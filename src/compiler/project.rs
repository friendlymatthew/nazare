use super::{
    BufferId, BufferLayout, ColumnValue, MaterializedColumn, Relation, RelationColumn, RowCount,
    Rows, compact,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
    scan,
};
use crate::query::{
    expr::Expr,
    physical::{
        Placement, ProjectionOp, ProjectionPlan, ProjectionRows, ProjectionSource, ProjectionWrite,
        Temp, TempId, WriteId,
    },
};
use anyhow::{Context, Result};

struct Projection<'a> {
    pub columns: Vec<RelationColumn>,
    pub writes: Vec<Write<'a>>,
}

#[derive(Clone, Copy)]
enum Write<'a> {
    Text(TextOutput),
    Alias,
    Copy {
        src: BufferId,
        bits: u32,
        dst: BufferId,
    },
    Compute {
        expression: &'a Expr,
        dst: BufferId,
    },
}

#[derive(Clone, Copy)]
pub(super) struct TextOutput {
    pub src_offsets: BufferId,
    pub src_values: BufferId,
    pub offsets: BufferId,
    pub values: BufferId,
    pub byte_count: BufferId,
}

// packed rows share a word, so atomic writes require a cleared destination
fn word_access(bits: u32) -> Access {
    if bits < 32 {
        Access::Atomic
    } else {
        Access::ReadWrite
    }
}

impl Projection<'_> {
    pub fn text(&self, id: WriteId) -> Result<TextOutput> {
        let Some(Write::Text(output)) = self.writes.get(id.0) else {
            anyhow::bail!("expected text write")
        };

        Ok(*output)
    }
}

fn destination(
    source: BufferLayout,
    compiler: &mut Compiler<'_>,
) -> (BufferLayout, Write<'static>) {
    match source {
        BufferLayout::Constant(_) | BufferLayout::Aggregate { .. } => {
            unreachable!("only scan inputs can require projection writes")
        }
        BufferLayout::Words { values: src, bits } => {
            let bytes = compiler.capacity(src);
            let dst = if word_access(bits) == Access::Atomic {
                compiler.zeroed_scratch(bytes)
            } else {
                compiler.scratch(bytes)
            };

            (
                BufferLayout::Words { values: dst, bits },
                Write::Copy { src, bits, dst },
            )
        }
        BufferLayout::Utf8 {
            offsets, values, ..
        } => {
            let output = TextOutput {
                src_offsets: offsets,
                src_values: values,
                offsets: compiler.scratch(compiler.capacity(offsets)),
                values: compiler.zeroed_scratch(compiler.capacity(values)),
                byte_count: compiler.scratch(4),
            };

            (
                BufferLayout::Utf8 {
                    offsets: output.offsets,
                    values: output.values,
                    byte_count: Some(output.byte_count),
                },
                Write::Text(output),
            )
        }
    }
}

fn prepare<'a>(
    compiler: &mut Compiler<'a>,
    rows: usize,
    plan: &ProjectionPlan<'a>,
) -> Result<Projection<'a>> {
    let mut writes = Vec::new();
    let mut destinations: Vec<MaterializedColumn> = Vec::with_capacity(plan.writes.len());

    for (i, write) in plan.writes.iter().enumerate() {
        let value = match *write {
            ProjectionWrite::Copy(id) => {
                let mut value = compiler.context.column(id)?.clone();

                if matches!(plan.schedule.rows, ProjectionRows::Empty { .. }) {
                    writes.push(Write::Alias);
                } else if let Some(alias) = plan.schedule.aliases.get(&WriteId(i)) {
                    value.layout = destinations[alias.0].layout;
                    writes.push(Write::Alias);
                } else {
                    let (layout, write) = destination(value.layout, compiler);
                    value.layout = layout;
                    writes.push(write);
                }

                value
            }
            ProjectionWrite::Compute(_) if rows == 0 => {
                writes.push(Write::Alias);
                MaterializedColumn {
                    layout: BufferLayout::Constant(None),
                    dictionary: None,
                }
            }
            ProjectionWrite::Compute(id) => {
                let expression = *plan
                    .expressions
                    .get(id.0)
                    .context("unknown projection expression")?;
                let dst = compiler.scratch(rows as u64 * 4);

                writes.push(Write::Compute { expression, dst });

                MaterializedColumn {
                    layout: BufferLayout::Words {
                        values: dst,
                        bits: 32,
                    },
                    dictionary: None,
                }
            }
        };

        destinations.push(value);
    }

    let mut columns = Vec::with_capacity(plan.outputs.len());
    for output in &plan.outputs {
        let value = match output.source {
            ProjectionSource::Existing(id) => compiler.context.input.column(id)?.value.clone(),
            ProjectionSource::Written(id) => ColumnValue::Stored(
                destinations
                    .get(id.0)
                    .context("unknown projection write")?
                    .clone(),
            ),
        };

        columns.push(RelationColumn {
            id: output.field.id,
            field: output.field.field_ref.clone(),
            value,
        });
    }

    Ok(Projection { columns, writes })
}

fn emit(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    write: &Write<'_>,
    index: &str,
) -> Result<()> {
    match *write {
        Write::Alias | Write::Text(_) => anyhow::bail!("expected word write"),
        Write::Compute { expression, dst } => {
            let word = expr::lower_word(expression, &compiler.context, kernel)?;
            let out = kernel.bind(dst, Access::ReadWrite)?;
            kernel.emit(format_args!("{out}[{index}] = {word};"));
        }
        Write::Copy { src, bits, dst } => {
            let out = kernel.bind(dst, word_access(bits))?;

            let value = kernel.load(src, bits)?;
            match bits {
                64 => kernel.emit(format_args!(
                    "{{ let pair = {value}; {out}[2u*{index}] = pair.x; {out}[2u*{index}+1u] = pair.y; }}"
                )),
                32 => kernel.emit(format_args!("{out}[{index}] = {value};")),
                _ => {
                    let lanes = 32 / bits;
                    kernel.emit(format_args!(
                        "atomicOr(&{out}[{index} / {lanes}u], {value} << (({index} % {lanes}u) * {bits}u));"
                    ));
                }
            }
        }
    }

    Ok(())
}

pub(super) fn compile<'a>(
    compiler: &mut Compiler<'a>,
    rows: usize,
    plan: &ProjectionPlan<'a>,
) -> Result<Relation> {
    let projection = prepare(compiler, rows, plan)?;
    let schedule = &plan.schedule;

    if let ProjectionRows::Empty { predicates } = &schedule.rows {
        expr::validate(&compiler.context, predicates)?;
        expr::validate(&compiler.context, &plan.expressions)?;
    }

    let mut temps = Vec::with_capacity(schedule.temps.len());
    for temp in &schedule.temps {
        temps.push(match *temp {
            Temp::Words(words) => compiler.scratch(words as u64 * 4),
            Temp::AtomicCounter => compiler.zeroed_scratch(4),
            Temp::ByteCount(id) => projection.text(id)?.byte_count,
        });
    }

    let buffer = |id: TempId| temps[id.0];

    for (grid, op) in &schedule.stages {
        let dispatch = match *op {
            ProjectionOp::Select {
                selection,
                ref predicates,
            } => {
                let mut kernel = KernelBuilder::new(*grid)?;
                let predicate = expr::condition(&compiler.context, predicates, &mut kernel)?;

                compact::select(
                    kernel,
                    &predicate,
                    buffer(selection.bitmap),
                    buffer(selection.offsets),
                )?
            }
            ProjectionOp::Scan { values, totals } => {
                scan::prefix(compiler, *grid, buffer(values), buffer(totals))?;
                continue;
            }
            ProjectionOp::Project {
                ref placement,
                ref writes,
            } => {
                let mut kernel = KernelBuilder::new(*grid)?;
                // Direct writes stay in physical order and inherit the input permutation.
                kernel.guard_rows(compiler.context.input.rows.count)?;
                let index = match placement {
                    Placement::Direct => {
                        kernel.map_row(compiler.context.input.rows.indices)?;
                        kernel.source_row
                    }
                    Placement::Selected(selection) => {
                        compact::selected(
                            &mut kernel,
                            selection.lanes,
                            buffer(selection.bitmap),
                            buffer(selection.offsets),
                        )?;

                        "dst"
                    }
                    Placement::Atomic {
                        count,
                        local,
                        predicates,
                    } => {
                        let predicate =
                            expr::condition(&compiler.context, predicates, &mut kernel)?;
                        compact::reserve(&mut kernel, buffer(*count), &predicate, *local)?;
                        "dst"
                    }
                };

                for id in writes {
                    emit(compiler, &mut kernel, &projection.writes[id.0], index)?;
                }

                if matches!(placement, Placement::Atomic { .. }) {
                    kernel.emit("}");
                }
                if matches!(placement, Placement::Atomic { local: true, .. }) {
                    kernel.finish_blocks(
                        "var<workgroup> matches: atomic<u32>; var<workgroup> base: u32;",
                    )?
                } else {
                    kernel.finish()?
                }
            }
            ProjectionOp::TextLengths {
                write,
                bitmap,
                lengths,
            } => {
                let output = projection.text(write)?;
                compact::text_lengths(
                    KernelBuilder::new(*grid)?,
                    buffer(bitmap),
                    output.src_offsets,
                    buffer(lengths),
                )?
            }
            ProjectionOp::ScatterText {
                write,
                selection,
                lengths,
            } => {
                let mut kernel = KernelBuilder::new(*grid)?;
                compact::selected(
                    &mut kernel,
                    selection.lanes,
                    buffer(selection.bitmap),
                    buffer(selection.offsets),
                )?;

                compact::scatter_text(kernel, projection.text(write)?, buffer(lengths))?
            }
        };

        compiler.dispatches.push(dispatch);
    }

    let input = compiler.context.input.rows;
    let rows = match schedule.rows {
        ProjectionRows::Input => input,
        ProjectionRows::Computed(count) => Rows {
            capacity: rows,
            count: RowCount::Computed(buffer(count)),
            indices: None,
            source_count: None,
        },
        ProjectionRows::Empty { .. } => Rows {
            capacity: 0,
            count: RowCount::Known(0),
            indices: None,
            source_count: None,
        },
    };
    Ok(Relation {
        columns: projection.columns,
        rows,
    })
}
