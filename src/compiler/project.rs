use super::{
    BufferId, BufferLayout, MaterializedColumn, OutputColumn, OutputLayout, RowCount, compact,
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
    pub columns: Vec<OutputColumn>,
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
            unreachable!("aggregate outputs are terminal")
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
                let mut value = compiler.column(id)?.clone();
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
            ProjectionSource::Existing(id) => compiler.column(id)?.clone(),
            ProjectionSource::Written(id) => destinations
                .get(id.0)
                .context("unknown projection write")?
                .clone(),
        };

        columns.push(OutputColumn {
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
            let value = expr::lower(expression, compiler, kernel)?;
            let word = expr::encode_word(&value, expression.data_type())?;
            let out = kernel.bind(dst, Access::ReadWrite)?;
            kernel.emit(format_args!("{out}[{index}] = {word};"));
        }
        Write::Copy { src, bits, dst } => {
            let out = kernel.bind(dst, word_access(bits))?;
            if bits == 64 {
                let src = kernel.bind(src, Access::Read)?;
                kernel.emit(format_args!(
                    "{out}[2u*{index}] = {src}[2u*row]; {out}[2u*{index}+1u] = {src}[2u*row+1u];"
                ));
            } else {
                let value = kernel.load(src, bits)?;
                if bits == 32 {
                    kernel.emit(format_args!("{out}[{index}] = {value};"));
                } else {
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
) -> Result<OutputLayout> {
    let projection = prepare(compiler, rows, plan)?;
    let schedule = &plan.schedule;
    if let ProjectionRows::Empty { predicates } = &schedule.rows {
        expr::validate(compiler, predicates)?;
        expr::validate(compiler, &plan.expressions)?;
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
        let mut kernel = KernelBuilder::new(*grid)?;
        let dispatch = match *op {
            ProjectionOp::Select {
                selection,
                ref predicates,
            } => {
                let predicate = condition(compiler, predicates, &mut kernel)?;
                compact::select(
                    kernel,
                    &predicate,
                    buffer(selection.bitmap),
                    buffer(selection.offsets),
                )?
            }
            ProjectionOp::Scan { values, totals } => {
                scan::scan(kernel, buffer(values), buffer(totals))?
            }
            ProjectionOp::AddOffsets { values, offsets } => {
                scan::add_offsets(kernel, buffer(values), buffer(offsets))?
            }
            ProjectionOp::Project {
                ref placement,
                ref writes,
            } => {
                let index = match placement {
                    Placement::Direct => "row",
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
                        let predicate = condition(compiler, predicates, &mut kernel)?;
                        compact::reserve(&mut kernel, buffer(*count), &predicate, *local)?;
                        "dst"
                    }
                };
                for id in writes {
                    emit(compiler, &mut kernel, &projection.writes[id.0], index)?;
                }
                if let Placement::Atomic { local, .. } = placement {
                    kernel.emit("}");
                    if *local {
                        kernel.finish_blocks(
                            "var<workgroup> matches: atomic<u32>; var<workgroup> base: u32;",
                        )?
                    } else {
                        kernel.finish()?
                    }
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
                compact::text_lengths(kernel, buffer(bitmap), output.src_offsets, buffer(lengths))?
            }
            ProjectionOp::ScatterText {
                write,
                selection,
                lengths,
            } => {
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
    let row_count = match schedule.rows {
        ProjectionRows::Computed(count) => RowCount::Computed(buffer(count)),
        ProjectionRows::Input => RowCount::Known(rows),
        ProjectionRows::Empty { .. } => RowCount::Known(0),
    };
    Ok(OutputLayout::Projection {
        columns: projection.columns,
        row_count,
    })
}

fn condition(
    compiler: &Compiler<'_>,
    predicates: &[&Expr],
    kernel: &mut KernelBuilder,
) -> Result<String> {
    Ok(predicates
        .iter()
        .map(|p| expr::lower(p, compiler, kernel))
        .collect::<Result<Vec<_>>>()?
        .join(" && "))
}
