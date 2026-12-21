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
                    in_result_order: false,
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
                    dictionary: match expression {
                        Expr::Dictionary { labels, .. } => Some(std::sync::Arc::new(
                            crate::storage::Dictionary::new(labels.clone())?,
                        )),
                        _ => None,
                    },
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

/// Scan the lengths of the surviving strings, using the projected key
/// to locate each original value.
pub(super) fn gather_text(
    compiler: &mut Compiler<'_>,
    result: &mut Relation,
    text: &crate::query::physical::LateText<'_>,
    source: BufferLayout,
    capacity: usize,
) -> Result<()> {
    use crate::query::physical::Grid;
    let BufferLayout::Utf8 {
        offsets: src_offsets,
        values: src_values,
        ..
    } = source
    else {
        anyhow::bail!("expected UTF-8 source")
    };
    let rows = result.rows;
    let layout = if capacity == 0 {
        BufferLayout::Constant(None)
    } else {
        let count = rows.count;
        let key = result.column(text.key)?;
        let layout = key
            .value
            .stored()
            .context("expected stored group key")?
            .layout;
        let grid = Grid::block(capacity);
        let bytes = capacity
            .checked_mul(text.column.max_text_bytes)
            .context("text size overflow")?;
        let offsets = (capacity as u64 + 1) * 4;
        let size = (bytes as u64).max(4).next_multiple_of(4);
        anyhow::ensure!(
            u32::try_from(bytes).is_ok()
                && size.max(offsets) <= compiler.limits.max_storage_buffer_bytes,
            "late text exceeds buffer limit"
        );
        let output = TextOutput {
            src_offsets,
            src_values,
            offsets: compiler.scratch(offsets),
            values: compiler.zeroed_scratch(size),
            byte_count: compiler.scratch(4),
        };
        let lengths = compiler.scratch(capacity as u64 * 4);
        let mut kernel = KernelBuilder::new(grid)?;
        kernel.guard_rows(count)?;
        // Without a selection, gathering in physical order avoids an
        // extra ID buffer. The result decoder then applies the permutation.
        let permutation = rows.indices.filter(|_| rows.source_count.is_some());
        kernel.map_row(permutation)?;
        let (value, _) = kernel.load_fixed(layout, key.field.data_type, kernel.source_row)?;
        let base = kernel.parameter(text.base);
        kernel.emit(format_args!("let src_row = {value} - {base};"));
        let mut sizes = kernel.clone();
        if permutation.is_some() {
            // Save the resolved IDs so the scatter stays within eight bindings
            // even with a computed count and an input permutation.
            let ids = compiler.scratch(capacity as u64 * 4);
            let dst = sizes.bind(ids, Access::ReadWrite)?;
            sizes.emit(format_args!("{dst}[row] = src_row;"));
            kernel = KernelBuilder::new(grid)?;
            kernel.guard_rows(count)?;
            let src = kernel.bind(ids, Access::Read)?;
            kernel.emit(format_args!("let src_row = {src}[row];"));
        }
        let positions = sizes.bind(src_offsets, Access::Read)?;
        let dest = sizes.bind(lengths, Access::ReadWrite)?;
        sizes.emit(format_args!(
            "{dest}[row] = {positions}[src_row+1u] - {positions}[src_row];"
        ));
        compiler.dispatches.push(sizes.finish()?);
        scan::prefix_live(compiler, grid, lengths, output.byte_count, count)?;
        kernel.emit("let dst = row;");
        kernel.source_row = "src_row";
        compiler
            .dispatches
            .push(compact::scatter_text(kernel, output, lengths)?);
        BufferLayout::Utf8 {
            offsets: output.offsets,
            values: output.values,
            byte_count: Some(output.byte_count),
            in_result_order: permutation.is_some(),
        }
    };
    result.columns.insert(
        text.position,
        RelationColumn {
            id: text.field.id,
            field: text.field.field_ref.clone(),
            value: ColumnValue::Stored(MaterializedColumn {
                layout,
                dictionary: None,
            }),
        },
    );
    Ok(())
}
