use super::{
    BufferId, BufferLayout, MaterializedColumn, OutputColumn,
    compile::{ColumnValue, Compiler},
    expr,
    kernel::{Access, KernelBuilder},
};
use crate::query::{expr::Expr, logical::LogicalField, physical::Materialization};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

pub(super) struct Projection<'a> {
    pub columns: Vec<OutputColumn>,
    pub writes: Vec<Write<'a>>,
    pub text: BTreeMap<(BufferId, BufferId), TextOutput>,
}

pub(super) enum Write<'a> {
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

// ordered maps give each distinct source one destination and deterministic bindings
#[derive(Default)]
struct Scatter {
    words: BTreeMap<(BufferId, u32), BufferId>,
    text: BTreeMap<(BufferId, BufferId), TextOutput>,
}

pub(super) struct TextOutput {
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

impl Scatter {
    fn destination(&mut self, source: BufferLayout, compiler: &mut Compiler<'_>) -> BufferLayout {
        match source {
            BufferLayout::Constant(_) | BufferLayout::Aggregate { .. } => {
                unreachable!("aggregate outputs are terminal")
            }
            BufferLayout::Words { values, bits } => {
                let output = self.words.entry((values, bits)).or_insert_with(|| {
                    let bytes = compiler.capacity(values);
                    if word_access(bits) == Access::Atomic {
                        compiler.zeroed_scratch(bytes)
                    } else {
                        compiler.scratch(bytes)
                    }
                });

                BufferLayout::Words {
                    values: *output,
                    bits,
                }
            }
            BufferLayout::Utf8 {
                offsets, values, ..
            } => {
                let output = self
                    .text
                    .entry((offsets, values))
                    .or_insert_with(|| TextOutput {
                        offsets: compiler.scratch(compiler.capacity(offsets)),
                        values: compiler.zeroed_scratch(compiler.capacity(values)),
                        byte_count: compiler.scratch(4),
                    });

                BufferLayout::Utf8 {
                    offsets: output.offsets,
                    values: output.values,
                    byte_count: Some(output.byte_count),
                }
            }
        }
    }
}

pub(super) fn prepare<'a>(
    compiler: &mut Compiler<'a>,
    rows: usize,
    fields: &[&LogicalField],
    strategy: Materialization,
) -> Result<Projection<'a>> {
    let mut columns = Vec::with_capacity(fields.len());
    let mut scatter = Scatter::default();
    let mut writes = Vec::new();
    for field in fields {
        let value = match compiler.column(field.id)?.clone() {
            ColumnValue::Materialized(mut value) => {
                if rows > 0 && matches!(strategy, Materialization::Compact(_)) {
                    value.layout = scatter.destination(value.layout, compiler);
                }
                value
            }
            ColumnValue::Computed(expression) => {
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
        columns.push(OutputColumn {
            field: field.field_ref.clone(),
            value,
        });
    }
    writes.extend(
        scatter
            .words
            .into_iter()
            .map(|((src, bits), dst)| Write::Copy { src, bits, dst }),
    );
    Ok(Projection {
        columns,
        writes,
        text: scatter.text,
    })
}

pub(super) fn dispatch(
    compiler: &mut Compiler<'_>,
    rows: usize,
    writes: &[Write<'_>],
    index: &str,
    make_kernel: impl Fn() -> Result<KernelBuilder>,
) -> Result<()> {
    let mut pending = writes;
    while !pending.is_empty() {
        let mut kernel = make_kernel()?;
        let mut count = 0;
        for write in pending {
            if !kernel.try_append(compiler.limits.max_storage_bindings, |kernel| {
                emit(compiler, kernel, write, index)
            })? {
                break;
            }
            count += 1;
        }
        ensure!(
            count > 0,
            "insufficient storage bindings for a projected column"
        );
        if rows > 0 {
            compiler.dispatches.push(kernel.finish(rows)?);
        }
        pending = &pending[count..];
    }
    Ok(())
}

pub(super) fn emit(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    write: &Write<'_>,
    index: &str,
) -> Result<()> {
    match *write {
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
