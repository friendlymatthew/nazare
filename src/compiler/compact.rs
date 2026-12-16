use super::{
    BufferId, BufferLayout, OutputColumn, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
    scan::exclusive_scan,
};
use crate::query::{expr::Expr, physical::Compaction};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;

const BLOCK: usize = 256;
const WORDS: usize = BLOCK / 32;

// ordered maps give each distinct source one destination and deterministic bindings
#[derive(Default)]
struct Scatter {
    words: BTreeMap<(BufferId, u32), BufferId>,
    text: BTreeMap<(BufferId, BufferId), TextOutput>,
}

struct TextOutput {
    offsets: BufferId,
    values: BufferId,
    byte_count: BufferId,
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

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    mode: Compaction,
    predicates: &[&Expr],
    rows: usize,
    columns: &mut [OutputColumn],
) -> Result<RowCount> {
    let mut filter = KernelBuilder::new(BLOCK as u32)?;
    let condition = predicates
        .iter()
        .map(|p| expr::lower(p, compiler, &mut filter))
        .collect::<Result<Vec<_>>>()?
        .join(" && ");

    if rows == 0 {
        return Ok(RowCount::Known(0));
    }

    let mut transfers = Scatter::default();
    for column in columns {
        column.value.layout = transfers.destination(column.value.layout, compiler);
    }

    let mut words = transfers.words.into_iter();
    let count = match mode {
        Compaction::Stable => {
            let selection = select(compiler, filter, &condition, rows)?;

            // leave three bindings for the bitmap, block offsets and parameters
            let max_columns = compiler.limits.max_storage_bindings.saturating_sub(3) / 2;
            ensure!(max_columns > 0, "insufficient bindings for stable scatter");

            while words.len() > 0 {
                let mut kernel = selection.kernel()?;
                write_words(&mut kernel, words.by_ref().take(max_columns))?;
                compiler.dispatches.push(kernel.finish(rows)?);
            }

            for ((offsets, values), destination) in transfers.text {
                selection.text(compiler, offsets, values, destination)?;
            }

            selection.count
        }
        Compaction::GlobalAtomic | Compaction::WorkgroupAtomic => {
            ensure!(
                transfers.text.is_empty(),
                "variable-width output requires stable compaction"
            );

            let count = compiler.zeroed_scratch(4);
            let local = mode == Compaction::WorkgroupAtomic;
            reserve(&mut filter, count, &condition, local)?;
            write_words(&mut filter, words)?;
            filter.emit("}");

            let dispatch = if local {
                filter.finish_blocks(
                    rows,
                    "var<workgroup> matches: atomic<u32>; var<workgroup> base: u32;",
                )?
            } else {
                filter.finish(rows)?
            };
            compiler.dispatches.push(dispatch);
            count
        }
    };

    Ok(RowCount::Computed(count))
}

// all projected columns use the same reservation so their rows stay aligned
fn reserve(
    filter: &mut KernelBuilder,
    count: BufferId,
    condition: &str,
    local: bool,
) -> Result<()> {
    let counter = filter.bind(count, Access::Atomic)?;
    if local {
        filter.emit(format_args!(
            "
                    if lane == 0u {{ atomicStore(&matches, 0u); }}
                    workgroupBarrier();
                    let keep = row < params[0] && ({condition});
                    var rank = 0u;
                    if keep {{ rank = atomicAdd(&matches, 1u); }}
                    workgroupBarrier();
                    if lane == 0u {{
                        let n = atomicLoad(&matches);
                        if n != 0u {{ base = atomicAdd(&{counter}[0], n); }}
                    }}
                    workgroupBarrier();
                    if keep {{ let dst = base + rank;"
        ));
    } else {
        filter.emit(format_args!(
            "if {condition} {{ let dst = atomicAdd(&{counter}[0], 1u);"
        ));
    }

    Ok(())
}

fn write_words(
    kernel: &mut KernelBuilder,
    columns: impl Iterator<Item = ((BufferId, u32), BufferId)>,
) -> Result<()> {
    for ((src, bits), dst) in columns {
        let out = kernel.bind(dst, word_access(bits))?;
        if bits == 64 {
            let src = kernel.bind(src, Access::Read)?;
            kernel.emit(format_args!(
                "{out}[2u*dst] = {src}[2u*row]; {out}[2u*dst+1u] = {src}[2u*row+1u];"
            ));
        } else {
            let value = kernel.load(src, bits)?;
            if bits == 32 {
                kernel.emit(format_args!("{out}[dst] = {value};"));
            } else {
                let lanes = 32 / bits;
                kernel.emit(format_args!(
                    "atomicOr(&{out}[dst / {lanes}u], {value} << ((dst % {lanes}u) * {bits}u));"
                ));
            }
        }
    }

    Ok(())
}

struct Selection {
    count: BufferId,
    bitmap: BufferId,
    offsets: BufferId,
    rows: usize,
}

fn select(
    compiler: &mut Compiler<'_>,
    mut filter: KernelBuilder,
    condition: &str,
    rows: usize,
) -> Result<Selection> {
    let blocks = rows.div_ceil(BLOCK);
    let bitmap = compiler.scratch(rows.div_ceil(32) as u64 * 4);
    let offsets = compiler.scratch(blocks as u64 * 4);

    let bits = filter.bind(bitmap, Access::ReadWrite)?;
    let counts = filter.bind(offsets, Access::ReadWrite)?;
    filter.emit(format_args!(
        "
        if lane < {WORDS}u {{ atomicStore(&flags[lane], 0u); }}
        workgroupBarrier();
        if row < params[0] && ({condition}) {{
            atomicOr(&flags[lane / 32u], 1u << (lane % 32u));
        }}
        workgroupBarrier();
        if lane == 0u {{
            var total = 0u;
            for (var i = 0u; i < {WORDS}u; i++) {{
                let word = atomicLoad(&flags[i]);
                let index = block * {WORDS}u + i;
                if index <= (params[0] - 1u) / 32u {{ {bits}[index] = word; }}
                total += countOneBits(word);
            }}
            {counts}[block] = total;
        }}"
    ));
    compiler.dispatches.push(filter.finish_blocks(
        rows,
        &format!("var<workgroup> flags: array<atomic<u32>, {WORDS}>;"),
    )?);

    let count = compiler.scratch(4);
    exclusive_scan(compiler, offsets, blocks, count)?;

    Ok(Selection {
        count,
        bitmap,
        offsets,
        rows,
    })
}

impl Selection {
    fn kernel(&self) -> Result<KernelBuilder> {
        let mut kernel = KernelBuilder::new(BLOCK as u32)?;
        let bits = kernel.bind(self.bitmap, Access::Read)?;
        let blocks = kernel.bind(self.offsets, Access::Read)?;
        kernel.emit(format_args!(
            "
            let word = row / 32u;
            let bit = 1u << (row % 32u);
            let flags = {bits}[word];
            if (flags & bit) == 0u {{ continue; }}
            let block = row / {BLOCK}u;
            var dst = {blocks}[block] + countOneBits(flags & (bit - 1u));
            for (var i = block * {WORDS}u; i < word; i++) {{
                dst += countOneBits({bits}[i]);
            }}"
        ));

        Ok(kernel)
    }

    fn text(
        &self,
        compiler: &mut Compiler<'_>,
        offsets: BufferId,
        values: BufferId,
        output: TextOutput,
    ) -> Result<()> {
        let mut kernel = self.kernel()?;

        // scan selected byte lengths in input order so strings stay contiguous
        let lengths = compiler.scratch(self.rows as u64 * 4);
        let mut sizes = KernelBuilder::new(BLOCK as u32)?;
        let mask = sizes.bind(self.bitmap, Access::Read)?;
        let positions = sizes.bind(offsets, Access::Read)?;
        let bytes = sizes.bind(lengths, Access::ReadWrite)?;
        sizes.emit(format_args!(
            "
                    let keep = ({mask}[row / 32u] & (1u << (row % 32u))) != 0u;
                    {bytes}[row] = select(0u, {positions}[row+1u] - {positions}[row], keep);"
        ));
        compiler.dispatches.push(sizes.finish(self.rows)?);
        exclusive_scan(compiler, lengths, self.rows, output.byte_count)?;

        let starts = kernel.bind(lengths, Access::Read)?;
        let positions = kernel.bind(offsets, Access::Read)?;
        let src = kernel.bind(values, Access::Read)?;
        let positions_out = kernel.bind(output.offsets, Access::ReadWrite)?;
        let out = kernel.bind(output.values, Access::Atomic)?;

        kernel.emit(format_args!(
            "
                    let begin = {positions}[row];
                    let end = {positions}[row+1u];
                    let start = {starts}[row];
                    if dst == 0u {{ {positions_out}[0] = 0u; }}
                    {positions_out}[dst+1u] = start + (end - begin);
                    for (var i = begin; i < end; i++) {{
                        let byte = ({src}[i/4u] >> ((i%4u)*8u)) & 255u;
                        let j = start + (i - begin);
                        atomicOr(&{out}[j/4u], byte << ((j%4u)*8u));
                    }}"
        ));

        compiler.dispatches.push(kernel.finish(self.rows)?);
        Ok(())
    }
}
