use super::{
    BufferId, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
    project::{self, Projection, TextOutput},
    scan::exclusive_scan,
};
use crate::query::{expr::Expr, physical::Compaction};
use anyhow::{Result, ensure};

const BLOCK: usize = 256;
const WORDS: usize = BLOCK / 32;

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    mode: Compaction,
    predicates: &[&Expr],
    rows: usize,
    projection: &Projection<'_>,
) -> Result<RowCount> {
    let mut filter = match mode {
        Compaction::GlobalAtomic => KernelBuilder::row_parallel(),
        Compaction::Stable | Compaction::WorkgroupAtomic => KernelBuilder::new(BLOCK as u32)?,
    };
    let condition = predicates
        .iter()
        .map(|p| expr::lower(p, compiler, &mut filter))
        .collect::<Result<Vec<_>>>()?
        .join(" && ");

    if rows == 0 {
        // Still validate computed expressions for empty inputs.
        for write in &projection.writes {
            project::emit(compiler, &mut filter, write, "row")?;
        }
        return Ok(RowCount::Known(0));
    }

    let count = match mode {
        Compaction::Stable => {
            let selection = select(compiler, filter, &condition, rows)?;

            project::dispatch(compiler, rows, &projection.writes, "dst", || {
                selection.kernel()
            })?;

            for (&(offsets, values), destination) in &projection.text {
                selection.text(compiler, offsets, values, destination)?;
            }

            selection.count
        }
        Compaction::GlobalAtomic | Compaction::WorkgroupAtomic => {
            ensure!(
                projection.text.is_empty(),
                "variable-width output requires stable compaction"
            );

            let count = compiler.zeroed_scratch(4);
            let local = mode == Compaction::WorkgroupAtomic;
            reserve(&mut filter, count, &condition, local)?;
            // All writes must share this reservation, even for computed columns.
            for write in &projection.writes {
                project::emit(compiler, &mut filter, write, "dst")?;
            }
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
        let mut kernel = KernelBuilder::row_parallel();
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
        output: &TextOutput,
    ) -> Result<()> {
        let mut kernel = self.kernel()?;

        // scan selected byte lengths in input order so strings stay contiguous
        let lengths = compiler.scratch(self.rows as u64 * 4);
        let mut sizes = KernelBuilder::row_parallel();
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
