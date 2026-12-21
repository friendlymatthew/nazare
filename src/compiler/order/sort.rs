use super::compare;
use crate::compiler::{
    BufferId, Relation,
    compile::Compiler,
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{OrderPass, OrderSchedule};
use anyhow::Result;

pub(in crate::compiler) fn compile(
    compiler: &mut Compiler<'_>,
    output: &Relation,
    schedule: &OrderSchedule,
    limit: Option<u32>,
) -> Result<BufferId> {
    let mut ranks = None;
    for (index, pass) in schedule.passes.iter().enumerate() {
        let final_pass = index + 1 == schedule.passes.len();

        ranks = Some(sort_pass(
            compiler, output, schedule, pass, ranks, final_pass, limit,
        )?);
    }

    Ok(ranks.expect("validated order schedule"))
}

// Intermediate passes write the inverse permutation directly. Each row's rank
// then serves as the last comparison key in the next pass.
fn store(dst: &str, position: &str, inverse: bool, indices: Option<&str>) -> String {
    if inverse {
        format!("{dst}[item] = {position};")
    } else if let Some(ids) = indices {
        format!("{dst}[{position}] = {ids}[item];")
    } else {
        format!("{dst}[{position}] = item;")
    }
}

fn sort_pass(
    compiler: &mut Compiler<'_>,
    output: &Relation,
    schedule: &OrderSchedule,
    pass: &OrderPass,
    ranks: Option<BufferId>,
    final_pass: bool,
    limit: Option<u32>,
) -> Result<BufferId> {
    let grid = schedule.grid;
    grid.check_shared(compiler.limits, 1, "order by")?;
    let mut kernel = KernelBuilder::new(grid)?;

    compare::emit(compiler, &mut kernel, output, pass, grid, ranks)?;

    let bytes = grid.rows as u64 * 4;
    let mut order = compiler.scratch(bytes);
    // Comparisons and ranks use logical positions. Compose with the input
    // permutation on the final write, or in the top-K gather when bounded.
    let indices = output
        .rows
        .indices
        .filter(|_| limit.is_none())
        .map(|id| kernel.bind(id, Access::Read))
        .transpose()?;
    let mut local = kernel.clone();
    local.guard_rows(output.row_count())?;
    local.emit(format!("let n = {};", local.row_limit()));
    let dst = local.bind(order, Access::ReadWrite)?;
    let lanes = grid.lanes;
    let write = store(
        &dst,
        "row",
        !final_pass && schedule.merge_widths.is_empty(),
        indices
            .as_deref()
            .filter(|_| final_pass && schedule.merge_widths.is_empty()),
    );

    // Pad the last block with a sentinel that sorts after every live row.
    local.emit("var item = select(0xffffffffu, row, row < n);");
    bitonic(&mut local);
    local.emit(format_args!("if row < n {{ {write} }}"));
    let shared = format!("var<workgroup> ids: array<u32, {lanes}>;");
    compiler.dispatches.push(local.finish_blocks(&shared)?);

    let mut rows = grid.rows;
    let mut stride = grid.lanes as u32;
    for &width in &schedule.merge_widths {
        // The first pass reads whole blocks. Subsequent passes see only
        // the packed winners of each run, including a possibly short tail.
        let mut merge = kernel.for_rows(rows);
        if stride == width {
            merge.guard_rows(output.row_count())?;
        } else {
            merge.guard_runs(output.row_count(), width, stride)?;
        }
        merge.emit(format!("let n = {};", merge.row_limit()));
        let span = 2 * width as usize;
        let keep = span.min(limit.unwrap_or(u32::MAX) as usize);
        rows = (grid.rows / span) * keep + (grid.rows % span).min(keep);
        let next = compiler.scratch(rows as u64 * 4);
        let src = merge.bind(order, Access::Read)?;
        let dst = merge.bind(next, Access::ReadWrite)?;
        let inverse = !final_pass && schedule.merge_widths.last() == Some(&width);
        let write = store(
            &dst,
            "position",
            inverse,
            indices
                .as_deref()
                .filter(|_| final_pass && schedule.merge_widths.last() == Some(&width)),
        );
        let width = merge.parameter(stride);
        // The first truncated level can have a different output stride
        // from its input. Later levels merge two K-wide lists into one.
        let (bounds, write_rank) = if keep < span {
            let keep = merge.parameter(keep as u32);
            (
                format!("let run = row / width;
                    let start = run * width;
                    let other = select(start + min(width, n - start), start - width, (run & 1u) != 0u);
                    let base = (run >> 1u) * {keep};"),
                format!("if rank < {keep} {{ let position = base + rank; {write} }}"),
            )
        } else {
            (
                "let start = row & ~(width - 1u); let other = start ^ width;".to_owned(),
                format!("let position = min(start, other) + rank; {write}"),
            )
        };
        stride = keep as u32;

        // Each row keeps its rank in its own run and finds its rank in the other.
        merge.emit(format_args!(
            "
            let item = {src}[row];
            let width = {width};
            {bounds}
            var lo = 0u;
            var hi = min(width, n - min(n, other));
            while lo < hi {{
                let mid = (lo + hi) / 2u;
                if precedes({src}[other + mid], item) {{
                    lo = mid + 1u;
                }} else {{
                    hi = mid;
                }}
            }}
            let rank = (row - start) + lo;
            {write_rank}"
        ));
        compiler.dispatches.push(merge.finish()?);
        order = next;
    }

    Ok(order)
}

// Sort logical row IDs in a workgroup. All lanes participate, including
// sentinel lanes in the last partial block.
pub(super) fn bitonic(kernel: &mut KernelBuilder) {
    let lanes = kernel.lanes();
    kernel.emit(format_args!(
        "
        for (var size = 2u; size <= {lanes}u; size *= 2u) {{
            for (var step = size / 2u; step > 0u; step /= 2u) {{
                ids[lane] = item;
                workgroupBarrier();
                let peer = ids[lane ^ step];
                workgroupBarrier();
                let take_min = ((lane & size) == 0u) == ((lane & step) == 0u);
                if precedes(peer, item) == take_min {{ item = peer; }}
            }}
        }}
"
    ));
}
