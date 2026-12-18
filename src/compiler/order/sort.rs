use super::compare;
use crate::compiler::{
    BufferId, OutputLayout, RowCount,
    compile::Compiler,
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{OrderPass, OrderSchedule};
use anyhow::{Result, ensure};

pub(in crate::compiler) fn compile(
    compiler: &mut Compiler<'_>,
    output: &OutputLayout,
    schedule: &OrderSchedule,
) -> Result<BufferId> {
    let mut ranks = None;
    for (index, pass) in schedule.passes.iter().enumerate() {
        let final_pass = index + 1 == schedule.passes.len();

        ranks = Some(sort_pass(
            compiler, output, schedule, pass, ranks, final_pass,
        )?);
    }

    Ok(ranks.expect("validated order schedule"))
}

// Intermediate passes write the inverse permutation directly. Each row's rank
// then serves as the last comparison key in the next pass.
fn store(dst: &str, position: &str, inverse: bool) -> String {
    if inverse {
        format!("{dst}[item] = {position};")
    } else {
        format!("{dst}[{position}] = item;")
    }
}

fn sort_pass(
    compiler: &mut Compiler<'_>,
    output: &OutputLayout,
    schedule: &OrderSchedule,
    pass: &OrderPass,
    ranks: Option<BufferId>,
    final_pass: bool,
) -> Result<BufferId> {
    let grid = schedule.grid;
    ensure!(
        (grid.lanes + 1) * 4 <= compiler.limits.max_workgroup_storage_bytes,
        "insufficient workgroup memory for order by"
    );

    let mut kernel = KernelBuilder::new(grid)?;

    compare::emit(compiler, &mut kernel, output, pass, grid, ranks)?;

    let count = match output.row_count() {
        RowCount::Known(_) => "params[0]".to_owned(),
        RowCount::Computed(id) => format!("{}[0]", kernel.bind(id, Access::Read)?),
    };

    kernel.emit(format_args!("let n = {count};"));

    let bytes = grid.rows as u64 * 4;
    let mut order = compiler.scratch(bytes);
    let mut local = kernel.clone();
    let dst = local.bind(order, Access::ReadWrite)?;
    let lanes = grid.lanes;
    let write = store(&dst, "row", !final_pass && schedule.merge_widths.is_empty());

    // Pad the last block with a sentinel that sorts after every live row.
    local.emit(format_args!(
        "
        var item = select(0xffffffffu, row, row < n);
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
        if row < n {{ {write} }}"
    ));

    let shared = format!("var<workgroup> ids: array<u32, {lanes}>;");

    compiler.dispatches.push(local.finish_blocks(&shared)?);

    for &width in &schedule.merge_widths {
        let next = compiler.scratch(bytes);
        let mut merge = kernel.clone();
        let src = merge.bind(order, Access::Read)?;
        let dst = merge.bind(next, Access::ReadWrite)?;
        let inverse = !final_pass && schedule.merge_widths.last() == Some(&width);
        let write = store(&dst, "position", inverse);
        let width = merge.parameter(width);

        // Each row keeps its rank in its own run and finds its rank in the other.
        merge.emit(format_args!(
            "
            if row >= n {{ continue; }}
            let item = {src}[row];
            let width = {width};
            let start = row & ~(width - 1u);
            let other = start ^ width;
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
            let position = min(start, other) + (row - start) + lo;
            {write}"
        ));
        compiler.dispatches.push(merge.finish()?);
        order = next;
    }

    Ok(order)
}
