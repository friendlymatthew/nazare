use super::{
    BufferId, Dispatch, Relation, RowCount, Rows,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
    project, scan,
};
use anyhow::{Result, ensure};

/// Shift logical positions through any existing permutation. Only the page
/// needs new indices, while column data remains in physical row order.
pub(super) fn page(
    compiler: &mut Compiler<'_>,
    grid: crate::query::physical::Grid,
    offset: u32,
    limit: u32,
) -> Result<Relation> {
    let input = compiler.context.input;
    let mut kernel = KernelBuilder::new(grid)?;
    let n = match input.rows.count {
        RowCount::Known(n) => kernel.parameter(n.try_into()?),
        RowCount::Computed(_) => kernel.live_count(input.rows.count)?,
    };
    let skip = kernel.parameter(offset);
    let take = kernel.parameter(limit);
    let count = compiler.scratch(4);
    let indices = compiler.scratch(grid.rows as u64 * 4);
    let size = kernel.bind(count, Access::ReadWrite)?;
    let dst = kernel.bind(indices, Access::ReadWrite)?;
    let source = match input.rows.indices {
        Some(ids) => format!("{}[pos]", kernel.bind(ids, Access::Read)?),
        None => "pos".to_owned(),
    };
    kernel.emit(format_args!(
        "
        let length = min({take}, {n} - min({n}, {skip}));
        if row == 0u {{ {size}[0] = length; }}
        if row < length {{
            let pos = row + {skip};
            {dst}[row] = {source};
        }}"
    ));
    compiler.dispatches.push(kernel.finish()?);
    Ok(Relation {
        columns: input.columns.clone(),
        rows: Rows {
            capacity: input.rows.capacity,
            count: RowCount::Computed(count),
            indices: Some(indices),
            source_count: Some(input.rows.physical_count()),
        },
    })
}

/// Stable selection composes the incoming row map without moving column data.
pub(super) fn filter(
    compiler: &mut Compiler<'_>,
    grid: crate::query::physical::Grid,
    predicates: &[&crate::query::expr::Expr],
) -> Result<Relation> {
    let input = compiler.context.input;
    if grid.rows == 0 {
        expr::validate(&compiler.context, predicates)?;
        return Ok(input.clone());
    }

    let bitmap = compiler.scratch(grid.rows.div_ceil(32) as u64 * 4);
    let offsets = compiler.scratch(grid.blocks() as u64 * 4);
    let count = compiler.scratch(4);
    let mut mark = KernelBuilder::new(grid)?;
    let n = mark.live_count(input.rows.count)?;
    mark.emit(format_args!("var matched = false; if row < {n} {{"));
    mark.map_row(input.rows.indices)?;
    let condition = expr::condition(&compiler.context, predicates, &mut mark)?;
    mark.emit(format_args!("matched = {condition}; }}"));
    compiler
        .dispatches
        .push(select(mark, "matched", bitmap, offsets)?);
    scan::prefix(
        compiler,
        crate::query::physical::Grid {
            rows: grid.blocks(),
            ..grid
        },
        offsets,
        count,
    )?;

    let indices = compiler.scratch(grid.rows as u64 * 4);
    let mut scatter = KernelBuilder::new(grid)?;
    selected(&mut scatter, grid.lanes, bitmap, offsets)?;
    scatter.map_row(input.rows.indices)?;
    let source = scatter.source_row;
    let ids = scatter.bind(indices, Access::ReadWrite)?;
    scatter.emit(format_args!("{ids}[dst] = {source};"));
    compiler.dispatches.push(scatter.finish()?);

    Ok(Relation {
        columns: input.columns.clone(),
        rows: Rows {
            capacity: grid.rows,
            count: RowCount::Computed(count),
            indices: Some(indices),
            source_count: Some(input.rows.physical_count()),
        },
    })
}

// all projected columns use the same reservation so their rows stay aligned
pub(super) fn reserve(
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

pub(super) fn select(
    mut filter: KernelBuilder,
    condition: &str,
    bitmap: BufferId,
    offsets: BufferId,
) -> Result<Dispatch> {
    ensure!(
        filter.lanes().is_multiple_of(32),
        "selection requires whole bitmap words"
    );

    let words = filter.lanes() / 32;
    let bits = filter.bind(bitmap, Access::ReadWrite)?;
    let counts = filter.bind(offsets, Access::ReadWrite)?;

    filter.emit(format_args!(
        "
        if lane < {words}u {{ atomicStore(&flags[lane], 0u); }}
        workgroupBarrier();
        if row < params[0] && ({condition}) {{
            atomicOr(&flags[lane / 32u], 1u << (lane % 32u));
        }}
        workgroupBarrier();
        if lane == 0u {{
            var total = 0u;
            for (var i = 0u; i < {words}u; i++) {{
                let word = atomicLoad(&flags[i]);
                let index = block * {words}u + i;
                if index <= (params[0] - 1u) / 32u {{ {bits}[index] = word; }}
                total += countOneBits(word);
            }}
            {counts}[block] = total;
        }}"
    ));

    filter.finish_blocks(&format!(
        "var<workgroup> flags: array<atomic<u32>, {words}>;"
    ))
}

pub(super) fn selected(
    kernel: &mut KernelBuilder,
    lanes: usize,
    bitmap: BufferId,
    offsets: BufferId,
) -> Result<()> {
    let words = lanes / 32;
    let bits = kernel.bind(bitmap, Access::Read)?;
    let blocks = kernel.bind(offsets, Access::Read)?;

    kernel.emit(format_args!(
        "
            let word = row / 32u;
            let bit = 1u << (row % 32u);
            let flags = {bits}[word];
            if (flags & bit) == 0u {{ continue; }}
            let block = row / {lanes}u;
            var dst = {blocks}[block] + countOneBits(flags & (bit - 1u));
            for (var i = block * {words}u; i < word; i++) {{
                dst += countOneBits({bits}[i]);
            }}"
    ));

    Ok(())
}

pub(super) fn text_lengths(
    mut sizes: KernelBuilder,
    bitmap: BufferId,
    offsets: BufferId,
    lengths: BufferId,
) -> Result<Dispatch> {
    let mask = sizes.bind(bitmap, Access::Read)?;
    let positions = sizes.bind(offsets, Access::Read)?;
    let bytes = sizes.bind(lengths, Access::ReadWrite)?;

    sizes.emit(format_args!(
        "
                    let keep = ({mask}[row / 32u] & (1u << (row % 32u))) != 0u;
                    {bytes}[row] = select(0u, {positions}[row+1u] - {positions}[row], keep);"
    ));

    sizes.finish()
}

pub(super) fn scatter_text(
    mut kernel: KernelBuilder,
    output: project::TextOutput,
    lengths: BufferId,
) -> Result<Dispatch> {
    let offsets = output.src_offsets;
    let values = output.src_values;
    let starts = kernel.bind(lengths, Access::Read)?;
    let positions = kernel.bind(offsets, Access::Read)?;
    let src = kernel.bind(values, Access::Read)?;
    let positions_out = kernel.bind(output.offsets, Access::ReadWrite)?;
    let out = kernel.bind(output.values, Access::Atomic)?;

    let source = kernel.source_row;
    kernel.emit(format_args!(
        "
                    let begin = {positions}[{source}];
                    let end = {positions}[{source}+1u];
                    let start = {starts}[row];
                    if dst == 0u {{ {positions_out}[0] = 0u; }}
                    {positions_out}[dst+1u] = start + (end - begin);
                    for (var i = begin; i < end; i++) {{
                        let byte = ({src}[i/4u] >> ((i%4u)*8u)) & 255u;
                        let j = start + (i - begin);
                        atomicOr(&{out}[j/4u], byte << ((j%4u)*8u));
                    }}"
    ));

    kernel.finish()
}
