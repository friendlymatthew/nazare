use super::{compare, sort};
use crate::compiler::{
    BufferId, BufferLayout, ColumnValue, Relation, Rows,
    compile::Compiler,
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{Grid, TopKSchedule, TopKStrategy};
use anyhow::{Result, bail, ensure};
use std::collections::BTreeMap;

pub(in crate::compiler) fn compile(
    compiler: &mut Compiler<'_>,
    input: &Relation,
    top: &TopKSchedule,
) -> Result<Relation> {
    let winners = match top.strategy {
        TopKStrategy::Block { width } => block_candidates(compiler, input, top, width)?,
        TopKStrategy::Merge => sort::compile(compiler, input, &top.order, Some(top.limit))?,
    };
    gather(compiler, input, winners, top.limit)
}

fn block_candidates(
    compiler: &mut Compiler<'_>,
    input: &Relation,
    top: &TopKSchedule,
    width: usize,
) -> Result<BufferId> {
    let grid = top.order.grid;
    grid.check_shared(compiler.limits, 1, "top-k")?;
    let lanes = grid.lanes;
    let shared = format!("var<workgroup> ids: array<u32, {lanes}>;");
    let mut base = KernelBuilder::new(grid)?;
    compare::emit(compiler, &mut base, input, &top.order.passes[0], grid, None)?;

    // Every discarded row already has at least K better rows in its block.
    // Retain a power-of-two width so each subsequent block consumes whole lists.
    let mut divisor = 1;
    let mut previous = None;
    let winners = loop {
        let rows = grid.rows.div_ceil(divisor);
        let blocks = rows.div_ceil(lanes);
        let mut kernel = base.for_rows(rows);
        kernel.guard_prefix(input.row_count(), divisor)?;
        let live = kernel.row_limit().to_owned();
        if let Some(src) = previous {
            let src = kernel.bind(src, Access::Read)?;
            // The last list is fully written, including sentinel padding.
            // Round the live prefix up to a list boundary before loading.
            kernel.emit(format_args!(
                "var item = 0xffffffffu;
                if row / {width}u * {width}u < {live} {{ item = {src}[row]; }}"
            ));
        } else {
            kernel.emit(format_args!(
                "var item = select(0xffffffffu,row,row < {live});"
            ));
        }
        sort::bitonic(&mut kernel);
        let bytes = (blocks * width) as u64 * 4;
        ensure!(
            bytes <= compiler.limits.max_storage_buffer_bytes,
            "top-k candidates exceed buffer limit"
        );
        let next = compiler.scratch(bytes);
        let dst = kernel.bind(next, Access::ReadWrite)?;
        kernel.emit(format_args!(
            "if lane < {width}u {{ {dst}[block * {width}u + lane] = item; }}"
        ));
        compiler.dispatches.push(kernel.finish_blocks(&shared)?);
        if blocks == 1 {
            break next;
        }
        previous = Some(next);
        divisor *= lanes / width;
    };
    Ok(winners)
}

#[derive(Clone, Copy)]
enum Copy {
    Scalar(u32),
    Record(usize),
}

/// Copy only the winning rows. Keep aggregate records intact so aliases
/// and deferred averages still share their sums and counts.
fn gather(
    compiler: &mut Compiler<'_>,
    input: &Relation,
    winners: BufferId,
    limit: u32,
) -> Result<Relation> {
    let capacity = limit as usize;
    let count = compiler.limit_count(input.row_count(), limit)?;
    let mut copies = BTreeMap::new();
    let mut columns = input.columns.clone();
    let mut remap = |layout: &mut BufferLayout| -> Result<()> {
        let (values, copy, words) = match layout {
            BufferLayout::Words { values, bits } => {
                let source = *bits;
                *bits = source.max(32);
                (values, Copy::Scalar(source), (*bits / 32) as usize)
            }
            BufferLayout::Aggregate { values, stride, .. } => {
                (values, Copy::Record(*stride), *stride)
            }
            BufferLayout::Constant(_) => return Ok(()),
            BufferLayout::Utf8 { .. } => bail!("variable-width top-k payload"),
        };
        let bytes = (capacity * words) as u64 * 4;
        ensure!(
            bytes <= compiler.limits.max_storage_buffer_bytes,
            "top-k output exceeds buffer limit"
        );
        *values = copies
            .entry(*values)
            .or_insert_with(|| (compiler.scratch(bytes), copy))
            .0;
        Ok(())
    };
    for column in &mut columns {
        match &mut column.value {
            ColumnValue::Stored(v) => remap(&mut v.layout)?,
            ColumnValue::SumRatio {
                numerator,
                denominator,
                ..
            } => {
                remap(&mut numerator.layout)?;
                if !matches!(denominator.layout, BufferLayout::Constant(_)) {
                    remap(&mut denominator.layout)?;
                }
            }
            ColumnValue::Average { sum, count } => {
                remap(&mut sum.layout)?;
                remap(&mut count.layout)?;
            }
        }
    }

    let mut base = KernelBuilder::new(Grid::block(capacity))?;
    base.guard_rows(count)?;
    let ids = base.bind(winners, Access::Read)?;
    base.emit(format_args!("let logical = {ids}[row];"));
    if let Some(indices) = input.rows.indices {
        let indices = base.bind(indices, Access::Read)?;
        base.emit(format_args!("let source = {indices}[logical];"));
    } else {
        base.emit("let source = logical;");
    }
    // Parameters, row IDs, optional live count and input permutation.
    let fixed = 2
        + usize::from(input.rows.indices.is_some())
        + usize::from(matches!(count, crate::compiler::RowCount::Computed(_)));
    let batch = compiler.limits.max_storage_bindings.saturating_sub(fixed) / 2;
    ensure!(batch > 0, "insufficient top-k gather bindings");
    let copies: Vec<_> = copies.into_iter().collect();
    for chunk in copies.chunks(batch) {
        let mut kernel = base.clone();
        for &(src, (dst, copy)) in chunk {
            let dst = kernel.bind(dst, Access::ReadWrite)?;
            match copy {
                Copy::Scalar(bits) => {
                    let value = kernel.load_at(src, bits, "source")?;
                    if bits == 64 {
                        kernel.emit(format_args!("{{ let pair = {value}; {dst}[row*2u] = pair.x; {dst}[row*2u+1u] = pair.y; }}"));
                    } else {
                        kernel.emit(format_args!("{dst}[row] = {value};"));
                    }
                }
                Copy::Record(stride) => {
                    let src = kernel.bind(src, Access::Read)?;
                    kernel.emit(format_args!(
                        "for (var i=0u; i<{stride}u; i++) {{
                        {dst}[row*{stride}u+i] = {src}[source*{stride}u+i];
                    }}"
                    ));
                }
            }
        }
        compiler.dispatches.push(kernel.finish()?);
    }
    Ok(Relation {
        columns,
        rows: Rows {
            capacity,
            count,
            indices: None,
            source_count: None,
        },
    })
}
