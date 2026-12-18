// stable binary radix passes permute row ids only, leaving column buffers untouched
use super::load_key;
use crate::{
    compiler::{
        BufferId,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
        scan,
    },
    query::{
        logical::ColumnId,
        physical::{Grid, RadixDigit, SortSchedule},
    },
};
use anyhow::{Result, ensure};

pub(super) struct SortedRows {
    order: Option<BufferId>,
    segments: BufferId,
}

impl SortedRows {
    pub(super) fn bind(&self, kernel: &mut KernelBuilder, stride: usize) -> Result<()> {
        if let Some(order) = self.order {
            let order = kernel.bind(order, Access::Read)?;
            kernel.emit(format_args!("let source = {order}[row];"));
            kernel.source_row = "source";
        }

        let ids = kernel.bind(self.segments, Access::Read)?;

        kernel.emit(format_args!("let bucket = {ids}[row] * {stride}u;"));

        Ok(())
    }
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    keys: &[ColumnId],
    plan: &SortSchedule,
) -> Result<SortedRows> {
    let grid = plan.scans[0];
    ensure!(
        (grid.lanes + 1) * 4 <= compiler.limits.max_workgroup_storage_bytes,
        "insufficient scan memory"
    );

    let bytes = grid.rows as u64 * 4;
    let mut order = None;

    for digit in &plan.digits {
        let flags = compiler.scratch(bytes);
        let mut mark = KernelBuilder::new(grid)?;
        let is_zero = zero_bit(compiler, &mut mark, order, digit)?;
        let out = mark.bind(flags, Access::ReadWrite)?;

        mark.emit(format_args!("{out}[row] = select(0u, 1u, {is_zero});"));
        compiler.dispatches.push(mark.finish()?);

        let total = prefix(compiler, &plan.scans, flags)?;
        let next = compiler.scratch(bytes);
        let mut scatter = KernelBuilder::new(grid)?;
        let is_zero = zero_bit(compiler, &mut scatter, order, digit)?;
        let offsets = scatter.bind(flags, Access::Read)?;
        let zeros = scatter.bind(total, Access::Read)?;
        let dst = scatter.bind(next, Access::ReadWrite)?;

        scatter.emit(format_args!(
            "let rank = {offsets}[row];
            let pos = select({zeros}[0] + row - rank, rank, {is_zero});
            {dst}[pos] = item;"
        ));
        compiler.dispatches.push(scatter.finish()?);
        order = Some(next);
    }

    // exclusive scan of run ends assigns the same segment id to every equal tuple
    let segments = compiler.scratch(bytes);
    let mut mark = KernelBuilder::new(grid)?;

    let (current, next) = match order {
        Some(id) => {
            let ids = mark.bind(id, Access::Read)?;
            (format!("{ids}[row]"), format!("{ids}[row + 1u]"))
        }
        None => ("row".into(), "(row + 1u)".into()),
    };

    let mut ends = vec!["row + 1u == params[0]".to_owned()];
    for &key in keys {
        let a = load_key(compiler, &mut mark, key, &current)?;
        let b = load_key(compiler, &mut mark, key, &next)?;
        ends.push(format!("{a} != {b}"));
    }

    let out = mark.bind(segments, Access::ReadWrite)?;

    mark.emit(format_args!(
        "{out}[row] = select(0u, 1u, {});",
        ends.join(" || ")
    ));
    compiler.dispatches.push(mark.finish()?);
    prefix(compiler, &plan.scans, segments)?;

    Ok(SortedRows { order, segments })
}

fn zero_bit(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    order: Option<BufferId>,
    digit: &RadixDigit,
) -> Result<String> {
    match order {
        Some(id) => {
            let ids = kernel.bind(id, Access::Read)?;
            kernel.emit(format_args!("let item = {ids}[row];"));
        }
        None => kernel.emit("let item = row;"),
    }

    let value = load_key(compiler, kernel, digit.key, "item")?;
    let base = kernel.parameter(digit.base);
    let mask = kernel.parameter(1 << digit.bit);

    Ok(format!("(({value} - {base}) & {mask}) == 0u"))
}

fn prefix(compiler: &mut Compiler<'_>, levels: &[Grid], mut data: BufferId) -> Result<BufferId> {
    let mut offsets = Vec::new();
    for &grid in levels {
        let totals = compiler.scratch(grid.blocks() as u64 * 4);

        compiler
            .dispatches
            .push(scan::scan(KernelBuilder::new(grid)?, data, totals)?);

        if grid.blocks() > 1 {
            offsets.push((grid, data, totals));
        }

        data = totals;
    }

    for (grid, data, totals) in offsets.into_iter().rev() {
        compiler
            .dispatches
            .push(scan::add_offsets(KernelBuilder::new(grid)?, data, totals)?);
    }

    Ok(data)
}
