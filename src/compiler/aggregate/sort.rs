// stable binary radix passes permute row ids only, leaving column buffers untouched
use crate::{
    compiler::{
        BufferId, RowCount,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
        scan,
    },
    query::{
        logical::ColumnId,
        physical::{Grid, RadixDigit, SortSchedule},
    },
};
use anyhow::Result;

pub(super) struct SortedRows {
    order: Option<BufferId>,
    segments: BufferId,
}

impl SortedRows {
    pub(super) fn bind(&self, kernel: &mut KernelBuilder, stride: usize) -> Result<()> {
        kernel.map_row(self.order)?;
        let ids = kernel.bind(self.segments, Access::Read)?;

        kernel.emit(format_args!("let bucket = {ids}[row] * {stride}u;"));

        Ok(())
    }
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    keys: &[ColumnId],
    plan: &SortSchedule,
    grid: Grid,
) -> Result<SortedRows> {
    let bytes = grid.rows as u64 * 4;
    let mut order = compiler.context.input.rows.indices;
    let rows = compiler.context.input.rows.count;

    for digit in &plan.digits {
        let flags = compiler.scratch(bytes);
        let mut mark = KernelBuilder::new(grid)?;
        let out = mark.bind(flags, Access::ReadWrite)?;
        // Prefix scans span the allocation. Padding contributes no zero bits.
        if let RowCount::Computed(_) = rows {
            let n = mark.live_count(rows)?;
            mark.emit(format_args!(
                "if row >= {n} {{ {out}[row] = 0u; continue; }}"
            ));
        }
        let is_zero = zero_bit(compiler, &mut mark, order, digit)?;

        mark.emit(format_args!("{out}[row] = select(0u, 1u, {is_zero});"));
        compiler.dispatches.push(mark.finish()?);

        let total = compiler.scratch(4);
        scan::prefix(compiler, grid, flags, total)?;
        let next = compiler.scratch(bytes);
        let mut scatter = KernelBuilder::new(grid)?;
        scatter.guard_rows(rows)?;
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

    let n = mark.live_count(rows)?;
    let mut ends = vec![format!("row + 1u >= {n}")];
    for &key in keys {
        let a = compiler.load_word(&mut mark, key, &current)?;
        let b = compiler.load_word(&mut mark, key, &next)?;
        ends.push(format!("{a} != {b}"));
    }

    let out = mark.bind(segments, Access::ReadWrite)?;

    if let RowCount::Computed(_) = rows {
        mark.emit(format_args!(
            "if row >= {n} {{ {out}[row] = 0u; continue; }}"
        ));
    }
    mark.emit(format_args!(
        "{out}[row] = select(0u, 1u, {});",
        ends.join(" || ")
    ));
    compiler.dispatches.push(mark.finish()?);
    let total = compiler.scratch(4);
    scan::prefix(compiler, grid, segments, total)?;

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

    let value = compiler.load_word(kernel, digit.key, "item")?;
    let base = kernel.parameter(digit.base);
    let mask = kernel.parameter(1 << digit.bit);

    Ok(format!("(({value} - {base}) & {mask}) == 0u"))
}
