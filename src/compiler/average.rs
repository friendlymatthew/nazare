use crate::{
    DataType, IntegerType,
    compiler::{
        AggregateState, BufferId, BufferLayout, RowCount,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
    },
    query::physical::Grid,
};
use anyhow::{Result, bail, ensure};

// Materialize a binary64 column in physical row order.
pub(super) fn prepare(
    compiler: &mut Compiler<'_>,
    grid: Grid,
    rows: RowCount,
    sum: &AggregateState,
    count: &AggregateState,
) -> Result<BufferId> {
    let BufferLayout::Aggregate {
        values,
        offset,
        stride,
        is_count: false,
    } = sum.layout
    else {
        bail!("expected a grouped sum")
    };

    // Reductions keep the contributing count in word zero of the same record.
    ensure!(
        count.layout
            == BufferLayout::Aggregate {
                values,
                offset: 0,
                stride,
                is_count: true,
            },
        "average requires a count from the same reduction record"
    );

    let DataType::Integer { kind, scale } = sum.data_type else {
        bail!("expected an integer sum")
    };

    let signed = kind == IntegerType::I64;
    let mut kernel = KernelBuilder::new(grid)?;

    kernel.guard_rows(rows)?;

    let data = kernel.bind(values, Access::Read)?;
    let keys = compiler.scratch(grid.rows as u64 * 8);
    let dst = kernel.bind(keys, Access::ReadWrite)?;
    let divisor = 10f64.powi(i32::from(scale)).to_bits();
    let lo = kernel.parameter(divisor as u32);
    let hi = kernel.parameter((divisor >> 32) as u32);

    kernel.include(include_str!("average.wgsl"));
    kernel.emit(format_args!(
        "
        let base = row * {stride}u;
        let sum = vec2u({data}[base + {offset}u], {data}[base + {offset}u + 1u]);
        let bits = average_bits(sum, {data}[base], {signed}, vec2u({lo}, {hi}));
        {dst}[2u * row] = bits.x;
        {dst}[2u * row + 1u] = bits.y;"
    ));
    compiler.dispatches.push(kernel.finish()?);

    Ok(keys)
}
