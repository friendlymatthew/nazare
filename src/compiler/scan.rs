use super::{
    BufferId, Dispatch,
    kernel::{Access, KernelBuilder},
};

use anyhow::{Result, ensure};

/// Both row selection and radix grouping scan block totals, then propagate
/// offsets back down. Intermediate totals are private to this operation.
pub(super) fn prefix(
    compiler: &mut super::compile::Compiler<'_>,
    grid: crate::query::physical::Grid,
    mut values: BufferId,
    total: BufferId,
) -> Result<()> {
    grid.check_shared(compiler.limits, 1, "scan")?;
    let mut offsets = Vec::new();
    for level in grid.levels() {
        let totals = if level.blocks() == 1 {
            total
        } else {
            let buffer = compiler.scratch(level.blocks() as u64 * 4);
            offsets.push((level, values, buffer));
            buffer
        };
        compiler
            .dispatches
            .push(scan(KernelBuilder::new(level)?, values, totals)?);
        values = totals;
    }
    for (level, values, totals) in offsets.into_iter().rev() {
        compiler
            .dispatches
            .push(add_offsets(KernelBuilder::new(level)?, values, totals)?);
    }
    Ok(())
}

fn scan(mut scan: KernelBuilder, values: BufferId, totals: BufferId) -> Result<Dispatch> {
    let lanes = scan.lanes();
    ensure!(
        lanes > 1 && lanes.is_power_of_two(),
        "scan requires a power-of-two workgroup size"
    );

    let data = scan.bind(values, Access::ReadWrite)?;
    let sums = scan.bind(totals, Access::ReadWrite)?;

    scan.emit(format_args!(
        "
        var value = 0u;
        if row < params[0] {{ value = {data}[row]; }}
        prefix[lane] = value;
        workgroupBarrier();
        for (var distance = 1u; distance < {lanes}u; distance *= 2u) {{
            let i = (lane + 1u) * distance * 2u - 1u;
            if i < {lanes}u {{ prefix[i] += prefix[i - distance]; }}
            workgroupBarrier();
        }}
        if lane == 0u {{
            {sums}[block] = prefix[{lanes}u - 1u];
            prefix[{lanes}u - 1u] = 0u;
        }}
        workgroupBarrier();
        for (var distance = {lanes}u / 2u; distance > 0u; distance /= 2u) {{
            let i = (lane + 1u) * distance * 2u - 1u;
            if i < {lanes}u {{
                let left = prefix[i - distance];
                prefix[i - distance] = prefix[i];
                prefix[i] += left;
            }}
            workgroupBarrier();
        }}
        if row < params[0] {{ {data}[row] = prefix[lane]; }}"
    ));

    scan.finish_blocks(&format!("var<workgroup> prefix: array<u32, {lanes}>;"))
}

fn add_offsets(mut add: KernelBuilder, values: BufferId, totals: BufferId) -> Result<Dispatch> {
    let lanes = add.lanes();
    let data = add.bind(values, Access::ReadWrite)?;

    let offsets = add.bind(totals, Access::Read)?;

    add.emit(format_args!("{data}[row] += {offsets}[row / {lanes}u];"));

    add.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compiler::kernel::validate, query::physical::Grid};

    #[test]
    fn scan_and_add_offsets_use_the_planned_block_size() -> Result<()> {
        let grid = Grid {
            rows: 65,
            lanes: 64,
        };

        let scan_pass = scan(KernelBuilder::new(grid)?, BufferId(0), BufferId(1))?;
        let add = add_offsets(KernelBuilder::new(grid)?, BufferId(0), BufferId(1))?;

        validate(&scan_pass);
        validate(&add);

        assert_eq!(scan_pass.workgroups, 2);
        assert!(scan_pass.source.contains("prefix: array<u32, 64>"));
        assert!(scan_pass.source.contains("distance < 64u"));
        assert!(add.source.contains("row / 64u"));

        let invalid = KernelBuilder::new(Grid {
            rows: 65,
            lanes: 48,
        })?;

        assert!(scan(invalid, BufferId(0), BufferId(1)).is_err());

        Ok(())
    }
}
