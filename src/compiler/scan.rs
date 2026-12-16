use super::{
    BufferId,
    compile::Compiler,
    kernel::{Access, KernelBuilder},
};
use anyhow::{Result, ensure};

const BLOCK: usize = 256;

/// replace each value with its exclusive prefix and write the total in a separate word
pub(super) fn exclusive_scan(
    compiler: &mut Compiler<'_>,
    values: BufferId,
    len: usize,
    total: BufferId,
) -> Result<()> {
    ensure!(len > 0, "cannot scan an empty buffer");

    let blocks = len.div_ceil(BLOCK);
    let totals = if blocks == 1 {
        total
    } else {
        compiler.scratch(blocks as u64 * 4)
    };

    let mut scan = KernelBuilder::new(BLOCK as u32)?;
    let data = scan.bind(values, Access::ReadWrite)?;
    let sums = scan.bind(totals, Access::ReadWrite)?;
    scan.emit(format_args!(
        "
        var value = 0u;
        if row < params[0] {{ value = {data}[row]; }}
        prefix[lane] = value;
        workgroupBarrier();
        for (var distance = 1u; distance < {BLOCK}u; distance *= 2u) {{
            let i = (lane + 1u) * distance * 2u - 1u;
            if i < {BLOCK}u {{ prefix[i] += prefix[i - distance]; }}
            workgroupBarrier();
        }}
        if lane == 0u {{
            {sums}[block] = prefix[{BLOCK}u - 1u];
            prefix[{BLOCK}u - 1u] = 0u;
        }}
        workgroupBarrier();
        for (var distance = {BLOCK}u / 2u; distance > 0u; distance /= 2u) {{
            let i = (lane + 1u) * distance * 2u - 1u;
            if i < {BLOCK}u {{
                let left = prefix[i - distance];
                prefix[i - distance] = prefix[i];
                prefix[i] += left;
            }}
            workgroupBarrier();
        }}
        if row < params[0] {{ {data}[row] = prefix[lane]; }}"
    ));

    compiler
        .dispatches
        .push(scan.finish_blocks(len, &format!("var<workgroup> prefix: array<u32, {BLOCK}>;"))?);

    if blocks == 1 {
        return Ok(());
    }

    exclusive_scan(compiler, totals, blocks, total)?;

    let mut add = KernelBuilder::new(BLOCK as u32)?;

    let data = add.bind(values, Access::ReadWrite)?;

    let offsets = add.bind(totals, Access::Read)?;

    add.emit(format_args!("{data}[row] += {offsets}[row / {BLOCK}u];"));

    compiler.dispatches.push(add.finish(len)?);

    Ok(())
}
