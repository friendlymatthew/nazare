use crate::{
    DataType, IntegerType,
    compiler::{
        AggregateState, BufferId, BufferLayout, OutputColumn, OutputLayout,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
    },
    query::physical::{Grid, OrderPass, OrderSource},
    storage::Dictionary,
};
use anyhow::{Context, Result, bail};
use std::fmt::Write;

pub(super) fn emit(
    compiler: &mut Compiler<'_>,
    kernel: &mut KernelBuilder,
    output: &OutputLayout,
    pass: &OrderPass,
    grid: Grid,
    ranks: Option<BufferId>,
) -> Result<()> {
    let mut code = String::from(
        "
fn precedes(x: u32, y: u32) -> bool {
    if x == 0xffffffffu || y == 0xffffffffu { return x < y; }
",
    );
    for key in &pass.keys {
        let (a, b) = if key.descending {
            ("y", "x")
        } else {
            ("x", "y")
        };

        writeln!(code, "    {{ let a = {a}; let b = {b};")?;

        match (key.source, output) {
            (OrderSource::Projection(index), OutputLayout::Projection { columns, .. }) => {
                column(compiler, kernel, &mut code, &columns[index])?;
            }
            (OrderSource::GroupKey(id), OutputLayout::Aggregate { keys, .. }) => {
                let key = keys
                    .iter()
                    .find(|key| key.id == id)
                    .context("missing group key")?;

                column(compiler, kernel, &mut code, &key.column)?;
            }
            (OrderSource::State(id), OutputLayout::Aggregate { states, .. }) => {
                state(kernel, &mut code, &states[id.0])?;
            }
            (
                OrderSource::Average(sum),
                OutputLayout::Aggregate {
                    states, row_count, ..
                },
            ) => {
                let values = super::average::prepare(compiler, grid, *row_count, &states[sum.0])?;
                wide(kernel, &mut code, values, DataType::Float64)?;
            }
            _ => bail!("order by source does not match output layout"),
        }

        code.push_str("    }\n");
    }

    // Prior ranks preserve the order of less significant keys across passes.
    if let Some(id) = ranks {
        let ranks = kernel.bind(id, Access::Read)?;
        writeln!(code, "    return {ranks}[x] < {ranks}[y];")?;
    } else {
        code.push_str("    return x < y;\n");
    }

    code.push_str("}\n");
    kernel.include(&code);

    Ok(())
}

fn column(
    compiler: &mut Compiler<'_>,
    kernel: &mut KernelBuilder,
    code: &mut String,
    column: &OutputColumn,
) -> Result<()> {
    let ty = column.field.data_type;

    match column.value.layout {
        BufferLayout::Words { values, bits: 64 } => wide(kernel, code, values, ty),
        BufferLayout::Words { values, bits } => {
            let a = kernel.load_at(values, bits, "a")?;
            let b = kernel.load_at(values, bits, "b")?;

            if ty == DataType::Boolean {
                // Like predicates and readback, treat every nonzero word as true.
                return compare(
                    code,
                    format!("u32({a} != 0u)"),
                    format!("u32({b} != 0u)"),
                    1,
                    false,
                );
            }

            if let Some(dictionary) = &column.value.dictionary {
                let labels = compiler.data(label_table(dictionary)?)?;
                return text(kernel, code, labels, labels, &a, &b);
            }

            compare(
                code,
                a,
                b,
                1,
                signed(ty) && ty.fixed_width_bytes() == Some(4),
            )
        }
        BufferLayout::Utf8 {
            offsets, values, ..
        } => text(kernel, code, offsets, values, "a", "b"),
        _ => bail!("expected a materialized order by column"),
    }
}

fn wide(
    kernel: &mut KernelBuilder,
    code: &mut String,
    values: BufferId,
    ty: DataType,
) -> Result<()> {
    let data = kernel.bind(values, Access::Read)?;
    let word = |row| format!("vec2u({data}[2u * {row}], {data}[2u * {row} + 1u])");

    if ty == DataType::Float64 {
        kernel.include(FLOAT_KEY);

        return compare(
            code,
            format!("float_key({})", word("a")),
            format!("float_key({})", word("b")),
            2,
            false,
        );
    }

    compare(code, word("a"), word("b"), 2, signed(ty))
}

fn state(kernel: &mut KernelBuilder, code: &mut String, state: &AggregateState) -> Result<()> {
    let BufferLayout::Aggregate {
        values,
        offset,
        stride,
    } = state.layout
    else {
        bail!("expected a grouped aggregate state")
    };

    let data = kernel.bind(values, Access::Read)?;
    let signed = signed(state.data_type);
    let value = |row| format!("{data}[{row} * {stride}u + {offset}u]");

    if offset == 0 || state.data_type.fixed_width_bytes() == Some(4) {
        return compare(code, value("a"), value("b"), 1, signed);
    }

    let pair = |row| {
        format!(
            "vec2u({}, {data}[{row} * {stride}u + {}u])",
            value(row),
            offset + 1
        )
    };

    compare(code, pair("a"), pair("b"), 2, signed)
}

fn signed(ty: DataType) -> bool {
    matches!(
        ty,
        DataType::Date
            | DataType::Timestamp
            | DataType::Integer {
                kind: IntegerType::I32 | IntegerType::I64,
                ..
            }
    )
}

// Compare high words first. Only the most significant word carries the sign.
fn compare(code: &mut String, a: String, b: String, words: usize, signed: bool) -> Result<()> {
    writeln!(code, "        let lhs = {a}; let rhs = {b};")?;

    for i in (0..words).rev() {
        let part = if words == 1 { "" } else { [".x", ".y"][i] };
        let ty = if signed && i == words - 1 {
            "i32"
        } else {
            "u32"
        };

        writeln!(
            code,
            "        if lhs{part} != rhs{part} {{ return {ty}(lhs{part}) < {ty}(rhs{part}); }}"
        )?;
    }

    Ok(())
}

// Dictionary codes are assigned in insertion order. Pack the offset table and
// labels into one binding so the same byte comparator works for either encoding.
fn label_table(dictionary: &Dictionary) -> Result<Vec<u8>> {
    let labels = dictionary.values();
    let mut data = vec![0u8; (labels.len() + 1) * 4];

    for (i, label) in labels.iter().enumerate() {
        let offset = u32::try_from(data.len())?;
        data[4 * i..4 * i + 4].copy_from_slice(&offset.to_le_bytes());
        data.extend_from_slice(label.as_bytes());
    }

    let end = u32::try_from(data.len())?;

    data[4 * labels.len()..4 * labels.len() + 4].copy_from_slice(&end.to_le_bytes());

    Ok(data)
}

fn text(
    kernel: &mut KernelBuilder,
    code: &mut String,
    offsets: BufferId,
    values: BufferId,
    a: &str,
    b: &str,
) -> Result<()> {
    let offsets = kernel.bind(offsets, Access::Read)?;
    let left = kernel.load_at(values, 8, "i")?;
    let right = kernel.load_at(values, 8, "j")?;

    writeln!(
        code,
        "
        let ca = {a}; let cb = {b};
        var i = {offsets}[ca]; var j = {offsets}[cb];
        let end_a = {offsets}[ca + 1u]; let end_b = {offsets}[cb + 1u];
        while i < end_a && j < end_b {{
            let lhs = {left}; let rhs = {right};
            if lhs != rhs {{ return lhs < rhs; }}
            i++; j++;
        }}
        if i != end_a || j != end_b {{ return i == end_a; }}"
    )?;

    Ok(())
}

// Transform IEEE bits into unsigned keys, coalescing signed zero and sorting NaNs last.
const FLOAT_KEY: &str = "
fn float_key(bits: vec2u) -> vec2u {
    let magnitude = bits.y & 0x7fffffffu;
    if magnitude > 0x7ff00000u || (magnitude == 0x7ff00000u && bits.x != 0u) {
        return vec2u(0xffffffffu);
    }
    if magnitude == 0u && bits.x == 0u { return vec2u(0u, 0x80000000u); }
    if i32(bits.y) < 0 { return ~bits; }
    return vec2u(bits.x, bits.y ^ 0x80000000u);
}
";
