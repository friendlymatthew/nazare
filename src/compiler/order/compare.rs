use crate::{
    DataType,
    compiler::{
        BufferId, BufferLayout, OutputColumn, Relation,
        compile::Compiler,
        kernel::{Access, KernelBuilder},
    },
    query::physical::{Grid, OrderPass},
    storage::Dictionary,
};
use anyhow::Result;
use std::fmt::Write;

pub(super) fn emit(
    compiler: &mut Compiler<'_>,
    kernel: &mut KernelBuilder,
    output: &Relation,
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

        if let Some(indices) = output.rows.indices {
            let ids = kernel.bind(indices, Access::Read)?;
            writeln!(code, "    {{ let a = {ids}[{a}]; let b = {ids}[{b}];")?;
        } else {
            writeln!(code, "    {{ let a = {a}; let b = {b};")?;
        }
        let prepared = compiler.prepare_column(output.column(key.column)?, output.rows, grid)?;
        column(compiler, kernel, &mut code, &prepared)?;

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

    let layout = column.value.layout;
    if let BufferLayout::Utf8 {
        offsets, values, ..
    } = layout
    {
        return text(kernel, code, offsets, values, "a", "b");
    }

    let (a, words) = kernel.load_fixed(layout, ty, "a")?;
    let (b, _) = kernel.load_fixed(layout, ty, "b")?;
    if let Some(dictionary) = &column.value.dictionary {
        let labels = compiler.data(label_table(dictionary)?)?;
        return text(kernel, code, labels, labels, &a, &b);
    }
    if ty == DataType::Float64 {
        kernel.include(FLOAT_KEY);
    }
    let key = |word: String| match ty {
        DataType::Float64 => format!("float_key({word})"),
        DataType::Boolean => format!("u32({word} != 0u)"),
        _ => word,
    };
    let signed = ty.is_signed_integer() || matches!(ty, DataType::Date | DataType::Timestamp);
    compare(code, key(a), key(b), words, signed)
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
