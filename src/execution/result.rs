use crate::{
    DataType, IntegerType, ScalarValue,
    compiler::{BufferId, BufferLayout, OutputColumn, OutputLayout},
    storage::FieldRef,
};
use anyhow::{Context, Result, bail};

#[derive(Debug)]
pub struct QueryResult {
    pub fields: Vec<FieldRef>,
    pub rows: Vec<Vec<ScalarValue>>,
}

pub(super) fn byte_counts(output: &OutputLayout) -> impl Iterator<Item = usize> {
    output
        .columns
        .iter()
        .filter_map(|column| match column.value.layout {
            BufferLayout::Utf8 { byte_count, .. } => byte_count.map(|id| id.0),
            _ => None,
        })
}

pub(super) fn output_ranges(
    output: &OutputLayout,
    rows: usize,
    bytes: impl Fn(usize) -> Option<u64>,
) -> impl Iterator<Item = (usize, Option<u64>)> {
    let rows = rows as u64;
    output.columns.iter().flat_map(move |column| {
        let (first, second) = match column.value.layout {
            BufferLayout::Constant(_) => (None, None),
            BufferLayout::Aggregate { values, stride, .. } => {
                (Some((values.0, Some(rows * stride as u64 * 4))), None)
            }
            BufferLayout::Words { values, bits } => (
                Some((values.0, Some((rows * u64::from(bits)).div_ceil(32) * 4))),
                None,
            ),
            BufferLayout::Utf8 {
                offsets,
                values,
                byte_count,
            } => (
                Some((offsets.0, Some((rows + 1) * 4))),
                Some((values.0, byte_count.and_then(|id| bytes(id.0)))),
            ),
        };
        first.into_iter().chain(second)
    })
}

pub(super) fn decode_rows<'a>(
    layout: &OutputLayout,
    count: usize,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<QueryResult> {
    let mut rows = Vec::with_capacity(count);
    for row in 0..count {
        let mut values = Vec::with_capacity(layout.columns.len());
        for column in &layout.columns {
            values.push(decode_value(column, row, &words)?);
        }
        rows.push(values);
    }

    Ok(QueryResult {
        fields: layout.columns.iter().map(|c| c.field.clone()).collect(),
        rows,
    })
}

fn decode_value<'a>(
    column: &OutputColumn,
    row: usize,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<ScalarValue> {
    let ty = column.field.data_type;
    Ok(match column.value.layout {
        BufferLayout::Constant(Some(value)) => scalar(ty, value)?,
        BufferLayout::Constant(None) => ScalarValue::Null(ty),
        BufferLayout::Aggregate {
            values,
            offset,
            stride,
        } => {
            let data = &words(values)[row * stride..];
            if offset == 0 {
                ScalarValue::from(u64::from(data[0]))
            } else if data[0] == 0 {
                ScalarValue::Null(ty)
            } else {
                let mut bits = u64::from(data[offset]);
                if ty.fixed_width_bytes() == Some(8) {
                    bits |= u64::from(data[offset + 1]) << 32;
                }
                scalar(ty, bits)?
            }
        }
        BufferLayout::Words { values, bits } => {
            let data = words(values);
            let value = match bits {
                64 => u64::from(data[2 * row]) | u64::from(data[2 * row + 1]) << 32,
                32 => u64::from(data[row]),
                1 | 2 | 4 | 8 | 16 => u64::from(unpack(data, bits, row)),
                _ => bail!("invalid value width"),
            };

            if let Some(dictionary) = &column.value.dictionary {
                let label = dictionary
                    .values()
                    .get(value as usize)
                    .context("invalid dictionary code")?;
                ScalarValue::Utf8(label.clone())
            } else {
                scalar(ty, value)?
            }
        }
        BufferLayout::Utf8 {
            offsets, values, ..
        } => {
            let offsets = words(offsets);
            let bytes = bytemuck::cast_slice::<u32, u8>(words(values));
            let range = offsets[row] as usize..offsets[row + 1] as usize;
            let text = bytes.get(range).context("invalid string offsets")?;
            ScalarValue::from(std::str::from_utf8(text)?)
        }
    })
}

fn unpack(words: &[u32], width: u32, row: usize) -> u32 {
    let lanes = 32 / width as usize;
    let shift = (row % lanes) * width as usize;
    (words[row / lanes] >> shift) & (u32::MAX >> (32 - width))
}

fn scalar(ty: DataType, bits: u64) -> Result<ScalarValue> {
    Ok(match ty {
        DataType::Boolean => ScalarValue::Boolean(bits != 0),
        DataType::Date => ScalarValue::Date(bits as i32),
        DataType::Timestamp => ScalarValue::Timestamp(bits as i64),
        DataType::Integer { kind, scale } => match kind {
            IntegerType::I32 => ScalarValue::I32 {
                units: bits as i32,
                scale,
            },
            IntegerType::I64 => ScalarValue::I64 {
                units: bits as i64,
                scale,
            },
            IntegerType::U32 => ScalarValue::U32 {
                units: bits as u32,
                scale,
            },
            IntegerType::U64 => ScalarValue::U64 { units: bits, scale },
        },
        DataType::Utf8 => bail!("expected numeric storage"),
    })
}
