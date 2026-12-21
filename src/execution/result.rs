use crate::{
    DataType, IntegerType, ScalarValue,
    compiler::{AggregateState, BufferId, BufferLayout, ColumnValue, Relation},
    storage::{Dictionary, FieldRef},
};
use anyhow::{Context, Result, bail};

#[derive(Debug)]
pub struct QueryResult {
    pub fields: Vec<FieldRef>,
    pub rows: Vec<Vec<ScalarValue>>,
}

pub(super) fn byte_counts(output: &Relation) -> impl Iterator<Item = usize> {
    output.layouts().filter_map(|layout| match layout {
        BufferLayout::Utf8 { byte_count, .. } => byte_count.map(|id| id.0),
        _ => None,
    })
}

pub(super) fn output_ranges(
    output: &Relation,
    rows: usize,
    bytes: impl Fn(usize) -> Option<u64>,
) -> impl Iterator<Item = (usize, Option<u64>)> {
    let logical = rows as u64;
    // Selected IDs may reference any row in the original physical prefix.
    let physical = match output.rows.source_count {
        None => logical,
        Some(crate::compiler::RowCount::Known(n)) => n as u64,
        Some(crate::compiler::RowCount::Computed(id)) => bytes(id.0).expect("missing source count"),
    };

    output.layouts().flat_map(move |layout| {
        let rows = match layout {
            BufferLayout::Words { values, .. } if Some(values) == output.rows.indices => logical,
            BufferLayout::Utf8 {
                in_result_order: true,
                ..
            } => logical,
            _ => physical,
        };
        let (first, second) = match layout {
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
                ..
            } => (
                Some((offsets.0, Some((rows + 1) * 4))),
                Some((values.0, byte_count.and_then(|id| bytes(id.0)))),
            ),
        };

        first.into_iter().chain(second)
    })
}

pub(super) fn decode_rows<'a>(
    layout: &Relation,
    count: usize,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<QueryResult> {
    let order = layout.order().filter(|_| count > 0).map(&words);
    let indices = (0..count).map(|i| order.map_or(i, |ids| ids[i] as usize));

    let fields = layout.columns.iter().map(|c| c.field.clone()).collect();
    let mut rows = Vec::with_capacity(count);
    let mut cache = Vec::<(AggregateState, ScalarValue)>::new();
    for (position, row) in indices.enumerate() {
        cache.clear();
        let mut state = |state: AggregateState| -> Result<ScalarValue> {
            if let Some((_, v)) = cache.iter().find(|(s, _)| *s == state) {
                return Ok(v.clone());
            }
            let value = decode_value(state.layout, state.data_type, None, row, &words)?;
            cache.push((state, value.clone()));
            Ok(value)
        };
        let values = layout
            .columns
            .iter()
            .map(|column| {
                let ty = column.field.data_type;
                match &column.value {
                    ColumnValue::Stored(value)
                        if matches!(value.layout, BufferLayout::Aggregate { .. }) =>
                    {
                        state(AggregateState {
                            data_type: ty,
                            layout: value.layout,
                        })
                    }
                    ColumnValue::Stored(value) => {
                        let index = match value.layout {
                            BufferLayout::Utf8 {
                                in_result_order: true,
                                ..
                            } => position,
                            _ => row,
                        };
                        decode_value(value.layout, ty, value.dictionary.as_deref(), index, &words)
                    }
                    ColumnValue::SumRatio {
                        numerator,
                        denominator,
                        factor,
                    } => sum_ratio(state(*numerator)?, state(*denominator)?, *factor),
                    ColumnValue::Average { sum, count } => average(state(*sum)?, state(*count)?),
                }
            })
            .collect::<Result<_>>()?;
        rows.push(values);
    }
    Ok(QueryResult { fields, rows })
}

// As with AVG, keep the GPU reductions exact until the final row is decoded.
// A zero denominator follows floating-point division (infinity or NaN).
fn sum_ratio(numerator: ScalarValue, denominator: ScalarValue, factor: u64) -> Result<ScalarValue> {
    if numerator.is_null() || denominator.is_null() {
        return Ok(ScalarValue::Null(DataType::Float64));
    }
    let decimal = |value| -> Result<f64> {
        let (units, scale) = match value {
            ScalarValue::I64 { units, scale } => (units as f64, scale),
            ScalarValue::U64 { units, scale } => (units as f64, scale),
            _ => bail!("expected an integer sum"),
        };
        Ok(units / 10f64.powi(i32::from(scale)))
    };
    Ok(ScalarValue::F64(
        factor as f64 * decimal(numerator)? / decimal(denominator)?,
    ))
}

fn average(sum: ScalarValue, count: ScalarValue) -> Result<ScalarValue> {
    let ScalarValue::U64 {
        units: count,
        scale: 0,
    } = count
    else {
        bail!("expected an unsigned row count")
    };

    if count == 0 {
        return Ok(ScalarValue::Null(DataType::Float64));
    }

    let (total, scale) = match sum {
        ScalarValue::I64 { units, scale } => (units as f64, scale),
        ScalarValue::U64 { units, scale } => (units as f64, scale),
        _ => bail!("expected an integer sum"),
    };

    Ok(ScalarValue::F64(
        total / count as f64 / 10f64.powi(i32::from(scale)),
    ))
}

fn decode_value<'a>(
    layout: BufferLayout,
    ty: DataType,
    dictionary: Option<&Dictionary>,
    row: usize,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<ScalarValue> {
    Ok(match layout {
        BufferLayout::Constant(Some(value)) => scalar(ty, value)?,
        BufferLayout::Constant(None) => ScalarValue::Null(ty),
        BufferLayout::Aggregate {
            values,
            offset,
            stride,
            is_count,
        } => {
            let data = &words(values)[row * stride..];

            if is_count {
                ScalarValue::from(u64::from(data[offset]))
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

            if let Some(dictionary) = dictionary {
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
        DataType::Float64 => ScalarValue::F64(f64::from_bits(bits)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compiler::RowCount, storage::Field};
    use std::cell::Cell;

    #[test]
    fn shared_states_are_decoded_once_per_row() -> Result<()> {
        use crate::compiler::{MaterializedColumn, RelationColumn, Rows};
        use crate::query::logical::ColumnId;
        let state = |kind, offset| AggregateState {
            data_type: DataType::integer(kind, 0),
            layout: BufferLayout::Aggregate {
                values: BufferId(0),
                offset,
                stride: 3,
                is_count: offset == 0,
            },
        };

        let count = state(IntegerType::U64, 0);
        let sum = state(IntegerType::I64, 1);
        let average = ColumnValue::Average { sum, count };
        let output = |id, name: &str, data_type, value| RelationColumn {
            id: ColumnId::test(id),
            field: Field {
                name: name.into(),
                data_type,
            }
            .into(),
            value,
        };
        let stored = |state: AggregateState| {
            ColumnValue::Stored(MaterializedColumn {
                layout: state.layout,
                dictionary: None,
            })
        };
        let layout = Relation {
            rows: Rows {
                indices: None,
                source_count: None,
                capacity: 2,
                count: RowCount::Known(2),
            },
            columns: vec![
                output(0, "mean", DataType::Float64, average.clone()),
                output(1, "total", sum.data_type, stored(sum)),
                output(2, "again", DataType::Float64, average),
                output(3, "n", count.data_type, stored(count)),
            ],
        };

        let reads = Cell::new(0);
        let result = decode_rows(&layout, 2, |_| {
            reads.set(reads.get() + 1);
            &[2, 5, 0, 0, 0, 0]
        })?;

        assert_eq!(reads.get(), 4);
        assert_eq!(
            result.rows[0],
            [
                ScalarValue::F64(2.5),
                ScalarValue::from(5i64),
                ScalarValue::F64(2.5),
                ScalarValue::from(2u64),
            ]
        );
        assert_eq!(
            result.rows[1],
            [
                ScalarValue::Null(DataType::Float64),
                ScalarValue::Null(DataType::integer(IntegerType::I64, 0)),
                ScalarValue::Null(DataType::Float64),
                ScalarValue::from(0u64),
            ]
        );

        Ok(())
    }
}
