use crate::{
    DataType, IntegerType, ScalarValue,
    compiler::{
        AggregateKey, AggregateOutput, AggregateState, BufferId, BufferLayout, OutputColumn,
        OutputLayout,
    },
    query::{
        logical::ColumnId,
        physical::{AccumulatorId, FinalizeExpr},
    },
    storage::{Dictionary, FieldRef},
};
use anyhow::{Context, Result, bail};

#[derive(Debug)]
pub struct QueryResult {
    pub fields: Vec<FieldRef>,
    pub rows: Vec<Vec<ScalarValue>>,
}

pub(super) fn byte_counts(output: &OutputLayout) -> impl Iterator<Item = usize> {
    output.layouts().filter_map(|layout| match layout {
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

    output.layouts().flat_map(move |layout| {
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
    let order = layout.order().filter(|_| count > 0).map(&words);
    let indices = (0..count).map(|i| order.map_or(i, |ids| ids[i] as usize));

    match layout {
        OutputLayout::Projection { columns, .. } => decode_projection(columns, indices, words),
        OutputLayout::Aggregate {
            keys,
            states,
            outputs,
            ..
        } => decode_aggregate(keys, states, outputs, indices, words),
    }
}

fn decode_column<'a>(
    column: &OutputColumn,
    row: usize,
    words: &impl Fn(BufferId) -> &'a [u32],
) -> Result<ScalarValue> {
    decode_value(
        column.value.layout,
        column.field.data_type,
        column.value.dictionary.as_deref(),
        row,
        words,
    )
}

fn decode_projection<'a>(
    columns: &[OutputColumn],
    indices: impl ExactSizeIterator<Item = usize>,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<QueryResult> {
    let fields = columns.iter().map(|column| column.field.clone()).collect();
    let mut rows = Vec::with_capacity(indices.len());

    for row in indices {
        let values = columns
            .iter()
            .map(|column| decode_column(column, row, &words))
            .collect::<Result<_>>()?;

        rows.push(values);
    }

    Ok(QueryResult { fields, rows })
}

fn decode_aggregate<'a>(
    keys: &[AggregateKey],
    states: &[AggregateState],
    outputs: &[AggregateOutput],
    indices: impl ExactSizeIterator<Item = usize>,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<QueryResult> {
    let fields = outputs.iter().map(|output| output.field.clone()).collect();
    let mut rows = Vec::with_capacity(indices.len());
    let mut decoded_keys = Vec::with_capacity(keys.len());
    let mut decoded = Vec::with_capacity(states.len());

    for row in indices {
        decoded.clear();

        for state in states {
            decoded.push(decode_value(
                state.layout,
                state.data_type,
                None,
                row,
                &words,
            )?);
        }

        decoded_keys.clear();

        for key in keys {
            decoded_keys.push((key.id, decode_column(&key.column, row, &words)?));
        }

        let finalizer = Finalizer {
            keys: &decoded_keys,
            states: &decoded,
        };

        rows.push(
            outputs
                .iter()
                .map(|output| finalizer.evaluate(output.value))
                .collect::<Result<_>>()?,
        );
    }

    Ok(QueryResult { fields, rows })
}

struct Finalizer<'a> {
    keys: &'a [(ColumnId, ScalarValue)],
    states: &'a [ScalarValue],
}

impl Finalizer<'_> {
    fn state(&self, id: AccumulatorId) -> Result<&ScalarValue> {
        self.states.get(id.0).context("unknown aggregate state")
    }

    fn evaluate(&self, expr: FinalizeExpr) -> Result<ScalarValue> {
        match expr {
            FinalizeExpr::State(id) => Ok(self.state(id)?.clone()),
            FinalizeExpr::Average { sum, count } => self.average(sum, count),
            FinalizeExpr::Key(id) => self
                .keys
                .iter()
                .find(|(key, _)| *key == id)
                .map(|(_, value)| value.clone())
                .context("missing group key"),
        }
    }

    fn average(&self, sum: AccumulatorId, count: AccumulatorId) -> Result<ScalarValue> {
        let ScalarValue::U64 {
            units: count,
            scale: 0,
        } = *self.state(count)?
        else {
            bail!("expected an unsigned row count")
        };

        if count == 0 {
            return Ok(ScalarValue::Null(DataType::Float64));
        }

        let (total, scale) = match *self.state(sum)? {
            ScalarValue::I64 { units, scale } => (units as f64, scale),
            ScalarValue::U64 { units, scale } => (units as f64, scale),
            _ => bail!("expected an integer sum"),
        };

        Ok(ScalarValue::F64(
            total / count as f64 / 10f64.powi(i32::from(scale)),
        ))
    }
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
        let count = AccumulatorId(0);
        let sum = AccumulatorId(1);
        let average = FinalizeExpr::Average { sum, count };

        let state = |kind, offset| AggregateState {
            data_type: DataType::integer(kind, 0),
            layout: BufferLayout::Aggregate {
                values: BufferId(0),
                offset,
                stride: 3,
            },
        };

        let output = |name: &str, data_type, value| AggregateOutput {
            field: Field {
                name: name.into(),
                data_type,
            }
            .into(),
            value,
        };

        let layout = OutputLayout::Aggregate {
            order: None,
            keys: Vec::new(),
            states: vec![state(IntegerType::U64, 0), state(IntegerType::I64, 1)],
            outputs: vec![
                output("mean", DataType::Float64, average),
                output(
                    "total",
                    DataType::integer(IntegerType::I64, 0),
                    FinalizeExpr::State(sum),
                ),
                output("again", DataType::Float64, average),
                output(
                    "n",
                    DataType::integer(IntegerType::U64, 0),
                    FinalizeExpr::State(count),
                ),
            ],
            row_count: RowCount::Known(2),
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
