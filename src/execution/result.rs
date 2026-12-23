use crate::{
    DataType, IntegerType, ScalarRef,
    compiler::{AggregateState, BufferId, BufferLayout, ColumnValue, Relation},
    storage::{Dictionary, Field, FieldRef},
};
use anyhow::{Context, Result, bail, ensure};

use super::{ColumnData, QueryResult, ResultColumn};
use std::{
    collections::{HashMap, VecDeque, hash_map::Entry},
    sync::Arc,
};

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

/// Materialize while readback is mapped. Never retain references to staging memory.
pub(super) fn decode_columns<'a>(
    layout: &Relation,
    count: usize,
    words: impl Fn(BufferId) -> &'a [u32],
) -> Result<QueryResult> {
    let order = layout.order().filter(|_| count > 0).map(&words);
    let selection = Selection { count, order };
    let mut columns = Vec::with_capacity(layout.columns.len());
    // AVG and ratios can share reduction states with each other and with visible
    // SUM/COUNT columns. Compute derived columns first, then move states into place.
    let mut states = HashMap::new();
    let mut derived = VecDeque::new();
    for output in &layout.columns {
        let (left, right, factor) = match output.value {
            ColumnValue::Stored(_) => continue,
            ColumnValue::Average { sum, count } => (sum, count, None),
            ColumnValue::SumRatio {
                numerator,
                denominator,
                factor,
            } => (numerator, denominator, Some(factor)),
        };
        for state in [left, right] {
            if let Entry::Vacant(slot) = states.entry(state) {
                let field = Field {
                    name: String::new(),
                    data_type: state.data_type,
                };
                slot.insert(selection.decode(field.into(), state.layout, None, &words)?);
            }
        }
        let a = &states[&left];
        let b = &states[&right];
        let mut nulls = vec![];
        let mut values = Vec::with_capacity(count);
        for i in 0..count {
            let value = match factor {
                Some(factor) => sum_ratio(a.value(i), b.value(i), factor)?,
                None => average(a.value(i), b.value(i))?,
            };
            match value {
                Some(v) => values.push(v),
                None => {
                    mark_null(&mut nulls, i);
                    values.push(0.);
                }
            }
        }
        derived.push_back(ResultColumn {
            field: output.field.clone(),
            data: ColumnData::F64(values),
            nulls,
        });
    }
    for output in &layout.columns {
        let column = if let ColumnValue::Stored(value) = &output.value {
            let field = output.field.clone();
            let key = AggregateState {
                layout: value.layout,
                data_type: field.data_type,
            };
            if let Some(state) = states.remove(&key) {
                ResultColumn { field, ..state }
            } else {
                selection.decode(field, value.layout, value.dictionary.as_ref(), &words)?
            }
        } else {
            derived.pop_front().expect("derived output")
        };
        columns.push(column);
    }
    Ok(QueryResult {
        columns,
        row_count: count,
    })
}

fn mark_null(nulls: &mut Vec<u64>, i: usize) {
    nulls.resize(i / 64 + 1, 0);
    nulls[i / 64] |= 1 << (i % 64);
}

#[derive(Clone, Copy)]
struct Selection<'a> {
    count: usize,
    order: Option<&'a [u32]>,
}

impl Selection<'_> {
    fn indices(self) -> impl ExactSizeIterator<Item = usize> {
        (0..self.count).map(move |i| self.order.map_or(i, |ids| ids[i] as usize))
    }

    fn decode<'a>(
        self,
        field: FieldRef,
        layout: BufferLayout,
        dictionary: Option<&Arc<Dictionary>>,
        words: &impl Fn(BufferId) -> &'a [u32],
    ) -> Result<ResultColumn> {
        let ty = field.data_type;
        let mut nulls = Vec::new();
        // A filtered-out table can have no mapped buffers at all.
        let data = if self.count == 0 {
            if ty == DataType::Utf8 {
                ColumnData::Utf8 {
                    offsets: vec![0],
                    values: String::new(),
                }
            } else {
                self.numeric(ty, |_| 0)?
            }
        } else {
            match layout {
                BufferLayout::Constant(value) => {
                    if value.is_none() {
                        nulls = vec![u64::MAX; self.count.div_ceil(64)];
                    }
                    if ty == DataType::Utf8 && value.is_none() {
                        ColumnData::Utf8 {
                            offsets: vec![0; self.count + 1],
                            values: String::new(),
                        }
                    } else {
                        self.numeric(ty, |_| value.unwrap_or_default())?
                    }
                }
                BufferLayout::Aggregate {
                    values,
                    offset,
                    stride,
                    is_count,
                } => {
                    let data = words(values);
                    let wide = !is_count && ty.fixed_width_bytes() == Some(8);
                    let mut position = 0;
                    self.numeric(ty, |row| {
                        let record = &data[row * stride..];
                        if !is_count && record[0] == 0 {
                            mark_null(&mut nulls, position);
                        }
                        position += 1;
                        let low = u64::from(record[offset]);
                        if wide {
                            low | u64::from(record[offset + 1]) << 32
                        } else {
                            low
                        }
                    })?
                }
                BufferLayout::Words { values, bits } => {
                    let data = words(values);
                    self.decode_words(ty, bits, data, dictionary)?
                }
                BufferLayout::Utf8 {
                    offsets,
                    values,
                    in_result_order,
                    ..
                } => {
                    let offsets = words(offsets);
                    let bytes = bytemuck::cast_slice(words(values));
                    let selection = if in_result_order {
                        Selection {
                            order: None,
                            ..self
                        }
                    } else {
                        self
                    };
                    selection.utf8(offsets, bytes)?
                }
            }
        };
        Ok(ResultColumn { field, data, nulls })
    }

    fn decode_words(
        self,
        ty: DataType,
        bits: u32,
        data: &[u32],
        dictionary: Option<&Arc<Dictionary>>,
    ) -> Result<ColumnData> {
        ensure!(
            matches!(bits, 1 | 2 | 4 | 8 | 16 | 32 | 64),
            "invalid value width"
        );
        Ok(if let Some(dictionary) = dictionary {
            let codes = self
                .indices()
                .map(|row| {
                    let code = word(data, bits, row);
                    ensure!(
                        code < dictionary.values().len() as u64,
                        "invalid dictionary code"
                    );
                    Ok(code as u32)
                })
                .collect::<Result<_>>()?;
            ColumnData::Dictionary {
                codes,
                dictionary: dictionary.clone(),
            }
        } else if self.order.is_none() && bits == 32 && ty.fixed_width_bytes() == Some(4) {
            let input = &data[..self.count];
            match ty {
                DataType::Boolean => ColumnData::Boolean(input.iter().map(|&v| v != 0).collect()),
                DataType::Integer {
                    kind: IntegerType::U32,
                    ..
                } => ColumnData::U32(input.to_vec()),
                _ => ColumnData::I32(bytemuck::cast_slice(input).to_vec()),
            }
        } else if self.order.is_none() && bits == 64 && ty.fixed_width_bytes() == Some(8) {
            let input = &data[..2 * self.count];
            match ty {
                DataType::Float64 => ColumnData::F64(copy_wide(input)),
                DataType::Integer {
                    kind: IntegerType::U64,
                    ..
                } => ColumnData::U64(copy_wide(input)),
                _ => ColumnData::I64(copy_wide(input)),
            }
        } else {
            self.numeric(ty, |row| word(data, bits, row))?
        })
    }

    fn numeric(self, ty: DataType, mut read: impl FnMut(usize) -> u64) -> Result<ColumnData> {
        let values = self.indices().map(&mut read);
        Ok(match ty {
            DataType::Float64 => ColumnData::F64(values.map(f64::from_bits).collect()),
            DataType::Boolean => ColumnData::Boolean(values.map(|v| v != 0).collect()),
            DataType::Date
            | DataType::Integer {
                kind: IntegerType::I32,
                ..
            } => ColumnData::I32(values.map(|v| v as i32).collect()),
            DataType::Timestamp
            | DataType::Integer {
                kind: IntegerType::I64,
                ..
            } => ColumnData::I64(values.map(|v| v as i64).collect()),
            DataType::Integer {
                kind: IntegerType::U32,
                ..
            } => ColumnData::U32(values.map(|v| v as u32).collect()),
            DataType::Integer {
                kind: IntegerType::U64,
                ..
            } => ColumnData::U64(values.collect()),
            DataType::Utf8 => bail!("expected numeric storage"),
        })
    }

    fn utf8(self, source: &[u32], bytes: &[u8]) -> Result<ColumnData> {
        let mut offsets = Vec::with_capacity(self.count + 1);
        offsets.push(0);
        let mut values = String::new();
        if self.order.is_none() {
            let start = source[0] as usize;
            let end = source[self.count] as usize;
            let text =
                std::str::from_utf8(bytes.get(start..end).context("invalid string offsets")?)?;
            let mut last = start;
            for &offset in &source[1..=self.count] {
                let offset = offset as usize;
                ensure!(
                    offset >= last && text.is_char_boundary(offset - start),
                    "invalid string offsets"
                );
                offsets.push(offset - start);
                last = offset;
            }
            values.push_str(text);
        } else {
            for row in self.indices() {
                let range = source[row] as usize..source[row + 1] as usize;
                let text = bytes.get(range).context("invalid string offsets")?;
                values.push_str(std::str::from_utf8(text)?);
                offsets.push(values.len());
            }
        }
        Ok(ColumnData::Utf8 { offsets, values })
    }
}

fn word(data: &[u32], bits: u32, row: usize) -> u64 {
    match bits {
        64 => u64::from(data[2 * row]) | u64::from(data[2 * row + 1]) << 32,
        32 => u64::from(data[row]),
        _ => {
            let lanes = 32 / bits as usize;
            let shift = (row % lanes) * bits as usize;
            u64::from((data[row / lanes] >> shift) & (u32::MAX >> (32 - bits)))
        }
    }
}

// Staging ranges can start on a four-byte boundary. Cast the aligned destination instead.
fn copy_wide<T: bytemuck::Pod>(words: &[u32]) -> Vec<T> {
    if let Ok(aligned) = bytemuck::try_cast_slice(words) {
        return aligned.to_vec();
    }
    let mut values = vec![T::zeroed(); words.len() / 2];
    bytemuck::cast_slice_mut(&mut values).copy_from_slice(words);
    values
}

fn sum_units(value: ScalarRef<'_>) -> Result<(f64, u8)> {
    match value {
        ScalarRef::I64 { units, scale } => Ok((units as f64, scale)),
        ScalarRef::U64 { units, scale } => Ok((units as f64, scale)),
        _ => bail!("expected an integer sum"),
    }
}

// Preserve the original rounding order, including IEEE division by zero for ratios.
fn sum_ratio(a: ScalarRef<'_>, b: ScalarRef<'_>, factor: u64) -> Result<Option<f64>> {
    if a.is_null() || b.is_null() {
        return Ok(None);
    }
    let decimal = |value| -> Result<f64> {
        let (units, scale) = sum_units(value)?;
        Ok(units / 10f64.powi(i32::from(scale)))
    };
    Ok(Some(factor as f64 * decimal(a)? / decimal(b)?))
}

fn average(sum: ScalarRef<'_>, count: ScalarRef<'_>) -> Result<Option<f64>> {
    let ScalarRef::U64 {
        units: count,
        scale: 0,
    } = count
    else {
        bail!("expected an unsigned row count")
    };
    if count == 0 {
        return Ok(None);
    }
    let (total, scale) = sum_units(sum)?;
    Ok(Some(total / count as f64 / 10f64.powi(i32::from(scale))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ScalarValue, compiler::RowCount};
    use std::cell::Cell;

    #[test]
    fn dense_columns_own_exactly_the_logical_prefix() -> Result<()> {
        let selection = Selection {
            count: 2,
            order: None,
        };
        let column = {
            let staging = [i32::MIN as u32, 42, 999];
            selection.decode_words(DataType::integer(IntegerType::I32, 0), 32, &staging, None)?
        };
        assert!(matches!(column, ColumnData::I32(v) if v == [i32::MIN, 42]));

        // A wide column may follow an odd number of 32-bit words.
        let mut staging = [0u64; 3];
        let words: &mut [u32] = bytemuck::cast_slice_mut(&mut staging);
        words[1..5].copy_from_slice(&[u32::MAX, u32::MAX, 2, 1]);
        let wide = selection.decode_words(DataType::Timestamp, 64, &words[1..], None)?;
        assert!(matches!(wide, ColumnData::I64(v) if v == [-1, (1i64 << 32) + 2]));
        Ok(())
    }

    #[test]
    fn null_mask_follows_logical_order_across_words() -> Result<()> {
        let order: Vec<_> = (0..130).rev().collect();
        let mut records = vec![1; 260];
        for i in [0, 63, 64, 129] {
            records[order[i] as usize * 2] = 0;
        }
        let column = Selection {
            count: order.len(),
            order: Some(&order),
        }
        .decode(
            crate::field!(min: i32).into(),
            BufferLayout::Aggregate {
                values: BufferId(0),
                stride: 2,
                offset: 1,
                is_count: false,
            },
            None,
            &|_| &records,
        )?;
        for (i, value) in column.iter().enumerate() {
            assert_eq!(value.is_null(), [0, 63, 64, 129].contains(&i));
        }
        assert_eq!(column.get(130), None);
        Ok(())
    }

    #[test]
    fn packed_codes_share_the_dictionary_after_gather() -> Result<()> {
        let dictionary = Arc::new(Dictionary::new(vec!["east".into(), "west".into()])?);
        let column = Selection {
            count: 3,
            order: Some(&[2, 0, 1]),
        }
        .decode(
            crate::field!(region: utf8).into(),
            BufferLayout::Words {
                values: BufferId(0),
                bits: 1,
            },
            Some(&dictionary),
            &|_| &[0b100],
        )?;
        let ColumnData::Dictionary {
            codes,
            dictionary: shared,
        } = column.data()
        else {
            panic!("expected dictionary storage")
        };
        assert!(Arc::ptr_eq(shared, &dictionary));
        assert_eq!(codes, &[1, 0, 0]);
        assert_eq!(column.get(0), Some(ScalarRef::Utf8("west")));
        Ok(())
    }

    #[test]
    fn shared_states_are_decoded_once_per_column() -> Result<()> {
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
        let result = decode_columns(&layout, 2, |_| {
            reads.set(reads.get() + 1);
            &[2, 5, 0, 0, 0, 0]
        })?;

        assert_eq!(reads.get(), 2);
        let rows = result.to_rows();
        assert_eq!(
            rows[0],
            [
                ScalarValue::F64(2.5),
                ScalarValue::from(5i64),
                ScalarValue::F64(2.5),
                ScalarValue::from(2u64),
            ]
        );
        assert_eq!(
            rows[1],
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
