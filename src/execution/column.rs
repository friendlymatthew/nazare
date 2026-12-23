use crate::{
    DataType, ScalarRef, ScalarValue,
    storage::{Dictionary, Field, FieldRef},
};
use std::{ops::Range, sync::Arc};

/// Owned CPU buffers in final result order. Dates, timestamps and decimals
/// use their integer units. Consult the field for the logical type and scale.
#[derive(Debug)]
pub enum ColumnData {
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F64(Vec<f64>),
    Boolean(Vec<bool>),
    Utf8 {
        offsets: Vec<usize>,
        values: String,
    },
    Dictionary {
        codes: Vec<u32>,
        dictionary: Arc<Dictionary>,
    },
}

#[derive(Debug)]
pub struct ResultColumn {
    pub(super) field: FieldRef,
    pub(super) data: ColumnData,
    // A set bit marks a SQL null. Non-nullable results need no bitmap.
    pub(super) nulls: Vec<u64>,
}

impl ResultColumn {
    pub fn field(&self) -> &Field {
        &self.field
    }

    /// Raw values. Positions for which `is_null` returns true are placeholders.
    pub fn data(&self) -> &ColumnData {
        &self.data
    }

    pub fn len(&self) -> usize {
        match &self.data {
            ColumnData::I32(v) => v.len(),
            ColumnData::U32(v) => v.len(),
            ColumnData::I64(v) => v.len(),
            ColumnData::U64(v) => v.len(),
            ColumnData::F64(v) => v.len(),
            ColumnData::Boolean(v) => v.len(),
            ColumnData::Utf8 { offsets, .. } => offsets.len() - 1,
            ColumnData::Dictionary { codes, .. } => codes.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_null(&self, i: usize) -> bool {
        self.nulls
            .get(i / 64)
            .is_some_and(|word| word & (1 << (i % 64)) != 0)
    }

    /// Out-of-range indices return None. SQL nulls return Some(ScalarRef::Null).
    pub fn get(&self, i: usize) -> Option<ScalarRef<'_>> {
        (i < self.len()).then(|| self.value(i))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = ScalarRef<'_>> {
        (0..self.len()).map(|i| self.value(i))
    }

    /// Convert the column in result order, stopping at the first conversion error.
    /// Use `to_vec::<&str>()` to borrow the text or `to_vec::<String>()` to copy it.
    pub fn to_vec<'a, T>(&'a self) -> Result<Vec<T>, T::Error>
    where
        T: TryFrom<ScalarRef<'a>>,
    {
        let mut values = Vec::with_capacity(self.len());
        for cell in self.iter() {
            values.push(cell.try_into()?);
        }
        Ok(values)
    }

    pub(super) fn value(&self, i: usize) -> ScalarRef<'_> {
        let ty = self.field.data_type;
        if self.is_null(i) {
            return ScalarRef::Null(ty);
        }
        let scale = match ty {
            DataType::Integer { scale, .. } => scale,
            _ => 0,
        };
        match &self.data {
            ColumnData::I32(v) if ty == DataType::Date => ScalarRef::Date(v[i]),
            ColumnData::I64(v) if ty == DataType::Timestamp => ScalarRef::Timestamp(v[i]),
            ColumnData::I32(v) => ScalarRef::I32 { units: v[i], scale },
            ColumnData::U32(v) => ScalarRef::U32 { units: v[i], scale },
            ColumnData::I64(v) => ScalarRef::I64 { units: v[i], scale },
            ColumnData::U64(v) => ScalarRef::U64 { units: v[i], scale },
            ColumnData::F64(v) => ScalarRef::F64(v[i]),
            ColumnData::Boolean(v) => ScalarRef::Boolean(v[i]),
            ColumnData::Utf8 { offsets, values } => {
                ScalarRef::Utf8(&values[offsets[i]..offsets[i + 1]])
            }
            ColumnData::Dictionary { codes, dictionary } => {
                ScalarRef::Utf8(&dictionary.values()[codes[i] as usize])
            }
        }
    }
}

/// Owned columnar data, independent of the GPU readback and prepared query.
/// Row views and text cells borrow from these columns without copying.
///
/// ```no_run
/// # use nazare::{Database, ScalarRef, execution::ColumnData};
/// # fn example(db: &Database) -> anyhow::Result<()> {
/// let result = db.query("SELECT id, name FROM users")?;
/// if let ColumnData::I32(ids) = result.columns()[0].data() {
///     // This query selects a non-nullable i32 column.
///     println!("{ids:?}");
/// }
/// for row in &result {
///     if let Some(ScalarRef::Utf8(name)) = row.by_name("name") {
///         println!("{name}");
///     }
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct QueryResult {
    pub(super) columns: Vec<ResultColumn>,
    pub(super) row_count: usize,
}

impl QueryResult {
    pub fn len(&self) -> usize {
        self.row_count
    }

    pub fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    pub fn columns(&self) -> &[ResultColumn] {
        &self.columns
    }

    pub fn fields(&self) -> impl ExactSizeIterator<Item = &Field> {
        self.columns.iter().map(ResultColumn::field)
    }

    /// Returns the first column with this name. Use columns() for duplicate names.
    pub fn column(&self, name: &str) -> Option<&ResultColumn> {
        self.columns.iter().find(|c| c.field.name == name)
    }

    pub fn row(&self, index: usize) -> Option<Row<'_>> {
        (index < self.len()).then_some(Row {
            result: self,
            index,
        })
    }

    pub fn iter(&self) -> Rows<'_> {
        Rows {
            result: self,
            indices: 0..self.len(),
        }
    }

    /// Explicitly copy into owned rows, including all strings. Prefer iter() for borrowed access.
    pub fn to_rows(&self) -> Vec<Vec<ScalarValue>> {
        self.iter()
            .map(|row| row.iter().map(ScalarValue::from).collect())
            .collect()
    }
}

/// A borrowed view of a single row in output order.
#[derive(Debug, Clone, Copy)]
pub struct Row<'a> {
    result: &'a QueryResult,
    index: usize,
}

impl<'a> Row<'a> {
    pub fn get(&self, index: usize) -> Option<ScalarRef<'a>> {
        Some(self.result.columns.get(index)?.value(self.index))
    }

    pub fn by_name(&self, name: &str) -> Option<ScalarRef<'a>> {
        Some(self.result.column(name)?.value(self.index))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = ScalarRef<'a>> + 'a {
        let index = self.index;
        self.result
            .columns
            .iter()
            .map(move |column| column.value(index))
    }
}

pub struct Rows<'a> {
    result: &'a QueryResult,
    indices: Range<usize>,
}

impl<'a> Iterator for Rows<'a> {
    type Item = Row<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        Some(Row {
            result: self.result,
            index: self.indices.next()?,
        })
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.indices.size_hint()
    }
}
impl ExactSizeIterator for Rows<'_> {}

impl<'a> IntoIterator for &'a QueryResult {
    type Item = Row<'a>;
    type IntoIter = Rows<'a>;
    fn into_iter(self) -> Rows<'a> {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field;

    #[test]
    fn to_vec_can_borrow_text_or_copy_it() -> anyhow::Result<()> {
        let column = ResultColumn {
            field: field!(name: utf8).into(),
            data: ColumnData::Utf8 {
                offsets: vec![0, 3, 9],
                values: "Bob東京".into(),
            },
            nulls: vec![],
        };
        let names = column.to_vec::<&str>()?;
        assert_eq!(names, ["Bob", "東京"]);
        let ColumnData::Utf8 { values, .. } = column.data() else {
            unreachable!()
        };
        assert_eq!(names[0].as_ptr(), values.as_ptr());
        assert_eq!(column.to_vec::<String>()?, names);
        assert!(column.to_vec::<u32>().is_err());
        Ok(())
    }

    #[test]
    fn to_vec_checks_range_and_nulls() -> anyhow::Result<()> {
        let mut column = ResultColumn {
            field: field!(id: i32).into(),
            data: ColumnData::I32(vec![1, -2]),
            nulls: vec![],
        };
        assert_eq!(column.to_vec::<i64>()?, [1, -2]);
        assert!(column.to_vec::<u32>().is_err());
        column.nulls.push(2);
        assert!(column.to_vec::<i32>().is_err());
        Ok(())
    }
}
