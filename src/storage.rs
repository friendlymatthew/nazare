use crate::{
    DataType, IntegerType,
    gpu::{Buffer, GpuContext, RawBuffer},
};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::Pod;
use std::{
    any::{TypeId, type_name},
    collections::HashSet,
    sync::Arc,
};

#[derive(Debug)]
pub struct Field {
    pub name: String,
    pub data_type: DataType,
}

pub type FieldRef = Arc<Field>;

#[derive(Debug)]
pub enum ColumnStorage {
    FixedWidth(RawBuffer),
    /// utf-8 row `i` starts at `offsets[i]` and ends just before `offsets[i + 1]`
    VariableWidth {
        offsets: Buffer<u32>,
        values: Buffer<u8>,
    },
}

#[derive(Debug)]
pub struct Column {
    field: FieldRef,
    storage: ColumnStorage,
    row_count: usize,
}

impl Column {
    pub fn fixed_width<T: Pod>(field: Field, buffer: Buffer<T>) -> Result<Self> {
        validate_type::<T>(field.data_type)?;

        Ok(Self::from_fixed_buffer(field, buffer))
    }

    fn from_fixed_buffer<T: Pod>(field: Field, buffer: Buffer<T>) -> Self {
        Self {
            field: Arc::new(field),
            row_count: buffer.len(),
            storage: ColumnStorage::FixedWidth(buffer.into_raw()),
        }
    }

    pub fn variable_width(field: Field, offsets: Buffer<u32>, values: Buffer<u8>) -> Result<Self> {
        ensure!(
            field.data_type == DataType::Utf8,
            "variable-width storage requires a UTF-8 field"
        );
        ensure!(
            offsets.raw().same_device(values.raw()),
            "offsets and values belong to different GPU devices"
        );

        let row_count = offsets
            .len()
            .checked_sub(1)
            .context("missing initial UTF-8 offset")?;

        ensure!(
            row_count > 0 || values.is_empty(),
            "zero rows cannot contain UTF-8 data"
        );

        ensure!(
            u32::try_from(values.len()).is_ok(),
            "UTF-8 data exceeds u32 offset range"
        );

        Ok(Self {
            field: Arc::new(field),
            row_count,
            storage: ColumnStorage::VariableWidth { offsets, values },
        })
    }

    pub fn new_utf8(
        gpu: &GpuContext,
        field_name: impl Into<String>,
        values: &[&str],
    ) -> Result<Self> {
        let (offsets, bytes) = encode_utf8(values)?;
        Self::variable_width(
            Field {
                name: field_name.into(),
                data_type: DataType::Utf8,
            },
            gpu.upload_buffer(&offsets)?,
            gpu.upload_buffer(&bytes)?,
        )
    }

    pub fn field(&self) -> &FieldRef {
        &self.field
    }

    pub fn storage(&self) -> &ColumnStorage {
        &self.storage
    }

    fn values(&self) -> &RawBuffer {
        match &self.storage {
            ColumnStorage::FixedWidth(values) => values,
            ColumnStorage::VariableWidth { values, .. } => values.raw(),
        }
    }

    pub fn row_count(&self) -> usize {
        self.row_count
    }
}

fn encode_utf8(values: &[&str]) -> Result<(Vec<u32>, Vec<u8>)> {
    let mut offsets = Vec::with_capacity(values.len() + 1);
    offsets.push(0);
    let mut total = 0u32;
    for value in values {
        total = total
            .checked_add(u32::try_from(value.len()).context("string exceeds u32 offset range")?)
            .context("UTF-8 data exceeds u32 offset range")?;
        offsets.push(total);
    }
    let mut bytes = Vec::with_capacity(total as usize);
    for value in values {
        bytes.extend_from_slice(value.as_bytes());
    }

    Ok((offsets, bytes))
}

fn validate_type<T: Pod>(ty: DataType) -> Result<()> {
    let expected = match ty {
        DataType::Boolean
        | DataType::Integer {
            kind: IntegerType::U32,
            ..
        } => TypeId::of::<u32>(),
        DataType::Date
        | DataType::Integer {
            kind: IntegerType::I32,
            ..
        } => TypeId::of::<i32>(),
        DataType::Timestamp
        | DataType::Integer {
            kind: IntegerType::I64,
            ..
        } => TypeId::of::<i64>(),
        DataType::Integer {
            kind: IntegerType::U64,
            ..
        } => TypeId::of::<u64>(),
        DataType::Utf8 => bail!("UTF-8 requires variable-width storage"),
    };

    ensure!(
        TypeId::of::<T>() == expected,
        "cannot store {ty:?} in a buffer of {}",
        type_name::<T>()
    );
    Ok(())
}

#[derive(Debug)]
pub struct Table {
    columns: Vec<Column>,
}

impl Table {
    pub fn new(columns: impl Into<Vec<Column>>) -> Result<Self> {
        let columns = columns.into();
        let first = columns
            .first()
            .context("a table needs at least one column")?;
        let row_count = first.row_count;
        let mut names = HashSet::with_capacity(columns.len());
        for column in &columns {
            let name = &column.field.name;
            ensure!(!name.is_empty(), "empty field name");
            ensure!(names.insert(name), "duplicate field {name}");
            ensure!(
                column.row_count == row_count,
                "field {name} has {} rows, expected {row_count}",
                column.row_count
            );
            ensure!(
                column.values().same_device(first.values()),
                "field {name} belongs to a different GPU device"
            );
        }
        Ok(Self { columns })
    }

    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    pub fn fields(&self) -> impl Iterator<Item = &FieldRef> {
        self.columns.iter().map(Column::field)
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.fields().position(|field| field.name == name)
    }

    pub fn row_count(&self) -> usize {
        self.columns[0].row_count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, data_type: DataType) -> Field {
        Field {
            name: name.into(),
            data_type,
        }
    }

    #[test]
    fn utf8_offsets_count_bytes_and_include_the_end() -> Result<()> {
        let (offsets, bytes) = encode_utf8(&["", "é", "🌊", "", "a\0"])?;
        assert_eq!(offsets, [0, 0, 2, 6, 6, 8]);
        assert_eq!(bytes, "é🌊a\0".as_bytes());
        assert_eq!(encode_utf8(&[])?, (vec![0], vec![]));
        assert_eq!(encode_utf8(&["", ""])?, (vec![0, 0, 0], vec![]));
        Ok(())
    }

    #[test]
    fn rejects_utf8_offset_overflow_before_copying() {
        let text = "x".repeat(65536);
        let rows = vec![text.as_str(); 65536];
        assert!(encode_utf8(&rows).is_err());
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn mixes_strings_and_fixed_width_columns() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let table = Table::new([
            Column::new_utf8(&gpu, "name", &["é", "", "air"])?,
            Column::fixed_width(
                field("day", DataType::Date),
                gpu.upload_buffer(&[1i32, 2, 3])?,
            )?,
        ])?;
        assert_eq!(table.row_count(), 3);
        let names = &table.columns()[0];
        assert_eq!(names.field().data_type, DataType::Utf8);
        let ColumnStorage::VariableWidth { offsets, values } = names.storage() else {
            panic!("expected variable-width storage");
        };
        assert_eq!(offsets.len(), 4);
        assert_eq!(values.len(), 5);
        assert!(matches!(
            table.columns()[1].storage(),
            ColumnStorage::FixedWidth(_)
        ));
        let blanks = Column::new_utf8(&gpu, "blanks", &["", ""])?;
        assert!(blanks.values().is_empty());
        assert_eq!(blanks.row_count(), 2);
        let empty = Column::new_utf8(&gpu, "empty", &[])?;
        assert!(
            matches!(empty.storage(), ColumnStorage::VariableWidth { offsets, .. } if offsets.len() == 1)
        );
        assert!(Table::new([blanks, empty]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn rejects_incompatible_variable_width_buffers() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let utf8 = || field("name", DataType::Utf8);
        let offsets = gpu.upload_buffer(&[0u32])?;
        let empty = gpu.allocate_buffer::<u8>(0)?;
        assert!(
            Column::variable_width(field("day", DataType::Date), offsets.clone(), empty.clone())
                .is_err()
        );
        assert!(Column::variable_width(utf8(), gpu.allocate_buffer(0)?, empty).is_err());
        assert!(Column::variable_width(utf8(), offsets, gpu.upload_buffer(b"x")?).is_err());
        Ok(())
    }

    #[test]
    fn validates_element_types_before_erasure() {
        assert!(validate_type::<i32>(DataType::Date).is_ok());
        assert!(validate_type::<u32>(DataType::Boolean).is_ok());
        assert!(validate_type::<i64>(DataType::Timestamp).is_ok());
        assert!(validate_type::<u64>(DataType::integer(IntegerType::U64, 2)).is_ok());
        assert!(validate_type::<u32>(DataType::Date).is_err());
        assert!(validate_type::<u8>(DataType::Utf8).is_err());
    }

    #[test]
    fn requires_at_least_one_column() {
        assert!(Table::new([]).is_err());
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn fixed_width_checks_types_even_for_empty_buffers() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let day = || field("day", DataType::Date);
        assert!(Column::fixed_width(day(), gpu.upload_buffer::<u32>(&[])?).is_err());
        let empty = Column::fixed_width(day(), gpu.upload_buffer::<i32>(&[])?)?;
        assert_eq!(empty.row_count(), 0);
        assert!(empty.values().is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn preserves_field_and_buffer_order() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let price = DataType::integer(IntegerType::I32, 2);
        assert!(Column::fixed_width(field("price", price), gpu.upload_buffer(&[1u32])?).is_err());
        let table = Table::new([
            Column::fixed_width(
                field("id", DataType::integer(IntegerType::U64, 0)),
                gpu.upload_buffer(&[1u64, 2])?,
            )?,
            Column::fixed_width(field("price", price), gpu.upload_buffer(&[125i32, 250])?)?,
        ])?;
        assert_eq!(table.row_count(), 2);
        assert_eq!(table.index_of("price"), Some(1));
        assert!(table.fields().map(|f| f.name.as_str()).eq(["id", "price"]));
        let columns = table.columns();
        assert_eq!(columns.len(), 2);
        assert_eq!(columns[1].field().data_type, price);
        assert_eq!(columns[0].values().byte_len(), 16);
        assert_eq!(columns[1].values().byte_len(), 8);
        assert!(table.index_of("missing").is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn validates_columns_even_for_empty_tables() -> Result<()> {
        let a = pollster::block_on(GpuContext::try_new())?;
        let b = pollster::block_on(GpuContext::try_new())?;
        assert!(
            Column::variable_width(
                field("name", DataType::Utf8),
                a.upload_buffer(&[0u32])?,
                b.allocate_buffer(0)?
            )
            .is_err()
        );
        let date = |gpu: &GpuContext, name: &str, len| {
            Column::fixed_width(
                field(name, DataType::Date),
                gpu.allocate_buffer::<i32>(len)?,
            )
        };
        assert_eq!(Table::new([date(&a, "x", 0)?])?.row_count(), 0);
        assert!(Table::new([date(&a, "", 0)?]).is_err());
        assert!(Table::new([date(&a, "x", 0)?, date(&a, "x", 0)?]).is_err());
        assert!(Table::new([date(&a, "x", 0)?, date(&a, "y", 1)?]).is_err());
        assert!(Table::new([date(&a, "x", 0)?, date(&b, "y", 0)?]).is_err());
        assert!(Table::new([date(&a, "x", 0)?, Column::new_utf8(&b, "y", &[])?]).is_err());
        Ok(())
    }
}
