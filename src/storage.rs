use crate::{
    DataType, IntegerType,
    gpu::{Buffer, GpuContext, RawBuffer},
};
use anyhow::{Context, Result, bail, ensure};
use bytemuck::Pod;
use std::{
    any::{TypeId, type_name},
    borrow::Cow,
    collections::{HashMap, HashSet, hash_map::Entry},
    sync::Arc,
};

/// Conversion used by table! to borrow raw epoch units or encode temporal values.
#[doc(hidden)]
pub trait EpochUnits<T: Copy> {
    fn epoch_units(&self, name: &str) -> Result<Cow<'_, [T]>>;
}

impl<T: Copy> EpochUnits<T> for [T] {
    fn epoch_units(&self, _name: &str) -> Result<Cow<'_, [T]>> {
        Ok(Cow::Borrowed(self))
    }
}

impl EpochUnits<i32> for [jiff::civil::Date] {
    fn epoch_units(&self, _name: &str) -> Result<Cow<'_, [i32]>> {
        Ok(Cow::Owned(
            self.iter()
                .copied()
                .map(crate::scalar::epoch_days)
                .collect(),
        ))
    }
}

impl EpochUnits<i64> for [jiff::Timestamp] {
    fn epoch_units(&self, _name: &str) -> Result<Cow<'_, [i64]>> {
        Ok(Cow::Owned(
            self.iter()
                .copied()
                .map(jiff::Timestamp::as_microsecond)
                .collect(),
        ))
    }
}

fn parse_temporal<T: std::str::FromStr<Err = jiff::Error>, U>(
    values: &[impl AsRef<str>],
    name: &str,
    kind: &str,
    to_units: fn(T) -> U,
) -> Result<Vec<U>> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_ref()
                .parse::<T>()
                .map(to_units)
                .with_context(|| format!("invalid {kind} in column {name} at row {}", index + 1))
        })
        .collect()
}

impl EpochUnits<i32> for [&str] {
    fn epoch_units(&self, name: &str) -> Result<Cow<'_, [i32]>> {
        parse_temporal(self, name, "date", crate::scalar::epoch_days).map(Cow::Owned)
    }
}

impl EpochUnits<i32> for [String] {
    fn epoch_units(&self, name: &str) -> Result<Cow<'_, [i32]>> {
        parse_temporal(self, name, "date", crate::scalar::epoch_days).map(Cow::Owned)
    }
}

impl EpochUnits<i64> for [&str] {
    fn epoch_units(&self, name: &str) -> Result<Cow<'_, [i64]>> {
        parse_temporal(self, name, "timestamp", jiff::Timestamp::as_microsecond).map(Cow::Owned)
    }
}

impl EpochUnits<i64> for [String] {
    fn epoch_units(&self, name: &str) -> Result<Cow<'_, [i64]>> {
        parse_temporal(self, name, "timestamp", jiff::Timestamp::as_microsecond).map(Cow::Owned)
    }
}

#[derive(Debug)]
pub struct Field {
    pub name: String,
    pub data_type: DataType,
}

pub type FieldRef = Arc<Field>;

/// creates a field with an optional decimal scale for integer types.
///
/// ```
/// use nazare::{field, DataType, IntegerType};
///
/// let id = field!(id: i32);
/// assert_eq!(id.name, "id");
/// assert_eq!(id.data_type, DataType::integer(IntegerType::I32, 0));
///
/// let price = field!("unit price": i64, 2);
/// assert_eq!(price.name, "unit price");
/// assert_eq!(price.data_type, DataType::integer(IntegerType::I64, 2));
/// assert_eq!(field!(created_at: timestamp).data_type, DataType::Timestamp);
/// ```
#[macro_export]
macro_rules! field {
    ($name:tt : $ty:ident $(, $scale:expr)? $(,)?) => {
        $crate::storage::Field {
            name: $crate::field!(@name $name).into(),
            data_type: $crate::field!(@type $ty $(, $scale)?),
        }
    };
    (@name $name:ident) => { stringify!($name) };
    (@name $name:literal) => { $name };
    (@type f64) => { $crate::DataType::Float64 };
    (@type bool) => { $crate::DataType::Boolean };
    (@type date) => { $crate::DataType::Date };
    (@type timestamp) => { $crate::DataType::Timestamp };
    (@type utf8) => { $crate::DataType::Utf8 };
    (@type $ty:ident) => { $crate::field!(@type $ty, 0) };
    (@type $ty:ident, $scale:expr) => {
        $crate::DataType::integer($crate::field!(@integer $ty), $scale)
    };
    (@integer i32) => { $crate::IntegerType::I32 };
    (@integer u32) => { $crate::IntegerType::U32 };
    (@integer i64) => { $crate::IntegerType::I64 };
    (@integer u64) => { $crate::IntegerType::U64 };
}

#[derive(Debug)]
pub struct PackedBuffer {
    words: Buffer<u32>,
    width: u32,
}

impl PackedBuffer {
    pub fn words(&self) -> &Buffer<u32> {
        &self.words
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    fn width_for(max: u32) -> u32 {
        (u32::BITS - max.leading_zeros()).max(1).next_power_of_two()
    }

    /// the first value occupies the least significant bits of each word
    fn pack(values: &[u32], bits: u32) -> Vec<u32> {
        values
            .chunks((u32::BITS / bits) as usize)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |word, (i, &value)| word | (value << (i as u32 * bits)))
            })
            .collect()
    }

    fn upload(gpu: &GpuContext, values: &[u32], max: u32) -> Result<Self> {
        let width = Self::width_for(max);
        let words = if width == u32::BITS {
            gpu.upload_buffer(values)?
        } else {
            gpu.upload_buffer(&Self::pack(values, width))?
        };

        Ok(Self { words, width })
    }
}

/// a code is the index of its label in this dictionary
#[derive(Debug)]
pub struct Dictionary {
    values: Vec<String>,
}

impl Dictionary {
    pub fn new(values: Vec<String>) -> Result<Self> {
        let mut unique = HashSet::with_capacity(values.len());
        ensure!(
            values.iter().all(|value| unique.insert(value)),
            "duplicate dictionary label"
        );

        Ok(Self { values })
    }

    pub fn encode(values: &[&str]) -> Result<(Self, Vec<u32>)> {
        let mut index = HashMap::new();
        let mut labels = Vec::new();
        let mut codes = Vec::with_capacity(values.len());

        for &value in values {
            let code = match index.entry(value) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let code =
                        u32::try_from(labels.len()).context("dictionary code space exhausted")?;

                    labels.push(value.to_owned());
                    entry.insert(code);

                    code
                }
            };

            codes.push(code);
        }

        Ok((Self { values: labels }, codes))
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }
}

#[derive(Debug)]
pub enum ColumnStorage {
    FixedWidth(RawBuffer),
    Packed(PackedBuffer),
    /// utf-8 row `i` starts at `offsets[i]` and ends just before `offsets[i + 1]`
    VariableWidth {
        offsets: Buffer<u32>,
        values: Buffer<u8>,
    },
    Dictionary {
        codes: PackedBuffer,
        dictionary: Arc<Dictionary>,
    },
}

impl ColumnStorage {
    fn buffer(&self) -> &RawBuffer {
        match self {
            Self::FixedWidth(values) => values,
            Self::Packed(buffer) | Self::Dictionary { codes: buffer, .. } => buffer.words().raw(),
            Self::VariableWidth { values, .. } => values.raw(),
        }
    }
}

/// inclusive bounds in stored integer units, or codes for dictionary columns
/// i128 covers the full range of both signed and unsigned 64-bit inputs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnDomain {
    pub min: i128,
    pub max: i128,
}

impl ColumnDomain {
    /// number of direct-address buckets, including gaps between observed keys
    pub fn bucket_count(self) -> Option<usize> {
        let span = self.max.checked_sub(self.min)?;
        usize::try_from(span).ok()?.checked_add(1)
    }

    fn statistics<T: Copy + Ord + Into<i128>>(values: &[T]) -> (Option<Self>, bool) {
        let Some((&first, rest)) = values.split_first() else {
            return (None, true);
        };

        let (mut min, mut max) = (first, first);
        let mut ordered = true;

        for &value in rest {
            ordered &= value >= max;
            min = min.min(value);
            max = max.max(value);
        }

        (
            Some(Self {
                min: min.into(),
                max: max.into(),
            }),
            ordered,
        )
    }
}

#[derive(Debug)]
pub struct Column {
    field: FieldRef,
    storage: ColumnStorage,
    domain: Option<ColumnDomain>,
    /// Sum of absolute stored units, bounding every subset of an immutable scan.
    pub(crate) abs_sum: Option<u64>,
    /// Upper bound for gathering a repeated text row after a join.
    pub(crate) max_text_bytes: usize,
    ordered: bool,
    pub(crate) unique: bool,
    /// Bits proven constant across all stored 32-bit keys. Their values come from the minimum.
    pub(crate) constant_bits: u32,
    /// Longest equal-key run for ordered 32-bit integer columns.
    pub(crate) max_run_length: Option<usize>,
    row_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ColumnBuffers<T> {
    Words(T, u32),
    Text(T, T),
}

fn key_statistics(values: &[u32], ordered: bool) -> (bool, u32, Option<usize>) {
    let max_run_length = ordered.then(|| {
        values
            .chunk_by(|a, b| a == b)
            .map(<[u32]>::len)
            .max()
            .unwrap_or(0)
    });
    let unique = match max_run_length {
        Some(longest) => longest <= 1,
        None => {
            // Avoid reserving a full-size set for columns with early duplicates.
            let mut seen = HashSet::new();
            values.iter().all(|&v| seen.insert(v))
        }
    };
    // Ordered keys also back semi joins and grouped lookups with duplicates.
    let constant_bits = if (unique || ordered) && values.len() > 1 {
        !values
            .iter()
            .fold(0, |bits, &word| bits | (word ^ values[0]))
    } else {
        0
    };
    (unique, constant_bits, max_run_length)
}

fn abs_sum<T: Copy + Into<i64>>(ty: DataType, values: &[T]) -> Option<u64> {
    // At most u32::MAX values of magnitude at most u32::MAX fit in u64.
    if !matches!(
        ty,
        DataType::Integer {
            kind: IntegerType::I32 | IntegerType::U32,
            ..
        }
    ) {
        return None;
    }
    u32::try_from(values.len()).ok()?;
    Some(values.iter().map(|&v| v.into().unsigned_abs()).sum())
}

impl Column {
    /// describe the stored buffers while leaving their identifiers to the caller
    pub(crate) fn buffers<'a, T>(
        &'a self,
        mut bind: impl FnMut(&'a RawBuffer) -> T,
    ) -> Result<ColumnBuffers<T>> {
        Ok(match self.storage() {
            ColumnStorage::FixedWidth(buffer) => {
                let bytes = self
                    .field()
                    .data_type
                    .fixed_width_bytes()
                    .context("expected fixed-width field")?;

                ColumnBuffers::Words(bind(buffer), bytes * 8)
            }
            ColumnStorage::Packed(buffer) | ColumnStorage::Dictionary { codes: buffer, .. } => {
                ColumnBuffers::Words(bind(buffer.words().raw()), buffer.width())
            }
            ColumnStorage::VariableWidth { offsets, values } => {
                ColumnBuffers::Text(bind(offsets.raw()), bind(values.raw()))
            }
        })
    }

    pub fn fixed_width<T: Pod>(field: Field, buffer: Buffer<T>) -> Result<Self> {
        validate_fixed_width::<T>(field.data_type)?;

        Ok(Self {
            field: Arc::new(field),
            row_count: buffer.len(),
            domain: None,
            ordered: false,
            unique: false,
            constant_bits: 0,
            max_run_length: None,
            abs_sum: None,
            max_text_bytes: 0,
            storage: ColumnStorage::FixedWidth(buffer.into_raw()),
        })
    }

    pub fn upload_fixed<T: Pod>(gpu: &GpuContext, field: Field, values: &[T]) -> Result<Self> {
        let mut column = Self::fixed_width(field, gpu.upload_buffer(values)?)?;

        // fixed_width has verified the element type before we interpret the slice
        (column.domain, column.ordered) = match column.field.data_type {
            DataType::Integer {
                kind: IntegerType::I32,
                ..
            }
            | DataType::Date => ColumnDomain::statistics::<i32>(bytemuck::cast_slice(values)),
            DataType::Integer {
                kind: IntegerType::U32,
                ..
            }
            | DataType::Boolean => ColumnDomain::statistics::<u32>(bytemuck::cast_slice(values)),
            DataType::Integer {
                kind: IntegerType::I64,
                ..
            }
            | DataType::Timestamp => ColumnDomain::statistics::<i64>(bytemuck::cast_slice(values)),
            DataType::Integer {
                kind: IntegerType::U64,
                ..
            } => ColumnDomain::statistics::<u64>(bytemuck::cast_slice(values)),
            DataType::Float64 | DataType::Utf8 => (None, false),
        };

        let ty = column.field.data_type;
        column.abs_sum = match ty {
            DataType::Integer {
                kind: IntegerType::I32,
                ..
            } => abs_sum::<i32>(ty, bytemuck::cast_slice(values)),
            DataType::Integer {
                kind: IntegerType::U32,
                ..
            } => abs_sum::<u32>(ty, bytemuck::cast_slice(values)),
            _ => None,
        };

        if matches!(
            column.field.data_type,
            DataType::Integer {
                kind: IntegerType::I32 | IntegerType::U32,
                scale: 0
            }
        ) {
            (column.unique, column.constant_bits, column.max_run_length) =
                key_statistics(bytemuck::cast_slice(values), column.ordered);
        }
        Ok(column)
    }

    pub(crate) fn ordered(&self) -> bool {
        self.ordered
    }

    /// values are nonnegative integer units before applying the field scale
    pub fn upload_packed(gpu: &GpuContext, field: Field, values: &[u32]) -> Result<Self> {
        let (domain, ordered) = ColumnDomain::statistics(values);
        let max = u32::try_from(domain.map_or(0, |d| d.max))?;

        match field.data_type {
            DataType::Boolean => ensure!(max <= 1, "invalid boolean value"),
            DataType::Date
            | DataType::Integer {
                kind: IntegerType::I32,
                ..
            } => ensure!(max <= i32::MAX as u32, "packed value exceeds i32 range"),
            DataType::Integer { .. } | DataType::Timestamp => {}
            DataType::Float64 => bail!("floating-point values require fixed-width storage"),
            DataType::Utf8 => bail!("use dictionary codes for packed text"),
        }

        let (unique, constant_bits, max_run_length) = if matches!(
            field.data_type,
            DataType::Integer {
                kind: IntegerType::I32 | IntegerType::U32,
                scale: 0
            }
        ) {
            key_statistics(values, ordered)
        } else {
            (false, 0, None)
        };
        Ok(Self {
            max_text_bytes: 0,
            abs_sum: abs_sum(field.data_type, values),
            field: Arc::new(field),
            row_count: values.len(),
            domain,
            ordered,
            unique,
            constant_bits,
            max_run_length,
            storage: ColumnStorage::Packed(PackedBuffer::upload(gpu, values, max)?),
        })
    }

    pub fn upload_codes(
        gpu: &GpuContext,
        name: impl Into<String>,
        codes: &[u32],
        dictionary: Arc<Dictionary>,
    ) -> Result<Self> {
        let (domain, ordered) = ColumnDomain::statistics(codes);
        Self::upload_codes_with_domain(gpu, name, codes, dictionary, domain, ordered)
    }

    fn upload_codes_with_domain(
        gpu: &GpuContext,
        name: impl Into<String>,
        codes: &[u32],
        dictionary: Arc<Dictionary>,
        domain: Option<ColumnDomain>,
        ordered: bool,
    ) -> Result<Self> {
        let max = u32::try_from(domain.map_or(0, |d| d.max))?;
        ensure!(
            codes.is_empty() || (max as usize) < dictionary.values.len(),
            "dictionary code out of bounds"
        );

        Ok(Self {
            field: Arc::new(Field {
                name: name.into(),
                data_type: DataType::Utf8,
            }),
            row_count: codes.len(),
            domain,
            ordered,
            unique: false,
            constant_bits: 0,
            max_run_length: None,
            abs_sum: None,
            max_text_bytes: 0,
            storage: ColumnStorage::Dictionary {
                codes: PackedBuffer::upload(gpu, codes, max)?,
                dictionary,
            },
        })
    }

    pub fn upload_dictionary(
        gpu: &GpuContext,
        name: impl Into<String>,
        values: &[&str],
    ) -> Result<Self> {
        let (dictionary, codes) = Dictionary::encode(values)?;

        // first-seen labels receive consecutive codes starting at zero
        let domain = dictionary
            .values
            .len()
            .checked_sub(1)
            .map(|max| ColumnDomain {
                min: 0,
                max: max as i128,
            });

        Self::upload_codes_with_domain(
            gpu,
            name,
            &codes,
            Arc::new(dictionary),
            domain,
            codes.is_sorted(),
        )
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
            max_text_bytes: values.len(),
            storage: ColumnStorage::VariableWidth { offsets, values },
            domain: None,
            ordered: false,
            unique: false,
            constant_bits: 0,
            max_run_length: None,
            abs_sum: None,
        })
    }

    pub fn upload_utf8(
        gpu: &GpuContext,
        field_name: impl Into<String>,
        values: &[&str],
    ) -> Result<Self> {
        let (offsets, bytes) = encode_utf8(values)?;

        let mut column = Self::variable_width(
            Field {
                name: field_name.into(),
                data_type: DataType::Utf8,
            },
            gpu.upload_buffer(&offsets)?,
            gpu.upload_buffer(&bytes)?,
        )?;
        // Strict lexical order makes a dense row key an equivalent sort key.
        if values.windows(2).all(|pair| pair[0] < pair[1]) {
            column.ordered = true;
            column.unique = true;
        }
        column.max_text_bytes = values.iter().map(|s| s.len()).max().unwrap_or(0);
        Ok(column)
    }

    pub fn field(&self) -> &FieldRef {
        &self.field
    }

    /// exact bounds when known, with no gpu readback
    pub fn domain(&self) -> Option<ColumnDomain> {
        self.domain
    }

    pub fn storage(&self) -> &ColumnStorage {
        &self.storage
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

fn validate_fixed_width<T: Pod>(ty: DataType) -> Result<()> {
    let expected = match ty {
        DataType::Float64 => TypeId::of::<f64>(),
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
        DataType::Utf8 => bail!("UTF-8 requires variable-width or dictionary storage"),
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
                column.storage.buffer().same_device(first.storage.buffer()),
                "field {name} belongs to a different GPU device"
            );
        }

        Ok(Self { columns })
    }

    pub fn columns(&self) -> &[Column] {
        &self.columns
    }

    pub(crate) fn belongs_to(&self, gpu: &GpuContext) -> bool {
        // Table::new guarantees a nonempty table on a single device.
        gpu.owns(self.columns[0].storage.buffer())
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
    fn ordered_duplicates_preserve_constant_key_bits() {
        let (unique, bits, _) = key_statistics(&[1, 1, 33, 33], true);
        assert!(!unique);
        assert_eq!(bits, !32u32);
    }

    #[test]
    fn ordered_key_statistics_measure_the_longest_run() {
        assert_eq!(key_statistics(&[], true).2, Some(0));
        assert_eq!(key_statistics(&[1, 2, 3], true).2, Some(1));
        assert_eq!(key_statistics(&[0, 0, 1, 1, 1, 2], true).2, Some(3));
        assert_eq!(key_statistics(&[4; 513], true).2, Some(513));
        assert_eq!(key_statistics(&[2, 1, 2], false).2, None);
    }

    #[test]
    fn domain_bounds_use_integer_units_and_include_gaps() -> Result<()> {
        let gpu = GpuContext::noop();
        let price = field("price", DataType::integer(IntegerType::I32, 2));
        let column = Column::upload_fixed(&gpu, price, &[75i32, -125, 75, 250])?;
        let domain = column.domain().unwrap();

        assert_eq!(
            domain,
            ColumnDomain {
                min: -125,
                max: 250
            }
        );
        assert_eq!(domain.bucket_count(), Some(376));

        let key = field("key", DataType::integer(IntegerType::U32, 0));
        let packed = Column::upload_packed(&gpu, key, &[17, 24, 19, 24])?;

        assert_eq!(packed.domain(), Some(ColumnDomain { min: 17, max: 24 }));
        assert_eq!(packed.domain().unwrap().bucket_count(), Some(8));

        Ok(())
    }

    #[test]
    fn domain_width_handles_extreme_values_without_wrapping() -> Result<()> {
        let gpu = GpuContext::noop();
        let key = || field("key", DataType::integer(IntegerType::U64, 0));
        let high = Column::upload_fixed(&gpu, key(), &[u64::MAX, u64::MAX - 2])?;

        assert_eq!(high.domain().unwrap().max, i128::from(u64::MAX));
        assert_eq!(high.domain().unwrap().bucket_count(), Some(3));

        let full = Column::upload_fixed(&gpu, key(), &[u64::MAX, 0])?;
        assert_eq!(full.domain().unwrap().bucket_count(), None);

        let time = Column::upload_fixed(
            &gpu,
            field("time", DataType::Timestamp),
            &[i64::MIN, i64::MAX],
        )?;

        assert_eq!(time.domain().unwrap().bucket_count(), None);

        Ok(())
    }

    #[test]
    fn dictionary_bounds_describe_the_codes_used_by_each_column() -> Result<()> {
        let gpu = GpuContext::noop();
        let labels = Column::upload_dictionary(&gpu, "labels", &["c", "b", "c", "a"])?;

        assert_eq!(labels.domain(), Some(ColumnDomain { min: 0, max: 2 }));

        let ColumnStorage::Dictionary { dictionary, .. } = labels.storage() else {
            unreachable!()
        };

        let subset = Column::upload_codes(&gpu, "subset", &[1, 1], dictionary.clone())?;
        assert_eq!(subset.domain(), Some(ColumnDomain { min: 1, max: 1 }));
        assert_eq!(subset.domain().unwrap().bucket_count(), Some(1));

        let empty = Column::upload_codes(&gpu, "empty", &[], dictionary.clone())?;
        assert_eq!(empty.domain(), None);

        Ok(())
    }

    #[test]
    fn missing_domain_bounds_are_distinct_from_zero() -> Result<()> {
        let gpu = GpuContext::noop();
        let day = || field("day", DataType::Date);
        let zero = Column::upload_packed(&gpu, day(), &[0])?;

        assert_eq!(zero.domain(), Some(ColumnDomain { min: 0, max: 0 }));

        let buffer = gpu.upload_buffer(&[1i32, 2])?;

        for column in [
            Column::fixed_width(day(), buffer)?,
            Column::upload_fixed::<i32>(&gpu, day(), &[])?,
            Column::upload_packed(&gpu, day(), &[])?,
            Column::upload_dictionary(&gpu, "labels", &[])?,
            Column::upload_utf8(&gpu, "text", &["x"])?,
            Column::upload_fixed(&gpu, field("float", DataType::Float64), &[1.0f64])?,
        ] {
            assert_eq!(column.domain(), None);
        }

        Ok(())
    }

    #[test]
    fn dictionary_encoding_assigns_consecutive_codes_in_first_seen_order() -> Result<()> {
        for values in [&[][..], &["a", "a"], &["é", "", "é", "a", ""]] {
            let (dictionary, codes) = Dictionary::encode(values)?;
            let decoded: Vec<_> = codes
                .iter()
                .map(|&code| dictionary.values()[code as usize].as_str())
                .collect();

            assert_eq!(decoded, values);
            assert_eq!(
                codes.iter().copied().max().map(|code| code as usize),
                dictionary.values().len().checked_sub(1)
            );
        }

        Ok(())
    }

    #[test]
    fn packing_round_trips_boundaries_and_zero_pads_the_last_word() {
        for (max, bits) in [
            (0, 1),
            (1, 1),
            (2, 2),
            (3, 2),
            (4, 4),
            (15, 4),
            (16, 8),
            (255, 8),
            (256, 16),
            (65535, 16),
            (65536, 32),
            (u32::MAX, 32),
        ] {
            let width = PackedBuffer::width_for(max);

            assert_eq!(width, bits);

            let count = 32 / bits as usize;
            let mut values = vec![max; count + 1];

            values[0] = 0;

            let words = PackedBuffer::pack(&values, width);
            assert_eq!(words.len(), 2);
            assert_eq!(words[1], max);

            for (i, &value) in values.iter().enumerate() {
                let shift = (i % count) as u32 * bits;
                let mask = u32::MAX >> (32 - bits);
                assert_eq!((words[i / count] >> shift) & mask, value);
            }
        }

        assert_eq!(
            PackedBuffer::pack(&[1, 5, 2, 10, 7, 3, 6, 4], 4),
            [0x4637a251]
        );
        assert!(PackedBuffer::pack(&[], 1).is_empty());
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn packed_columns_and_shared_dictionaries_keep_logical_rows() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let ty = DataType::integer(IntegerType::I32, 2);
        let price = Column::upload_packed(&gpu, field("price", ty), &[1, 5, 10, 0, 4])?;

        assert_eq!(price.field().data_type, ty);

        let ColumnStorage::Packed(buffer) = price.storage() else {
            panic!("expected packed storage")
        };

        assert_eq!(buffer.width(), 4);
        assert_eq!(buffer.words().len(), 1);

        let flags = Column::upload_dictionary(&gpu, "flags", &["N", "A", "N", "", "A"])?;

        let ColumnStorage::Dictionary { codes, dictionary } = flags.storage() else {
            panic!("expected dictionary")
        };

        assert_eq!(dictionary.values(), ["N", "A", ""]);
        assert_eq!(codes.width(), 2);

        let shared = Column::upload_codes(&gpu, "shared", &[1, 0, 2, 1, 2], dictionary.clone())?;

        assert!(
            matches!(shared.storage(), ColumnStorage::Dictionary {dictionary: other,..} if Arc::ptr_eq(dictionary,other))
        );

        let plain = Column::upload_utf8(&gpu, "plain", &["a"; 5])?;
        let fixed = Column::upload_fixed(&gpu, field("fixed", ty), &[0i32; 5])?;
        let table = Table::new([price, flags, shared, plain, fixed])?;

        assert_eq!(table.row_count(), 5);

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn packed_storage_checks_domains_and_empty_columns() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;

        assert!(Dictionary::new(vec!["a".into(), "a".into()]).is_err());

        let dictionary = Arc::new(Dictionary::new(vec!["é".into()])?);
        assert!(Column::upload_codes(&gpu, "s", &[0, 1], dictionary).is_err());

        assert!(Column::upload_packed(&gpu, field("flag", DataType::Boolean), &[2]).is_err());
        assert!(Column::upload_packed(&gpu, field("date", DataType::Date), &[u32::MAX]).is_err());
        assert!(Column::upload_packed(&gpu, field("text", DataType::Utf8), &[]).is_err());

        let empty = Table::new([
            Column::upload_dictionary(&gpu, "s", &[])?,
            Column::upload_packed(&gpu, field("date", DataType::Date), &[])?,
        ])?;

        assert_eq!(empty.row_count(), 0);

        Ok(())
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
            Column::upload_utf8(&gpu, "name", &["é", "", "air"])?,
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

        let blanks = Column::upload_utf8(&gpu, "blanks", &["", ""])?;
        assert!(blanks.storage.buffer().is_empty());
        assert_eq!(blanks.row_count(), 2);

        let empty = Column::upload_utf8(&gpu, "empty", &[])?;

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
        assert!(validate_fixed_width::<i32>(DataType::Date).is_ok());
        assert!(validate_fixed_width::<u32>(DataType::Boolean).is_ok());
        assert!(validate_fixed_width::<i64>(DataType::Timestamp).is_ok());
        assert!(validate_fixed_width::<u64>(DataType::integer(IntegerType::U64, 2)).is_ok());

        assert!(validate_fixed_width::<u32>(DataType::Date).is_err());
        assert!(validate_fixed_width::<u8>(DataType::Utf8).is_err());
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
        assert!(empty.storage.buffer().is_empty());

        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn preserves_field_and_buffer_order() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let price = DataType::integer(IntegerType::I32, 2);

        assert!(Column::upload_fixed(&gpu, field("price", price), &[1u32]).is_err());

        let table = Table::new([
            Column::fixed_width(
                field("id", DataType::integer(IntegerType::U64, 0)),
                gpu.upload_buffer(&[1u64, 2])?,
            )?,
            Column::upload_fixed(&gpu, field("price", price), &[125i32, 250])?,
        ])?;

        assert_eq!(table.row_count(), 2);
        assert_eq!(table.index_of("price"), Some(1));
        assert!(table.fields().map(|f| f.name.as_str()).eq(["id", "price"]));

        let columns = table.columns();
        assert_eq!(columns.len(), 2);
        assert_eq!(columns[1].field().data_type, price);
        assert_eq!(columns[0].storage.buffer().byte_len(), 16);
        assert_eq!(columns[1].storage.buffer().byte_len(), 8);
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
        assert!(Table::new([date(&a, "x", 0)?, Column::upload_utf8(&b, "y", &[])?]).is_err());

        Ok(())
    }
}
