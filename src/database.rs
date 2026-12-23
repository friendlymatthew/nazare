use crate::{
    catalog::{Catalog, TableId},
    execution::{self, PreparedQuery, QueryResult},
    gpu::GpuContext,
    storage::Table,
};
use anyhow::{Result, ensure};

/// A source that can materialize a table on a database's GPU.
pub trait IntoTable {
    fn into_table(self, gpu: &GpuContext) -> Result<Table>;
}

impl IntoTable for Table {
    fn into_table(self, _gpu: &GpuContext) -> Result<Table> {
        Ok(self)
    }
}

impl<F> IntoTable for F
where
    F: FnOnce(&GpuContext) -> Result<Table>,
{
    fn into_table(self, gpu: &GpuContext) -> Result<Table> {
        self(gpu)
    }
}

/// Defines a table source. Column expressions run when the database registers it.
/// Dates accept YYYY-MM-DD strings, Jiff civil dates or i32 days since the Unix epoch. Timestamps
/// accept strings with a UTC offset or Z, Jiff timestamps, or i64 microseconds
/// since the Unix epoch. Jiff parses strings at registration. Sub-microsecond
/// precision is truncated toward zero. Raw integer slices are borrowed directly.
///
/// ```no_run
/// use nazare::{Database, table};
///
/// let mut db = Database::try_new()?;
/// let ids = vec![1, 2];
/// let users = table! {
///     id: i32 => &ids,
///     name: utf8 => ["Alice", "Bob"],
///     "balance": i64, 2 => [1250, 375],
///     day: date => ["1970-01-01", "1970-01-02"],
///     time: timestamp => [jiff::Timestamp::UNIX_EPOCH; 2],
/// };
/// db.try_register("users", users)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[macro_export]
macro_rules! table {
    ($($name:tt : $ty:ident $(, $scale:expr)? => $values:expr),+ $(,)?) => {
        |gpu: &$crate::gpu::GpuContext| {
            $crate::storage::Table::new([
                $($crate::table!(@column gpu, $crate::field!($name: $ty $(, $scale)?), $ty, $values)?),+
            ])
        }
    };
    (@column $gpu:ident, $field:expr, utf8, $values:expr) => {
        $crate::storage::Column::upload_utf8($gpu, $field.name, &($values))
    };
    (@column $gpu:ident, $field:expr, bool, $values:expr) => {{
        let values: &[bool] = &($values);
        let words = values.iter().copied().map(u32::from).collect::<::std::vec::Vec<_>>();
        $crate::storage::Column::upload_packed($gpu, $field, &words)
    }};
    (@column $gpu:ident, $field:expr, date, $values:expr) => {
        $crate::table!(@epoch $gpu, $field, i32, $values)
    };
    (@column $gpu:ident, $field:expr, timestamp, $values:expr) => {
        $crate::table!(@epoch $gpu, $field, i64, $values)
    };
    (@epoch $gpu:ident, $field:expr, $ty:ident, $values:expr) => {{
        let values = &($values)[..];
        let field = $field;
        let units = $crate::storage::EpochUnits::<$ty>::epoch_units(values, &field.name)?;
        $crate::storage::Column::upload_fixed($gpu, field, units.as_ref())
    }};
    (@column $gpu:ident, $field:expr, $ty:ident, $values:expr) => {
        $crate::storage::Column::upload_fixed::<$ty>($gpu, $field, &($values))
    };
}

pub struct Database {
    gpu: GpuContext,
    catalog: Catalog,
}

impl Database {
    /// opens an empty database, blocking until GPU initialization completes
    pub fn try_new() -> Result<Self> {
        Ok(Self::with_gpu(pollster::block_on(GpuContext::try_new())?))
    }

    /// opens an empty database using an initialized GPU context
    pub fn with_gpu(gpu: GpuContext) -> Self {
        Self {
            gpu,
            catalog: Catalog::default(),
        }
    }

    pub fn gpu(&self) -> &GpuContext {
        &self.gpu
    }

    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    /// Materializes a source or registers an existing table on this GPU device.
    pub fn try_register(
        &mut self,
        name: impl Into<String>,
        source: impl IntoTable,
    ) -> Result<TableId> {
        let table = source.into_table(&self.gpu)?;
        ensure!(
            table.belongs_to(&self.gpu),
            "table belongs to a different GPU device"
        );

        self.catalog.register(name, table)
    }

    pub fn prepare(&self, sql: &str) -> Result<PreparedQuery<'_>> {
        execution::prepare(&self.gpu, &self.catalog, sql)
    }

    /// Prepares and executes a single query.
    pub fn query(&self, sql: &str) -> Result<QueryResult> {
        self.prepare(sql)?.execute()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ScalarValue, field, storage::Column};

    fn users(gpu: &GpuContext) -> Result<Table> {
        Table::new([Column::upload_fixed(gpu, field!(id: i32), &[1, 2, 3])?])
    }

    #[test]
    fn table_source_defers_upload_and_borrows_inputs() -> Result<()> {
        let mut db = Database::with_gpu(GpuContext::noop());
        let ids = vec![1u32, 2];
        let names = &["Alice", "Bob"][..];
        let calls = std::cell::Cell::new(0);
        let source = table! {
            id: u32 => { calls.set(calls.get() + 1); &ids },
            name: utf8 => names,
            "unit price": i64, 2 => [199, 250],
            active: bool => [true, false],
            day: date => [-1, 0],
            time: timestamp => [0, 1],
            score: f64 => [0.5, 1.0],
            count: u64 => [0, u64::MAX],
        };
        assert_eq!(calls.get(), 0);
        let id = db.try_register("items", source)?;
        assert_eq!(calls.get(), 1);
        let table = db.catalog().table_by_id(id).unwrap();
        assert_eq!(table.row_count(), ids.len());
        let price = &table.columns()[table.index_of("unit price").unwrap()];
        assert_eq!(
            price.field().data_type,
            crate::DataType::integer(crate::IntegerType::I64, 2)
        );
        assert_eq!(price.domain().unwrap().max, 250);
        Ok(())
    }

    #[test]
    fn date_strings_parse_at_registration() -> Result<()> {
        let mut db = Database::with_gpu(GpuContext::noop());
        let dates = [String::from("1969-12-31"), String::from("2000-02-29")];
        let id = db.try_register("users", table! { birthday: date => &dates })?;
        let column = &db.catalog().table_by_id(id).unwrap().columns()[0];
        let domain = column.domain().unwrap();
        assert_eq!((domain.min, domain.max), (-1, 11016));

        let invalid = table! { birthday: date => ["2000-02-29", "2001-02-29"] };
        let err = db.try_register("invalid", invalid).unwrap_err();
        assert_eq!(err.to_string(), "invalid date in column birthday at row 2");
        assert!(db.catalog().resolve("invalid").is_none());
        Ok(())
    }

    #[test]
    fn timestamp_strings_parse_at_registration() -> Result<()> {
        let mut db = Database::with_gpu(GpuContext::noop());
        let times = vec![String::from("1970-01-01T01:00:00+01:00")];
        let id = db.try_register("events", table! { created_at: timestamp => &times })?;
        assert_eq!(
            db.catalog().table_by_id(id).unwrap().columns()[0]
                .domain()
                .unwrap()
                .max,
            0
        );

        let invalid = table! { created_at: timestamp => ["1970-01-01T00:00:00Z", "bad"] };
        let err = db.try_register("invalid", invalid).unwrap_err();
        assert!(err.to_string().contains("created_at at row 2"));
        assert!(db.catalog().resolve("invalid").is_none());
        Ok(())
    }

    #[test]
    fn invalid_source_leaves_catalog_unchanged() {
        let mut db = Database::with_gpu(GpuContext::noop());
        let result = db.try_register(
            "users",
            table! {
                id: i32 => [1, 2],
                name: utf8 => ["Alice"],
            },
        );
        assert!(result.is_err());
        assert!(db.catalog().resolve("users").is_none());
    }

    #[test]
    fn registration_checks_device_before_updating_catalog() -> Result<()> {
        let mut db = Database::with_gpu(GpuContext::noop());
        let other = GpuContext::noop();
        assert!(db.try_register("users", users(&other)?).is_err());
        let id = db.try_register("users", users(db.gpu())?)?;
        assert_eq!(db.catalog().resolve("users"), Some(id));
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or software adapter"]
    fn jiff_and_raw_epoch_values_round_trip() -> Result<()> {
        use jiff::{Timestamp, civil::date};

        let mut db = Database::try_new()?;
        let dates = [date(1969, 12, 31), date(1970, 1, 1), date(2000, 2, 29)];
        let times = [
            Timestamp::from_nanosecond(-1_999)?,
            Timestamp::UNIX_EPOCH,
            Timestamp::from_nanosecond(2_999)?,
        ];
        let days = [-1i32, 0, 11016];
        let micros = [-1i64, 0, 2];
        db.try_register(
            "events",
            table! {
                day_jiff: date => &dates[..],
                day_raw: date => &days,
                day_text: date => ["1969-12-31", "1970-01-01", "2000-02-29"],
                time_jiff: timestamp => times,
                time_raw: timestamp => &micros[..],
                time_text: timestamp => [
                    "1969-12-31T23:59:59.999999Z",
                    "1970-01-01T01:00:00+01:00",
                    "1970-01-01T00:00:00.000002Z",
                ],
            },
        )?;
        let rows = db.query("SELECT * FROM events")?.to_rows();
        assert_eq!(rows.len(), days.len());
        for (row, (day, time)) in rows.iter().zip(days.into_iter().zip(micros)) {
            assert_eq!(
                row,
                &[
                    ScalarValue::Date(day),
                    ScalarValue::Date(day),
                    ScalarValue::Date(day),
                    ScalarValue::Timestamp(time),
                    ScalarValue::Timestamp(time),
                    ScalarValue::Timestamp(time),
                ]
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or software adapter"]
    fn borrowed_row_views_use_owned_result_columns() -> Result<()> {
        use crate::{ScalarRef, execution::ColumnData};
        let result = {
            let mut db = Database::try_new()?;
            db.try_register(
                "users",
                table! {
                    id: i32 => [2, 1, 3],
                    name: utf8 => ["東京", "Bob", "Alice"],
                },
            )?;
            db.query("SELECT id, name FROM users WHERE id < 3 ORDER BY id")?
        };
        assert_eq!(result.iter().len(), 2);
        assert!(result.row(2).is_none());
        assert!(
            matches!(result.column("id").unwrap().data(), ColumnData::I32(ids) if ids == &[1, 2])
        );
        let names = result.column("name").unwrap();
        let ColumnData::Utf8 { values, .. } = names.data() else {
            panic!("expected text")
        };
        let row = result.row(0).unwrap();
        let Some(ScalarRef::Utf8(name)) = row.by_name("name") else {
            panic!("missing name")
        };
        assert_eq!(name, "Bob");
        assert_eq!(name.as_ptr(), values.as_ptr());
        assert_eq!(row.get(1), names.get(0));
        assert_eq!(row.get(2), None);
        assert_eq!(row.by_name("missing"), None);
        assert_eq!(
            result.iter().last().unwrap().get(1),
            Some(ScalarRef::Utf8("東京"))
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU or software adapter"]
    fn query_and_reuse_prepared_statement() -> Result<()> {
        let mut db = Database::try_new()?;
        db.try_register("users", table! { id: i32 => [1, 2, 3] })?;
        let sql = "SELECT id FROM users WHERE id = 2";
        let expected = [[ScalarValue::from(2i32)]];
        assert_eq!(db.query(sql)?.to_rows(), expected);
        let mut query = db.prepare(sql)?;
        assert_eq!(query.execute()?.to_rows(), expected);
        assert_eq!(query.execute()?.to_rows(), expected);
        Ok(())
    }
}
