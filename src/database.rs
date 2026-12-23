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
/// Arrays, vectors and slices are borrowed for the upload. Dates use days (i32)
/// and timestamps use microseconds (i64) since the Unix epoch.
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
    (@column $gpu:ident, $field:expr, $ty:ident, $values:expr) => {
        $crate::storage::Column::upload_fixed::<$crate::table!(@native $ty)>($gpu, $field, &($values))
    };
    (@native date) => { i32 };
    (@native timestamp) => { i64 };
    (@native $ty:ident) => { $ty };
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
    fn query_and_reuse_prepared_statement() -> Result<()> {
        let mut db = Database::try_new()?;
        db.try_register("users", table! { id: i32 => [1, 2, 3] })?;
        let sql = "SELECT id FROM users WHERE id = 2";
        let expected = [[ScalarValue::from(2i32)]];
        assert_eq!(db.query(sql)?.rows, expected);
        let mut query = db.prepare(sql)?;
        assert_eq!(query.execute()?.rows, expected);
        assert_eq!(query.execute()?.rows, expected);
        Ok(())
    }
}
