use std::collections::{BTreeMap, HashMap, btree_map::Entry};

use anyhow::{Context, Result, bail, ensure};

use crate::storage::Table;

/// stable within one catalog and never reused after removal
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TableId(u32);

#[derive(Debug, Default)]
pub struct Catalog {
    next_id: u64,
    names: BTreeMap<String, TableId>,
    tables: HashMap<TableId, Table>,
}

impl Catalog {
    pub fn register(&mut self, name: impl Into<String>, table: Table) -> Result<TableId> {
        let name = name.into();
        ensure!(!name.is_empty(), "empty table name");

        let entry = match self.names.entry(name) {
            Entry::Vacant(entry) => entry,
            Entry::Occupied(entry) => bail!("table '{}' already exists", entry.key()),
        };

        let id = TableId(u32::try_from(self.next_id).context("table id space exhausted")?);

        self.next_id += 1;

        self.tables.insert(id, table);
        entry.insert(id);

        Ok(id)
    }

    pub fn resolve(&self, name: &str) -> Option<TableId> {
        self.names.get(name).copied()
    }

    pub fn table_by_id(&self, id: TableId) -> Option<&Table> {
        self.tables.get(&id)
    }

    pub fn table_by_name(&self, name: &str) -> Option<&Table> {
        self.table_by_id(self.resolve(name)?)
    }

    pub fn remove(&mut self, name: &str) -> Option<Table> {
        let id = self.names.remove(name)?;
        self.tables.remove(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gpu::GpuContext, storage::Column};

    #[test]
    #[ignore = "requires a GPU"]
    fn exhausted_ids_leave_both_indexes_unchanged() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let table = || Table::new([Column::upload_utf8(&gpu, "name", &[])?]);
        let mut catalog = Catalog {
            next_id: u64::from(u32::MAX),
            ..Catalog::default()
        };

        let last = catalog.register("last", table()?)?;
        assert_eq!(last, TableId(u32::MAX));
        assert!(catalog.register("overflow", table()?).is_err());

        assert!(catalog.resolve("overflow").is_none());
        assert_eq!(catalog.resolve("last"), Some(last));
        assert!(catalog.table_by_id(last).is_some());
        assert_eq!(catalog.tables.len(), 1);

        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn table_ids_survive_unrelated_removals_and_never_alias_replacements() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let table = |rows: &[&str]| Table::new([Column::upload_utf8(&gpu, "name", rows)?]);
        let mut catalog = Catalog::default();

        assert!(catalog.register("", table(&[])?).is_err());

        let orders = catalog.register("orders", table(&["a"])?)?;
        let customers = catalog.register("customers", table(&[])?)?;

        assert!(catalog.register("orders", table(&[])?).is_err());
        assert_eq!(catalog.resolve("orders"), Some(orders));
        assert_eq!(catalog.table_by_name("orders").unwrap().row_count(), 1);

        assert_eq!(catalog.remove("orders").unwrap().row_count(), 1);
        assert!(catalog.resolve("orders").is_none());
        assert!(catalog.remove("orders").is_none());

        let replacement = catalog.register("orders", table(&["b", "c"])?)?;
        assert_ne!(replacement, orders);
        assert!(catalog.table_by_id(orders).is_none());
        assert_eq!(catalog.resolve("orders"), Some(replacement));
        assert_eq!(catalog.table_by_id(replacement).unwrap().row_count(), 2);

        assert_eq!(catalog.resolve("customers"), Some(customers));
        assert_eq!(catalog.table_by_id(customers).unwrap().row_count(), 0);

        Ok(())
    }
}
