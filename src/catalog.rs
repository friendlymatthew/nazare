use std::collections::{BTreeMap, btree_map::Entry};

use anyhow::{Result, bail, ensure};

use crate::storage::Table;

#[derive(Debug, Default)]
pub struct Catalog {
    tables: BTreeMap<String, Table>,
}

impl Catalog {
    pub fn register(&mut self, name: impl Into<String>, table: Table) -> Result<()> {
        let name = name.into();
        ensure!(!name.is_empty(), "empty table name");

        match self.tables.entry(name) {
            Entry::Vacant(e) => {
                e.insert(table);
                Ok(())
            }
            Entry::Occupied(entry) => {
                bail!("table '{}' already exists", entry.key());
            }
        }
    }

    pub fn table(&self, name: &str) -> Option<&Table> {
        self.tables.get(name)
    }

    pub fn remove(&mut self, name: &str) -> Option<Table> {
        self.tables.remove(name)
    }
}
