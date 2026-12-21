use super::{AggregateState, BufferId, BufferLayout, MaterializedColumn, RowCount};
use crate::{query::logical::ColumnId, storage::FieldRef};
use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct Relation {
    pub columns: Vec<RelationColumn>,
    pub rows: Rows,
}

#[derive(Debug, Clone, Copy)]
pub struct Rows {
    pub capacity: usize,
    pub count: RowCount,
    /// Maps logical positions to physical rows, except for text already in result order.
    pub indices: Option<BufferId>,
    /// Before the first selection, all physical rows formed a dense prefix.
    pub source_count: Option<RowCount>,
}

#[derive(Debug, Clone)]
pub struct RelationColumn {
    pub id: ColumnId,
    pub field: FieldRef,
    pub value: ColumnValue,
}

#[derive(Debug, Clone)]
pub enum ColumnValue {
    Stored(MaterializedColumn),
    SumRatio {
        numerator: AggregateState,
        denominator: AggregateState,
        factor: u64,
    },
    Average {
        sum: AggregateState,
        count: AggregateState,
    },
}

impl ColumnValue {
    pub fn stored(&self) -> Option<&MaterializedColumn> {
        match self {
            Self::Stored(value) => Some(value),
            Self::Average { .. } | Self::SumRatio { .. } => None,
        }
    }
}

impl Rows {
    pub fn physical_count(self) -> RowCount {
        self.source_count.unwrap_or(self.count)
    }
}

impl Relation {
    pub fn column(&self, id: ColumnId) -> Result<&RelationColumn> {
        self.columns
            .iter()
            .find(|c| c.id == id)
            .context("unknown relation column")
    }

    pub fn row_count(&self) -> RowCount {
        self.rows.count
    }

    pub fn order(&self) -> Option<BufferId> {
        self.rows.indices
    }

    pub(crate) fn layouts(&self) -> impl Iterator<Item = BufferLayout> {
        let mut seen = std::collections::HashSet::new();
        self.columns
            .iter()
            .flat_map(|column| {
                let (first, second) = match &column.value {
                    ColumnValue::Stored(value) => (value.layout, None),
                    ColumnValue::SumRatio {
                        numerator,
                        denominator,
                        ..
                    } => (numerator.layout, Some(denominator.layout)),
                    ColumnValue::Average { sum, count } => (sum.layout, Some(count.layout)),
                };
                std::iter::once(first).chain(second)
            })
            .chain(
                self.rows
                    .indices
                    .map(|values| BufferLayout::Words { values, bits: 32 }),
            )
            .filter(move |layout| seen.insert(*layout))
    }

    pub fn buffers(&self) -> impl Iterator<Item = BufferId> {
        [Some(self.rows.count), self.rows.source_count]
            .into_iter()
            .filter_map(|count| match count {
                Some(RowCount::Computed(id)) => Some(id),
                _ => None,
            })
            .chain(self.layouts().flat_map(BufferLayout::buffers))
    }
}
