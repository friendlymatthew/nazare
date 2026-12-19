use crate::query::logical::ColumnId;
use std::collections::BTreeMap;

/// Equivalence of column references within one inner-join tree. The smallest
/// query-local ID represents a class, independent of predicate orientation.
#[derive(Default)]
pub(super) struct Equalities(BTreeMap<ColumnId, ColumnId>);

impl Equalities {
    fn class(&self, id: ColumnId) -> ColumnId {
        self.0.get(&id).copied().unwrap_or(id)
    }

    pub(super) fn equivalent(&self, a: ColumnId, b: ColumnId) -> bool {
        self.class(a) == self.class(b)
    }

    /// Returns false when the equality is already implied.
    pub(super) fn connect(&mut self, a: ColumnId, b: ColumnId) -> bool {
        let (x, y) = (self.class(a), self.class(b));
        if x == y {
            return false;
        }
        let (keep, merge) = (x.min(y), x.max(y));
        for class in self.0.values_mut() {
            if *class == merge {
                *class = keep;
            }
        }
        self.0.insert(merge, keep);
        true
    }
}
