use crate::query::expr::Expr;
use crate::{
    catalog::Catalog,
    query::logical::{AggregateValue, ColumnId, LogicalField, LogicalPlan},
    storage::{Column, ColumnStorage},
};

/// Fetch a dependent string by its projected source key after selection.
#[derive(Debug, Clone)]
pub(crate) struct LateText<'a> {
    pub position: usize,
    pub field: LogicalField,
    pub key: ColumnId,
    pub base: u32,
    pub column: &'a Column,
}

impl<'a> LateText<'a> {
    /// Run before pruning so the joins never carry unused string payloads.
    pub fn extract(plan: &mut LogicalPlan, catalog: &'a Catalog) -> Vec<Self> {
        if let LogicalPlan::WithInputs { body, .. } = plan {
            return Self::extract(body, catalog);
        }
        let plan = match plan {
            LogicalPlan::Limit { input, .. } => input.as_mut(),
            other => other,
        };
        let LogicalPlan::OrderBy { input, keys: order } = plan else {
            return vec![];
        };
        let (source, projected): (_, Vec<_>) = match input.as_ref() {
            LogicalPlan::Aggregate { input, outputs, .. } => (
                input,
                outputs
                    .iter()
                    .enumerate()
                    .filter_map(|(i, o)| match o.value {
                        AggregateValue::Key(id) => Some((i, id, &o.field)),
                        _ => None,
                    })
                    .collect(),
            ),
            LogicalPlan::Projection { input, assignments } => (
                input,
                assignments
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| match a.expr {
                        Expr::Column { id, .. } => Some((i, id, &a.output)),
                        _ => None,
                    })
                    .collect(),
            ),
            _ => return vec![],
        };
        let mut late = Vec::new();
        let mut scans = vec![source.as_ref()];
        while let Some(node) = scans.pop() {
            let (table, columns) = match node {
                LogicalPlan::InnerJoin { left, right, .. } => {
                    scans.extend([left.as_ref(), right.as_ref()]);
                    continue;
                }
                LogicalPlan::Scan { table, columns, .. } => (table, columns),
                _ => continue,
            };
            let Some(table) = catalog.table_by_id(*table) else {
                continue;
            };
            // Only a projected, ordered, gap-free unique integer key from
            // this very scan proves both dependency and key-to-row mapping.
            let mapping = columns.iter().find_map(|scan| {
                let key = &table.columns()[scan.source_index];
                if !key.unique
                    || !key.ordered()
                    || key.field().data_type.fixed_width_bytes() != Some(4)
                {
                    return None;
                }
                let domain = key.domain()?;
                if domain.max - domain.min + 1 != table.row_count() as i128 {
                    return None;
                }
                let (_, _, field) = projected.iter().find(|(_, id, _)| *id == scan.output.id)?;
                Some((field.id, domain.min as u32))
            });
            let Some((key, base)) = mapping else { continue };
            for scan in columns {
                let column = &table.columns()[scan.source_index];
                if !matches!(column.storage(), ColumnStorage::VariableWidth { .. }) {
                    continue;
                }
                let id = scan.output.id;
                if projected
                    .iter()
                    .any(|(_, src, f)| *src == id && order.iter().any(|k| k.column == f.id))
                {
                    continue;
                }
                for &(position, _, field) in projected.iter().filter(|(_, src, _)| *src == id) {
                    late.push(Self {
                        position,
                        field: field.clone(),
                        key,
                        base,
                        column,
                    });
                }
            }
        }
        late.sort_by_key(|t| t.position);
        match input.as_mut() {
            LogicalPlan::Aggregate { outputs, keys, .. } => {
                outputs.retain(|o| {
                    if !late.iter().any(|t| t.field.id == o.field.id) {
                        return true;
                    }
                    if let AggregateValue::Key(id) = o.value {
                        keys.retain(|k| *k != id);
                    }
                    false
                });
            }
            LogicalPlan::Projection { assignments, .. } => {
                assignments.retain(|a| !late.iter().any(|t| t.field.id == a.output.id))
            }
            _ => unreachable!(),
        }
        late
    }
}
