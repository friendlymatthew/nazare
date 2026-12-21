use crate::{
    catalog::Catalog,
    query::logical::{AggregateOutput, AggregateValue, ColumnId, LogicalField, LogicalPlan},
    storage::{Column, ColumnStorage},
};

/// Fetch a dependent string by its grouped source key after selection.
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
        let LogicalPlan::Limit { input, .. } = plan else {
            return vec![];
        };
        let LogicalPlan::OrderBy { input, keys: order } = input.as_mut() else {
            return vec![];
        };
        let LogicalPlan::Aggregate {
            input,
            keys,
            outputs,
        } = input.as_mut()
        else {
            return vec![];
        };
        let mut late = Vec::new();
        let mut scans = vec![input.as_ref()];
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
                if !key.unique || !key.ordered() || !keys.contains(&scan.output.id) {
                    return None;
                }
                let domain = key.domain()?;
                if domain.max - domain.min + 1 != table.row_count() as i128 {
                    return None;
                }
                let output = outputs
                    .iter()
                    .find(|o| matches!(o.value, AggregateValue::Key(id) if id == scan.output.id))?;
                Some((output.field.id, domain.min as u32))
            });
            let Some((key, base)) = mapping else { continue };
            for scan in columns {
                let column = &table.columns()[scan.source_index];
                if !matches!(column.storage(), ColumnStorage::VariableWidth { .. }) {
                    continue;
                }
                let id = scan.output.id;
                let projects =
                    |o: &AggregateOutput| matches!(o.value, AggregateValue::Key(src) if src == id);
                if outputs
                    .iter()
                    .any(|o| projects(o) && order.iter().any(|k| k.column == o.field.id))
                {
                    continue;
                }
                keys.retain(|&k| k != id);
                for (position, output) in outputs.iter().enumerate().filter(|(_, o)| projects(o)) {
                    late.push(Self {
                        position,
                        field: output.field.clone(),
                        key,
                        base,
                        column,
                    });
                }
            }
        }
        late.sort_by_key(|t| t.position);
        outputs.retain(|o| !late.iter().any(|t| t.field.id == o.field.id));
        late
    }
}
