use crate::query::expr::Expr;
use crate::{
    catalog::Catalog,
    query::logical::{
        AggregateOutput, AggregateValue, Assignment, ColumnId, LogicalField, LogicalPlan,
    },
    storage::{Column, ColumnStorage},
};

/// Fetch a dependent string by its projected source key after selection.
#[derive(Debug, Clone)]
pub(crate) struct LateText<'a> {
    pub position: usize,
    pub field: LogicalField,
    pub key: ColumnId,
    pub hidden_key: bool,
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
        let carry_key = matches!(input.as_ref(), LogicalPlan::Projection { .. })
            && matches!(source.as_ref(), LogicalPlan::InnerJoin { .. });
        let mut hidden = Vec::new();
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
            // A unique grouped string and a unique row key determine
            // one another. Substituting the key cannot split a group.
            let unique_group = matches!(input.as_ref(), LogicalPlan::Aggregate { .. })
                && columns.iter().any(|c| {
                    let col = &table.columns()[c.source_index];
                    col.unique
                        && col.ordered()
                        && matches!(col.storage(), ColumnStorage::VariableWidth { .. })
                        && projected.iter().any(|(_, id, _)| *id == c.output.id)
                });
            // Only an ordered, gap-free unique integer key from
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
                let visible = projected.iter().find(|(_, id, _)| *id == scan.output.id);
                // A hidden grouping key requires a proven dependency.
                if !carry_key && !unique_group && visible.is_none() {
                    return None;
                }
                Some((
                    &scan.output,
                    visible.map(|(_, _, f)| f.id),
                    domain.min as u32,
                ))
            });
            let Some((source_key, visible, base)) = mapping else {
                continue;
            };
            let key = visible.unwrap_or(source_key.id);
            let before = late.len();
            for scan in columns {
                let column = &table.columns()[scan.source_index];
                if !matches!(column.storage(), ColumnStorage::VariableWidth { .. }) {
                    continue;
                }
                let id = scan.output.id;
                // Keep all aliases together. A non-unique string needs
                // its actual value for sorting, including ties.
                let aliases = projected.iter().filter(|(_, src, _)| *src == id);
                if (!column.ordered() || !column.unique)
                    && aliases
                        .clone()
                        .any(|(_, _, field)| order.iter().any(|k| k.column == field.id))
                {
                    continue;
                }
                for &(position, _, field) in aliases {
                    for k in order.iter_mut().filter(|k| k.column == field.id) {
                        k.column = key;
                    }
                    late.push(Self {
                        position,
                        field: field.clone(),
                        key,
                        hidden_key: visible.is_none(),
                        base,
                        column,
                    });
                }
            }
            if visible.is_none() && late.len() != before {
                hidden.push(Assignment {
                    output: source_key.clone(),
                    expr: Expr::from(source_key),
                });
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
                for a in hidden {
                    let id = a.output.id;
                    if !keys.contains(&id) {
                        keys.push(id);
                    }
                    outputs.push(AggregateOutput {
                        field: a.output,
                        value: AggregateValue::Key(id),
                    });
                }
            }
            LogicalPlan::Projection { assignments, .. } => {
                assignments.retain(|a| !late.iter().any(|t| t.field.id == a.output.id));
                assignments.extend(hidden);
            }
            _ => unreachable!(),
        }
        late
    }
}
