use crate::{
    ScalarValue,
    query::{
        expr::{BinaryOp, Expr},
        logical::ColumnId,
    },
    storage::{Column, ColumnStorage},
};
use std::collections::BTreeMap;

/// Estimate filtered rows assuming uniform values within an observed domain.
/// Intersect bounds on the same column before combining independent filters.
pub(in crate::query) fn estimate(
    rows: usize,
    columns: &BTreeMap<ColumnId, &Column>,
    filters: &[&Expr],
) -> Option<f64> {
    let mut ranges = BTreeMap::new();
    let mut count = rows as f64;
    for predicate in filters {
        let Expr::Binary {
            left, op, right, ..
        } = predicate
        else {
            return None;
        };
        if *op == BinaryOp::Or {
            // An upper estimate when alternatives overlap.
            let union = estimate(rows, columns, &[left])? + estimate(rows, columns, &[right])?;
            count *= (union / rows.max(1) as f64).min(1.);
            continue;
        }
        let (id, value, op) = match (&**left, &**right) {
            (Expr::Column { id, .. }, Expr::Literal(value)) => (id, value, *op),
            (Expr::Literal(value), Expr::Column { id, .. }) => (
                id,
                value,
                match op {
                    BinaryOp::LessThan => BinaryOp::GreaterThan,
                    BinaryOp::LessThanOrEqual => BinaryOp::GreaterThanOrEqual,
                    BinaryOp::GreaterThan => BinaryOp::LessThan,
                    BinaryOp::GreaterThanOrEqual => BinaryOp::LessThanOrEqual,
                    op => *op,
                },
            ),
            _ => return None,
        };
        let column = columns.get(id)?;
        let value = match value {
            // Pattern frequencies are unknown. Retain the full cardinality
            // estimate so these filters do not prevent join enumeration.
            ScalarValue::Utf8(_) if matches!(op, BinaryOp::Like) => {
                continue;
            }
            ScalarValue::Utf8(_) if op == BinaryOp::Equal => {
                let ColumnStorage::Dictionary { dictionary, .. } = column.storage() else {
                    return None;
                };
                count /= dictionary.values().len().max(1) as f64;
                continue;
            }
            ScalarValue::I32 { units, .. } | ScalarValue::Date(units) => i128::from(*units),
            ScalarValue::U32 { units, .. } => i128::from(*units),
            _ => return None,
        };
        let range = ranges.entry(*id).or_insert(column.domain()?);
        match op {
            BinaryOp::Equal => {
                range.min = range.min.max(value);
                range.max = range.max.min(value);
            }
            BinaryOp::GreaterThan => range.min = range.min.max(value + 1),
            BinaryOp::GreaterThanOrEqual => range.min = range.min.max(value),
            BinaryOp::LessThan => range.max = range.max.min(value - 1),
            BinaryOp::LessThanOrEqual => range.max = range.max.min(value),
            _ => return None,
        }
    }
    for (id, range) in ranges {
        count *= range.bucket_count().unwrap_or(0) as f64
            / columns[&id].domain()?.bucket_count()? as f64;
    }
    Some(count)
}
