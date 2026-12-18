use super::expr::resolve_column;
use crate::query::logical::{LogicalPlan, OrderKey};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast::{Expr, OrderBy, OrderByKind, OrderBySort, Value};
use std::ops::ControlFlow;

pub(super) fn bind_keys(order: &OrderBy, input: &LogicalPlan) -> Result<Vec<OrderKey>> {
    let OrderByKind::Expressions(keys) = &order.kind else {
        bail!("order by all is not supported")
    };

    ensure!(order.interpolate.is_none(), "interpolate is not supported");

    let mut result = Vec::with_capacity(keys.len());
    for key in keys {
        ensure!(key.with_fill.is_none(), "with fill is not supported");

        let descending = match key.options.sort {
            None | Some(OrderBySort::Asc) => false,
            Some(OrderBySort::Desc) => true,
            Some(OrderBySort::Using(_)) => bail!("order by using is not supported"),
        };

        // Only global aggregates can return null, and those have exactly one row.
        let column = match &key.expr {
            Expr::Identifier(name) => resolve_column(input, &name.value)?.id,
            Expr::Value(value) if let Value::Number(n, false) = &value.value => {
                let position: usize = n.parse().context("expected an order by position")?;
                let mut index = 0;

                input
                    .visit_outputs(&mut |field| {
                        index += 1;

                        if index == position {
                            ControlFlow::Break(field.id)
                        } else {
                            ControlFlow::Continue(())
                        }
                    })
                    .break_value()
                    .context("order by position out of range")?
            }
            _ => bail!("order by requires an output column or position"),
        };

        result.push(OrderKey { column, descending });
    }

    Ok(result)
}
