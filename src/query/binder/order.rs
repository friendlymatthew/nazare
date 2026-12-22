use super::{Binder, aggregate, expr::column_expr};
use crate::query::{
    expr::Expr,
    logical::{AggregateValue, Assignment, ColumnId, LogicalField, LogicalPlan, OrderKey},
};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast::{self, OrderBy, OrderByKind, OrderBySort, Value};
use std::{borrow::Cow, ops::ControlFlow};

impl Binder<'_> {
    /// Resolve names and positions against the original SELECT list. Additional
    /// keys are private to this ORDER BY, including in a derived table.
    pub(super) fn bind_order(
        &mut self,
        select: &ast::Select,
        order: &OrderBy,
    ) -> Result<(LogicalPlan, Option<Vec<Assignment>>)> {
        let OrderByKind::Expressions(keys) = &order.kind else {
            bail!("order by all is not supported")
        };
        ensure!(order.interpolate.is_none(), "interpolate is not supported");
        // Bind ORDER BY aggregates with SELECT, before HAVING and DISTINCT
        // rewrites. This also applies the normal restrictions on mixed states.
        let mut expanded = Cow::Borrowed(select);
        let find_call = |projection: &[ast::SelectItem], call: &ast::Function| {
            projection.iter().position(|item| {
                aggregate::aggregate_call(item).is_some_and(|(candidate, _)| candidate == call)
            })
        };
        for key in keys {
            if let ast::Expr::Function(call) = aggregate::unnest(&key.expr)
                && find_call(&expanded.projection, call).is_none()
            {
                expanded
                    .to_mut()
                    .projection
                    .push(ast::SelectItem::UnnamedExpr(ast::Expr::Function(
                        call.clone(),
                    )));
            }
        }
        let mut plan = self.try_bind_select(&expanded)?;
        let mut visible = Vec::new();
        let _ = plan.visit_outputs(&mut |f| {
            visible.push(f.clone());
            ControlFlow::<()>::Continue(())
        });
        let visible_count = visible
            .len()
            .checked_sub(expanded.projection.len() - select.projection.len())
            .context("invalid order by projection")?;
        let mut hidden = visible_count != visible.len();
        let selected = &visible[..visible_count];
        let mut result = Vec::with_capacity(keys.len());
        for key in keys {
            ensure!(key.with_fill.is_none(), "with fill is not supported");
            let descending = match key.options.sort {
                None | Some(OrderBySort::Asc) => false,
                Some(OrderBySort::Desc) => true,
                Some(OrderBySort::Using(_)) => bail!("order by using is not supported"),
            };
            let expr = aggregate::unnest(&key.expr);
            let column = match expr {
                ast::Expr::Value(value) if let Value::Number(n, false) = &value.value => {
                    let position: usize = n.parse().context("expected an order by position")?;
                    position
                        .checked_sub(1)
                        .and_then(|i| selected.get(i))
                        .context("order by position out of range")?
                        .id
                }
                ast::Expr::Identifier(name) => {
                    let mut matches = selected.iter().filter(|f| f.field_ref.name == name.value);
                    if let Some(field) = matches.next() {
                        ensure!(matches.next().is_none(), "ambiguous column {name}");
                        field.id
                    } else {
                        self.source_key(&mut plan, expr, &mut hidden)?
                    }
                }
                ast::Expr::Function(call) => {
                    let index =
                        find_call(&expanded.projection, call).context("missing aggregate key")?;
                    visible.get(index).context("missing aggregate output")?.id
                }
                _ => self.source_key(&mut plan, expr, &mut hidden)?,
            };
            result.push(OrderKey { column, descending });
        }
        let ordered = LogicalPlan::OrderBy {
            input: Box::new(plan),
            keys: result,
        };
        if !hidden {
            return Ok((ordered, None));
        }
        let mut assignments = Vec::with_capacity(visible_count);
        for field in visible.into_iter().take(visible_count) {
            assignments.push(Assignment {
                expr: Expr::from(&field),
                output: LogicalField {
                    id: self.try_allocate_column_id()?,
                    field_ref: field.field_ref,
                },
            });
        }
        Ok((ordered, Some(assignments)))
    }

    fn source_key(
        &mut self,
        plan: &mut LogicalPlan,
        expr: &ast::Expr,
        hidden: &mut bool,
    ) -> Result<ColumnId> {
        match plan {
            LogicalPlan::Projection { input, assignments } => {
                let field = column_expr(input, expr)?;
                let value = Expr::from(field);
                if let Some(a) = assignments.iter().find(|a| a.expr == value) {
                    return Ok(a.output.id);
                }
                let id = self.try_allocate_column_id()?;
                assignments.push(Assignment {
                    output: LogicalField {
                        id,
                        field_ref: field.field_ref.clone(),
                    },
                    expr: value,
                });
                *hidden = true;
                Ok(id)
            }
            LogicalPlan::Aggregate { input, outputs, .. } => {
                let source = column_expr(input, expr)?.id;
                outputs
                    .iter()
                    .find_map(|o| {
                        matches!(o.value, AggregateValue::Key(id) if id == source)
                            .then_some(o.field.id)
                    })
                    .context("order by requires a selected group key")
            }
            _ => bail!("expected projected order key"),
        }
    }
}
