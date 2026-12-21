use crate::query::expr::Expr;
use std::sync::Arc;

use super::expr::{bind_expr, column_expr};
use crate::{
    DataType, IntegerType,
    query::logical::{AggregateFunction, AggregateValue, ColumnId, LogicalField, LogicalPlan},
    storage::{Field, FieldRef},
};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast;

pub(super) fn is_average(query: &ast::Query) -> bool {
    let ast::SetExpr::Select(select) = query.body.as_ref() else {
        return false;
    };
    let [item] = select.projection.as_slice() else {
        return false;
    };
    aggregate_call(item).is_some_and(|(call, _)| call.name.to_string().eq_ignore_ascii_case("avg"))
}

pub(super) fn has_aggregate(items: &[ast::SelectItem]) -> bool {
    items
        .iter()
        .any(|item| aggregate_call(item).is_some() || sum_ratio(item).is_some())
}

pub(super) fn bind_keys<'a>(
    group: &[ast::Expr],
    input: &'a LogicalPlan,
    items: &[ast::SelectItem],
) -> Result<Vec<&'a LogicalField>> {
    let mut keys: Vec<&LogicalField> = Vec::new();
    for expression in group {
        // Input names take precedence over SELECT aliases.
        let mut key = expression;
        if let ast::Expr::Identifier(name) = expression
            && input
                .visit_outputs(&mut |field| {
                    use std::ops::ControlFlow;
                    if field.field_ref.name == name.value {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
                .is_continue()
        {
            let mut aliases = items.iter().filter_map(|item| match item {
                ast::SelectItem::ExprWithAlias { expr, alias } if alias.value == name.value => {
                    Some(expr)
                }
                _ => None,
            });
            if let Some(expr) = aliases.next() {
                ensure!(aliases.next().is_none(), "ambiguous grouping alias");
                key = expr;
            }
        }
        let field = column_expr(input, key)?;
        if !keys.iter().any(|key| key.id == field.id) {
            keys.push(field);
        }
    }

    Ok(keys)
}

pub(super) fn bind_output(
    item: &ast::SelectItem,
    input: &LogicalPlan,
    keys: &[ColumnId],
) -> Result<(AggregateValue, FieldRef)> {
    if let Some((expr, alias)) = sum_ratio(item) {
        let value = bind_ratio(expr, input)?;
        let name = alias.map_or_else(|| expr.to_string(), |a| a.value.clone());
        return Ok((
            value,
            Arc::new(Field {
                name,
                data_type: DataType::Float64,
            }),
        ));
    }
    if let Some((call, alias)) = aggregate_call(item) {
        let (function, data_type) = bind_aggregate(call, input)?;
        let name = alias.map_or_else(|| call.to_string(), |a| a.value.clone());
        let field = Arc::new(Field { name, data_type });

        return Ok((AggregateValue::Function(function), field));
    }

    ensure!(
        !keys.is_empty(),
        "global aggregates cannot be mixed with row projections"
    );

    let (column, alias) = match item {
        ast::SelectItem::UnnamedExpr(
            id @ (ast::Expr::Identifier(_) | ast::Expr::CompoundIdentifier(_)),
        ) => (id, None),
        ast::SelectItem::ExprWithAlias {
            expr: id @ (ast::Expr::Identifier(_) | ast::Expr::CompoundIdentifier(_)),
            alias,
        } => (id, Some(alias)),
        _ => bail!("expected a grouping column or aggregate function"),
    };

    let key = column_expr(input, column)?;

    ensure!(keys.contains(&key.id), "column {column} is not grouped");

    let field = match alias {
        Some(alias) => Arc::new(Field {
            name: alias.value.clone(),
            data_type: key.field_ref.data_type,
        }),
        None => key.field_ref.clone(),
    };

    Ok((AggregateValue::Key(key.id), field))
}

pub(super) fn unnest(mut expr: &ast::Expr) -> &ast::Expr {
    while let ast::Expr::Nested(inner) = expr {
        expr = inner;
    }
    expr
}

fn sum_ratio(item: &ast::SelectItem) -> Option<(&ast::Expr, Option<&ast::Ident>)> {
    let (expr, alias) = match item {
        ast::SelectItem::UnnamedExpr(expr) => (expr, None),
        ast::SelectItem::ExprWithAlias { expr, alias } => (expr, Some(alias)),
        _ => return None,
    };
    let expr = unnest(expr);
    match expr {
        ast::Expr::BinaryOp {
            op: ast::BinaryOperator::Divide,
            right,
            left,
        } if (matches!(unnest(left), ast::Expr::Function(f) if f.name.to_string().eq_ignore_ascii_case("sum"))
            && matches!(unnest(right), ast::Expr::Value(_)))
            || matches!(unnest(right), ast::Expr::Function(f) if f.name.to_string().eq_ignore_ascii_case("sum")) =>
        {
            Some((expr, alias))
        }
        _ => None,
    }
}

fn bind_ratio(expr: &ast::Expr, input: &LogicalPlan) -> Result<AggregateValue> {
    let ast::Expr::BinaryOp { left, right, .. } = expr else {
        unreachable!()
    };
    let (factor, numerator) = match unnest(left) {
        ast::Expr::BinaryOp {
            left,
            op: ast::BinaryOperator::Multiply,
            right,
        } => {
            let Expr::Literal(crate::ScalarValue::U64 { units, scale: 0 }) =
                bind_expr(left, input)?
            else {
                bail!("expected a whole number multiplier");
            };
            (units, right.as_ref())
        }
        other => (1, other),
    };
    let sum = |expr: &ast::Expr| -> Result<Expr> {
        let ast::Expr::Function(call) = unnest(expr) else {
            bail!("expected a SUM ratio")
        };
        let (AggregateFunction::Sum(arg), _) = bind_aggregate(call, input)? else {
            bail!("expected a SUM ratio");
        };
        Ok(arg)
    };
    if let ast::Expr::Value(_) = unnest(right) {
        let Expr::Literal(crate::ScalarValue::U64 {
            units: divisor,
            scale,
        }) = bind_expr(right, input)?
        else {
            bail!("expected numeric divisor")
        };
        return Ok(AggregateValue::DivideSum {
            arg: sum(numerator)?,
            divisor,
            scale,
        });
    }
    Ok(AggregateValue::SumRatio {
        args: [sum(numerator)?, sum(right)?],
        factor,
    })
}

/// A single distinct count can consume a grouping by (keys, argument).
/// Physical grouping rejects nullable keys, so each tuple contributes one.
pub(super) fn distinct_count(
    item: &ast::SelectItem,
    input: &LogicalPlan,
) -> Result<Option<(ColumnId, FieldRef)>> {
    let Some((call, alias)) = aggregate_call(item) else {
        return Ok(None);
    };
    let ast::FunctionArguments::List(args) = &call.args else {
        return Ok(None);
    };
    if args.duplicate_treatment != Some(ast::DuplicateTreatment::Distinct) {
        return Ok(None);
    }
    ensure!(
        call.name.to_string().eq_ignore_ascii_case("count"),
        "expected COUNT DISTINCT"
    );
    validate_modifiers(call, args)?;
    let [ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(arg))] = args.args.as_slice() else {
        bail!("COUNT DISTINCT requires one column")
    };
    let id = column_expr(input, arg)?.id;
    let data_type = DataType::integer(IntegerType::U64, 0);
    let name = alias.map_or_else(|| call.to_string(), |a| a.value.clone());
    Ok(Some((id, Arc::new(Field { name, data_type }))))
}

pub(super) fn aggregate_call(
    item: &ast::SelectItem,
) -> Option<(&ast::Function, Option<&ast::Ident>)> {
    match item {
        ast::SelectItem::UnnamedExpr(ast::Expr::Function(call)) => Some((call, None)),
        ast::SelectItem::ExprWithAlias {
            expr: ast::Expr::Function(call),
            alias,
        } => Some((call, Some(alias))),
        _ => None,
    }
}

// Follow direct aliases across derived tables. A grouped SUM or COUNT can
// be reduced again without introducing a wider input domain.
fn aggregate_source(input: &LogicalPlan, id: ColumnId) -> Option<&AggregateFunction> {
    match input {
        LogicalPlan::WithInputs { body, .. } => aggregate_source(body, id),
        LogicalPlan::Limit { input, .. }
        | LogicalPlan::OrderBy { input, .. }
        | LogicalPlan::Filter { input, .. } => aggregate_source(input, id),
        LogicalPlan::Projection { input, assignments } => {
            let assignment = assignments.iter().find(|a| a.output.id == id)?;
            let crate::query::expr::Expr::Column { id, .. } = assignment.expr else {
                return None;
            };
            aggregate_source(input, id)
        }
        LogicalPlan::Aggregate { outputs, .. } => {
            let out = outputs.iter().find(|o| o.field.id == id)?;
            match &out.value {
                AggregateValue::Function(f) => Some(f),
                _ => None,
            }
        }
        LogicalPlan::Cte { .. } | LogicalPlan::InnerJoin { .. } | LogicalPlan::Scan { .. } => None,
    }
}

// Only a global aggregate can introduce nulls. Keep COUNT's operand
// across intervening projections until the planner can inspect its inputs.
fn has_global_input(input: &LogicalPlan) -> bool {
    match input {
        LogicalPlan::WithInputs { body, .. } => has_global_input(body),
        LogicalPlan::Cte { .. } => true,
        LogicalPlan::InnerJoin { .. } | LogicalPlan::Scan { .. } => false,
        LogicalPlan::Aggregate { keys, .. } => keys.is_empty(),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Limit { input, .. }
        | LogicalPlan::OrderBy { input, .. }
        | LogicalPlan::Projection { input, .. } => has_global_input(input),
    }
}

fn validate_modifiers(call: &ast::Function, args: &ast::FunctionArgumentList) -> Result<()> {
    ensure!(
        args.clauses.is_empty()
            && call.filter.is_none()
            && call.over.is_none()
            && call.null_treatment.is_none()
            && call.within_group.is_empty()
            && matches!(call.parameters, ast::FunctionArguments::None)
            && !call.uses_odbc_syntax,
        "unsupported aggregate modifier: {call}"
    );
    Ok(())
}

fn bind_aggregate(
    call: &ast::Function,
    input: &LogicalPlan,
) -> Result<(AggregateFunction, DataType)> {
    use ast::FunctionArgExpr as Arg;

    let ast::FunctionArguments::List(args) = &call.args else {
        bail!("expected aggregate arguments");
    };

    ensure!(
        matches!(
            args.duplicate_treatment,
            None | Some(ast::DuplicateTreatment::All)
        ),
        "unsupported aggregate modifier: {call}"
    );
    validate_modifiers(call, args)?;

    let [ast::FunctionArg::Unnamed(arg)] = args.args.as_slice() else {
        bail!("expected one aggregate argument");
    };

    let name = call.name.to_string().to_ascii_lowercase();

    if name == "count" {
        let count = match arg {
            Arg::Wildcard => AggregateFunction::Count,
            Arg::Expr(id @ (ast::Expr::Identifier(_) | ast::Expr::CompoundIdentifier(_))) => {
                let field = column_expr(input, id)?;
                if has_global_input(input) {
                    AggregateFunction::CountValid(field.into())
                } else {
                    AggregateFunction::Count
                }
            }
            _ => bail!("count requires * or a column"),
        };

        return Ok((count, DataType::integer(IntegerType::U64, 0)));
    }

    let Arg::Expr(arg) = arg else {
        bail!("expected a numeric aggregate argument")
    };

    let expr = bind_expr(arg, input)?;
    let ty = expr.data_type();
    let prior_total = matches!(expr, crate::query::expr::Expr::Column { id, .. }
        if matches!(aggregate_source(input, id), Some(AggregateFunction::Count | AggregateFunction::CountValid(_) | AggregateFunction::Sum(_))));
    // The producer schema proves the total and nullability of a CTE column during planning.
    let prior_total = prior_total
        || matches!(input, LogicalPlan::Cte { .. })
            && matches!(
                ty,
                DataType::Integer {
                    kind: IntegerType::I64 | IntegerType::U64,
                    ..
                }
            );
    let sum_type = ty
        .sum_type()
        .or_else(|| (prior_total && matches!(name.as_str(), "sum" | "avg" | "max")).then_some(ty))
        .context("aggregates require 32-bit integer inputs")?;

    Ok(match name.as_str() {
        "avg" => (AggregateFunction::Avg(expr), DataType::Float64),
        "sum" => (AggregateFunction::Sum(expr), sum_type),
        "min" => (AggregateFunction::Min(expr), ty),
        "max" => (AggregateFunction::Max(expr), ty),
        _ => bail!("unsupported aggregate: {name}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::Catalog,
        gpu::GpuContext,
        query::binder::{Binder, test_utils::parse},
        storage::{Column, Table},
    };

    #[test]
    fn grouped_projections_require_a_key_or_aggregate() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();

        let column = |name: &str| {
            let field = Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, 0),
            };

            Column::upload_fixed(&gpu, field, &[1i32])
        };
        catalog.register("t", Table::new([column("k")?, column("x")?])?)?;

        for sql in [
            "select x from t group by k",
            "select x as k, sum(x) from t group by k",
        ] {
            let error = Binder::new(&catalog).try_bind(&parse(sql)).unwrap_err();
            assert_eq!(error.to_string(), "column x is not grouped");
        }

        Ok(())
    }
}
