use super::expr::bind_expr;
use crate::{DataType, query::logical::LogicalPlan};
use anyhow::{Result, ensure};
use sqlparser::ast;
use std::ops::ControlFlow;

pub(super) fn combine(
    left: LogicalPlan,
    right: LogicalPlan,
    on: Option<&ast::Expr>,
) -> Result<LogicalPlan> {
    let mut columns = Vec::new();
    for input in [&left, &right] {
        ensure!(
            matches!(
                input,
                LogicalPlan::Cte { .. }
                    | LogicalPlan::Scan { .. }
                    | LogicalPlan::InnerJoin { .. }
                    | LogicalPlan::Aggregate { .. }
            ),
            "expected a base table or aggregate join input"
        );
        let _ = input.visit_outputs(&mut |field| {
            columns.push(field.id);
            ControlFlow::<()>::Continue(())
        });
    }
    let mut plan = LogicalPlan::InnerJoin {
        distinct_right: false,
        left: Box::new(left),
        right: Box::new(right),
        predicates: Vec::new(),
        keys: Vec::new(),
        columns,
    };
    if let Some(on) = on {
        let predicate = bind_expr(on, &plan)?;
        ensure!(
            predicate.data_type() == DataType::Boolean,
            "ON requires a boolean predicate"
        );
        if let LogicalPlan::InnerJoin { predicates, .. } = &mut plan {
            predicates.push(predicate);
        }
    }
    Ok(plan)
}
