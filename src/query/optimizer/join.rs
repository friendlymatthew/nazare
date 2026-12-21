use crate::query::{
    expr::{BinaryOp, Expr, UnaryOp},
    logical::{AggregateValue, JoinKey, LogicalPlan},
};
use std::{collections::HashSet, ops::ControlFlow};

/// Route a conjunct to its lowest input before column pruning. Child
/// joins process their own pending predicates when pruning descends.
fn push(mut input: LogicalPlan, predicate: Expr) -> LogicalPlan {
    if let LogicalPlan::InnerJoin { predicates, .. } = &mut input {
        predicates.push(predicate);
        input
    } else {
        LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        }
    }
}

pub(super) fn normalize(
    mut left: LogicalPlan,
    mut right: LogicalPlan,
    pending: Vec<Expr>,
    keys: &mut Vec<JoinKey>,
) -> (LogicalPlan, LogicalPlan, Vec<Expr>) {
    let mut rhs = HashSet::new();
    let _ = right.visit_outputs(&mut |field| {
        rhs.insert(field.id);
        ControlFlow::<()>::Continue(())
    });
    // Reordered joins already carry keys and the filtered scan inputs.
    let derive_filters = keys.is_empty();
    let mut residual = Vec::new();
    for predicate in pending.into_iter().flat_map(super::predicate::conjuncts) {
        let (mut reads_left, mut reads_right) = (false, false);
        predicate.visit_columns(&mut |id| {
            if rhs.contains(&id) {
                reads_right = true;
            } else {
                reads_left = true;
            }
        });
        if !reads_right {
            left = push(left, predicate);
        } else if !reads_left {
            right = push(right, predicate);
        } else if let Expr::Binary {
            op: BinaryOp::Equal,
            left: a,
            right: b,
            ..
        } = &predicate
            && let (Expr::Column { id: a, .. }, Expr::Column { id: b, .. }) = (&**a, &**b)
        {
            let (left, right) = if rhs.contains(a) { (*b, *a) } else { (*a, *b) };
            keys.push(JoinKey {
                left,
                right,
                predicate,
            });
        } else {
            if derive_filters {
                if let Some(filter) =
                    super::predicate::implied_filter(&predicate, |id| !rhs.contains(&id))
                {
                    left = push(left, filter);
                }
                if let Some(filter) =
                    super::predicate::implied_filter(&predicate, |id| rhs.contains(&id))
                {
                    right = push(right, filter);
                }
            }
            residual.push(predicate);
        }
    }
    let right = propagate_membership(&left, right, keys);
    (left, right, residual)
}

/// An inner equality can only match groups whose key passes the same
/// membership test. Keep the original probe filter and reuse its bitmap.
/// Filtering whole groups preserves every row of each surviving aggregate.
fn propagate_membership(
    mut left: &LogicalPlan,
    right: LogicalPlan,
    equalities: &[JoinKey],
) -> LogicalPlan {
    let LogicalPlan::Aggregate {
        mut input,
        keys,
        outputs,
    } = right
    else {
        return right;
    };
    while let LogicalPlan::Filter {
        input: child,
        predicate,
    } = left
    {
        left = child;
        let Expr::Unary {
            op: UnaryOp::InSet(slot),
            expr,
            result_type,
        } = predicate
        else {
            continue;
        };
        let Expr::Column { id, data_type } = **expr else {
            continue;
        };
        for equality in equalities.iter().filter(|k| k.left == id) {
            let Some(output) = outputs.iter().find(|o| o.field.id == equality.right) else {
                continue;
            };
            let AggregateValue::Key(key) = output.value else {
                continue;
            };
            if data_type != output.field.field_ref.data_type {
                continue;
            }
            let test = Expr::Unary {
                op: UnaryOp::InSet(*slot),
                expr: Box::new(Expr::Column { id: key, data_type }),
                result_type: *result_type,
            };
            input = Box::new(push(*input, test));
        }
    }
    LogicalPlan::Aggregate {
        input,
        keys,
        outputs,
    }
}
