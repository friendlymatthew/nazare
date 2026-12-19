use crate::query::{
    expr::{BinaryOp, Expr},
    logical::{JoinKey, LogicalPlan},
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
    mut pending: Vec<Expr>,
    keys: &mut Vec<JoinKey>,
) -> (LogicalPlan, LogicalPlan, Vec<Expr>) {
    let mut rhs = HashSet::new();
    let _ = right.visit_outputs(&mut |field| {
        rhs.insert(field.id);
        ControlFlow::<()>::Continue(())
    });
    let mut residual = Vec::new();
    pending.reverse();
    while let Some(predicate) = pending.pop() {
        if let Expr::Binary {
            op: BinaryOp::And,
            left: a,
            right: b,
            ..
        } = predicate
        {
            pending.extend([*b, *a]);
            continue;
        }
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
            residual.push(predicate);
        }
    }
    (left, right, residual)
}
