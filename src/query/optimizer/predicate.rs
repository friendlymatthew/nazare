use crate::query::expr::{BinaryOp, Expr};

/// Expose join keys and filters shared by every alternative without
/// distributing AND over OR, which can multiply the number of terms.
pub(super) fn conjuncts(predicate: Expr) -> Vec<Expr> {
    let mut result = Vec::new();
    for term in split(predicate, BinaryOp::And) {
        if matches!(
            term,
            Expr::Binary {
                op: BinaryOp::Or,
                ..
            }
        ) {
            factor(term, &mut result);
        } else {
            result.push(term);
        }
    }
    result
}

fn split(expr: Expr, op: BinaryOp) -> Vec<Expr> {
    let mut terms = Vec::new();
    let mut pending = vec![expr];
    while let Some(term) = pending.pop() {
        match term {
            Expr::Binary {
                left,
                op: current,
                right,
                ..
            } if current == op => {
                pending.extend([*right, *left]);
            }
            _ => terms.push(term),
        }
    }
    terms
}

/// Each branch must constrain the input. Dropping the other conjuncts
/// gives a necessary condition only, so keep the original join predicate.
pub(super) fn implied_filter(
    expr: &Expr,
    local: impl Fn(crate::query::logical::ColumnId) -> bool,
) -> Option<Expr> {
    if !matches!(
        expr,
        Expr::Binary {
            op: BinaryOp::Or,
            ..
        }
    ) {
        return None;
    }
    let mut alternatives = Vec::new();
    for branch in split(expr.clone(), BinaryOp::Or) {
        let terms = split(branch, BinaryOp::And)
            .into_iter()
            .filter(|term| {
                let mut here = false;
                let mut elsewhere = false;
                term.visit_columns(&mut |id| {
                    if local(id) {
                        here = true
                    } else {
                        elsewhere = true
                    }
                });
                here && !elsewhere
            })
            .collect();
        alternatives.push(Expr::combine(BinaryOp::And, terms)?);
    }
    Expr::combine(BinaryOp::Or, alternatives)
}

fn factor(expr: Expr, result: &mut Vec<Expr>) {
    let branches: Vec<_> = split(expr, BinaryOp::Or)
        .into_iter()
        .map(|branch| split(branch, BinaryOp::And))
        .collect();
    let start = result.len();
    for term in &branches[0] {
        if !result[start..].contains(term) && branches[1..].iter().all(|b| b.contains(term)) {
            result.push(term.clone());
        }
    }
    let common = &result[start..];
    let mut remaining = Vec::new();
    for mut branch in branches {
        branch.retain(|term| !common.contains(term));
        let Some(rest) = Expr::combine(BinaryOp::And, branch) else {
            // A OR (A AND B) is A.
            return;
        };
        remaining.push(rest);
    }
    result.extend(Expr::combine(BinaryOp::Or, remaining));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataType, query::logical::ColumnId};

    fn column(id: u32) -> Expr {
        Expr::Column {
            id: ColumnId::test(id),
            data_type: DataType::Boolean,
        }
    }

    fn and(a: Expr, b: Expr) -> Expr {
        Expr::binary(a, BinaryOp::And, b, DataType::Boolean)
    }

    fn or(a: Expr, b: Expr) -> Expr {
        Expr::binary(a, BinaryOp::Or, b, DataType::Boolean)
    }

    #[test]
    fn local_filter_requires_a_term_in_every_alternative() {
        let local = |id| id == ColumnId::test(1) || id == ColumnId::test(2);
        let pairs = or(and(column(1), column(3)), and(column(4), column(2)));
        assert_eq!(
            implied_filter(&pairs, local),
            Some(or(column(1), column(2)))
        );
        assert_eq!(
            implied_filter(&pairs, |id| !local(id)),
            Some(or(column(3), column(4)))
        );
        assert_eq!(implied_filter(&or(pairs, column(5)), local), None);
    }

    #[test]
    fn factors_only_terms_shared_by_every_branch() {
        let first = and(column(1), and(column(2), column(3)));
        let second = and(column(4), and(column(2), column(1)));
        let third = and(column(1), column(5));
        assert_eq!(
            conjuncts(or(or(first, second), third)),
            [
                column(1),
                or(
                    and(column(2), column(3)),
                    or(and(column(4), column(2)), column(5))
                )
            ]
        );
    }

    #[test]
    fn an_empty_remainder_absorbs_other_branches() {
        let predicate = or(and(column(2), column(1)), and(column(1), column(1)));
        assert_eq!(conjuncts(and(column(0), predicate)), [column(0), column(1)]);
    }
}
