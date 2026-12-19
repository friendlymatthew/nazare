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
