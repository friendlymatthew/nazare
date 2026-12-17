use super::plan::ExprId;
use crate::query::expr::Expr;

/// expressions registered together are evaluated in the same row scope
#[derive(Default)]
pub(super) struct ExprPlanner<'a> {
    expressions: Vec<&'a Expr>,
}

impl<'a> ExprPlanner<'a> {
    pub(super) fn register(&mut self, expr: &'a Expr) -> ExprId {
        if let Some(index) = self
            .expressions
            .iter()
            .position(|&existing| existing == expr)
        {
            return ExprId(index);
        }

        let id = ExprId(self.expressions.len());
        self.expressions.push(expr);
        id
    }

    pub(super) fn finish(self) -> Vec<&'a Expr> {
        self.expressions
    }
}
