mod aggregate;
mod bind;
mod expr;
mod join;
mod lookup;
mod numeric;
mod order;
mod subquery;

pub use bind::Binder;

#[cfg(test)]
mod test_utils {
    use super::Binder;
    use crate::{
        catalog::Catalog,
        query::{expr::Expr, logical::LogicalPlan},
    };
    use anyhow::Result;
    use sqlparser::{ast::Statement, dialect::GenericDialect, parser::Parser};

    pub(super) fn parse(sql: &str) -> Statement {
        Parser::parse_sql(&GenericDialect, sql).unwrap().remove(0)
    }

    pub(super) fn bind_order_expr(catalog: &Catalog, expr: &str) -> Result<Expr> {
        let statement = parse(&format!("select {expr} as result from orders"));
        let LogicalPlan::Projection {
            mut assignments, ..
        } = Binder::new(catalog).try_bind(&statement)?
        else {
            panic!("expected projection")
        };

        Ok(assignments.pop().unwrap().expr)
    }
}
