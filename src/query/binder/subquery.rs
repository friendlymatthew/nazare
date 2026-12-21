use super::{
    Binder,
    aggregate::{bind_output, unnest},
    expr::{bind_binary, bind_expr},
};
use crate::{
    DataType, IntegerType, ScalarValue,
    query::{
        expr::{BinaryOp, Expr, UnaryOp},
        logical::{
            AggregateFunction, AggregateOutput, AggregateValue, Assignment, LogicalField,
            LogicalPlan, SubqueryKind,
        },
    },
};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast;
use std::ops::ControlFlow;

impl Binder<'_> {
    pub(super) fn bind_conjunct(&mut self, term: &ast::Expr, input: &LogicalPlan) -> Result<Expr> {
        let ast::Expr::In {
            expr,
            target: ast::InTarget::Subquery(query),
            negated: false,
            global: false,
        } = term
        else {
            let predicate = bind_expr(term, input)?;
            ensure!(
                predicate.data_type() == DataType::Boolean,
                "WHERE requires boolean terms"
            );
            return Ok(predicate);
        };
        let probe = bind_expr(expr, input)?;
        let inner = self.try_bind_query(query)?;
        let mut types = Vec::new();
        let _ = inner.visit_outputs(&mut |field| {
            types.push(field.field_ref.data_type);
            ControlFlow::<()>::Continue(())
        });
        ensure!(
            types == [probe.data_type()]
                && matches!(
                    probe.data_type(),
                    DataType::Integer {
                        kind: IntegerType::I32 | IntegerType::U32,
                        scale: 0
                    }
                ),
            "IN requires one matching 32-bit integer column"
        );
        let slot = self.inputs.len();
        self.inputs.push((SubqueryKind::Membership, inner));
        Ok(Expr::Unary {
            op: UnaryOp::InSet(slot),
            expr: Box::new(probe),
            result_type: DataType::Boolean,
        })
    }

    pub(super) fn bind_having(
        &mut self,
        mut plan: LogicalPlan,
        condition: &ast::Expr,
    ) -> Result<LogicalPlan> {
        let LogicalPlan::Aggregate {
            input,
            keys,
            outputs,
        } = &mut plan
        else {
            unreachable!()
        };
        let ast::Expr::BinaryOp { left, op, right } = unnest(condition) else {
            bail!("HAVING requires an aggregate comparison")
        };
        let comparison = match op {
            ast::BinaryOperator::Eq => BinaryOp::Equal,
            ast::BinaryOperator::NotEq => BinaryOp::NotEqual,
            ast::BinaryOperator::Gt => BinaryOp::GreaterThan,
            ast::BinaryOperator::GtEq => BinaryOp::GreaterThanOrEqual,
            ast::BinaryOperator::Lt => BinaryOp::LessThan,
            ast::BinaryOperator::LtEq => BinaryOp::LessThanOrEqual,
            _ => bail!("expected HAVING comparison"),
        };
        let item = ast::SelectItem::UnnamedExpr(unnest(left).clone());
        let (value, field_ref) = bind_output(&item, input, keys)?;
        let AggregateValue::Function(function) = &value else {
            bail!("expected aggregate in HAVING")
        };
        let visible = outputs.len();
        let index = outputs
            .iter()
            .position(|o| matches!(&o.value, AggregateValue::Function(f) if f == function));
        let lhs = if let Some(i) = index {
            Expr::from(&outputs[i].field)
        } else {
            let field = LogicalField {
                id: self.try_allocate_column_id()?,
                field_ref,
            };
            let expr = Expr::from(&field);
            outputs.push(AggregateOutput { field, value });
            expr
        };
        let predicate = match unnest(right) {
            ast::Expr::Subquery(q) => self.bind_scalar_comparison(lhs, comparison, q)?,
            other => {
                let rhs = bind_expr(other, input)?;
                ensure!(
                    matches!(rhs, Expr::Literal(_)),
                    "expected HAVING literal or scalar subquery"
                );
                bind_binary(op, lhs, rhs)?
            }
        };
        // A HAVING-only state survives until filtering but is not a SQL output.
        let mut assignments = Vec::new();
        if index.is_none() {
            for out in &outputs[..visible] {
                assignments.push(Assignment {
                    expr: Expr::from(&out.field),
                    output: LogicalField {
                        id: self.try_allocate_column_id()?,
                        field_ref: out.field.field_ref.clone(),
                    },
                });
            }
        }
        let filtered = LogicalPlan::Filter {
            input: Box::new(plan),
            predicate,
        };
        Ok(if assignments.is_empty() {
            filtered
        } else {
            LogicalPlan::Projection {
                input: Box::new(filtered),
                assignments,
            }
        })
    }

    fn bind_scalar_comparison(
        &mut self,
        lhs: Expr,
        op: BinaryOp,
        query: &ast::Query,
    ) -> Result<Expr> {
        let mut query = query.clone();
        let ast::SetExpr::Select(select) = query.body.as_mut() else {
            bail!("expected scalar SELECT")
        };
        let [item] = select.projection.as_mut_slice() else {
            bail!("expected one scalar aggregate")
        };
        let expr = match item {
            ast::SelectItem::ExprWithAlias { expr, .. } | ast::SelectItem::UnnamedExpr(expr) => {
                expr
            }
            _ => bail!("expected scalar aggregate"),
        };
        // Move a constant multiplier to the comparison, keeping SUM in its
        // original decimal units and widening only the final comparison.
        let mut right_factor = 1;
        let mut digits = 0;
        if let ast::Expr::BinaryOp {
            left,
            op: ast::BinaryOperator::Multiply,
            right,
        } = unnest(expr)
        {
            let (call, literal) = if matches!(unnest(left), ast::Expr::Function(_)) {
                (left, right)
            } else {
                (right, left)
            };
            let ast::Expr::Value(v) = unnest(literal) else {
                bail!("expected scalar multiplier")
            };
            let ast::Value::Number(n, false) = &v.value else {
                bail!("expected numeric multiplier")
            };
            let ScalarValue::U64 { units, scale } = super::numeric::bind_number(n)? else {
                bail!("expected positive decimal")
            };
            right_factor = u32::try_from(units)?;
            digits = u32::from(scale);
            *expr = unnest(call).clone();
        }
        let inner = self.try_bind_query(&query)?;
        let LogicalPlan::Aggregate { keys, outputs, .. } = &inner else {
            bail!("expected a global aggregate")
        };
        ensure!(
            keys.is_empty()
                && matches!(
                    outputs[0].value,
                    AggregateValue::Function(AggregateFunction::Sum(_))
                )
                && outputs[0].field.field_ref.data_type == lhs.data_type(),
            "scalar comparison requires a matching global SUM"
        );
        let left_factor = 10u32
            .checked_pow(digits)
            .context("scalar multiplier scale too large")?;
        let slot = self.inputs.len();
        self.inputs.push((SubqueryKind::Scalar, inner));
        Ok(Expr::Unary {
            op: UnaryOp::CompareScalar {
                slot,
                op,
                left_factor,
                right_factor,
            },
            expr: Box::new(lhs),
            result_type: DataType::Boolean,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::Catalog,
        gpu::GpuContext,
        query::binder::test_utils::parse,
        storage::{Column, Field, Table},
    };

    #[test]
    fn rejects_invalid_subquery_shapes() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "k".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "t",
            Table::new([Column::upload_fixed(&gpu, field, &[1i32])?])?,
        )?;
        for sql in [
            "select k from t where k in (select k,k from t)",
            "select k from t where k not in (select k from t)",
            "select k from t where k in (select sum(k) from t)",
            "select k from t group by k having sum(k) > (select k from t)",
            "select k from t group by k having sum(k) > (select sum(k) from t group by k)",
            "select k from t group by k having sum(k) > (select sum(k)*0.0000000001 from t)",
        ] {
            assert!(
                Binder::new(&catalog).try_bind(&parse(sql)).is_err(),
                "{sql}"
            );
        }
        Ok(())
    }
}
