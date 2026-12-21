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
            negated,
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
        // SubqueryLayout rejects nullable keys and row planning rejects
        // nullable probes. Only then is complementing membership valid.
        let member = Expr::Unary {
            op: UnaryOp::InSet(slot),
            expr: Box::new(probe),
            result_type: DataType::Boolean,
        };
        Ok(if *negated {
            Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(member),
                result_type: DataType::Boolean,
            }
        } else {
            member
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

    // A missing group yields NULL, so an inner join is equivalent only for
    // a positive WHERE conjunct. Keep the lookup columns out of SELECT *.
    pub(super) fn bind_group_filter(
        &mut self,
        outer: LogicalPlan,
        lhs: Expr,
        op: &ast::BinaryOperator,
        query: &ast::Query,
    ) -> Result<LogicalPlan> {
        let mut query = query.clone();
        let ast::SetExpr::Select(select) = query.body.as_mut() else {
            bail!("expected scalar SELECT")
        };
        let selection = select
            .selection
            .take()
            .context("expected a correlated predicate")?;
        let [ast::SelectItem::UnnamedExpr(expr)] = select.projection.as_mut_slice() else {
            bail!("expected one grouped measure")
        };
        let (multiplier, divisor) = extract_multiplier(expr)?;
        let LogicalPlan::Aggregate {
            mut input,
            mut keys,
            mut outputs,
        } = self.try_bind_query(&query)?
        else {
            bail!("expected aggregate")
        };
        ensure!(
            keys.is_empty()
                && matches!(
                    input.as_ref(),
                    LogicalPlan::Scan { .. } | LogicalPlan::InnerJoin { .. }
                ),
            "expected a global aggregate over a scan or join"
        );
        let DataType::Integer { kind, scale } = lhs.data_type() else {
            bail!("expected integer comparison")
        };
        ensure!(
            matches!(kind, IntegerType::I32 | IntegerType::U32),
            "expected a word operand"
        );
        let comparison = match (op, &outputs[0].value) {
            (ast::BinaryOperator::Eq, AggregateValue::Function(AggregateFunction::Min(arg)))
                if arg.data_type() == lhs.data_type() && multiplier == divisor =>
            {
                BinaryOp::Equal
            }
            (ast::BinaryOperator::Lt, AggregateValue::Function(AggregateFunction::Avg(arg)))
                if arg.data_type() == lhs.data_type() =>
            {
                BinaryOp::BelowAverage {
                    multiplier,
                    divisor,
                }
            }
            (ast::BinaryOperator::Gt, AggregateValue::Function(AggregateFunction::Sum(arg))) => {
                let DataType::Integer {
                    kind: rhs,
                    scale: digits,
                } = arg.data_type()
                else {
                    bail!("expected an integer sum")
                };
                ensure!(kind == rhs, "incompatible SUM operands");
                let rescale = |n: u32, extra: u8| {
                    10u32
                        .checked_pow(extra.into())
                        .and_then(|m| n.checked_mul(m))
                        .context("SUM scale overflow")
                };
                BinaryOp::AboveSum {
                    multiplier: rescale(multiplier, scale.saturating_sub(digits))?,
                    divisor: rescale(divisor, digits.saturating_sub(scale))?,
                }
            }
            _ => bail!("unsupported grouped comparison"),
        };
        let mut conditions = vec![Expr::binary(
            lhs,
            comparison,
            Expr::from(&outputs[0].field),
            DataType::Boolean,
        )];
        let terms = super::bind::conjuncts(&selection);
        let mut local_filters = Vec::new();
        for term in terms {
            if let Ok(predicate) = bind_expr(term, &input) {
                ensure!(
                    predicate.data_type() == DataType::Boolean,
                    "expected boolean filter"
                );
                local_filters.push(predicate);
                continue;
            }
            let ast::Expr::BinaryOp {
                left,
                op: ast::BinaryOperator::Eq,
                right,
            } = term
            else {
                bail!("expected correlation equality")
            };
            let local = |e: &ast::Expr| super::expr::column_expr(&input, e);
            let (key, remote) = match (local(left), local(right)) {
                (Ok(key), Err(_)) => (key, right),
                (Err(_), Ok(key)) => (key, left),
                _ => bail!("expected one local and one outer key"),
            };
            // A local qualifier shadows the outer one even if the column
            // is absent. An ambiguous local name must not fall back either.
            match remote.as_ref() {
                ast::Expr::CompoundIdentifier(parts) if parts.len() == 2 => {
                    ensure!(
                        super::expr::find_table(&input, &parts[0].value).is_none(),
                        "unknown local correlation column"
                    );
                }
                ast::Expr::Identifier(name) => {
                    let found = input.visit_outputs(&mut |f| {
                        if f.field_ref.name == name.value {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    });
                    ensure!(found.is_continue(), "ambiguous local correlation column");
                }
                _ => bail!("expected an outer column"),
            }
            let probe = super::expr::column_expr(&outer, remote)?;
            keys.push(key.id);
            let field = LogicalField {
                id: self.try_allocate_column_id()?,
                field_ref: key.field_ref.clone(),
            };
            conditions.push(bind_binary(
                &ast::BinaryOperator::Eq,
                Expr::from(probe),
                Expr::from(&field),
            )?);
            outputs.push(AggregateOutput {
                field,
                value: AggregateValue::Key(key.id),
            });
        }
        ensure!(!keys.is_empty(), "missing correlation key");
        if let Some(predicate) = Expr::combine(BinaryOp::And, local_filters) {
            if let LogicalPlan::InnerJoin { predicates, .. } = input.as_mut() {
                predicates.push(predicate);
            } else {
                input = Box::new(LogicalPlan::Filter { input, predicate });
            }
        }
        let hidden = outputs.len();
        let groups = LogicalPlan::Aggregate {
            input,
            keys,
            outputs,
        };
        let mut joined = super::join::combine(outer, groups, None)?;
        let LogicalPlan::InnerJoin {
            columns,
            predicates,
            ..
        } = &mut joined
        else {
            unreachable!()
        };
        columns.truncate(columns.len() - hidden);
        predicates.extend(conditions);
        Ok(joined)
    }

    pub(super) fn above_average(&mut self, lhs: Expr, query: &ast::Query) -> Result<Expr> {
        let inner = self.try_bind_query(query)?;
        let LogicalPlan::Aggregate { keys, outputs, .. } = &inner else {
            bail!("expected scalar average")
        };
        ensure!(
            keys.is_empty()
                && outputs.len() == 1
                && matches!(&outputs[0].value,AggregateValue::Function(AggregateFunction::Avg(arg)) if arg.data_type() == lhs.data_type() && lhs.data_type().fixed_width_bytes() == Some(4)),
            "expected matching scalar average"
        );
        let slot = self.inputs.len();
        self.inputs.push((SubqueryKind::Average, inner));
        Ok(Expr::Unary {
            op: UnaryOp::AboveAverage(slot),
            expr: Box::new(lhs),
            result_type: DataType::Boolean,
        })
    }

    pub(super) fn bind_scalar_comparison(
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
        let (right_factor, left_factor) = extract_multiplier(expr)?;
        let inner = self.try_bind_query(&query)?;
        let LogicalPlan::Aggregate { keys, outputs, .. } = &inner else {
            bail!("expected a global aggregate")
        };
        ensure!(
            keys.is_empty()
                && matches!(
                    outputs[0].value,
                    AggregateValue::Function(AggregateFunction::Sum(_) | AggregateFunction::Max(_))
                )
                && lhs.data_type().fixed_width_bytes() == Some(8)
                && outputs[0].field.field_ref.data_type == lhs.data_type(),
            "scalar comparison requires a matching wide SUM or MAX"
        );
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

fn extract_multiplier(expr: &mut ast::Expr) -> Result<(u32, u32)> {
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
    let left_factor = 10u32
        .checked_pow(digits)
        .context("scalar multiplier scale too large")?;
    Ok((right_factor, left_factor))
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
            "select k from t where k = (select min(a.k) from t a, t b where a.k = k)",
            "select k from t where k in (select k,k from t)",
            "select k from t where k not in (select k,k from t)",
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
