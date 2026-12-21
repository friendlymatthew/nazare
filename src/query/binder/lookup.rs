//! Bind filtered equality lookups for EXISTS and grouped left joins.
use super::{
    Binder, aggregate,
    expr::{bind_expr, column_expr},
    join,
};
use crate::{
    DataType, IntegerType,
    query::{
        expr::{BinaryOp, Expr, UnaryOp},
        logical::{
            AggregateFunction, AggregateValue, Assignment, LogicalField, LogicalPlan, SubqueryKind,
        },
    },
    storage::Field,
};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast;
use std::sync::Arc;

struct Lookup {
    probe: Expr,
    key: Expr,
    different: Option<(Expr, Expr)>,
    filters: Vec<Expr>,
}

impl Binder<'_> {
    // Bind against both sides before deciding which columns are visible.
    // Predicates on the right run before matching, never after null extension.
    fn lookup(scope: &LogicalPlan, condition: &ast::Expr, correlated: bool) -> Result<Lookup> {
        let LogicalPlan::InnerJoin { right, .. } = scope else {
            unreachable!()
        };
        let LogicalPlan::Scan { columns, .. } = right.as_ref() else {
            bail!("expected a lookup scan")
        };
        let local = |id| columns.iter().any(|c| c.output.id == id);
        let terms = super::bind::conjuncts(condition);
        let mut filters = vec![];
        let mut equality = None;
        let mut different = None;
        for term in terms {
            // Resolve each side separately. In a self-correlation such as
            // inner_key = outer.inner_key the bare name belongs to the inner scan.
            let predicate = if correlated
                && let ast::Expr::BinaryOp {
                    left,
                    op,
                    right: rhs,
                } = term
            {
                let operand = |e| bind_expr(e, right).or_else(|_| bind_expr(e, scope));
                super::expr::bind_binary(op, operand(left)?, operand(rhs)?)?
            } else if correlated {
                bind_expr(term, right)?
            } else {
                bind_expr(term, scope)?
            };
            ensure!(
                predicate.data_type() == DataType::Boolean,
                "expected boolean lookup predicate"
            );
            let mut inner = true;
            predicate.visit_columns(&mut |id| inner &= local(id));
            if inner {
                filters.push(predicate);
                continue;
            }
            let Expr::Binary {
                left, op, right, ..
            } = predicate
            else {
                bail!("expected key comparison")
            };
            let (Expr::Column { id: a, .. }, Expr::Column { id: b, .. }) = (&*left, &*right) else {
                bail!("expected column comparison")
            };
            ensure!(
                local(*a) != local(*b)
                    && left.data_type() == right.data_type()
                    && matches!(
                        left.data_type(),
                        DataType::Integer {
                            kind: IntegerType::I32 | IntegerType::U32,
                            scale: 0
                        }
                    ),
                "expected matching integer lookup keys"
            );
            let pair = if local(*a) {
                (*left, *right)
            } else {
                (*right, *left)
            };
            match op {
                BinaryOp::Equal if equality.is_none() => equality = Some(pair),
                BinaryOp::NotEqual if different.is_none() && correlated => different = Some(pair),
                _ => bail!("unsupported lookup condition"),
            }
        }
        let (key, probe) = equality.context("missing lookup equality")?;
        Ok(Lookup {
            probe,
            key,
            different,
            filters,
        })
    }

    fn register_lookup(
        &mut self,
        kind: SubqueryKind,
        mut input: Box<LogicalPlan>,
        lookup: Lookup,
    ) -> Result<usize> {
        let LogicalPlan::Scan { columns, .. } = input.as_ref() else {
            unreachable!()
        };
        let mut assignments = vec![];
        for expr in std::iter::once(lookup.key).chain(lookup.different.map(|(e, _)| e)) {
            let Expr::Column { id, .. } = expr else {
                unreachable!()
            };
            let field = columns
                .iter()
                .find(|c| c.output.id == id)
                .context("missing lookup column")?;
            assignments.push(Assignment {
                expr,
                output: LogicalField {
                    id: self.try_allocate_column_id()?,
                    field_ref: field.output.field_ref.clone(),
                },
            });
        }
        if let Some(predicate) = Expr::combine(BinaryOp::And, lookup.filters) {
            input = Box::new(LogicalPlan::Filter { input, predicate });
        }
        let slot = self.inputs.len();
        self.inputs
            .push((kind, LogicalPlan::Projection { input, assignments }));
        Ok(slot)
    }

    pub(super) fn bind_exists(
        &mut self,
        outer: LogicalPlan,
        query: &ast::Query,
        negated: bool,
        single: bool,
        filters: &mut Vec<Expr>,
    ) -> Result<LogicalPlan> {
        let mut query = query.clone();
        let ast::SetExpr::Select(select) = query.body.as_mut() else {
            bail!("expected SELECT")
        };
        let condition = select.selection.take().context("missing correlation")?;
        if let [ast::SelectItem::UnnamedExpr(ast::Expr::Value(_))] = select.projection.as_slice() {
            select.projection = vec![ast::SelectItem::Wildcard(Default::default())];
        }
        let LogicalPlan::Projection { input, .. } = self.try_bind_query(&query)? else {
            bail!("expected an ungrouped EXISTS scan")
        };
        if let LogicalPlan::Scan { qualifier, .. } = input.as_ref() {
            ensure!(
                super::expr::find_table(&outer, qualifier).is_none(),
                "use distinct aliases for correlated tables"
            );
        }
        let mut scope = join::combine(outer, *input, None)?;
        let lookup = Self::lookup(&scope, &condition, true)?;
        let LogicalPlan::InnerJoin {
            left,
            distinct_right,
            columns,
            predicates,
            ..
        } = &mut scope
        else {
            unreachable!()
        };
        // Preserve the fused semi-join for a single positive equality.
        if single
            && !negated
            && lookup.different.is_none()
            && let LogicalPlan::Scan {
                columns: visible, ..
            } = left.as_ref()
        {
            *distinct_right = true;
            columns.truncate(visible.len());
            predicates.extend(lookup.filters);
            predicates.push(Expr::binary(
                lookup.probe,
                BinaryOp::Equal,
                lookup.key,
                DataType::Boolean,
            ));
            return Ok(scope);
        }
        let LogicalPlan::InnerJoin { left, right, .. } = scope else {
            unreachable!()
        };
        let probe = lookup.probe.clone();
        let predicate = if let Some((_, other)) = lookup.different.clone() {
            let slot = self.register_lookup(SubqueryKind::Different, right, lookup)?;
            Expr::binary(
                probe,
                BinaryOp::HasDifferent(slot),
                other,
                DataType::Boolean,
            )
        } else {
            let slot = self.register_lookup(SubqueryKind::Membership, right, lookup)?;
            Expr::Unary {
                op: UnaryOp::InSet(slot),
                expr: Box::new(probe),
                result_type: DataType::Boolean,
            }
        };
        filters.push(if negated {
            Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(predicate),
                result_type: DataType::Boolean,
            }
        } else {
            predicate
        });
        Ok(*left)
    }

    // When each preserved key occurs once, COUNT(right.column) is the
    // frequency of that key after ON filtering, including zero for a miss.
    pub(super) fn left_counts(
        &mut self,
        select: &ast::Select,
        group: &[ast::Expr],
        table: &ast::TableWithJoins,
        join: &ast::Join,
        on: &ast::Expr,
    ) -> Result<LogicalPlan> {
        ensure!(
            !join.global && select.selection.is_none() && select.having.is_none(),
            "unsupported left join filter"
        );
        let left = self.try_bind_source(&table.relation)?;
        let right = self.try_bind_source(&join.relation)?;
        if let LogicalPlan::Scan { qualifier, .. } = &right {
            ensure!(
                super::expr::find_table(&left, qualifier).is_none(),
                "duplicate table qualifier"
            );
        }
        let scope = join::combine(left, right, None)?;
        let lookup = Self::lookup(&scope, on, false)?;
        let probe = &lookup.probe;
        let [key] = group else {
            bail!("expected grouping by one preserved key")
        };
        let key = column_expr(&scope, key)?;
        ensure!(*probe == Expr::from(key), "group by the preserved join key");
        let LogicalPlan::InnerJoin { left, right, .. } = &scope else {
            unreachable!()
        };
        let LogicalPlan::Scan { table, columns, .. } = left.as_ref() else {
            bail!("expected preserved scan")
        };
        let source = columns
            .iter()
            .find(|c| c.output.id == key.id)
            .context("missing preserved key")?;
        ensure!(
            self.catalog
                .table_by_id(*table)
                .context("missing preserved scan")?
                .columns()[source.source_index]
                .unique,
            "preserved key must be unique"
        );
        let slot = self.inputs.len();
        let mut assignments = vec![];
        for item in &select.projection {
            let (value, field_ref) = aggregate::bind_output(item, &scope, &[key.id])?;
            let expr = match value {
                AggregateValue::Key(_) => probe.clone(),
                AggregateValue::Function(AggregateFunction::Count) => {
                    let (call, _) = aggregate::aggregate_call(item).context("expected count")?;
                    let ast::FunctionArguments::List(args) = &call.args else {
                        unreachable!()
                    };
                    // A miss contributes a null-extended row to COUNT(*)
                    // and COUNT(left.column), but not COUNT(right.column).
                    let preserve_empty = match args.args.as_slice() {
                        [ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Wildcard)] => true,
                        [ast::FunctionArg::Unnamed(ast::FunctionArgExpr::Expr(arg))] => {
                            let field = column_expr(&scope, arg)?;
                            !column_expr(right, arg).is_ok_and(|r| r.id == field.id)
                        }
                        _ => bail!("expected a column or wildcard"),
                    };
                    Expr::Unary {
                        op: UnaryOp::Frequency {
                            slot,
                            preserve_empty,
                        },
                        expr: Box::new(probe.clone()),
                        result_type: DataType::integer(IntegerType::U32, 0),
                    }
                }
                _ => bail!("expected a grouped count"),
            };
            let field_ref = Arc::new(Field {
                name: field_ref.name.clone(),
                data_type: expr.data_type(),
            });
            assignments.push(Assignment {
                expr,
                output: LogicalField {
                    id: self.try_allocate_column_id()?,
                    field_ref,
                },
            });
        }
        let LogicalPlan::InnerJoin { left, right, .. } = scope else {
            unreachable!()
        };
        self.register_lookup(SubqueryKind::Frequencies, right, lookup)?;
        Ok(LogicalPlan::Projection {
            input: left,
            assignments,
        })
    }
}
