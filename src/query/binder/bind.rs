use std::{ops::ControlFlow, sync::Arc};

use super::{aggregate, expr::bind_expr, order};
use crate::{
    DataType,
    catalog::Catalog,
    query::{
        expr::Expr,
        logical::{AggregateOutput, Assignment, ColumnId, LogicalField, LogicalPlan, ScanColumn},
    },
    storage::Field,
};
use anyhow::{Context, Result, bail, ensure};
use sqlparser::ast::{self, Statement};

pub(super) fn split_selection<'a>(
    expr: &'a ast::Expr,
    terms: &mut Vec<&'a ast::Expr>,
    exists: &mut Option<&'a ast::Query>,
) -> Result<()> {
    match expr {
        ast::Expr::Nested(inner) => split_selection(inner, terms, exists)?,
        ast::Expr::BinaryOp {
            left,
            op: ast::BinaryOperator::And,
            right,
        } => {
            split_selection(left, terms, exists)?;
            split_selection(right, terms, exists)?;
        }
        ast::Expr::Exists {
            subquery,
            negated: false,
        } => {
            ensure!(
                exists.replace(subquery).is_none(),
                "multiple EXISTS predicates are unsupported"
            );
        }
        _ => terms.push(expr),
    }
    Ok(())
}

#[derive(Debug)]
pub struct Binder<'a> {
    catalog: &'a Catalog,
    next_column_id: u32,
    ctes: Vec<(String, usize)>,
    pub(super) inputs: Vec<(crate::query::logical::SubqueryKind, LogicalPlan)>,
}

impl<'a> Binder<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            next_column_id: 0,
            ctes: Vec::new(),
            inputs: Vec::new(),
        }
    }

    pub fn try_bind(mut self, statement: &ast::Statement) -> Result<LogicalPlan> {
        match statement {
            Statement::Query(q) => {
                let body = self.try_bind_query(q)?;
                Ok(if self.inputs.is_empty() {
                    body
                } else {
                    LogicalPlan::WithInputs {
                        inputs: self.inputs,
                        body: Box::new(body),
                    }
                })
            }
            _ => bail!("unsupported statement"),
        }
    }

    pub(super) fn try_bind_query(&mut self, query: &ast::Query) -> Result<LogicalPlan> {
        let start = self.ctes.len();
        if let Some(with) = &query.with {
            ensure!(!with.recursive, "recursive CTEs are unsupported");
            for cte in &with.cte_tables {
                ensure!(
                    cte.alias.columns.is_empty()
                        && cte.from.is_none()
                        && cte.materialized.is_none(),
                    "unsupported CTE modifier"
                );
                let name = &cte.alias.name.value;
                ensure!(
                    !self.ctes[start..].iter().any(|(n, _)| n == name),
                    "duplicate CTE {name}"
                );
                let producer = self.try_bind_query(&cte.query)?;
                self.ctes.push((name.clone(), self.inputs.len()));
                self.inputs
                    .push((crate::query::logical::SubqueryKind::Relation, producer));
            }
        }
        let result = self.bind_query_body(query);
        self.ctes.truncate(start);
        result
    }

    fn bind_query_body(&mut self, query: &ast::Query) -> Result<LogicalPlan> {
        ensure!(query.fetch.is_none(), "fetch is not supported");
        ensure!(
            query.locks.is_empty()
                && query.for_clause.is_none()
                && query.settings.is_none()
                && query.format_clause.is_none()
                && query.pipe_operators.is_empty(),
            "unsupported query modifier"
        );
        let ast::SetExpr::Select(select) = query.body.as_ref() else {
            bail!("expected a simple select query")
        };

        let limit = match &query.limit_clause {
            None => None,
            Some(ast::LimitClause::LimitOffset {
                limit: Some(ast::Expr::Value(v)),
                offset: None,
                limit_by,
            }) if limit_by.is_empty() => {
                let ast::Value::Number(n, false) = &v.value else {
                    bail!("expected integer limit")
                };
                Some(
                    n.parse::<u32>()
                        .context("expected nonnegative 32-bit limit")?,
                )
            }
            _ => bail!("unsupported limit or offset"),
        };
        let mut input = self.try_bind_select(select)?;
        if let Some(order) = &query.order_by {
            input = LogicalPlan::OrderBy {
                keys: order::bind_keys(order, &input)?,
                input: Box::new(input),
            };
        }
        if let Some(count) = limit {
            input = LogicalPlan::Limit {
                input: Box::new(input),
                count,
            };
        }
        Ok(input)
    }

    fn try_bind_select(&mut self, select: &ast::Select) -> Result<LogicalPlan> {
        ensure!(select.distinct.is_none(), "distinct is not supported");

        let group = match &select.group_by {
            ast::GroupByExpr::Expressions(keys, modifiers) if modifiers.is_empty() => keys,
            _ => bail!("unsupported group by clause"),
        };

        ensure!(
            select.having.is_none() || !group.is_empty(),
            "ungrouped HAVING is not supported"
        );
        ensure!(
            select.flavor == ast::SelectFlavor::Standard
                && !select.projection.is_empty()
                && select.top.is_none()
                && select.into.is_none()
                && select.exclude.is_none()
                && select.optimizer_hints.is_empty()
                && select.select_modifiers.is_none()
                && select.value_table_mode.is_none()
                && select.lateral_views.is_empty()
                && select.prewhere.is_none()
                && select.connect_by.is_empty()
                && select.cluster_by.is_empty()
                && select.distribute_by.is_empty()
                && select.sort_by.is_empty()
                && select.named_window.is_empty()
                && select.qualify.is_none(),
            "unsupported select clause"
        );

        let plan = self.try_bind_from(&select.from, select.selection.as_ref())?;

        if !group.is_empty() || aggregate::has_aggregate(&select.projection) {
            let aggregate =
                self.try_bind_aggregate(plan, group, &select.projection, select.having.is_none())?;
            return match &select.having {
                Some(condition) => self.bind_having(aggregate, condition),
                None => Ok(aggregate),
            };
        }

        self.try_bind_projection(plan, &select.projection)
    }

    fn try_bind_aggregate(
        &mut self,
        input: LogicalPlan,
        group: &[ast::Expr],
        items: &[ast::SelectItem],
        allow_distinct: bool,
    ) -> Result<LogicalPlan> {
        let fields = aggregate::bind_keys(group, &input, items)?;
        let mut keys: Vec<_> = fields.iter().map(|f| f.id).collect();
        let mut outputs = Vec::with_capacity(items.len());

        use crate::query::logical::{AggregateFunction, AggregateValue};
        let mut distinct = None;
        for item in items {
            let (value, field_ref) =
                if let Some((arg, field)) = aggregate::distinct_count(item, &input)? {
                    ensure!(
                        allow_distinct && !keys.is_empty() && distinct.is_none(),
                        "expected one grouped COUNT DISTINCT without HAVING"
                    );
                    distinct = Some(arg);
                    (AggregateValue::Function(AggregateFunction::Count), field)
                } else {
                    aggregate::bind_output(item, &input, &keys)?
                };
            let field = LogicalField {
                id: self.try_allocate_column_id()?,
                field_ref,
            };

            outputs.push(AggregateOutput { field, value });
        }

        let input = if let Some(arg) = distinct {
            ensure!(
                outputs
                    .iter()
                    .filter(|out| !matches!(out.value, AggregateValue::Key(_)))
                    .count()
                    == 1,
                "cannot mix distinct and other aggregates"
            );
            // The inner grouping discards repeated arguments. Carry only
            // the original group columns forward with fresh output IDs.
            let mut tuple = std::mem::take(&mut keys);
            if !tuple.contains(&arg) {
                tuple.push(arg);
            }
            let mut groups = Vec::with_capacity(fields.len());
            for field in fields {
                let old = field.id;
                let id = self.try_allocate_column_id()?;
                keys.push(id);
                groups.push(AggregateOutput {
                    field: LogicalField {
                        id,
                        field_ref: field.field_ref.clone(),
                    },
                    value: AggregateValue::Key(old),
                });
                for out in &mut outputs {
                    if matches!(out.value, AggregateValue::Key(id) if id == old) {
                        out.value = AggregateValue::Key(id);
                    }
                }
            }
            LogicalPlan::Aggregate {
                keys: tuple,
                outputs: groups,
                input: Box::new(input),
            }
        } else {
            input
        };
        Ok(LogicalPlan::Aggregate {
            keys,
            input: Box::new(input),
            outputs,
        })
    }

    fn try_bind_from(
        &mut self,
        from: &[ast::TableWithJoins],
        selection: Option<&ast::Expr>,
    ) -> Result<LogicalPlan> {
        use ast::{JoinConstraint::On, JoinOperator};
        let mut names = std::collections::HashSet::new();
        let mut source = |table: &ast::TableFactor| -> Result<_> {
            let input = self.try_bind_source(table)?;
            if let LogicalPlan::Scan { qualifier, .. } | LogicalPlan::Cte { qualifier, .. } = &input
            {
                ensure!(
                    names.insert(qualifier.clone()),
                    "duplicate table name {qualifier}"
                );
            }
            Ok(input)
        };
        let mut plan = None;
        for table in from {
            // Explicit JOIN binds more tightly than a comma. Its ON clause
            // can only see the operands of this TableWithJoins.
            let mut tree = source(&table.relation)?;
            for join in &table.joins {
                ensure!(!join.global, "global joins are unsupported");
                let (JoinOperator::Inner(On(expr)) | JoinOperator::Join(On(expr))) =
                    &join.join_operator
                else {
                    bail!("expected inner join with ON")
                };
                tree = super::join::combine(tree, source(&join.relation)?, Some(expr))?;
            }
            plan = Some(match plan {
                None => tree,
                Some(left) => super::join::combine(left, tree, None)?,
            });
        }
        let mut plan = plan.context("expected a table")?;
        if let Some(expr) = selection {
            // Only positive, conjunctive EXISTS can filter outer rows directly.
            let mut terms = Vec::new();
            let mut exists = None;
            split_selection(expr, &mut terms, &mut exists)?;
            if let Some(subquery) = exists {
                let mut filters = Vec::new();
                for term in terms {
                    let predicate = bind_expr(term, &plan)?;
                    ensure!(
                        predicate.data_type() == DataType::Boolean,
                        "where requires a boolean predicate"
                    );
                    filters.push(predicate);
                }
                return self.bind_exists(plan, subquery, filters);
            }
            let mut filters = Vec::new();
            for term in terms {
                if let ast::Expr::BinaryOp { left, op, right } = term
                    && let ast::Expr::Subquery(query) = super::aggregate::unnest(right)
                {
                    let lhs = bind_expr(left, &plan)?;
                    match op {
                        ast::BinaryOperator::Eq
                            if lhs.data_type().fixed_width_bytes() == Some(4) =>
                        {
                            plan = self.bind_group_filter(plan, lhs, op, query)?
                        }
                        ast::BinaryOperator::Lt | ast::BinaryOperator::Gt => {
                            plan = self.bind_group_filter(plan, lhs, op, query)?
                        }
                        ast::BinaryOperator::Eq => filters.push(self.bind_scalar_comparison(
                            lhs,
                            crate::query::expr::BinaryOp::Equal,
                            query,
                        )?),
                        _ => bail!("unsupported scalar comparison"),
                    }
                } else {
                    filters.push(self.bind_conjunct(term, &plan)?);
                }
            }
            let Some(predicate) = Expr::combine(crate::query::expr::BinaryOp::And, filters) else {
                return Ok(plan);
            };
            if let LogicalPlan::InnerJoin { predicates, .. } = &mut plan {
                predicates.push(predicate);
            } else {
                plan = LogicalPlan::Filter {
                    input: Box::new(plan),
                    predicate,
                };
            }
        }
        Ok(plan)
    }

    fn bind_exists(
        &mut self,
        outer: LogicalPlan,
        query: &ast::Query,
        mut filters: Vec<Expr>,
    ) -> Result<LogicalPlan> {
        let LogicalPlan::Scan {
            qualifier, columns, ..
        } = &outer
        else {
            bail!("EXISTS requires a single outer table");
        };
        let outer_len = columns.len();
        // Bind the inner SELECT through the ordinary clause checks. Its WHERE
        // alone may reference both scopes. EXISTS discards the projected values.
        let mut query = query.clone();
        let ast::SetExpr::Select(select) = query.body.as_mut() else {
            bail!("expected SELECT in EXISTS");
        };
        let condition = select
            .selection
            .take()
            .context("EXISTS requires a correlation")?;
        if let [ast::SelectItem::UnnamedExpr(ast::Expr::Value(_))] = select.projection.as_slice() {
            select.projection = vec![ast::SelectItem::Wildcard(Default::default())];
        }
        let LogicalPlan::Projection { input, .. } = self.try_bind_query(&query)? else {
            bail!("EXISTS requires an ungrouped SELECT without ordering or limit");
        };
        let LogicalPlan::Scan {
            qualifier: inner, ..
        } = &*input
        else {
            bail!("EXISTS requires a single inner table");
        };
        ensure!(
            inner != qualifier,
            "use distinct aliases for correlated tables"
        );
        let mut join = super::join::combine(outer, *input, Some(&condition))?;
        if let LogicalPlan::InnerJoin {
            distinct_right,
            columns,
            predicates,
            ..
        } = &mut join
        {
            *distinct_right = true;
            columns.truncate(outer_len);
            predicates.append(&mut filters);
        }
        Ok(join)
    }

    fn try_bind_source(&mut self, source: &ast::TableFactor) -> Result<LogicalPlan> {
        if let ast::TableFactor::Derived {
            lateral: false,
            subquery,
            alias,
            sample: None,
        } = source
        {
            ensure!(
                alias.as_ref().is_none_or(|a| a.columns.is_empty()),
                "derived column lists are unsupported"
            );
            return self.try_bind_query(subquery);
        }

        let ast::TableFactor::Table {
            name,
            alias,
            args: None,
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            json_path: None,
            sample: None,
            index_directives,
            inheritance: None,
        } = source
        else {
            bail!("unsupported table source")
        };

        ensure!(
            with_hints.is_empty() && partitions.is_empty() && index_directives.is_empty(),
            "unsupported table modifier"
        );
        let [part] = name.0.as_slice() else {
            bail!("qualified table names are not supported")
        };

        let ident = part.as_ident().context("expected table name")?;

        ensure!(
            alias.as_ref().is_none_or(|a| a.columns.is_empty()),
            "table column aliases are unsupported"
        );
        if let Some(&(_, slot)) = self.ctes.iter().rev().find(|(n, _)| n == &ident.value) {
            let mut fields = Vec::new();
            let _ = self.inputs[slot].1.visit_outputs(&mut |field| {
                fields.push(field.field_ref.clone());
                ControlFlow::<()>::Continue(())
            });
            let columns = fields
                .into_iter()
                .enumerate()
                .map(|(source_index, field_ref)| {
                    Ok(ScanColumn {
                        source_index,
                        output: LogicalField {
                            id: self.try_allocate_column_id()?,
                            field_ref,
                        },
                    })
                })
                .collect::<Result<_>>()?;
            return Ok(LogicalPlan::Cte {
                slot,
                qualifier: alias
                    .as_ref()
                    .map_or(&ident.value, |a| &a.name.value)
                    .clone(),
                columns,
            });
        }
        self.try_bind_scan(
            &ident.value,
            alias.as_ref().map_or(&ident.value, |a| &a.name.value),
        )
    }

    fn try_bind_scan(&mut self, name: &str, qualifier: &str) -> Result<LogicalPlan> {
        let table_id = self
            .catalog
            .resolve(name)
            .with_context(|| format!("unknown table {name}"))?;

        let table = self
            .catalog
            .table_by_id(table_id)
            .context("missing table")?;

        let columns = table
            .fields()
            .enumerate()
            .map(|(source_index, field)| {
                Ok(ScanColumn {
                    output: LogicalField {
                        id: self.try_allocate_column_id()?,
                        field_ref: Arc::clone(field),
                    },
                    source_index,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(LogicalPlan::Scan {
            table: table_id,
            qualifier: qualifier.to_owned(),
            columns,
        })
    }

    fn try_bind_projection(
        &mut self,
        input: LogicalPlan,
        projection: &[ast::SelectItem],
    ) -> Result<LogicalPlan> {
        let mut assignments = Vec::with_capacity(projection.len());

        for item in projection {
            let (expr, field_ref) = match item {
                ast::SelectItem::UnnamedExpr(
                    expr @ (ast::Expr::Identifier(_) | ast::Expr::CompoundIdentifier(_)),
                ) => {
                    // todo: this could probably be optimized rather than linearly searching
                    // for each col
                    let field = super::expr::column_expr(&input, expr)?;

                    (Expr::from(field), Arc::clone(&field.field_ref))
                }
                ast::SelectItem::ExprWithAlias { expr, alias } => {
                    let expr = bind_expr(expr, &input)?;

                    let field = Field {
                        name: alias.value.clone(),
                        data_type: expr.data_type(),
                    };

                    (expr, Arc::new(field))
                }
                ast::SelectItem::Wildcard(options) => {
                    ensure!(
                        options == &ast::WildcardAdditionalOptions::default(),
                        "unsupported wildcard modifiers: {options}"
                    );

                    let result = input.visit_outputs(&mut |field| {
                        let id = match self.try_allocate_column_id() {
                            Ok(id) => id,
                            Err(err) => return ControlFlow::Break(err),
                        };

                        assignments.push(Assignment {
                            output: LogicalField {
                                id,
                                field_ref: Arc::clone(&field.field_ref),
                            },
                            expr: Expr::from(field),
                        });

                        ControlFlow::Continue(())
                    });

                    if let ControlFlow::Break(err) = result {
                        return Err(err);
                    }

                    continue;
                }
                _ => bail!("unsupported projection: {item}"),
            };

            assignments.push(Assignment {
                output: LogicalField {
                    id: self.try_allocate_column_id()?,
                    field_ref,
                },
                expr,
            })
        }

        Ok(LogicalPlan::Projection {
            input: Box::new(input),
            assignments,
        })
    }

    pub(super) fn try_allocate_column_id(&mut self) -> Result<ColumnId> {
        let id = ColumnId(self.next_column_id);

        self.next_column_id = self
            .next_column_id
            .checked_add(1)
            .context("column id space exhausted")?;

        Ok(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        IntegerType, ScalarValue,
        gpu::GpuContext,
        query::{binder::test_utils::parse, expr::BinaryOp},
        storage::{Column, Table},
    };

    #[test]
    fn unsupported_clauses_fail_before_table_lookup() {
        let catalog = Catalog::default();

        for sql in [
            "select distinct x from t",
            "select x from t having true",
            "select x from t limit 1 offset 1",
            "select x from t tablesample bernoulli (10)",
        ] {
            let error = Binder::new(&catalog).try_bind(&parse(sql)).unwrap_err();
            assert!(error.to_string().contains("supported"), "{sql}: {error}");
        }
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn binds_filter_before_projection_and_preserves_input_ids() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let price = Field {
            name: "price".into(),
            data_type: DataType::integer(IntegerType::I32, 2),
        };

        catalog.register(
            "orders",
            Table::new([
                Column::upload_utf8(&gpu, "name", &["apple"])?,
                Column::upload_fixed(&gpu, price, &[12000i32])?,
            ])?,
        )?;

        let bind = |sql| Binder::new(&catalog).try_bind(&parse(sql));
        let plan = bind("select name from orders where price > 100")?;

        let LogicalPlan::Projection { input, assignments } = &plan else {
            panic!("expected projection")
        };

        let LogicalPlan::Filter {
            input: scan,
            predicate,
        } = input.as_ref()
        else {
            panic!("expected filter")
        };

        let LogicalPlan::Scan { columns, .. } = scan.as_ref() else {
            panic!("expected scan")
        };

        assert_eq!(assignments.len(), 1);
        assert!(matches!(assignments[0].expr, Expr::Column {id, ..} if id == columns[0].output.id));
        assert_eq!(predicate.data_type(), DataType::Boolean);

        let Expr::Binary {
            left,
            op: BinaryOp::GreaterThan,
            right,
            ..
        } = predicate
        else {
            panic!("expected comparison")
        };

        assert!(matches!(**left, Expr::Column {id, ..} if id == columns[1].output.id));
        assert!(matches!(
            **right,
            Expr::Literal(ScalarValue::I32 {
                units: 10000,
                scale: 2
            })
        ));

        let mut fields = Vec::new();
        let result = input.visit_outputs(&mut |field| {
            fields.push(field.id);
            ControlFlow::<()>::Continue(())
        });

        assert!(result.is_continue());
        assert_eq!(fields, [columns[0].output.id, columns[1].output.id]);
        bind("select * from orders where 100 < price and not (name = 'pear' or false)")?;

        for sql in [
            "select name from orders where price",
            "select name from orders where missing = 1",
            "select name from orders where price = name",
            "select name from orders where true and price",
            "select name from orders where price > 999999999",
            "select price as cost from orders where cost > 1",
        ] {
            assert!(bind(sql).is_err(), "{sql}");
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn visit_outputs_respects_order_and_stops_on_break() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let table = Table::new([
            Column::upload_utf8(&gpu, "city", &[])?,
            Column::upload_utf8(&gpu, "country", &[])?,
        ])?;
        catalog.register("places", table)?;

        let mut binder = Binder::new(&catalog);
        let scan = binder.try_bind_scan("places", "places")?;

        let mut assignments = Vec::new();

        let result = scan.visit_outputs(&mut |field| {
            assignments.push(Assignment {
                output: LogicalField {
                    id: binder.try_allocate_column_id().unwrap(),
                    field_ref: Arc::clone(&field.field_ref),
                },
                expr: Expr::Column {
                    id: field.id,
                    data_type: field.field_ref.data_type,
                },
            });

            ControlFlow::<()>::Continue(())
        });

        assert!(result.is_continue());
        assert_eq!(assignments.len(), 2);
        assert_eq!(assignments[0].output.field_ref.name, "city");

        assignments.reverse();

        let plan = LogicalPlan::Projection {
            input: Box::new(scan),
            assignments,
        };

        let mut visits = 0;
        let first = plan.visit_outputs(&mut |field| {
            visits += 1;
            ControlFlow::Break(field)
        });

        assert_eq!(visits, 1);
        assert_eq!(first.break_value().unwrap().field_ref.name, "country");

        Ok(())
    }
}
