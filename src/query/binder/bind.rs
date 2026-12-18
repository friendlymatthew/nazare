use std::{ops::ControlFlow, sync::Arc};

use super::{
    aggregate,
    expr::{bind_expr, resolve_column},
    order,
};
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

#[derive(Debug)]
pub struct Binder<'a> {
    catalog: &'a Catalog,
    next_column_id: u32,
}

impl<'a> Binder<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            next_column_id: 0,
        }
    }

    pub fn try_bind(mut self, statement: &ast::Statement) -> Result<LogicalPlan> {
        match statement {
            Statement::Query(q) => self.try_bind_query(q),
            _ => bail!("unsupported statement"),
        }
    }

    fn try_bind_query(&mut self, query: &ast::Query) -> Result<LogicalPlan> {
        ensure!(query.with.is_none(), "with is not supported");
        ensure!(
            query.limit_clause.is_none() && query.fetch.is_none(),
            "limit, offset and fetch are not supported"
        );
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

        let input = self.try_bind_select(select)?;

        let Some(order) = &query.order_by else {
            return Ok(input);
        };

        Ok(LogicalPlan::OrderBy {
            keys: order::bind_keys(order, &input)?,
            input: Box::new(input),
        })
    }

    fn try_bind_select(&mut self, select: &ast::Select) -> Result<LogicalPlan> {
        ensure!(select.distinct.is_none(), "distinct is not supported");

        let group = match &select.group_by {
            ast::GroupByExpr::Expressions(keys, modifiers) if modifiers.is_empty() => keys,
            _ => bail!("unsupported group by clause"),
        };

        ensure!(select.having.is_none(), "having is not supported");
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

        let mut plan = self.try_bind_from(&select.from)?;

        if let Some(predicate) = &select.selection {
            plan = self.try_bind_filter(plan, predicate)?;
        }

        if !group.is_empty() || aggregate::has_aggregate(&select.projection) {
            return self.try_bind_aggregate(plan, group, &select.projection);
        }

        self.try_bind_projection(plan, &select.projection)
    }

    fn try_bind_aggregate(
        &mut self,
        input: LogicalPlan,
        group: &[ast::Expr],
        items: &[ast::SelectItem],
    ) -> Result<LogicalPlan> {
        let keys = aggregate::bind_keys(group, &input)?;
        let mut outputs = Vec::with_capacity(items.len());

        for item in items {
            let (value, field_ref) = aggregate::bind_output(item, &input, &keys)?;
            let field = LogicalField {
                id: self.try_allocate_column_id()?,
                field_ref,
            };

            outputs.push(AggregateOutput { field, value });
        }

        Ok(LogicalPlan::Aggregate {
            keys,
            input: Box::new(input),
            outputs,
        })
    }

    fn try_bind_filter(&self, input: LogicalPlan, predicate: &ast::Expr) -> Result<LogicalPlan> {
        let predicate = bind_expr(predicate, &input)?;

        ensure!(
            predicate.data_type() == DataType::Boolean,
            "where requires a boolean predicate"
        );

        Ok(LogicalPlan::Filter {
            input: Box::new(input),
            predicate,
        })
    }

    fn try_bind_from(&mut self, from: &[ast::TableWithJoins]) -> Result<LogicalPlan> {
        let [from] = from else {
            bail!("expected exactly one table")
        };

        ensure!(from.joins.is_empty(), "joins are not supported");

        if let ast::TableFactor::Derived {
            lateral: false,
            subquery,
            alias,
            sample: None,
        } = &from.relation
        {
            ensure!(
                alias.as_ref().is_none_or(|a| a.columns.is_empty()),
                "derived column lists are unsupported"
            );
            return self.try_bind_query(subquery);
        }

        let ast::TableFactor::Table {
            name,
            alias: None,
            args: None,
            with_hints,
            version: None,
            with_ordinality: false,
            partitions,
            json_path: None,
            sample: None,
            index_directives,
            inheritance: None,
        } = &from.relation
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

        self.try_bind_scan(&ident.value)
    }

    fn try_bind_scan(&mut self, name: &str) -> Result<LogicalPlan> {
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
                ast::SelectItem::UnnamedExpr(ast::Expr::Identifier(ident)) => {
                    // todo: this could probably be optimized rather than linearly searching
                    // for each col
                    let field = resolve_column(&input, &ident.value)?;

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

    fn try_allocate_column_id(&mut self) -> Result<ColumnId> {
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
            "select x from t limit 1",
            "select x from t join u on t.id = u.id",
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
        let scan = binder.try_bind_scan("places")?;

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
