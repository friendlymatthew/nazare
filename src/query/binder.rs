use std::{ops::ControlFlow, sync::Arc};

use super::{
    expr::{BinaryOp, Expr, UnaryOp},
    logical::{
        AggregateFunction, AggregateOutput, AggregateValue, Assignment, ColumnId, LogicalField,
        LogicalPlan, ScanColumn,
    },
};
use crate::{DataType, IntegerType, ScalarValue, catalog::Catalog, storage::Field};
use anyhow::{Context, Result, bail, ensure};
use jiff::civil::Date;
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
        ensure!(query.order_by.is_none(), "order by is not supported");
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
        match query.body.as_ref() {
            ast::SetExpr::Select(select) => self.try_bind_select(select),
            _ => bail!("expected a simple select query"),
        }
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

        if !group.is_empty()
            || select
                .projection
                .iter()
                .any(|item| aggregate_call(item).is_some())
        {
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
        let mut keys = Vec::new();
        for expression in group {
            let ast::Expr::Identifier(key) = expression else {
                bail!("expected a group by column")
            };
            let id = resolve_column(&input, &key.value)?.id;
            if !keys.contains(&id) {
                keys.push(id);
            }
        }

        let mut outputs = Vec::with_capacity(items.len());

        for item in items {
            let (value, field_ref) = if let Some((call, alias)) = aggregate_call(item) {
                let (function, data_type) = bind_aggregate(call, &input)?;
                let name = alias.map_or_else(|| call.to_string(), |a| a.value.clone());

                (
                    AggregateValue::Function(function),
                    Arc::new(Field { name, data_type }),
                )
            } else {
                ensure!(
                    !keys.is_empty(),
                    "global aggregates cannot be mixed with row projections"
                );

                let (column, alias) = match item {
                    ast::SelectItem::UnnamedExpr(ast::Expr::Identifier(id)) => (id, None),
                    ast::SelectItem::ExprWithAlias {
                        expr: ast::Expr::Identifier(id),
                        alias,
                    } => (id, Some(alias)),
                    _ => bail!("expected a grouping column or aggregate function"),
                };
                let key = resolve_column(&input, &column.value)?;
                ensure!(keys.contains(&key.id), "column {column} is not grouped");

                let field = match alias {
                    Some(alias) => Arc::new(Field {
                        name: alias.value.clone(),
                        data_type: key.field_ref.data_type,
                    }),
                    None => key.field_ref.clone(),
                };
                (AggregateValue::Key(key.id), field)
            };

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

fn resolve_column<'a>(input: &'a LogicalPlan, name: &str) -> Result<&'a LogicalField> {
    let mut found = None;

    let result = input.visit_outputs(&mut |field| {
        if field.field_ref.name == name {
            if found.is_some() {
                return ControlFlow::Break(());
            }

            found = Some(field);
        }

        ControlFlow::Continue(())
    });

    ensure!(result.is_continue(), "ambiguous column {name}");

    found.with_context(|| format!("unknown column {name}"))
}

fn aggregate_call(item: &ast::SelectItem) -> Option<(&ast::Function, Option<&ast::Ident>)> {
    match item {
        ast::SelectItem::UnnamedExpr(ast::Expr::Function(call)) => Some((call, None)),
        ast::SelectItem::ExprWithAlias {
            expr: ast::Expr::Function(call),
            alias,
        } => Some((call, Some(alias))),
        _ => None,
    }
}

fn bind_aggregate(
    call: &ast::Function,
    input: &LogicalPlan,
) -> Result<(AggregateFunction, DataType)> {
    use ast::FunctionArgExpr as Arg;

    let ast::FunctionArguments::List(args) = &call.args else {
        bail!("expected aggregate arguments");
    };

    ensure!(
        matches!(
            args.duplicate_treatment,
            None | Some(ast::DuplicateTreatment::All)
        ) && args.clauses.is_empty()
            && call.filter.is_none()
            && call.over.is_none()
            && call.null_treatment.is_none()
            && call.within_group.is_empty()
            && matches!(call.parameters, ast::FunctionArguments::None)
            && !call.uses_odbc_syntax,
        "unsupported aggregate modifier: {call}"
    );

    let [ast::FunctionArg::Unnamed(arg)] = args.args.as_slice() else {
        bail!("expected one aggregate argument");
    };

    let name = call.name.to_string().to_ascii_lowercase();
    if name == "count" {
        // stored columns are non-nullable, so counting a column needs no data binding
        match arg {
            Arg::Wildcard => {}
            Arg::Expr(ast::Expr::Identifier(id)) => {
                resolve_column(input, &id.value)?;
            }
            _ => bail!("count requires * or a column"),
        }

        return Ok((
            AggregateFunction::Count,
            DataType::integer(IntegerType::U64, 0),
        ));
    }

    let Arg::Expr(arg) = arg else {
        bail!("expected a numeric aggregate argument")
    };

    let expr = bind_expr(arg, input)?;
    let ty = expr.data_type();
    let sum_type = ty
        .sum_type()
        .context("aggregates require 32-bit integer inputs")?;

    Ok(match name.as_str() {
        "avg" => (AggregateFunction::Avg(expr), DataType::Float64),
        "sum" => (AggregateFunction::Sum(expr), sum_type),
        "min" => (AggregateFunction::Min(expr), ty),
        "max" => (AggregateFunction::Max(expr), ty),
        _ => bail!("unsupported aggregate: {name}"),
    })
}

fn bind_expr(expr: &ast::Expr, input: &LogicalPlan) -> Result<Expr> {
    match expr {
        ast::Expr::Identifier(ident) => {
            let field = resolve_column(input, &ident.value)?;
            Ok(Expr::from(field))
        }

        ast::Expr::Nested(inner) => bind_expr(inner, input),
        ast::Expr::TypedString(literal) if literal.data_type == ast::DataType::Date => {
            let ast::Value::SingleQuotedString(text) = &literal.value.value else {
                bail!("expected a quoted DATE literal")
            };
            bind_date(text)
        }
        ast::Expr::Cast {
            kind: ast::CastKind::Cast | ast::CastKind::DoubleColon,
            expr,
            data_type: ast::DataType::Date,
            format: None,
        } => match bind_expr(expr, input)? {
            Expr::Literal(ScalarValue::Utf8(text)) => bind_date(&text),
            expr if expr.data_type() == DataType::Date => Ok(expr),
            _ => bail!("DATE casts require a string literal or a DATE expression"),
        },
        ast::Expr::Value(value) => {
            let literal = match &value.value {
                ast::Value::Boolean(b) => ScalarValue::Boolean(*b),
                ast::Value::SingleQuotedString(s) => ScalarValue::Utf8(s.clone()),
                ast::Value::Number(n, false) => bind_number(n)?,
                _ => bail!("unsupported literal: {value}"),
            };
            Ok(Expr::Literal(literal))
        }
        ast::Expr::UnaryOp {
            op: ast::UnaryOperator::Minus,
            expr,
        } => {
            let Expr::Literal(ScalarValue::U64 { units, scale }) = bind_expr(expr, input)? else {
                bail!("unary minus requires a numeric literal")
            };
            Ok(Expr::Literal(ScalarValue::I64 {
                units: (-i128::from(units))
                    .try_into()
                    .context("literal overflow")?,
                scale,
            }))
        }
        ast::Expr::UnaryOp {
            op: ast::UnaryOperator::Not,
            expr,
        } => {
            let expr = bind_expr(expr, input)?;
            ensure!(
                expr.data_type() == DataType::Boolean,
                "not requires a boolean operand"
            );
            Ok(Expr::Unary {
                op: UnaryOp::Not,
                expr: Box::new(expr),
                result_type: DataType::Boolean,
            })
        }
        ast::Expr::BinaryOp { left, op, right } => {
            bind_binary(op, bind_expr(left, input)?, bind_expr(right, input)?)
        }
        ast::Expr::Between {
            expr,
            negated,
            low,
            high,
        } => {
            use ast::BinaryOperator as Sql;

            let (lower_op, combine, upper_op) = if *negated {
                (Sql::Lt, Sql::Or, Sql::Gt)
            } else {
                (Sql::GtEq, Sql::And, Sql::LtEq)
            };

            let value = bind_expr(expr, input)?;
            let lower = bind_binary(&lower_op, value.clone(), bind_expr(low, input)?)?;
            let upper = bind_binary(&upper_op, value, bind_expr(high, input)?)?;
            bind_binary(&combine, lower, upper)
        }
        _ => bail!("unsupported expression: {expr}"),
    }
}

fn bind_number(text: &str) -> Result<ScalarValue> {
    let (whole, fraction) = text.split_once('.').unwrap_or((text, ""));
    // only significant fractional digits count towards the required scale
    let fraction = fraction.trim_end_matches('0');
    let scale = u8::try_from(fraction.len()).context("decimal literal scale overflow")?;
    let whole = if whole.is_empty() { "0" } else { whole };
    let units = if fraction.is_empty() {
        whole.parse()
    } else {
        format!("{whole}{fraction}").parse()
    }
    .with_context(|| format!("invalid or overflowing numeric literal: {text}"))?;

    Ok(ScalarValue::U64 { units, scale })
}

fn bind_date(text: &str) -> Result<Expr> {
    ensure!(
        text.len() == 10,
        "invalid DATE '{text}', expected YYYY-MM-DD"
    );
    let date: Date = text
        .parse()
        .with_context(|| format!("invalid DATE '{text}'"))?;
    Ok(Expr::Literal(date.into()))
}

fn bind_binary(op: &ast::BinaryOperator, mut left: Expr, mut right: Expr) -> Result<Expr> {
    use ast::BinaryOperator as Sql;
    let op = match op {
        Sql::Eq => BinaryOp::Equal,
        Sql::NotEq => BinaryOp::NotEqual,
        Sql::Lt => BinaryOp::LessThan,
        Sql::LtEq => BinaryOp::LessThanOrEqual,
        Sql::Gt => BinaryOp::GreaterThan,
        Sql::GtEq => BinaryOp::GreaterThanOrEqual,
        Sql::And => BinaryOp::And,
        Sql::Or => BinaryOp::Or,
        Sql::Plus => BinaryOp::Add,
        Sql::Minus => BinaryOp::Subtract,
        Sql::Multiply => BinaryOp::Multiply,
        Sql::Divide => BinaryOp::Divide,
        Sql::Modulo => BinaryOp::Modulo,
        _ => bail!("unsupported binary op {op:?}"),
    };

    let result_type = match op {
        BinaryOp::And | BinaryOp::Or => {
            ensure!(
                left.data_type() == DataType::Boolean && right.data_type() == DataType::Boolean,
                "logical operators require boolean operands"
            );

            DataType::Boolean
        }

        _ => {
            coerce_integer_literal(&mut left, right.data_type())?;
            coerce_integer_literal(&mut right, left.data_type())?;

            let ty = left.data_type();

            ensure!(ty == right.data_type(), "incompatible operand types");

            match op {
                BinaryOp::Add
                | BinaryOp::Subtract
                | BinaryOp::Multiply
                | BinaryOp::Divide
                | BinaryOp::Modulo => {
                    ensure!(
                        matches!(
                            ty,
                            DataType::Integer {
                                kind: IntegerType::I32 | IntegerType::U32,
                                scale: 0,
                            }
                        ),
                        "arithmetic requires unscaled 32-bit integers"
                    );

                    // restrict divisors until kernels can report arithmetic errors :P
                    if matches!(op, BinaryOp::Divide | BinaryOp::Modulo) {
                        let nonzero = match &right {
                            Expr::Literal(ScalarValue::I32 { units, .. }) => *units != 0,
                            Expr::Literal(ScalarValue::U32 { units, .. }) => *units != 0,
                            _ => bail!("only literal divisors are supported"),
                        };

                        ensure!(nonzero, "division by zero");
                    }

                    ty
                }
                _ => DataType::Boolean,
            }
        }
    };

    Ok(Expr::Binary {
        left: Box::new(left),
        op,
        right: Box::new(right),
        result_type,
    })
}

// match the other operand's type without rounding the literal or rescaling the column
fn coerce_integer_literal(expr: &mut Expr, target: DataType) -> Result<()> {
    let (mut units, literal_scale) = match expr {
        Expr::Literal(ScalarValue::U64 { units, scale }) => (i128::from(*units), *scale),
        Expr::Literal(ScalarValue::I64 { units, scale }) => (i128::from(*units), *scale),
        _ => return Ok(()),
    };

    let DataType::Integer { kind, scale } = target else {
        return Ok(());
    };

    ensure!(
        literal_scale <= scale,
        "numeric literal would lose precision at scale {scale}"
    );
    for _ in literal_scale..scale {
        units = units.checked_mul(10).context("scaled literal overflow")?;
    }

    *expr = Expr::Literal(match kind {
        IntegerType::I32 => ScalarValue::I32 {
            units: units.try_into().context("literal out of range for i32")?,
            scale,
        },
        IntegerType::U32 => ScalarValue::U32 {
            units: units.try_into().context("literal out of range for u32")?,
            scale,
        },
        IntegerType::I64 => ScalarValue::I64 {
            units: units.try_into().context("literal out of range for i64")?,
            scale,
        },
        IntegerType::U64 => ScalarValue::U64 {
            units: units.try_into().context("literal out of range for u64")?,
            scale,
        },
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gpu::GpuContext,
        storage::{Column, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn parse(sql: &str) -> Statement {
        Parser::parse_sql(&GenericDialect, sql).unwrap().remove(0)
    }

    fn bind_sql_expr(sql: &str, input: &LogicalPlan) -> Result<Expr> {
        let expr = Parser::new(&GenericDialect)
            .try_with_sql(sql)?
            .parse_expr()?;
        bind_expr(&expr, input)
    }

    fn date_catalog() -> Result<Catalog> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let ship_date = Field {
            name: "ship_date".into(),
            data_type: DataType::Date,
        };
        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, ship_date, &[0i32])?,
                Column::upload_utf8(&gpu, "label", &["1994-01-01"])?,
            ])?,
        )?;
        Ok(catalog)
    }

    #[test]
    fn date_literals_and_casts_bind_to_signed_epoch_days() -> Result<()> {
        let catalog = date_catalog()?;
        for (expr, days) in [
            ("date '1969-12-31'", -1),
            ("cast(('1970-01-01') as date)", 0),
            ("'2000-02-29'::date", 11016),
        ] {
            let sql = format!("select {expr} as d from orders");
            let plan = Binder::new(&catalog).try_bind(&parse(&sql))?;
            let LogicalPlan::Projection { assignments, .. } = plan else {
                panic!("expected projection")
            };
            assert_eq!(assignments[0].expr, Expr::Literal(ScalarValue::Date(days)));
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_dates_and_unsupported_casts_at_bind_time() -> Result<()> {
        let catalog = date_catalog()?;
        for expr in [
            "date '1900-02-29'",
            "cast('1994-04-31' as date)",
            "'1994-1-01'::date",
            "date '1994/01/01'",
            "date '19940101'",
            "cast('1994-01-01T12:00:00' as date)",
            "cast(0 as date)",
            "cast(label as date)",
            "ship_date = '1994-01-01'",
        ] {
            let sql = format!("select {expr} as d from orders");
            assert!(
                Binder::new(&catalog).try_bind(&parse(&sql)).is_err(),
                "{sql}"
            );
        }
        Ok(())
    }

    #[test]
    fn between_binds_both_bounds_as_ordinary_comparisons() -> Result<()> {
        let catalog = date_catalog()?;
        let input = Binder::new(&catalog).try_bind_scan("orders")?;
        let bind = |sql: &str| bind_sql_expr(sql, &input);

        assert_eq!(
            bind("ship_date between date '1994-01-01' and date '1994-12-31'")?,
            bind("ship_date >= date '1994-01-01' and ship_date <= date '1994-12-31'")?,
        );
        assert_eq!(
            bind("ship_date not between date '1994-01-01' and date '1994-12-31'")?,
            bind("ship_date < date '1994-01-01' or ship_date > date '1994-12-31'")?,
        );

        for sql in [
            "ship_date between label and date '1994-12-31'",
            "ship_date not between date '1994-01-01' and 42",
        ] {
            assert_eq!(
                bind(sql).unwrap_err().to_string(),
                "incompatible operand types"
            );
        }
        Ok(())
    }

    #[test]
    fn decimal_comparisons_match_the_column_scale_exactly() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = |name: &str, kind, scale| Field {
            name: name.into(),
            data_type: DataType::integer(kind, scale),
        };
        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("price", IntegerType::I32, 2), &[0i32])?,
                Column::upload_fixed(&gpu, field("discount", IntegerType::U32, 2), &[0u32])?,
                Column::upload_fixed(&gpu, field("quantity", IntegerType::I32, 0), &[0i32])?,
            ])?,
        )?;
        let input = Binder::new(&catalog).try_bind_scan("orders")?;
        let bind = |sql: &str| bind_sql_expr(sql, &input);

        for (literal, units) in [
            ("0.0500", 5),
            ("0.5", 50),
            ("1", 100),
            ("1.00", 100),
            ("-21474836.48", i32::MIN),
            ("21474836.47", i32::MAX),
        ] {
            let Expr::Binary { right, .. } = bind(&format!("price = {literal}"))? else {
                panic!("expected a comparison")
            };
            assert_eq!(*right, Expr::Literal(ScalarValue::I32 { units, scale: 2 }));
        }

        let Expr::Binary { left, .. } = bind("42949672.95 >= discount")? else {
            panic!("expected a comparison")
        };
        assert_eq!(
            *left,
            Expr::Literal(ScalarValue::U32 {
                units: u32::MAX,
                scale: 2
            })
        );

        for sql in [
            "price = 0.055",
            "0.001 < price",
            "discount between 0.05 and 0.071",
            "quantity = 1.5",
            "price = -21474836.49",
            "price = 21474836.48",
            "discount = 42949672.96",
            "discount = -0.01",
            "price * 0.05",
        ] {
            assert!(bind(sql).is_err(), "{sql}");
        }
        Ok(())
    }

    #[test]
    fn decimal_parsing_preserves_digits_beyond_float_precision() -> Result<()> {
        assert_eq!(
            bind_number("90071992547409.93")?,
            ScalarValue::U64 {
                units: 9_007_199_254_740_993,
                scale: 2
            }
        );
        assert!(bind_number("184467440737095516.16").is_err());
        assert!(bind_number(&format!("0.{}1", "0".repeat(255))).is_err());
        assert!(bind_number("1.2e3").is_err());
        Ok(())
    }

    #[test]
    fn division_and_modulo_require_nonzero_literals() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = |name: &str, kind| Field {
            name: name.into(),
            data_type: DataType::integer(kind, 0),
        };
        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("qty", IntegerType::I32), &[5i32])?,
                Column::upload_fixed(&gpu, field("id", IntegerType::U32), &[1u32])?,
            ])?,
        )?;

        for (name, kind) in [("qty", IntegerType::I32), ("id", IntegerType::U32)] {
            for op in ["/", "%"] {
                let bind = |rhs: &str| {
                    let sql = format!("select {name} {op} {rhs} as result from orders");
                    Binder::new(&catalog).try_bind(&parse(&sql))
                };
                let LogicalPlan::Projection { assignments, .. } = bind("2")? else {
                    panic!("expected projection")
                };
                assert_eq!(assignments[0].expr.data_type(), DataType::integer(kind, 0));
                assert_eq!(bind("0").unwrap_err().to_string(), "division by zero");
                for rhs in [name, &format!("({name} + 1)")] {
                    assert_eq!(
                        bind(rhs).unwrap_err().to_string(),
                        "only literal divisors are supported"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn grouped_projections_require_a_key_or_aggregate() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let column = |name: &str| {
            let field = Field {
                name: name.into(),
                data_type: DataType::integer(IntegerType::I32, 0),
            };
            Column::upload_fixed(&gpu, field, &[1i32])
        };
        catalog.register("t", Table::new([column("k")?, column("x")?])?)?;

        for sql in [
            "select x from t group by k",
            "select x as k, sum(x) from t group by k",
        ] {
            let error = Binder::new(&catalog).try_bind(&parse(sql)).unwrap_err();
            assert_eq!(error.to_string(), "column x is not grouped");
        }

        Ok(())
    }

    #[test]
    fn unsupported_clauses_fail_before_table_lookup() {
        let catalog = Catalog::default();

        for sql in [
            "select distinct x from t",
            "select x from t having true",
            "select x from t order by x",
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
