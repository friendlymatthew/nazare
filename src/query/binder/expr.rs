use std::ops::ControlFlow;

use super::numeric::{bind_arithmetic, bind_number, coerce_integer_literal};
use crate::{
    DataType, IntegerType, ScalarValue,
    query::{
        expr::{BinaryOp, Expr, UnaryOp},
        logical::{LogicalField, LogicalPlan},
    },
};
use anyhow::{Context, Result, bail, ensure};
use jiff::civil::Date;
use sqlparser::ast;

pub(super) fn resolve_column<'a>(input: &'a LogicalPlan, name: &str) -> Result<&'a LogicalField> {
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

pub(super) fn find_table<'a>(input: &'a LogicalPlan, table: &str) -> Option<&'a LogicalPlan> {
    match input {
        LogicalPlan::Scan { qualifier, .. } | LogicalPlan::Cte { qualifier, .. }
            if qualifier == table =>
        {
            Some(input)
        }
        LogicalPlan::InnerJoin {
            left,
            distinct_right: true,
            ..
        } => find_table(left, table),
        LogicalPlan::InnerJoin { left, right, .. } => {
            find_table(left, table).or_else(|| find_table(right, table))
        }
        LogicalPlan::Filter { input, .. } => find_table(input, table),
        _ => None,
    }
}

pub(super) fn column_expr<'a>(
    input: &'a LogicalPlan,
    expr: &ast::Expr,
) -> Result<&'a LogicalField> {
    match expr {
        ast::Expr::Identifier(name) => resolve_column(input, &name.value),
        ast::Expr::CompoundIdentifier(parts) => {
            let [table, name] = parts.as_slice() else {
                bail!("expected table.column")
            };
            resolve_column(
                find_table(input, &table.value).context("unknown table qualifier")?,
                &name.value,
            )
        }
        _ => bail!("expected a column"),
    }
}

pub(super) fn bind_expr(expr: &ast::Expr, input: &LogicalPlan) -> Result<Expr> {
    match expr {
        ast::Expr::Identifier(_) | ast::Expr::CompoundIdentifier(_) => {
            let field = column_expr(input, expr)?;
            Ok(Expr::from(field))
        }

        ast::Expr::Like {
            negated,
            any: false,
            expr,
            pattern,
            escape_char: None,
        } => {
            let column = column_expr(input, expr)?;
            ensure!(
                column.field_ref.data_type == DataType::Utf8,
                "LIKE requires a text column"
            );
            let Expr::Literal(ScalarValue::Utf8(pattern)) = bind_expr(pattern, input)? else {
                bail!("LIKE requires a literal pattern");
            };
            ensure!(!pattern.contains('_'), "unsupported LIKE wildcard");
            let test = Expr::binary(
                Expr::from(column),
                BinaryOp::Like,
                Expr::Literal(ScalarValue::Utf8(pattern)),
                DataType::Boolean,
            );
            Ok(if *negated {
                Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(test),
                    result_type: DataType::Boolean,
                }
            } else {
                test
            })
        }
        ast::Expr::Extract {
            field: ast::DateTimeField::Year,
            expr,
            ..
        } => {
            let date = bind_expr(expr, input)?;
            ensure!(
                date.data_type() == DataType::Date,
                "EXTRACT(YEAR) requires a DATE"
            );
            Ok(Expr::Unary {
                op: UnaryOp::Year,
                expr: Box::new(date),
                result_type: DataType::integer(IntegerType::I32, 0),
            })
        }
        ast::Expr::Case {
            operand: None,
            conditions,
            else_result: Some(otherwise),
            ..
        } => bind_case(conditions, otherwise, input),
        ast::Expr::Case { .. } => bail!("expected searched CASE with ELSE"),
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
            let (units, scale) = match bind_expr(expr, input)? {
                Expr::Literal(ScalarValue::U64 { units, scale }) => (i128::from(units), scale),
                Expr::Literal(ScalarValue::I32 { units, scale }) => (i128::from(units), scale),
                _ => bail!("unary minus requires a numeric literal"),
            };

            Ok(Expr::Literal(ScalarValue::I64 {
                units: (-units).try_into().context("literal overflow")?,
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
        ast::Expr::In {
            expr,
            global: false,
            target: ast::InTarget::List(list),
            negated,
        } => {
            if matches!(expr.as_ref(), ast::Expr::Substring { .. }) && !negated {
                let (_, tests) = prefix_tests(expr, list, input)?;
                return Expr::combine(BinaryOp::Or, tests).context("empty prefix list");
            }
            let value = bind_expr(expr, input)?;
            bind_list(&value, list, *negated, input)
        }
        ast::Expr::In { .. } => bail!("IN requires a literal list"),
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

// A positive IN conjunct bounds the result dictionary. Comparing a
// prefix of N characters to an N-character literal is a prefix test,
// even when the literal contains multibyte UTF-8.
fn prefix_tests(
    expr: &ast::Expr,
    list: &[ast::Expr],
    input: &LogicalPlan,
) -> Result<(Vec<String>, Vec<Expr>)> {
    let ast::Expr::Substring {
        expr,
        substring_from: Some(start),
        substring_for: Some(len),
        ..
    } = expr
    else {
        bail!("expected bounded substring")
    };
    let number = |e: &ast::Expr| -> Result<usize> {
        let ast::Expr::Value(v) = e else {
            bail!("expected substring literal")
        };
        let ast::Value::Number(n, false) = &v.value else {
            bail!("expected integer")
        };
        Ok(n.parse()?)
    };
    ensure!(number(start)? == 1, "expected substring from 1");
    let n = number(len)?;
    let field = column_expr(input, expr)?;
    ensure!(field.field_ref.data_type == DataType::Utf8, "expected text");
    let mut labels = vec![];
    for literal in list {
        let Expr::Literal(ScalarValue::Utf8(label)) = bind_expr(literal, input)? else {
            bail!("expected string literal")
        };
        ensure!(
            label.chars().count() == n && !label.contains(['%', '_']),
            "expected full-length prefix literal without wildcards"
        );
        labels.push(label);
    }
    labels.sort();
    labels.dedup();
    let tests = labels
        .iter()
        .map(|s| {
            Expr::binary(
                Expr::from(field),
                BinaryOp::Like,
                Expr::Literal(ScalarValue::Utf8(format!("{s}%"))),
                DataType::Boolean,
            )
        })
        .collect();
    Ok((labels, tests))
}

pub(super) fn prefix_projection(
    expr: &ast::Expr,
    selection: Option<&ast::Expr>,
    input: &LogicalPlan,
) -> Result<Expr> {
    for term in super::bind::conjuncts(selection.context("expected a prefix filter")?) {
        if let ast::Expr::In {
            expr: target,
            global: false,
            negated: false,
            target: ast::InTarget::List(list),
        } = term
            && target.as_ref() == expr
        {
            let (labels, tests) = prefix_tests(expr, list, input)?;
            let code = |i| Expr::Literal(ScalarValue::U32 { units: i, scale: 0 });
            let last = u32::try_from(labels.len().checked_sub(1).context("empty prefix list")?)?;
            let branches = tests
                .into_iter()
                .take(last as usize)
                .enumerate()
                .map(|(i, t)| (t, code(i as u32)))
                .collect();
            return Ok(Expr::Dictionary {
                code: Box::new(Expr::Case {
                    branches,
                    otherwise: Box::new(code(last)),
                }),
                labels,
            });
        }
    }
    bail!("substring projection requires a matching IN filter")
}

fn bind_list(value: &Expr, list: &[ast::Expr], negated: bool, input: &LogicalPlan) -> Result<Expr> {
    use ast::BinaryOperator as Sql;

    let (comparison, combine) = if negated {
        (Sql::NotEq, BinaryOp::And)
    } else {
        (Sql::Eq, BinaryOp::Or)
    };
    let mut terms = Vec::with_capacity(list.len());
    for item in list {
        let literal = bind_expr(item, input)?;
        ensure!(
            matches!(&literal, Expr::Literal(v) if !v.is_null()),
            "IN requires non-null literals"
        );
        terms.push(bind_binary(&comparison, value.clone(), literal)?);
    }
    Expr::combine(combine, terms).context("IN requires a nonempty list")
}

fn bind_case(
    conditions: &[ast::CaseWhen],
    otherwise: &ast::Expr,
    input: &LogicalPlan,
) -> Result<Expr> {
    let mut branches = Vec::with_capacity(conditions.len());
    for branch in conditions {
        let condition = bind_expr(&branch.condition, input)?;
        ensure!(
            condition.data_type() == DataType::Boolean,
            "CASE WHEN requires a boolean"
        );
        branches.push((condition, bind_expr(&branch.result, input)?));
    }
    let mut otherwise = bind_expr(otherwise, input)?;
    // Use the existing word type for computed values. For literals alone,
    // preserve every fractional digit before narrowing to a signed word.
    let mut computed = None;
    let mut scale = 0;
    for value in branches.iter().map(|(_, v)| v).chain([&otherwise]) {
        let DataType::Integer { scale: digits, .. } = value.data_type() else {
            bail!("CASE requires numeric results");
        };
        scale = scale.max(digits);
        if !matches!(value, Expr::Literal(_)) {
            computed = Some(value.data_type());
        }
    }
    let ty = computed.unwrap_or(DataType::integer(IntegerType::I32, scale));
    ensure!(
        ty.fixed_width_bytes() == Some(4),
        "CASE requires 32-bit results"
    );
    for value in branches.iter_mut().map(|(_, v)| v).chain([&mut otherwise]) {
        coerce_integer_literal(value, ty)?;
        ensure!(value.data_type() == ty, "incompatible CASE results");
    }
    Ok(Expr::Case {
        branches,
        otherwise: Box::new(otherwise),
    })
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

pub(super) fn bind_binary(
    op: &ast::BinaryOperator,
    mut left: Expr,
    mut right: Expr,
) -> Result<Expr> {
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

    match op {
        BinaryOp::Add
        | BinaryOp::Subtract
        | BinaryOp::Multiply
        | BinaryOp::Divide
        | BinaryOp::Modulo => return bind_arithmetic(left, op, right),
        BinaryOp::And | BinaryOp::Or => {
            ensure!(
                left.data_type() == DataType::Boolean && right.data_type() == DataType::Boolean,
                "logical operators require boolean operands"
            );
        }
        _ => {
            if let (Expr::Literal(ScalarValue::Utf8(text)), DataType::Date) =
                (&left, right.data_type())
            {
                left = bind_date(text)?;
            }
            if let (DataType::Date, Expr::Literal(ScalarValue::Utf8(text))) =
                (left.data_type(), &right)
            {
                right = bind_date(text)?;
            }
            coerce_integer_literal(&mut left, right.data_type())?;
            coerce_integer_literal(&mut right, left.data_type())?;

            ensure!(
                left.data_type() == right.data_type(),
                "incompatible operand types"
            );
        }
    }

    Ok(Expr::binary(left, op, right, DataType::Boolean))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        catalog::Catalog,
        gpu::GpuContext,
        query::binder::test_utils::bind_order_expr,
        storage::{Column, Field, Table},
    };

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
            assert_eq!(
                bind_order_expr(&catalog, expr)?,
                Expr::Literal(ScalarValue::Date(days))
            );
        }

        Ok(())
    }

    #[test]
    fn date_comparisons_coerce_only_string_literals() -> Result<()> {
        let catalog = date_catalog()?;
        for (implicit, typed) in [
            ("ship_date = '1994-01-01'", "ship_date = date '1994-01-01'"),
            (
                "'1969-12-31' <= ship_date",
                "date '1969-12-31' <= ship_date",
            ),
        ] {
            assert_eq!(
                bind_order_expr(&catalog, implicit)?,
                bind_order_expr(&catalog, typed)?
            );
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
            "ship_date = label",
            "ship_date = '1994-02-29'",
        ] {
            assert!(bind_order_expr(&catalog, expr).is_err(), "{expr}");
        }

        Ok(())
    }

    #[test]
    fn like_rejects_unsupported_patterns_and_non_text_inputs() -> Result<()> {
        let catalog = date_catalog()?;
        for expr in [
            "label LIKE 'a_%'",
            "label LIKE label",
            "ship_date LIKE '1994%'",
        ] {
            assert!(bind_order_expr(&catalog, expr).is_err(), "{expr}");
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_year_and_case_operands() -> Result<()> {
        let catalog = date_catalog()?;
        for expr in [
            "extract(year from label)",
            "extract(month from ship_date)",
            "case when label then 1 else 0 end",
            "case when true then 1 end",
            "case when true then 1 else label end",
            "case when true then 2147483648 else 0 end",
            "case when true then extract(year from ship_date) else 0.5 end",
        ] {
            assert!(bind_order_expr(&catalog, expr).is_err(), "{expr}");
        }
        Ok(())
    }

    #[test]
    fn literal_lists_reuse_comparison_rules() -> Result<()> {
        let catalog = date_catalog()?;
        let bind = |sql: &str| bind_order_expr(&catalog, sql);

        assert_eq!(
            bind("label in ('a', 'b')")?,
            bind("label = 'a' or label = 'b'")?
        );
        assert_eq!(
            bind("label not in ('a', 'b')")?,
            bind("label <> 'a' and label <> 'b'")?
        );
        assert_eq!(bind("label in ('a')")?, bind("label = 'a'")?);
        for sql in [
            "label in ('a', 1)",
            "label not in ('a', null)",
            "label in (label)",
            "label in (select label from orders)",
        ] {
            assert!(bind(sql).is_err(), "{sql}");
        }
        Ok(())
    }

    #[test]
    fn between_binds_both_bounds_as_ordinary_comparisons() -> Result<()> {
        let catalog = date_catalog()?;
        let bind = |sql: &str| bind_order_expr(&catalog, sql);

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
}
