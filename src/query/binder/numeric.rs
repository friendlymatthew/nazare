use anyhow::{Context, Result, bail, ensure};

use crate::{
    DataType, IntegerType, ScalarValue,
    query::expr::{BinaryOp, Expr},
};

pub(super) fn bind_number(text: &str) -> Result<ScalarValue> {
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

pub(super) fn bind_arithmetic(left: Expr, op: BinaryOp, right: Expr) -> Result<Expr> {
    let (left_kind, a) = integer_type(&left)?;
    let (right_kind, b) = integer_type(&right)?;

    let kind = match (&left, &right) {
        (Expr::Literal(_), Expr::Literal(_)) => IntegerType::I32,
        (Expr::Literal(_), _) => right_kind,
        (_, Expr::Literal(_)) => left_kind,
        _ if left_kind == right_kind => left_kind,
        _ => bail!("incompatible operand types"),
    };
    ensure!(
        matches!(kind, IntegerType::I32 | IntegerType::U32),
        "arithmetic requires 32-bit integers"
    );

    let (left_scale, right_scale, result_scale) = match op {
        BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Modulo => {
            let common = a.max(b);
            (common, common, common)
        }
        BinaryOp::Multiply => (a, b, a.checked_add(b).context("product scale overflow")?),
        // cancel the divisor's scale before integer division, truncating at the dividend's scale
        BinaryOp::Divide => (a.checked_add(b).context("division scale overflow")?, b, a),
        _ => unreachable!("expected arithmetic operator"),
    };

    let right = at_scale(right, kind, right_scale)?;

    if matches!(op, BinaryOp::Divide | BinaryOp::Modulo) {
        let nonzero = match right {
            Expr::Literal(ScalarValue::I32 { units, .. }) => units != 0,
            Expr::Literal(ScalarValue::U32 { units, .. }) => units != 0,
            _ => bail!("only literal divisors are supported"),
        };
        ensure!(nonzero, "division by zero");
    }

    let left = at_scale(left, kind, left_scale)?;

    // Both constants now have the same representation the GPU would use.
    // Keep the result literal so an enclosing comparison can still rescale it.
    if let (
        Expr::Literal(ScalarValue::I32 { units: x, .. }),
        Expr::Literal(ScalarValue::I32 { units: y, .. }),
    ) = (&left, &right)
    {
        let units = match op {
            BinaryOp::Add => x.checked_add(*y),
            BinaryOp::Subtract => x.checked_sub(*y),
            BinaryOp::Multiply => x.checked_mul(*y),
            BinaryOp::Divide => x.checked_div(*y),
            BinaryOp::Modulo => x.checked_rem(*y),
            _ => unreachable!("expected arithmetic operator"),
        };
        // Leave overflow to the planner. A scaled product can be widened
        // inside an aggregate, while unscaled integers can wrap.
        if let Some(units) = units {
            return Ok(Expr::Literal(ScalarValue::I32 {
                units,
                scale: result_scale,
            }));
        }
    }

    Ok(Expr::binary(
        left,
        op,
        right,
        DataType::integer(kind, result_scale),
    ))
}

fn integer_type(expr: &Expr) -> Result<(IntegerType, u8)> {
    match expr.data_type() {
        DataType::Integer { kind, scale } => Ok((kind, scale)),
        _ => bail!("arithmetic requires integer operands"),
    }
}

fn at_scale(mut expr: Expr, kind: IntegerType, scale: u8) -> Result<Expr> {
    let target = DataType::integer(kind, scale);
    coerce_integer_literal(&mut expr, target)?;

    if expr.data_type() == target {
        return Ok(expr);
    }

    // multiplying by 1.00, for example, adds two stored digits without changing the value
    let (_, current) = integer_type(&expr)?;
    let mut one = Expr::Literal(ScalarValue::from(1u64));

    coerce_integer_literal(&mut one, DataType::integer(kind, scale - current))?;

    Ok(Expr::binary(expr, BinaryOp::Multiply, one, target))
}

// match the other operand's type without rounding the literal or rescaling the column
pub(super) fn coerce_integer_literal(expr: &mut Expr, target: DataType) -> Result<()> {
    let (mut units, literal_scale) = match expr {
        Expr::Literal(ScalarValue::I32 { units, scale }) => (i128::from(*units), *scale),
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
        catalog::Catalog,
        gpu::GpuContext,
        query::binder::test_utils::bind_order_expr,
        storage::{Column, Field, Table},
    };

    fn numeric_catalog() -> Result<Catalog> {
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
                Column::upload_fixed(&gpu, field("tiny", IntegerType::I32, 255), &[1i32])?,
            ])?,
        )?;

        Ok(catalog)
    }

    #[test]
    fn decimal_comparisons_match_the_column_scale_exactly() -> Result<()> {
        let catalog = numeric_catalog()?;
        let bind = |sql: &str| bind_order_expr(&catalog, sql);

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
        ] {
            assert!(bind(sql).is_err(), "{sql}");
        }

        Ok(())
    }

    #[test]
    fn constant_arithmetic_preserves_scale_and_comparison_coercion() -> Result<()> {
        let catalog = numeric_catalog()?;
        let bind = |sql: &str| bind_order_expr(&catalog, sql);

        for (expr, expected) in [
            ("price <= 1 + 10", "price <= 11"),
            ("(1.2 - 0.05) * 2 = discount", "2.30 = discount"),
            ("price in (-1, 10 + 10)", "price = -1 or price = 20"),
            ("quantity = -(9 % 4)", "quantity = -1"),
            ("price = 1.25 / 2", "price = 0.62"),
        ] {
            assert_eq!(bind(expr)?, bind(expected)?, "{expr}");
        }
        for sql in [
            "price in (1, 0.001)",
            "quantity / (1 - 1)",
            "1 % 0",
            "discount = 1 - 2",
        ] {
            assert!(bind(sql).is_err(), "{sql}");
        }
        // The planner may widen the final product of a SUM.
        assert!(matches!(
            bind("21474836.47 * 2")?,
            Expr::Binary {
                op: BinaryOp::Multiply,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn arithmetic_preserves_the_scale_of_each_factor() -> Result<()> {
        let catalog = numeric_catalog()?;

        for (sql, scale) in [
            ("price * quantity", 2),
            ("price * 2", 2),
            ("0.05 * price", 4),
            ("price * 0.001", 5),
            ("price * (1 - 0.05)", 4),
            ("price + 0.001", 3),
            ("quantity - price", 2),
            ("price / 0.5", 2),
            ("price % 0.125", 3),
        ] {
            let expr = bind_order_expr(&catalog, sql)?;

            assert_eq!(
                expr.data_type(),
                DataType::integer(IntegerType::I32, scale),
                "{sql}"
            );
        }

        let product = bind_order_expr(&catalog, "discount * 0.05")?;
        assert_eq!(product.data_type(), DataType::integer(IntegerType::U32, 4));

        for sql in [
            "tiny * price",
            "tiny / 0.1",
            "price * discount",
            "price / 0.00",
            "price % 0.00",
            "price / quantity",
            "price % price",
            "discount * -0.01",
        ] {
            assert!(bind_order_expr(&catalog, sql).is_err(), "{sql}");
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
                let bind = |rhs: &str| bind_order_expr(&catalog, &format!("{name} {op} {rhs}"));

                assert_eq!(bind("2")?.data_type(), DataType::integer(kind, 0));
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
}
