use anyhow::{Result, bail, ensure};

use super::{compile::PipelineContext, kernel::KernelBuilder};
use crate::{
    DataType, ScalarValue,
    query::expr::{BinaryOp, Expr, UnaryOp},
};

fn literal(value: &ScalarValue) -> Result<u32> {
    Ok(match value {
        ScalarValue::I32 { units, .. } | ScalarValue::Date(units) => *units as u32,
        ScalarValue::U32 { units, .. } => *units,
        ScalarValue::Boolean(value) => u32::from(*value),
        _ => bail!("unsupported filter literal: {value}"),
    })
}

// a plan without dispatches must still reject unsupported scalar expressions
pub(super) fn validate(context: &PipelineContext<'_>, expressions: &[&Expr]) -> Result<()> {
    // Run the same lowering checks as a populated input without dispatching.
    let mut kernel = KernelBuilder::new(crate::query::physical::Grid { rows: 0, lanes: 1 })?;
    for expr in expressions {
        lower(expr, context, &mut kernel)?;
    }
    Ok(())
}

pub(super) fn condition(
    context: &PipelineContext<'_>,
    predicates: &[&Expr],
    kernel: &mut KernelBuilder,
) -> Result<String> {
    Ok(predicates
        .iter()
        .map(|p| lower(p, context, kernel))
        .collect::<Result<Vec<_>>>()?
        .join(" && "))
}

pub(super) fn lower_word(
    expr: &Expr,
    context: &PipelineContext<'_>,
    kernel: &mut KernelBuilder,
) -> Result<String> {
    let value = lower(expr, context, kernel)?;
    Ok(match expr.data_type() {
        DataType::Boolean => format!("select(0u, 1u, {value})"),
        ty if ty.is_signed_integer() || ty == DataType::Date => format!("bitcast<u32>({value})"),
        _ => value,
    })
}

/// Counts are stored as one unsigned word, other 64-bit integers as a pair.
pub(super) fn wide_integer(
    expr: &Expr,
    context: &PipelineContext<'_>,
    kernel: &mut KernelBuilder,
) -> Result<String> {
    let bits = match expr {
        Expr::Literal(ScalarValue::I64 { units, .. }) => *units as u64,
        Expr::Literal(ScalarValue::U64 { units, .. }) => *units,
        Expr::Column { id, data_type } => {
            if let Some(definition) = context.definitions.get(id) {
                return wide_integer(definition, context, kernel);
            }
            let layout = context.column(*id)?.layout;
            let (source, row) = context.source(*id);
            if source.rows.capacity == 0 {
                return Ok("vec2u(0u)".into());
            }
            let (value, width) =
                kernel.load_fixed(layout, *data_type, row.unwrap_or(kernel.source_row))?;
            return Ok(if width == 1 {
                format!("vec2u({value}, 0u)")
            } else {
                value
            });
        }
        _ => bail!("expected a stored 64-bit integer or literal"),
    };
    let low = kernel.parameter(bits as u32);
    let high = kernel.parameter((bits >> 32) as u32);
    Ok(format!("vec2u({low}, {high})"))
}

fn lower(expr: &Expr, context: &PipelineContext<'_>, kernel: &mut KernelBuilder) -> Result<String> {
    if let Expr::Dictionary { code, .. } = expr {
        return lower_word(code, context, kernel);
    }
    let ty = expr.data_type();
    ensure!(
        ty != DataType::Utf8,
        "text predicates are not supported yet"
    );
    ensure!(
        ty.fixed_width_bytes() == Some(4),
        "unsupported scalar type: {ty:?}"
    );
    let word = match expr {
        Expr::Column { id, .. } => {
            if let Some(definition) = context.definitions.get(id) {
                return lower(definition, context, kernel);
            }

            context.load_word(kernel, *id, kernel.source_row)?
        }
        Expr::Literal(value) => kernel.parameter(literal(value)?),
        Expr::Case {
            branches,
            otherwise,
        } => {
            // WGSL select evaluates both operands. Suppress side effects in
            // inactive CASE arms, including later WHEN tests.
            if !context.checked.is_empty() {
                let mut remaining = context.guard.to_owned();
                let mut arms = Vec::new();
                for (condition, result) in branches {
                    let test = lower(
                        condition,
                        &PipelineContext {
                            guard: &remaining,
                            ..*context
                        },
                        kernel,
                    )?;
                    let active = format!("({remaining} && {test})");
                    let yes = lower(
                        result,
                        &PipelineContext {
                            guard: &active,
                            ..*context
                        },
                        kernel,
                    )?;
                    remaining = format!("({remaining} && !{test})");
                    arms.push((test, yes));
                }
                let mut value = lower(
                    otherwise,
                    &PipelineContext {
                        guard: &remaining,
                        ..*context
                    },
                    kernel,
                )?;
                for (test, yes) in arms.into_iter().rev() {
                    value = format!("select({value}, {yes}, {test})");
                }
                return Ok(value);
            }
            let mut value = lower(otherwise, context, kernel)?;
            for (condition, result) in branches.iter().rev() {
                let test = lower(condition, context, kernel)?;
                let yes = lower(result, context, kernel)?;
                value = format!("select({value}, {yes}, {test})");
            }
            return Ok(value);
        }
        Expr::Unary {
            op:
                UnaryOp::Frequency {
                    slot,
                    preserve_empty,
                },
            expr,
            ..
        } => {
            let key = lower_word(expr, context, kernel)?;
            let count = super::subquery::lookup(context, kernel, *slot, key, None)?;
            return Ok(if *preserve_empty {
                format!("max(1u, {count})")
            } else {
                count
            });
        }
        Expr::Unary {
            op: UnaryOp::AboveAverage(slot),
            expr,
            ..
        } => {
            let Some(super::subquery::Input::Average { sum, count }) = context.inputs.get(*slot)
            else {
                bail!("missing scalar average")
            };
            if matches!(sum.layout, super::BufferLayout::Constant(None)) {
                return Ok("false".into());
            }
            let (sum, _) = kernel.load_fixed(sum.layout, sum.data_type, "0u")?;
            let (count, _) = kernel.load_fixed(count.layout, count.data_type, "0u")?;
            let x = lower_word(expr, context, kernel)?;
            let signed = expr.data_type().is_signed_integer();
            kernel.include(super::aggregate::WIDE_PRODUCT);
            kernel.include(include_str!("scaled.wgsl"));
            return Ok(format!(
                "({count} != 0u && compare_scaled(times_count({x}, {count}, {signed}), 1u, {sum}, 1u, {signed}) > 0)"
            ));
        }
        Expr::Unary {
            op: UnaryOp::InSet(slot),
            expr,
            ..
        } => {
            let value = lower_word(expr, context, kernel)?;
            return super::subquery::contains(context, kernel, *slot, value);
        }
        Expr::Unary {
            op:
                UnaryOp::CompareScalar {
                    slot,
                    op,
                    left_factor,
                    right_factor,
                },
            expr,
            ..
        } => {
            let value = wide_integer(expr, context, kernel)?;
            return super::subquery::compare(
                context,
                kernel,
                *slot,
                *op,
                value,
                [*left_factor, *right_factor],
            );
        }
        Expr::Unary {
            op: UnaryOp::Year,
            expr,
            ..
        } => {
            let date = lower(expr, context, kernel)?;
            kernel.include(include_str!("year.wgsl"));
            return Ok(format!("calendar_year({date})"));
        }
        Expr::Unary {
            op: UnaryOp::Not,
            expr,
            ..
        } => {
            let value = lower(expr, context, kernel)?;
            return Ok(format!("(!{value})"));
        }
        Expr::Binary {
            left, op, right, ..
        } => {
            let token = match op {
                BinaryOp::BelowAverage {
                    multiplier,
                    divisor,
                } => {
                    let Expr::Column { id, .. } = right.as_ref() else {
                        bail!("expected grouped AVG")
                    };
                    let (source, row) = context.source(*id);
                    if source.rows.capacity == 0 {
                        return Ok("false".into());
                    }
                    let super::ColumnValue::Average { sum, count } = &source.column(*id)?.value
                    else {
                        bail!("expected AVG state")
                    };
                    let row = row.unwrap_or(kernel.source_row);
                    let (sum, _) = kernel.load_fixed(sum.layout, sum.data_type, row)?;
                    let (count, _) = kernel.load_fixed(count.layout, count.data_type, row)?;
                    let x = lower_word(left, context, kernel)?;
                    let signed = left.data_type().is_signed_integer();
                    kernel.include(super::aggregate::WIDE_PRODUCT);
                    kernel.include(include_str!("scaled.wgsl"));
                    let a = kernel.parameter(*divisor);
                    let b = kernel.parameter(*multiplier);
                    // count is unsigned even for a signed quantity.
                    return Ok(format!(
                        "(compare_scaled(times_count({x}, {count}, {signed}), {a}, {sum}, {b}, {signed}) < 0)"
                    ));
                }
                BinaryOp::AboveSum {
                    multiplier,
                    divisor,
                } => {
                    let lhs = lower_word(left, context, kernel)?;
                    let rhs = wide_integer(right, context, kernel)?;
                    let signed = left.data_type().is_signed_integer();
                    kernel.include(super::aggregate::WIDE_PRODUCT);
                    kernel.include(include_str!("scaled.wgsl"));
                    let a = kernel.parameter(*divisor);
                    let b = kernel.parameter(*multiplier);
                    return Ok(format!(
                        "(compare_scaled(times_count({lhs}, 1u, {signed}), {a}, {rhs}, {b}, {signed}) > 0)"
                    ));
                }
                BinaryOp::HasDifferent(slot) => {
                    let key = lower_word(left, context, kernel)?;
                    let value = lower_word(right, context, kernel)?;
                    return super::subquery::lookup(context, kernel, *slot, key, Some(value));
                }
                BinaryOp::Like => {
                    let (Expr::Column { id, .. }, Expr::Literal(ScalarValue::Utf8(pattern))) =
                        (left.as_ref(), right.as_ref())
                    else {
                        bail!("expected text column and literal pattern")
                    };
                    let value = context.column(*id)?;
                    let pattern = super::kernel::LikePattern::new(pattern);
                    if let Some(dictionary) = &value.dictionary {
                        let code = context.load_word(kernel, *id, kernel.source_row)?;
                        return Ok(kernel.membership(
                            &code,
                            dictionary.values().iter().map(|s| pattern.matches(s)),
                        ));
                    }
                    let super::BufferLayout::Utf8 {
                        offsets, values, ..
                    } = value.layout
                    else {
                        bail!("expected UTF-8 storage")
                    };
                    let row = context.source(*id).1.unwrap_or(kernel.source_row);
                    return kernel.text_match(offsets, values, row, &pattern);
                }
                BinaryOp::Add => "+",
                BinaryOp::Subtract => "-",
                BinaryOp::Multiply => "*",
                BinaryOp::Divide => "/",
                BinaryOp::Modulo => "%",
                BinaryOp::Equal => "==",
                BinaryOp::NotEqual => "!=",
                BinaryOp::LessThan => "<",
                BinaryOp::LessThanOrEqual => "<=",
                BinaryOp::GreaterThan => ">",
                BinaryOp::GreaterThanOrEqual => ">=",
                BinaryOp::And => "&&",
                BinaryOp::Or => "||",
            };

            let operand = left.data_type();
            if operand == DataType::Utf8 && matches!(op, BinaryOp::Equal | BinaryOp::NotEqual) {
                let (id, label) = match (left.as_ref(), right.as_ref()) {
                    (Expr::Column { id, .. }, Expr::Literal(ScalarValue::Utf8(label)))
                    | (Expr::Literal(ScalarValue::Utf8(label)), Expr::Column { id, .. }) => {
                        (*id, label)
                    }
                    _ => bail!("expected dictionary column and literal"),
                };
                let dictionary = context.column(id)?.dictionary.as_ref().ok_or_else(|| {
                    anyhow::anyhow!("text predicates require dictionary encoding")
                })?;
                let Some(code) = dictionary.values().iter().position(|x| x == label) else {
                    return Ok(matches!(op, BinaryOp::NotEqual).to_string());
                };
                let value = context.load_word(kernel, id, kernel.source_row)?;
                let code = kernel.parameter(u32::try_from(code)?);
                return Ok(format!("({value} {token} {code})"));
            }
            if matches!(operand, DataType::Integer { .. }) && operand.fixed_width_bytes() == Some(8)
            {
                let lhs = wide_integer(left, context, kernel)?;
                let rhs = wide_integer(right, context, kernel)?;
                let signed = operand.is_signed_integer();
                kernel.include(
                    "
fn compare_integer(a: vec2u, b: vec2u, is_signed: bool) -> i32 {
    let mask = select(0u, 0x80000000u, is_signed);
    if a.y != b.y { return select(1, -1, (a.y ^ mask) < (b.y ^ mask)); }
    return i32(a.x > b.x) - i32(a.x < b.x);
}",
                );
                return Ok(format!(
                    "(compare_integer({lhs}, {rhs}, {signed}) {token} 0)"
                ));
            }

            let lhs = lower(left, context, kernel)?;
            let rhs = lower(right, context, kernel)?;

            if context.checked.contains(&expr) {
                let function = checked_arithmetic(kernel, *op, ty.is_signed_integer())?;
                return Ok(format!("{function}({lhs}, {rhs}, {})", context.guard));
            }
            return Ok(format!("({lhs} {token} {rhs})"));
        }
        _ => bail!("unsupported filter expression: {expr:?}"),
    };

    Ok(match ty {
        DataType::Boolean => format!("({word} != 0u)"),
        ty if ty.is_signed_integer() || ty == DataType::Date => format!("i32({word})"),
        _ => word,
    })
}

// Keep checks inside the expression, so row guards and short-circuit
// predicates execute before any atomic store. A failed row can finish with
// a placeholder value because readback rejects the entire result.
fn checked_arithmetic(kernel: &mut KernelBuilder, op: BinaryOp, signed: bool) -> Result<String> {
    use super::{BufferId, kernel::Access};
    let flag = kernel.bind(BufferId::OVERFLOW, Access::Atomic)?;
    let ty = if signed { "i32" } else { "u32" };
    let (name, setup, overflow, value) = match (op, signed) {
        // Overflow flips the sign of a sum of like signs, or of a
        // difference of unlike signs. Compute low bits in unsigned words.
        (BinaryOp::Add, true) => (
            "add",
            "let v = i32(u32(a) + u32(b));",
            "((a ^ v) & (b ^ v)) < 0",
            "v",
        ),
        (BinaryOp::Subtract, true) => (
            "sub",
            "let v = i32(u32(a) - u32(b));",
            "((a ^ b) & (a ^ v)) < 0",
            "v",
        ),
        (BinaryOp::Add, false) => ("add", "let v = a + b;", "v < a", "v"),
        (BinaryOp::Subtract, false) => ("sub", "", "a < b", "a - b"),
        (BinaryOp::Multiply, _) => {
            kernel.include(super::aggregate::WIDE_PRODUCT);
            if signed {
                (
                    "mul",
                    "let v = wide_product(u32(a), u32(b), true);",
                    "v.y != select(0u, 0xffffffffu, i32(v.x) < 0)",
                    "i32(v.x)",
                )
            } else {
                (
                    "mul",
                    "let v = wide_product(a, b, false);",
                    "v.y != 0u",
                    "v.x",
                )
            }
        }
        (BinaryOp::Divide, true) => ("div", "", "u32(a) == 0x80000000u && b == -1", "a / b"),
        _ => bail!("unexpected checked operator {op:?}"),
    };
    let function = format!("checked_{name}_{ty}");
    kernel.include(&format!(
        "
fn {function}(a: {ty}, b: {ty}, enabled: bool) -> {ty} {{
    {setup}
    if {overflow} {{
        if enabled {{ atomicStore(&{flag}[0], 1u); }}
        return {ty}(0);
    }}
    return {value};
}}"
    ));
    Ok(function)
}
