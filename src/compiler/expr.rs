use anyhow::{Result, bail, ensure};

use super::{BufferId, BufferLayout, MaterializedColumn, compile::Compiler, kernel::KernelBuilder};
use crate::{
    DataType, IntegerType, ScalarValue,
    query::expr::{BinaryOp, Expr, UnaryOp},
};

fn column(compiler: &Compiler<'_>, id: crate::query::logical::ColumnId) -> Result<(BufferId, u32)> {
    let MaterializedColumn {
        layout: BufferLayout::Words { values, bits },
        dictionary: None,
    } = compiler.column(id)?
    else {
        bail!("text predicates are not supported yet")
    };

    ensure!(*bits <= 32, "unsupported filter width: {bits}");

    Ok((*values, *bits))
}

fn literal(value: &ScalarValue) -> Result<u32> {
    Ok(match value {
        ScalarValue::I32 { units, .. } | ScalarValue::Date(units) => *units as u32,
        ScalarValue::U32 { units, .. } => *units,
        ScalarValue::Boolean(value) => u32::from(*value),
        _ => bail!("unsupported filter literal: {value}"),
    })
}

// a plan without dispatches must still reject unsupported scalar expressions
pub(super) fn validate(compiler: &Compiler<'_>, expressions: &[&Expr]) -> Result<()> {
    for &expr in expressions {
        match expr {
            Expr::Column { id, .. } => {
                if let Some(definition) = compiler.definitions.get(id) {
                    validate(compiler, &[definition])?;
                } else {
                    column(compiler, *id)?;
                }
            }
            Expr::Literal(value) => {
                literal(value)?;
            }
            Expr::Unary {
                op: UnaryOp::Not,
                expr,
                ..
            } => validate(compiler, &[expr])?,
            Expr::Binary { left, right, .. } => validate(compiler, &[left, right])?,
            _ => bail!("unsupported filter expression: {expr:?}"),
        }

        word_type(expr.data_type())?;
    }

    Ok(())
}

enum WordType {
    Signed,
    Unsigned,
    Boolean,
}

fn word_type(ty: DataType) -> Result<WordType> {
    Ok(match ty {
        DataType::Integer {
            kind: IntegerType::I32,
            ..
        }
        | DataType::Date => WordType::Signed,
        DataType::Integer {
            kind: IntegerType::U32,
            ..
        } => WordType::Unsigned,
        DataType::Boolean => WordType::Boolean,
        _ => bail!("unsupported scalar type: {ty:?}"),
    })
}

pub(super) fn condition(
    compiler: &Compiler<'_>,
    predicates: &[&Expr],
    kernel: &mut KernelBuilder,
) -> Result<String> {
    Ok(predicates
        .iter()
        .map(|p| lower(p, compiler, kernel))
        .collect::<Result<Vec<_>>>()?
        .join(" && "))
}

pub(super) fn lower_word(
    expr: &Expr,
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
) -> Result<String> {
    let value = lower(expr, compiler, kernel)?;
    encode_word(&value, expr.data_type())
}

fn lower(expr: &Expr, compiler: &Compiler<'_>, kernel: &mut KernelBuilder) -> Result<String> {
    let word = match expr {
        Expr::Column { id, .. } => {
            if let Some(definition) = compiler.definitions.get(id) {
                return lower(definition, compiler, kernel);
            }

            let (values, bits) = column(compiler, *id)?;

            kernel.load(values, bits)?
        }
        Expr::Literal(value) => kernel.parameter(literal(value)?),
        Expr::Unary {
            op: UnaryOp::Not,
            expr,
            ..
        } => {
            let value = lower(expr, compiler, kernel)?;
            return Ok(format!("(!{value})"));
        }
        Expr::Binary {
            left, op, right, ..
        } => {
            let token = match op {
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

            let lhs = lower(left, compiler, kernel)?;
            let rhs = lower(right, compiler, kernel)?;

            return Ok(format!("({lhs} {token} {rhs})"));
        }
        _ => bail!("unsupported filter expression: {expr:?}"),
    };

    Ok(match word_type(expr.data_type())? {
        WordType::Signed => format!("i32({word})"),
        WordType::Unsigned => word,
        WordType::Boolean => format!("({word} != 0u)"),
    })
}

fn encode_word(value: &str, ty: DataType) -> Result<String> {
    Ok(match word_type(ty)? {
        WordType::Boolean => format!("select(0u, 1u, {value})"),
        WordType::Signed => format!("bitcast<u32>({value})"),
        WordType::Unsigned => value.to_owned(),
    })
}
