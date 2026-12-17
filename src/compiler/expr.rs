use anyhow::{Result, bail, ensure};

use super::{
    BufferLayout, MaterializedColumn,
    compile::{ColumnValue, Compiler},
    kernel::KernelBuilder,
};
use crate::{
    DataType, IntegerType, ScalarValue,
    query::expr::{BinaryOp, Expr, UnaryOp},
};

pub(super) fn lower(
    expr: &Expr,
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
) -> Result<String> {
    let word = match expr {
        Expr::Column { id, .. } => match compiler.column(*id)? {
            ColumnValue::Computed(expr) => return lower(expr, compiler, kernel),
            ColumnValue::Materialized(MaterializedColumn {
                layout: BufferLayout::Words { values, bits },
                dictionary: None,
            }) => {
                ensure!(*bits <= 32, "unsupported filter width: {bits}");
                kernel.load(*values, *bits)?
            }
            ColumnValue::Materialized(_) => bail!("text predicates are not supported yet"),
        },
        Expr::Literal(value) => kernel.parameter(match value {
            ScalarValue::I32 { units, .. } | ScalarValue::Date(units) => *units as u32,
            ScalarValue::U32 { units, .. } => *units,
            ScalarValue::Boolean(value) => u32::from(*value),
            _ => bail!("unsupported filter literal: {value}"),
        }),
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

    Ok(match expr.data_type() {
        DataType::Integer {
            kind: IntegerType::I32,
            ..
        }
        | DataType::Date => format!("i32({word})"),
        DataType::Integer {
            kind: IntegerType::U32,
            ..
        } => word,
        DataType::Boolean => format!("({word} != 0u)"),
        ty => bail!("unsupported filter type: {ty:?}"),
    })
}

pub(super) fn encode_word(value: &str, ty: DataType) -> Result<String> {
    let out = match ty {
        DataType::Boolean => format!("select(0u, 1u, {value})"),
        DataType::Integer {
            kind: IntegerType::I32,
            ..
        }
        | DataType::Date => format!("bitcast<u32>({value})"),
        DataType::Integer {
            kind: IntegerType::U32,
            ..
        } => value.to_owned(),
        _ => bail!("unsupported output type: {ty:?}"),
    };

    Ok(out)
}
