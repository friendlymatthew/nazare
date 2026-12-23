use super::plan::ExprId;
use super::planner::Rows;
use crate::{
    DataType, IntegerType, ScalarValue,
    query::expr::{BinaryOp, Expr},
    storage::{Column, ColumnDomain},
};
use anyhow::{Context, Result, ensure};

/// expressions registered together are evaluated in the same row scope
#[derive(Default)]
pub(super) struct ExprPlanner<'a> {
    expressions: Vec<&'a Expr>,
}

impl<'a> ExprPlanner<'a> {
    pub(super) fn register(&mut self, expr: &'a Expr) -> ExprId {
        if let Some(index) = self
            .expressions
            .iter()
            .position(|&existing| existing == expr)
        {
            return ExprId(index);
        }

        let id = ExprId(self.expressions.len());

        self.expressions.push(expr);

        id
    }

    pub(super) fn finish(self) -> Vec<&'a Expr> {
        self.expressions
    }
}

pub(super) fn scan_domain(column: &Column) -> Option<ColumnDomain> {
    if column.row_count() == 0 {
        return None;
    }

    column
        .domain()
        .or_else(|| integer_bounds(column.field().data_type))
}

pub(super) fn literal_domain(value: &ScalarValue) -> Option<ColumnDomain> {
    let units = match value {
        ScalarValue::I32 { units, .. } => i128::from(*units),
        ScalarValue::U32 { units, .. } => i128::from(*units),
        _ => return None,
    };

    Some(ColumnDomain {
        min: units,
        max: units,
    })
}

pub(super) fn integer_bounds(ty: DataType) -> Option<ColumnDomain> {
    let DataType::Integer { kind, .. } = ty else {
        return None;
    };

    let (min, max) = match kind {
        IntegerType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        IntegerType::U32 => (0, i128::from(u32::MAX)),
        IntegerType::I64 => (i128::from(i64::MIN), i128::from(i64::MAX)),
        IntegerType::U64 => (0, i128::from(u64::MAX)),
    };

    Some(ColumnDomain { min, max })
}

pub(super) enum ExprRange {
    Word(Option<ColumnDomain>),
    Wide(ColumnDomain),
}

impl<'a> Rows<'a> {
    pub(super) fn check_sum_range(
        &mut self,
        arg: &'a Expr,
        domain: ColumnDomain,
        ty: DataType,
    ) -> Result<()> {
        let bounds = integer_bounds(ty).context("expected an integer sum")?;
        let rows = i128::from(u32::try_from(self.row_count()?)?);
        // A single group may contain the entire input.
        if domain.min * rows >= bounds.min && domain.max * rows <= bounds.max {
            return Ok(());
        }
        ensure!(
            self.product_fits(arg, bounds.max)?,
            "integer sum may overflow a 64-bit value"
        );
        Ok(())
    }

    // sum |a*b| <= sum |a| * max |b|, in either direction. Divide the
    // remaining budget so even deeply nested products cannot overflow here.
    fn product_fits(&mut self, expr: &'a Expr, budget: i128) -> Result<bool> {
        match expr {
            Expr::Column { id, .. } => Ok(self
                .scan_abs_sum(*id)
                .is_some_and(|n| i128::from(n) <= budget)),
            Expr::Binary {
                left,
                op: BinaryOp::Multiply,
                right,
                ..
            } => {
                for (factor, other) in [(left, right), (right, left)] {
                    if let Some(range) = self.resolve(other)? {
                        let magnitude = range.min.abs().max(range.max.abs());
                        if magnitude == 0 || self.product_fits(factor, budget / magnitude)? {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }
}

pub(super) fn result_range(
    op: BinaryOp,
    ty: DataType,
    left: Option<ColumnDomain>,
    right: Option<ColumnDomain>,
) -> Result<ExprRange> {
    let Some(bounds) = integer_bounds(ty) else {
        return Ok(ExprRange::Word(None));
    };

    // Missing statistics cannot prove a word operation safe. Arithmetic
    // operands have the same integer representation as the result.
    let a = left.unwrap_or(bounds);
    let b = right.unwrap_or(bounds);
    let (min, max) = match op {
        BinaryOp::Add => (a.min + b.min, a.max + b.max),
        BinaryOp::Subtract => (a.min - b.max, a.max - b.min),
        BinaryOp::Multiply => {
            let products = [a.min * b.min, a.min * b.max, a.max * b.min, a.max * b.max];

            (
                *products.iter().min().unwrap(),
                *products.iter().max().unwrap(),
            )
        }
        BinaryOp::Divide | BinaryOp::Modulo => {
            ensure!(
                b.min == b.max && b.min != 0,
                "expected a nonzero literal divisor"
            );

            if op == BinaryOp::Divide {
                let (x, y) = (a.min / b.min, a.max / b.min);
                (x.min(y), x.max(y))
            } else {
                let limit = b.min.abs() - 1;
                (a.min.clamp(-limit, 0), a.max.clamp(0, limit))
            }
        }
        _ => return Ok(ExprRange::Word(None)),
    };

    let domain = ColumnDomain { min, max };

    Ok(if min >= bounds.min && max <= bounds.max {
        ExprRange::Word(Some(domain))
    } else {
        ExprRange::Wide(domain)
    })
}
