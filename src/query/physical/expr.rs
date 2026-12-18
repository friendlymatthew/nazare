use super::plan::ExprId;
use crate::{
    DataType, IntegerType, ScalarValue,
    query::expr::{BinaryOp, Expr},
    storage::{Column, ColumnDomain},
};
use anyhow::{Result, ensure};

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

fn integer_bounds(ty: DataType) -> Option<ColumnDomain> {
    let DataType::Integer { kind, .. } = ty else {
        return None;
    };
    let (min, max) = match kind {
        IntegerType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX)),
        IntegerType::U32 => (0, i128::from(u32::MAX)),
        _ => return None,
    };
    Some(ColumnDomain { min, max })
}

// SUM widens after evaluating each row, so even intermediate products must fit a word.
pub(super) fn result_domain(
    op: BinaryOp,
    ty: DataType,
    left: Option<ColumnDomain>,
    right: Option<ColumnDomain>,
) -> Result<Option<ColumnDomain>> {
    let (Some(bounds), Some(a), Some(b)) = (integer_bounds(ty), left, right) else {
        return Ok(None);
    };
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
        _ => return Ok(None),
    };
    if min < bounds.min || max > bounds.max {
        // ordinary integer operations retain their existing wrapping semantics
        ensure!(
            matches!(ty, DataType::Integer { scale: 0, .. }),
            "scaled arithmetic may overflow a 32-bit value"
        );
        return Ok(Some(bounds));
    }
    Ok(Some(ColumnDomain { min, max }))
}
