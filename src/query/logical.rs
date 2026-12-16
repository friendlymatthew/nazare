use std::ops::ControlFlow;

use crate::{DataType, ScalarValue, catalog::TableId, storage::FieldRef};

/// this is global at the query level!
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnId(pub(super) u32);

/// a logical field associates a query-specific column identity with its field
///
/// we can't use field because that same stored field can appear multiple times in a query
///
/// Suppose:
///     select a.price, b.price
///     from orders a
///     join orders b on a.id = b.id
///
/// both a.price and b.price reference the same stored field,
/// but they represent different logical values
#[derive(Debug, Clone)]
pub struct LogicalField {
    pub id: ColumnId,
    pub field_ref: FieldRef,
}

/// a scan column connects a logical column in a query to its original column in a table
///
/// you can think of it as a simple mapping between the logical plan and the
/// stored table's column order
#[derive(Debug, Clone)]
pub struct ScanColumn {
    pub output: LogicalField,
    pub source_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    // arithmetic
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,

    // comparison
    Equal,
    NotEqual,
    LessThan,
    LessThanOrEqual,
    GreaterThan,
    GreaterThanOrEqual,

    // logical
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Not,
    Negate,
    IsNull,
    IsNotNull,
}

/// a scalar expression over the input's logical columns
#[derive(Debug, Clone)]
pub enum LogicalExpr {
    Column {
        id: ColumnId,
        data_type: DataType,
    },
    Literal(ScalarValue),
    Binary {
        left: Box<LogicalExpr>,
        op: BinaryOp,
        right: Box<LogicalExpr>,
        result_type: DataType,
    },
    Unary {
        op: UnaryOp,
        expr: Box<LogicalExpr>,
        result_type: DataType,
    },
    Cast {
        expr: Box<LogicalExpr>,
        target_type: DataType,
    },
}

impl LogicalExpr {
    pub fn data_type(&self) -> DataType {
        match self {
            Self::Column { data_type, .. } => *data_type,
            Self::Literal(value) => value.data_type(),
            Self::Binary { result_type, .. } | Self::Unary { result_type, .. } => *result_type,
            Self::Cast { target_type, .. } => *target_type,
        }
    }

    pub fn visit_columns(&self, visitor: &mut impl FnMut(ColumnId)) {
        match self {
            Self::Column { id, .. } => visitor(*id),
            Self::Literal(_) => {}
            Self::Unary { expr, .. } | Self::Cast { expr, .. } => {
                expr.visit_columns(visitor);
            }
            Self::Binary { left, right, .. } => {
                left.visit_columns(visitor);
                right.visit_columns(visitor);
            }
        }
    }
}

impl From<&LogicalField> for LogicalExpr {
    fn from(field: &LogicalField) -> Self {
        Self::Column {
            id: field.id,
            data_type: field.field_ref.data_type,
        }
    }
}

/// one projection output and the expression that produces it
#[derive(Debug, Clone)]
pub struct Assignment {
    pub output: LogicalField,
    pub expr: LogicalExpr,
}

#[derive(Debug, Clone)]
pub enum LogicalPlan {
    Scan {
        table: TableId,
        columns: Vec<ScanColumn>,
    },
    Filter {
        input: Box<LogicalPlan>,
        predicate: LogicalExpr,
    },
    Projection {
        input: Box<LogicalPlan>,
        assignments: Vec<Assignment>,
    },
}

impl LogicalPlan {
    /// visit output fields in order until the visitor breaks
    pub fn visit_outputs<'a, B>(
        &'a self,
        visitor: &mut impl FnMut(&'a LogicalField) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        match self {
            Self::Filter { input, .. } => input.visit_outputs(visitor),
            Self::Scan { columns, .. } => columns
                .iter()
                .try_for_each(|column| visitor(&column.output)),
            Self::Projection { assignments, .. } => assignments
                .iter()
                .try_for_each(|assignment| visitor(&assignment.output)),
        }
    }
}
