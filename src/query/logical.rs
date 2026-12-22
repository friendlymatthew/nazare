use std::ops::ControlFlow;

use super::expr::Expr;
use crate::{catalog::TableId, storage::FieldRef};

/// this is global at the query level!
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColumnId(pub(super) u32);

#[cfg(test)]
impl ColumnId {
    pub(crate) fn test(id: u32) -> Self {
        Self(id)
    }
}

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

/// one projection output and the expression that produces it
#[derive(Debug, Clone)]
pub struct Assignment {
    pub output: LogicalField,
    pub expr: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AggregateFunction {
    Count,
    CountValid(Expr),
    Sum(Expr),
    Avg(Expr),
    Min(Expr),
    Max(Expr),
}

impl AggregateFunction {
    pub fn argument(&self) -> Option<&Expr> {
        match self {
            Self::Count => None,
            Self::CountValid(arg)
            | Self::Sum(arg)
            | Self::Avg(arg)
            | Self::Min(arg)
            | Self::Max(arg) => Some(arg),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AggregateOutput {
    pub field: LogicalField,
    pub value: AggregateValue,
}

#[derive(Debug, Clone)]
pub enum AggregateValue {
    Key(ColumnId),
    Function(AggregateFunction),
    DivideSum { arg: Expr, divisor: u64, scale: u8 },
    SumRatio { args: [Expr; 2], factor: u64 },
}

impl AggregateValue {
    pub fn arguments(&self) -> &[Expr] {
        match self {
            Self::Key(_) => &[],
            Self::Function(f) => f.argument().map_or(&[], std::slice::from_ref),
            Self::DivideSum { arg, .. } => std::slice::from_ref(arg),
            Self::SumRatio { args, .. } => args,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct OrderKey {
    pub column: ColumnId,
    pub descending: bool,
}

/// An equality is a lookup candidate. Keep its typed expression so a
/// different key can drive the lookup without losing this condition.
#[derive(Debug, Clone)]
pub struct JoinKey {
    pub left: ColumnId,
    pub right: ColumnId,
    pub predicate: Expr,
}

#[derive(Debug, Clone)]
pub enum LogicalPlan {
    /// Independent inputs, in dependency order. Predicates refer to these by slot.
    WithInputs {
        inputs: Vec<(SubqueryKind, LogicalPlan)>,
        body: Box<LogicalPlan>,
    },
    Limit {
        input: Box<LogicalPlan>,
        count: u32,
        offset: u32,
    },
    InnerJoin {
        /// For EXISTS, join against the distinct filtered right keys only.
        distinct_right: bool,
        left: Box<LogicalPlan>,
        right: Box<LogicalPlan>,
        /// Bound conditions, then residual predicates after key extraction.
        predicates: Vec<Expr>,
        keys: Vec<JoinKey>,
        columns: Vec<ColumnId>,
    },
    OrderBy {
        input: Box<LogicalPlan>,
        keys: Vec<OrderKey>,
    },
    Cte {
        slot: usize,
        qualifier: String,
        columns: Vec<ScanColumn>,
    },
    Scan {
        qualifier: String,
        table: TableId,
        columns: Vec<ScanColumn>,
    },
    Filter {
        input: Box<LogicalPlan>,
        predicate: Expr,
    },
    Aggregate {
        input: Box<LogicalPlan>,
        keys: Vec<ColumnId>,
        outputs: Vec<AggregateOutput>,
    },
    Projection {
        input: Box<LogicalPlan>,
        assignments: Vec<Assignment>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubqueryKind {
    Relation,
    Average,
    Membership,
    Frequencies,
    Different,
    Scalar,
}

impl LogicalPlan {
    /// visit output fields in order until the visitor breaks
    pub fn visit_outputs<'a, B>(
        &'a self,
        visitor: &mut dyn FnMut(&'a LogicalField) -> ControlFlow<B>,
    ) -> ControlFlow<B> {
        match self {
            Self::WithInputs { body, .. } => body.visit_outputs(visitor),
            Self::InnerJoin {
                left,
                right,
                columns,
                ..
            } => {
                let mut visit = |field: &'a LogicalField| {
                    if columns.contains(&field.id) {
                        visitor(field)
                    } else {
                        ControlFlow::Continue(())
                    }
                };
                left.visit_outputs(&mut visit)?;
                right.visit_outputs(&mut visit)
            }
            Self::Limit { input, .. }
            | Self::Filter { input, .. }
            | Self::OrderBy { input, .. } => input.visit_outputs(visitor),
            Self::Cte { columns, .. } | Self::Scan { columns, .. } => columns
                .iter()
                .try_for_each(|column| visitor(&column.output)),
            Self::Aggregate { outputs, .. } => outputs.iter().try_for_each(|o| visitor(&o.field)),
            Self::Projection { assignments, .. } => assignments
                .iter()
                .try_for_each(|assignment| visitor(&assignment.output)),
        }
    }
}
