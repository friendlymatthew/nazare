use super::logical::{ColumnId, LogicalField, SubqueryKind};
use crate::{DataType, ScalarValue};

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
    Like,
    HasDifferent(usize),
    AboveSum { multiplier: u32, divisor: u32 },
    BelowAverage { multiplier: u32, divisor: u32 },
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
    Year,
    IsNull,
    IsNotNull,
    InSet(usize),
    Frequency {
        slot: usize,
        preserve_empty: bool,
    },
    AboveAverage(usize),
    CompareScalar {
        slot: usize,
        op: BinaryOp,
        left_factor: u32,
        right_factor: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Read<T> {
    Column(T),
    Input(usize, SubqueryKind),
}

/// a scalar expression over the input's logical columns
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Column {
        id: ColumnId,
        data_type: DataType,
    },
    Literal(ScalarValue),
    Binary {
        left: Box<Expr>,
        op: BinaryOp,
        right: Box<Expr>,
        result_type: DataType,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
        result_type: DataType,
    },
    /// A computed code with a finite set of UTF-8 labels.
    Dictionary {
        code: Box<Expr>,
        labels: Vec<String>,
    },
    Case {
        branches: Vec<(Expr, Expr)>,
        otherwise: Box<Expr>,
    },
    Cast {
        expr: Box<Expr>,
        target_type: DataType,
    },
}

impl Expr {
    pub(super) fn binary(left: Self, op: BinaryOp, right: Self, result_type: DataType) -> Self {
        Self::Binary {
            left: Box::new(left),
            op,
            right: Box::new(right),
            result_type,
        }
    }

    /// Keep generated predicates shallow even for long literal lists.
    pub(super) fn combine(op: BinaryOp, terms: Vec<Self>) -> Option<Self> {
        debug_assert!(matches!(op, BinaryOp::And | BinaryOp::Or));
        fn build(op: BinaryOp, terms: &mut impl Iterator<Item = Expr>, n: usize) -> Option<Expr> {
            if n <= 1 {
                return terms.next();
            }
            let left = build(op, terms, n / 2)?;
            let right = build(op, terms, n - n / 2)?;
            Some(Expr::binary(left, op, right, DataType::Boolean))
        }
        let n = terms.len();
        build(op, &mut terms.into_iter(), n)
    }

    pub fn data_type(&self) -> DataType {
        match self {
            Self::Column { data_type, .. } => *data_type,
            Self::Literal(value) => value.data_type(),
            Self::Binary { result_type, .. } | Self::Unary { result_type, .. } => *result_type,
            Self::Dictionary { .. } => DataType::Utf8,
            Self::Case { otherwise, .. } => otherwise.data_type(),
            Self::Cast { target_type, .. } => *target_type,
        }
    }

    /// Whether a null operand always makes the result null.
    pub(super) fn is_strict(&self) -> bool {
        match self {
            Self::Column { .. } | Self::Literal(_) => true,
            Self::Case { .. } | Self::Dictionary { .. } => false,
            Self::Unary { op, expr, .. } => {
                matches!(op, UnaryOp::Not | UnaryOp::Negate | UnaryOp::Year) && expr.is_strict()
            }
            Self::Cast { expr, .. } => expr.is_strict(),
            Self::Binary {
                left, op, right, ..
            } => {
                !matches!(op, BinaryOp::And | BinaryOp::Or) && left.is_strict() && right.is_strict()
            }
        }
    }

    pub fn visit_columns(&self, visitor: &mut impl FnMut(ColumnId)) {
        self.visit_reads(&mut |read| {
            if let Read::Column(id) = read {
                visitor(id);
            }
        });
    }

    pub(crate) fn visit_reads(&self, visitor: &mut impl FnMut(Read<ColumnId>)) {
        match self {
            Self::Column { id, .. } => visitor(Read::Column(*id)),
            Self::Literal(_) => {}
            Self::Dictionary { code, .. } => code.visit_reads(visitor),
            Self::Case {
                branches,
                otherwise,
            } => {
                for (condition, result) in branches {
                    condition.visit_reads(visitor);
                    result.visit_reads(visitor);
                }
                otherwise.visit_reads(visitor);
            }
            Self::Unary { op, expr, .. } => {
                match *op {
                    UnaryOp::Frequency { slot, .. } => {
                        visitor(Read::Input(slot, SubqueryKind::Frequencies))
                    }
                    UnaryOp::AboveAverage(slot) => {
                        visitor(Read::Input(slot, SubqueryKind::Average))
                    }
                    UnaryOp::InSet(slot) => visitor(Read::Input(slot, SubqueryKind::Membership)),
                    UnaryOp::CompareScalar { slot, .. } => {
                        visitor(Read::Input(slot, SubqueryKind::Scalar))
                    }
                    _ => {}
                }
                expr.visit_reads(visitor);
            }
            Self::Cast { expr, .. } => {
                expr.visit_reads(visitor);
            }
            Self::Binary {
                left, right, op, ..
            } => {
                if let BinaryOp::HasDifferent(slot) = op {
                    visitor(Read::Input(*slot, SubqueryKind::Different));
                }
                left.visit_reads(visitor);
                right.visit_reads(visitor);
            }
        }
    }
}

impl From<&LogicalField> for Expr {
    fn from(field: &LogicalField) -> Self {
        Self::Column {
            id: field.id,
            data_type: field.field_ref.data_type,
        }
    }
}
