use super::plan::*;
use crate::query::{expr::Expr, logical::ColumnId};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub lanes: usize,
}

impl Grid {
    pub fn blocks(self) -> usize {
        self.rows.div_ceil(self.lanes)
    }

    pub fn workgroups(self) -> u32 {
        self.blocks().min(65535) as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderSource {
    Projection(usize),
    GroupKey(ColumnId),
    State(AccumulatorId),
    /// Materialize the rounded float64 key from this sum and the row count.
    Average(AccumulatorId),
}

impl From<FinalizeExpr> for OrderSource {
    fn from(value: FinalizeExpr) -> Self {
        match value {
            FinalizeExpr::Key(id) => Self::GroupKey(id),
            FinalizeExpr::State(id) => Self::State(id),
            FinalizeExpr::Average { sum, .. } => Self::Average(sum),
        }
    }
}

#[derive(Debug)]
pub struct OrderColumn {
    pub source: OrderSource,
    pub descending: bool,
}

/// A pass compares these keys together, using the previous pass's rank to break ties.
#[derive(Debug)]
pub struct OrderPass {
    pub keys: Vec<OrderColumn>,
}

/// Sort a block of row ids in shared memory, then merge pairs of sorted runs.
#[derive(Debug)]
pub struct OrderSchedule {
    pub passes: Vec<OrderPass>,
    pub grid: Grid,
    pub merge_widths: Vec<u32>,
}

impl Pipeline<'_> {
    pub(super) fn output_capacity(&self) -> anyhow::Result<usize> {
        Ok(match &self.output {
            Output::Order(schedule) => schedule.grid.rows,
            Output::Materialize(_) => {
                let Input::Scan { row_count, .. } = self.input else {
                    anyhow::bail!("expected scan input")
                };

                row_count
            }
            Output::Aggregate(plan) => match &plan.schedule {
                AggregateSchedule::Grouped { execution, .. } => match execution {
                    GroupExecution::Empty => 0,
                    GroupExecution::Buckets(groups) => groups.output_capacity(),
                },
                _ => 1,
            },
        })
    }
}

#[derive(Debug)]
pub struct AggregateInput<'a> {
    pub predicates: Vec<&'a Expr>,
    pub expressions: Vec<&'a Expr>,
}

#[derive(Debug)]
pub enum AggregateSchedule<'a> {
    Metadata {
        input: AggregateInput<'a>,
        values: Vec<Option<u64>>,
    },
    Reduce {
        input: AggregateInput<'a>,
        rows: Grid,
        partials: Vec<Grid>,
    },
    Grouped {
        input: AggregateInput<'a>,
        keys: &'a [ColumnId],
        execution: GroupExecution,
    },
}

#[derive(Debug)]
pub enum GroupExecution {
    Empty,
    Buckets(GroupSchedule),
}

#[derive(Debug, PartialEq, Eq)]
pub struct DenseKey {
    pub base: i64,
    pub radix: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub enum GroupMethod {
    Dense(Vec<DenseKey>),
    Hash,
    Sort(SortSchedule),
}

#[derive(Debug, PartialEq, Eq)]
pub struct RadixDigit {
    pub key: ColumnId,
    pub base: u32,
    pub bit: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SortSchedule {
    // least significant digit first, skip radix passes for ordered inputs
    pub digits: Vec<RadixDigit>,
    pub scans: Vec<Grid>,
}

#[derive(Debug)]
pub struct GroupSchedule {
    pub method: GroupMethod,
    pub aggregate: Grid,
    pub compact: Grid,
    pub output: GroupOutput,
    pub projected: Vec<ColumnId>,
}

impl GroupMethod {
    // sparse buckets identify the key tuple by a representative input row
    pub fn header_words(&self) -> usize {
        usize::from(!matches!(self, Self::Dense(_)))
    }
}

impl GroupSchedule {
    pub fn buckets(&self) -> usize {
        self.compact.rows
    }

    pub fn output_capacity(&self) -> usize {
        self.aggregate.rows.min(self.buckets())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupOutput {
    Keys,
    States,
    KeysAndStates,
}

impl<'a> AggregateSchedule<'a> {
    pub fn input(&self) -> &AggregateInput<'a> {
        match self {
            Self::Metadata { input, .. }
            | Self::Reduce { input, .. }
            | Self::Grouped { input, .. } => input,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TempId(pub usize);

#[derive(Debug, PartialEq, Eq)]
pub enum Temp {
    Words(usize),
    AtomicCounter,
    ByteCount(WriteId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Selection {
    pub bitmap: TempId,
    pub offsets: TempId,
    pub lanes: usize,
}

#[derive(Debug)]
pub enum Placement<'a> {
    Direct,
    Selected(Selection),
    Atomic {
        count: TempId,
        local: bool,
        predicates: Vec<&'a Expr>,
    },
}

#[derive(Debug)]
pub enum ProjectionOp<'a> {
    Select {
        selection: Selection,
        predicates: Vec<&'a Expr>,
    },
    Scan {
        values: TempId,
        totals: TempId,
    },
    AddOffsets {
        values: TempId,
        offsets: TempId,
    },
    Project {
        placement: Placement<'a>,
        writes: Vec<WriteId>,
    },
    TextLengths {
        write: WriteId,
        bitmap: TempId,
        lengths: TempId,
    },
    ScatterText {
        write: WriteId,
        selection: Selection,
        lengths: TempId,
    },
}

#[derive(Debug, Default)]
pub enum ProjectionRows<'a> {
    #[default]
    Input,
    Empty {
        predicates: Vec<&'a Expr>,
    },
    Computed(TempId),
}

#[derive(Debug, Default)]
pub struct ProjectionSchedule<'a> {
    pub temps: Vec<Temp>,
    pub stages: Vec<(Grid, ProjectionOp<'a>)>,
    pub rows: ProjectionRows<'a>,
    // distinct fields can share storage while retaining their own dictionaries
    pub aliases: BTreeMap<WriteId, WriteId>,
}
