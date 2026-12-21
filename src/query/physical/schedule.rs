use super::plan::*;
use crate::query::{expr::Expr, logical::ColumnId};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    pub rows: usize,
    pub lanes: usize,
}

impl Grid {
    pub(crate) fn block(rows: usize) -> Self {
        Self {
            rows,
            lanes: super::scheduler::BLOCK,
        }
    }

    /// Block kernels reserve one additional word for the uniform block count.
    pub(crate) fn check_shared(
        self,
        limits: crate::gpu::GpuLimits,
        words_per_lane: usize,
        operation: &str,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            (self.lanes * words_per_lane + 1) * 4 <= limits.max_workgroup_storage_bytes,
            "insufficient workgroup memory for {operation}"
        );
        Ok(())
    }

    pub fn blocks(self) -> usize {
        self.rows.div_ceil(self.lanes)
    }

    /// Each successive level consumes one total per block of the previous level.
    pub(crate) fn levels(self) -> impl Iterator<Item = Grid> {
        std::iter::successors(Some(self), |grid| {
            (grid.lanes > 1 && grid.blocks() > 1).then(|| Grid {
                rows: grid.blocks(),
                ..*grid
            })
        })
    }

    pub fn workgroups(self) -> u32 {
        self.blocks().min(65535) as u32
    }
}

pub use crate::query::logical::OrderKey as OrderColumn;

/// A pass compares these keys together, using the previous pass's rank to break ties.
#[derive(Debug)]
pub struct OrderPass {
    pub keys: Vec<OrderColumn>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopKStrategy {
    /// Retain power-of-two lists that can be reduced in shared memory.
    Block { width: usize },
    /// Merge sorted runs in parallel, retaining at most K IDs per run.
    Merge,
}

#[derive(Debug)]
pub struct TopKSchedule {
    pub order: OrderSchedule,
    pub strategy: TopKStrategy,
    pub limit: u32,
}

/// Sort a block of row ids in shared memory, then merge pairs of sorted runs.
#[derive(Debug)]
pub struct OrderSchedule {
    pub passes: Vec<OrderPass>,
    pub grid: Grid,
    pub merge_widths: Vec<u32>,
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
        /// First pass only. The grid covers ceil(input rows / rows per lane).
        rows_per_lane: usize,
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
    OrderedJoin(OrderedJoinSchedule),
}

#[derive(Debug, PartialEq, Eq)]
pub struct OrderedJoinSchedule {
    pub index: Grid,
    pub reduce: Grid,
    pub capacity: usize,
    pub projected: Vec<ColumnId>,
    pub output: GroupOutput,
    pub bindings: usize,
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
}

/// One dense table per stripe, shared by the lanes of a workgroup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalGroups {
    pub stripes: usize,
    pub workgroups: u32,
}

#[derive(Debug)]
pub struct GroupSchedule {
    pub local: Option<LocalGroups>,
    /// Restrict clearing, probing and compaction to a GPU-sized prefix.
    pub dynamic_hash: bool,
    pub max_groups: usize,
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
        self.max_groups.min(self.buckets())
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
