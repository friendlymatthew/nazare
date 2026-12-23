use std::collections::BTreeMap;

use crate::{
    DataType, IntegerType,
    query::{
        expr::Expr,
        logical::{ColumnId, LogicalField},
    },
    storage::Column,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId(pub usize);

/// pipelines form a dependency graph through intermediate inputs
#[derive(Debug)]
pub struct PhysicalPlan<'a> {
    pub pipelines: Vec<Pipeline<'a>>,
    /// The pipeline whose relation is returned to the caller.
    pub root: PipelineId,
    pub(crate) inputs: Vec<(super::SubqueryLayout<'a>, PhysicalPlan<'a>)>,
    pub(crate) late_text: Vec<super::LateText<'a>>,
}

/// operations that share one input stream without materializing intermediate rows
#[derive(Debug)]
pub struct Pipeline<'a> {
    pub input: Input<'a>,
    /// Ordinary integer operations whose bounds require a per-row check.
    pub(crate) checked: Vec<&'a Expr>,
    // earlier projections referenced by other expressions, evaluated inline
    pub(crate) definitions: BTreeMap<ColumnId, &'a Expr>,
    pub output: Output<'a>,
}

#[derive(Debug)]
pub enum Input<'a> {
    Cte {
        slot: usize,
        schema: Box<super::RelationSchema<'a>>,
    },
    Scan {
        columns: Vec<PhysicalColumn<'a>>,
        row_count: usize,
    },
    /// The producer must precede this pipeline in the plan.
    Intermediate { pipeline: PipelineId },
}

#[derive(Debug)]
pub struct PhysicalColumn<'a> {
    pub output: &'a LogicalField,
    pub column: &'a Column,
}

#[derive(Debug)]
pub enum Output<'a> {
    Limit(u32),
    Page {
        offset: u32,
        count: u32,
        grid: super::Grid,
    },
    TopK(super::TopKSchedule),
    /// The pipeline input is the probe side. Semi-joins only store membership.
    Join(JoinPlan<'a>),
    /// Probe a unique-key table inside the aggregate's input kernel.
    DirectJoinAggregate {
        join: JoinPlan<'a>,
        aggregate: Box<AggregatePlan<'a>>,
    },
    OrderedJoinAggregate {
        join: JoinPlan<'a>,
        aggregate: Box<AggregatePlan<'a>>,
    },
    Aggregate(AggregatePlan<'a>),
    Materialize(ProjectionPlan<'a>),
    /// Preserve column storage and compact matching physical row IDs in logical order.
    Filter {
        grid: super::Grid,
        predicates: Vec<&'a Expr>,
    },
    /// Preserve the input buffers and produce a permutation of their row IDs.
    Order(super::OrderSchedule),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinStrategy {
    Direct,
    /// Expand contiguous probe ranges in parallel, in unspecified order.
    Ordered,
}

#[derive(Debug)]
pub struct JoinPlan<'a> {
    pub strategy: JoinStrategy,
    /// Build a direct-address table once from an immutable scan.
    pub(crate) prepare_lookup: bool,
    /// Bitmap of initial hash slots following the pair table, or zero.
    pub(crate) pair_bitmap_words: usize,
    pub semi: bool,
    pub build: PipelineId,
    pub build_key: ColumnId,
    pub probe_key: ColumnId,
    /// Second (build, probe) key for an open-addressed pair lookup.
    pub pair: Option<(ColumnId, ColumnId)>,
    /// Keep variable-width probe payloads in place and select row IDs.
    pub select_probe: bool,
    /// Evaluated against original input rows before inserting or probing.
    pub build_predicates: Vec<&'a Expr>,
    pub probe_predicates: Vec<&'a Expr>,
    pub residuals: JoinResiduals<'a>,
    pub columns: &'a [ColumnId],
    pub lookup: JoinLookup,
}

/// Conditions evaluated on a matched pair, before output compaction.
#[derive(Debug)]
pub enum JoinResiduals<'a> {
    Probe(Vec<&'a Expr>),
    Filter(Vec<Vec<&'a Expr>>),
}

/// Drop one contiguous run of constant bits so addressing stays cheap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JoinLookup {
    pub buckets: usize,
    pub base: u32,
    pub removed: u32,
    pub expected: u32,
}

impl JoinLookup {
    pub(super) fn pair_bitmap_words(self, probe_rows: usize, max_bytes: u64) -> usize {
        // An extra atomic per build row pays off only for many more probes.
        // Keep the ordinary layout if the extra words would exceed a limit.
        let words = self.buckets.div_ceil(32);
        let total = self.buckets as u64 + 1 + words as u64;
        if probe_rows > self.buckets && total <= (max_bytes / 4).min(u32::MAX.into()) {
            words
        } else {
            0
        }
    }

    pub(super) fn pair(rows: usize) -> Option<Self> {
        let buckets = rows.checked_mul(2)?;
        u32::try_from(buckets).ok()?;
        Some(Self {
            buckets,
            ..Self::default()
        })
    }

    pub(super) fn new(min: u32, max: u32, constant_bits: u32) -> Option<Self> {
        let mut best_span = max.wrapping_sub(min);
        let mut best = Self {
            base: min,
            ..Self::default()
        };
        // Leading constant bits do not shrink the span. Keep the highest
        // varying bit so shifts never reach the word width.
        let varying = !constant_bits;
        let mut runs = constant_bits & u32::MAX.checked_shr(varying.leading_zeros()).unwrap_or(0);
        while runs != 0 {
            let low = runs.trailing_zeros();
            let width = (runs >> low).trailing_ones();
            let removed = ((1 << width) - 1) << low;
            runs &= !removed;
            let keep = (1 << low) - 1;
            let pack = |word: u32| (word & keep) | ((word >> width) & !keep);
            let base = pack(min);
            // Signed ranges crossing zero wrap at the packed word width.
            let span = pack(max).wrapping_sub(base) & (u32::MAX >> width);
            if span < best_span {
                best_span = span;
                best.base = base;
                best.removed = removed;
                best.expected = min & removed;
            }
        }
        best.buckets = best_span.checked_add(1)? as usize;
        Some(best)
    }
}

#[derive(Debug)]
pub struct ProjectionPlan<'a> {
    pub schedule: super::ProjectionSchedule<'a>,
    pub expressions: Vec<&'a Expr>,
    pub writes: Vec<ProjectionWrite>,
    pub outputs: Vec<ProjectionOutput<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct WriteId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionWrite {
    Copy(ColumnId),
    Compute(ExprId),
}

#[derive(Debug)]
pub struct ProjectionOutput<'a> {
    pub field: &'a LogicalField,
    pub source: ProjectionSource,
    pub(super) domain: Option<crate::storage::ColumnDomain>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionSource {
    Existing(ColumnId),
    Written(WriteId),
}

#[derive(Debug)]
pub struct AggregatePlan<'a> {
    pub schedule: super::AggregateSchedule<'a>,
    pub accumulators: AccumulatorSet,
    pub outputs: Vec<PhysicalAggregateOutput<'a>>,
}

/// index into the expressions evaluated once per qualifying input row
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExprId(pub usize);

/// identifies a computation independently of its eventual buffer offset
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AccumulatorId(pub usize);

/// unique states in accumulator id order with the contributing row count first
#[derive(Debug)]
pub struct AccumulatorSet {
    states: Vec<Accumulator>,
}

impl AccumulatorSet {
    pub(super) fn new() -> Self {
        Self {
            states: vec![Accumulator::Count],
        }
    }

    pub(super) fn register(&mut self, accumulator: Accumulator) -> AccumulatorId {
        if let Some(index) = self.states.iter().position(|a| *a == accumulator) {
            return AccumulatorId(index);
        }

        let id = AccumulatorId(self.states.len());

        self.states.push(accumulator);

        id
    }

    pub fn as_slice(&self) -> &[Accumulator] {
        &self.states
    }

    pub(super) fn is_additive(&self) -> bool {
        self.states
            .iter()
            .all(|state| state.is_count() || state.is_sum())
    }

    pub(crate) fn words(&self) -> usize {
        self.states.iter().map(|state| state.words()).sum()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accumulator {
    Count,
    CountValid(ColumnId),
    Sum(ExprId, DataType),
    /// Multiply two words directly into the sum, without a temporary column.
    SumProduct {
        left: ExprId,
        right: ExprId,
        subtract: Option<(ExprId, ExprId)>,
        data_type: DataType,
    },
    Min(ExprId, DataType),
    Max(ExprId, DataType),
}

impl Accumulator {
    pub fn data_type(self) -> DataType {
        match self {
            Self::Count | Self::CountValid(_) => DataType::integer(IntegerType::U64, 0),
            Self::Sum(_, ty)
            | Self::SumProduct { data_type: ty, .. }
            | Self::Min(_, ty)
            | Self::Max(_, ty) => ty,
        }
    }

    pub(crate) fn is_count(self) -> bool {
        matches!(self, Self::Count | Self::CountValid(_))
    }

    pub(crate) fn is_sum(self) -> bool {
        matches!(self, Self::Sum(..) | Self::SumProduct { .. })
    }

    pub(crate) fn words(self) -> usize {
        if !self.is_count() && self.data_type().fixed_width_bytes() == Some(8) {
            2
        } else {
            1
        }
    }
}

#[derive(Debug)]
pub struct PhysicalAggregateOutput<'a> {
    pub field: &'a LogicalField,
    pub value: FinalizeExpr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinalizeExpr {
    Key(ColumnId),
    State(AccumulatorId),
    DivideSum {
        sum: AccumulatorId,
        divisor: u64,
        scale: u8,
    },
    SumRatio {
        numerator: AccumulatorId,
        denominator: AccumulatorId,
        factor: u64,
    },
    Average {
        sum: AccumulatorId,
        count: AccumulatorId,
    },
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Compaction {
    #[default]
    Stable,
    GlobalAtomic,
    WorkgroupAtomic,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GroupStrategy {
    #[default]
    Auto,
    Dense,
    Hash,
    Sort,
}
