use anyhow::{Context, Result, ensure};
use std::collections::HashSet;

use super::{
    plan::{AccumulatorSet, FinalizeExpr, GroupStrategy, PhysicalAggregateOutput},
    schedule::{
        AggregateInput, DenseKey, Grid, GroupExecution, GroupMethod, GroupOutput, GroupSchedule,
        LocalGroups, RadixDigit, SortSchedule,
    },
    scheduler::{BLOCK, SchedulingContext},
};
use crate::{
    DataType, IntegerType,
    query::{expr::Read, logical::ColumnId},
    storage::{Column, ColumnDomain, ColumnStorage},
};

/// Columns determined by the same unique build key have at most one
/// distinct tuple per build row, even if a probe repeats the key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KeyDependency {
    pub key: ColumnId,
    pub max_distinct: usize,
}

/// Physical properties needed for key selection, independent of the producer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColumnInfo {
    pub ty: DataType,
    pub domain: Option<ColumnDomain>,
    pub ordered: bool,
    pub unique: bool,
    pub constant_bits: u32,
    pub max_run_length: Option<usize>,
    // Keep the current join bound even when an earlier join gives a tighter
    // bound for a subset of columns. Losing a proof only costs space.
    pub(super) dependency: Option<KeyDependency>,
    pub(super) inherited: Option<KeyDependency>,
    pub dictionary: bool,
    pub nullable: bool,
    pub total: bool,
}

impl ColumnInfo {
    pub fn new(ty: DataType) -> Self {
        Self {
            ty,
            domain: None,
            ordered: false,
            unique: false,
            constant_bits: 0,
            max_run_length: None,
            dependency: None,
            inherited: None,
            dictionary: false,
            nullable: false,
            total: false,
        }
    }

    pub(super) fn tightest_dependency(&self) -> Option<KeyDependency> {
        [self.dependency, self.inherited]
            .into_iter()
            .flatten()
            .min_by_key(|d| d.max_distinct)
    }

    pub fn scan(column: &Column) -> Self {
        Self {
            domain: column.domain(),
            ordered: column.ordered(),
            unique: column.unique,
            constant_bits: column.constant_bits,
            max_run_length: column.max_run_length,
            dictionary: matches!(column.storage(), ColumnStorage::Dictionary { .. }),
            ..Self::new(column.field().data_type)
        }
    }
}

/// The input grid must still process every row. Only the group table and
/// its output can use this bound. Unrelated probe columns may split a group.
pub(super) fn group_bound(columns: &[ColumnInfo], rows: usize) -> usize {
    let Some(first) = columns.first() else {
        return rows;
    };
    [first.dependency, first.inherited]
        .into_iter()
        .flatten()
        .filter(|&dep| {
            columns
                .iter()
                .all(|c| c.dependency == Some(dep) || c.inherited == Some(dep))
        })
        .fold(rows, |bound, dep| bound.min(dep.max_distinct))
}

pub(super) struct GroupPlanner<'a> {
    context: SchedulingContext<'a>,
    keys: &'a [ColumnId],
    columns: Vec<ColumnInfo>,
    state_words: usize,
    input_bindings: usize,
    projected_bindings: usize,
    output: GroupOutput,
    projected: Vec<ColumnId>,
}

impl<'a> GroupPlanner<'a> {
    pub(super) fn new(
        context: SchedulingContext<'a>,
        keys: &'a [ColumnId],
        input: &AggregateInput<'_>,
        states: &AccumulatorSet,
        outputs: &[PhysicalAggregateOutput<'_>],
    ) -> Result<Self> {
        let mut reads = context.aggregate_reads(input, states);
        let mut columns = Vec::with_capacity(keys.len());
        let (output, projected) = projection(keys, outputs)?;
        let mut key_reads = HashSet::new();

        for &id in keys {
            let (column, buffer) = context.stored_key(id)?;
            check_key(column)?;
            columns.push(column);
            reads.insert(Read::Column(buffer));

            if projected.contains(&id) {
                key_reads.insert(buffer);
            }
        }

        Ok(Self {
            context,
            keys,
            columns,
            state_words: states.words(),
            input_bindings: reads.len(),
            projected_bindings: key_reads.len(),
            output,
            projected,
        })
    }

    pub(super) fn plan(self, strategy: GroupStrategy) -> Result<GroupExecution> {
        if self.context.rows == 0 {
            return Ok(GroupExecution::Empty);
        }

        let mut plan = match strategy {
            GroupStrategy::Auto => self.choose()?,
            explicit => self.candidate(explicit)?,
        };

        // Keep explicitly selected strategies as direct execution controls.
        if strategy == GroupStrategy::Auto && matches!(plan.method, GroupMethod::Dense(_)) {
            plan.local = LocalGroups::choose(
                plan.aggregate,
                plan.buckets(),
                self.state_words,
                self.context.limits.max_workgroup_storage_bytes,
            );
        }
        Ok(GroupExecution::Buckets(plan))
    }

    fn choose(&self) -> Result<GroupSchedule> {
        // tolerate one workgroup of gaps, otherwise compare against the hash table size
        let dense = self.candidate(GroupStrategy::Dense);
        let threshold = group_bound(&self.columns, self.context.rows)
            .saturating_mul(2)
            .max(BLOCK);

        if matches!(&dense, Ok(plan) if plan.buckets() <= threshold) {
            return dense;
        }

        let [first, second] = if self.columns.iter().all(|c| c.ordered) {
            [GroupStrategy::Sort, GroupStrategy::Hash]
        } else {
            [GroupStrategy::Hash, GroupStrategy::Sort]
        };

        self.candidate(first)
            .or_else(|_| self.candidate(second))
            .or_else(|error| {
                dense.with_context(|| format!("no feasible grouping strategy ({error})"))
            })
    }

    fn candidate(&self, strategy: GroupStrategy) -> Result<GroupSchedule> {
        let aggregate = Grid::block(self.context.rows);
        let max_groups = group_bound(&self.columns, aggregate.rows);
        let (method, buckets) = schedule_method(strategy, self.keys, &self.columns, max_groups)?;
        let words = buckets
            .checked_mul(self.state_words + method.header_words())
            .context("group table size overflow")?;

        ensure!(
            u32::try_from(words).is_ok(),
            "group table exceeds 32-bit indexing"
        );

        let name = strategy.name();

        self.context
            .check_words(words)
            .with_context(|| format!("{name} group table exceeds storage buffer limit"))?;
        let dynamic_hash = self.plan_bindings(&method, name)?;

        Ok(GroupSchedule {
            local: None,
            dynamic_hash,
            method,
            aggregate,
            compact: Grid::block(buckets),
            max_groups,
            output: self.output,
            projected: self.projected.clone(),
        })
    }

    fn plan_bindings(&self, method: &GroupMethod, name: &str) -> Result<bool> {
        let limits = self.context.limits;

        // accumulation binds the table and parameters alongside the input buffers
        let mut bindings = self.input_bindings + 2 + self.context.row_bindings();

        if let GroupMethod::Sort(sort) = method {
            Grid::block(self.context.rows).check_shared(limits, 1, "scan")?;
            bindings += 1; // segment ids

            if !sort.digits.is_empty() {
                // Radix passes replace the input row map with a sorted one.
                bindings += usize::from(!self.context.indexed);
                bindings = bindings.max(6 + usize::from(self.context.computed));
            }
        }

        ensure!(
            bindings <= limits.max_storage_bindings,
            "insufficient storage bindings for {name} aggregation"
        );

        // sparse buckets gather projected key values from a representative input row
        let reads = if matches!(method, GroupMethod::Dense(_)) {
            0
        } else {
            self.projected_bindings
        };

        let writes = self.projected.len() + usize::from(self.output != GroupOutput::Keys);

        let compact = 3 + writes + reads;
        ensure!(
            compact <= limits.max_storage_bindings,
            "insufficient storage bindings for group compaction"
        );

        // A GPU-computed bucket count takes one additional binding in both passes.
        Ok(matches!(method, GroupMethod::Hash)
            && self.context.computed
            && bindings.max(compact) < limits.max_storage_bindings)
    }
}

impl LocalGroups {
    fn choose(grid: Grid, buckets: usize, words: usize, shared_bytes: usize) -> Option<Self> {
        // Amortize initialization and the final merge over at least 16
        // grid-stride iterations, with enough workgroups for parallelism.
        let workgroups = (grid.blocks() / 16).min(2048);
        if workgroups < 64 || buckets > 64 {
            return None;
        }
        // Bound both shared memory and merge work (one lane per partial
        // bucket). Powers of two keep lane selection cheap.
        let table_bytes = buckets.checked_mul(words)?.checked_mul(4)?;
        let capacity = shared_bytes.min(16 * 1024).checked_div(table_bytes)?;
        let stripes = [32, 16, 8, 4, 2, 1]
            .into_iter()
            .find(|&n| n <= capacity && n * buckets <= grid.lanes)?;
        Some(Self {
            stripes,
            workgroups: workgroups as u32,
        })
    }
}

impl GroupStrategy {
    fn name(self) -> &'static str {
        match self {
            Self::Auto => "automatic",
            Self::Dense => "dense",
            Self::Hash => "hash",
            Self::Sort => "sort",
        }
    }
}

pub(super) fn check_key(column: ColumnInfo) -> Result<()> {
    ensure!(
        matches!(
            column.ty,
            DataType::Integer {
                kind: IntegerType::I32 | IntegerType::U32,
                ..
            }
        ) || column.ty == DataType::Date
            || column.dictionary,
        "grouping requires a 32-bit integer key, date or dictionary codes"
    );

    Ok(())
}

pub(super) fn projection(
    keys: &[ColumnId],
    outputs: &[PhysicalAggregateOutput<'_>],
) -> Result<(GroupOutput, Vec<ColumnId>)> {
    ensure!(
        !outputs.is_empty(),
        "grouped aggregation requires an output"
    );

    let projected: Vec<_> = keys
        .iter()
        .copied()
        .filter(|&key| {
            outputs
                .iter()
                .any(|out| out.value == FinalizeExpr::Key(key))
        })
        .collect();

    let output = if projected.is_empty() {
        GroupOutput::States
    } else if outputs
        .iter()
        .all(|out| matches!(out.value, FinalizeExpr::Key(_)))
    {
        GroupOutput::Keys
    } else {
        GroupOutput::KeysAndStates
    };

    Ok((output, projected))
}

pub(super) fn schedule_method(
    strategy: GroupStrategy,
    keys: &[ColumnId],
    columns: &[ColumnInfo],
    max_groups: usize,
) -> Result<(GroupMethod, usize)> {
    match strategy {
        GroupStrategy::Dense => {
            let mut buckets = 1usize;
            let mut dimensions = Vec::new();

            for column in columns {
                let domain = column
                    .domain
                    .context("dense grouping requires known key bounds")?;
                let radix = domain.bucket_count().context("invalid grouping domain")?;

                buckets = buckets
                    .checked_mul(radix)
                    .context("composite key range overflow")?;

                ensure!(
                    u32::try_from(buckets).is_ok(),
                    "dense group table exceeds 32-bit indexing"
                );

                dimensions.push(DenseKey {
                    base: i64::try_from(domain.min)?,
                    radix,
                });
            }

            Ok((GroupMethod::Dense(dimensions), buckets))
        }
        // one slot per possible distinct tuple plus room for linear probing
        GroupStrategy::Hash => Ok((
            GroupMethod::Hash,
            max_groups.checked_mul(2).context("hash size overflow")?,
        )),
        GroupStrategy::Sort => {
            let mut digits = Vec::new();

            if !columns.iter().all(|c| c.ordered) {
                for (&id, column) in keys.iter().zip(columns).rev() {
                    let (base, span) = column
                        .domain
                        .map_or((0, u32::MAX), |d| (d.min as u32, (d.max - d.min) as u32));

                    for bit in 0..(32 - span.leading_zeros()) {
                        digits.push(RadixDigit { key: id, base, bit });
                    }
                }
            }

            Ok((GroupMethod::Sort(SortSchedule { digits }), max_groups))
        }
        GroupStrategy::Auto => anyhow::bail!("expected a concrete grouping strategy"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_groups_bound_the_merge_and_shared_storage() {
        let grid = Grid::block(100_000_000);
        let plan = LocalGroups::choose(grid, 6, 11, 16384).unwrap();
        assert_eq!(plan.stripes, 32);
        assert_eq!(plan.workgroups, 2048);
        assert_eq!(LocalGroups::choose(grid, 6, 11, 528).unwrap().stripes, 2);
        assert!(LocalGroups::choose(grid, 6, 11, 263).is_none());
        assert!(LocalGroups::choose(grid, 65, 1, 16384).is_none());
        assert!(LocalGroups::choose(Grid::block(1024), 2, 3, 16384).is_none());
        let plan = LocalGroups::choose(grid, 17, 3, 16384).unwrap();
        assert!(plan.stripes * 17 <= grid.lanes);
    }
}
