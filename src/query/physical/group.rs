use anyhow::{Context, Result, ensure};
use std::collections::HashSet;

use super::{
    plan::{AccumulatorSet, FinalizeExpr, GroupStrategy, PhysicalAggregateOutput},
    schedule::{
        AggregateInput, DenseKey, Grid, GroupExecution, GroupMethod, GroupOutput, GroupSchedule,
        RadixDigit, SortSchedule,
    },
    scheduler::{BLOCK, SchedulingContext},
};
use crate::{
    DataType, IntegerType,
    query::logical::ColumnId,
    storage::{Column, ColumnStorage},
};

pub(super) struct GroupPlanner<'a> {
    context: SchedulingContext<'a>,
    keys: &'a [ColumnId],
    columns: Vec<&'a Column>,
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
        let mut reads = context.aggregate_reads(input);
        let mut columns = Vec::with_capacity(keys.len());
        let (output, projected) = projection(keys, outputs)?;
        let mut key_reads = HashSet::new();

        for &id in keys {
            let (column, buffer) = context.group_key(id)?;
            check_key(column)?;
            columns.push(column);
            reads.insert(buffer);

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

        let plan = match strategy {
            GroupStrategy::Auto => self.choose()?,
            explicit => self.candidate(explicit)?,
        };

        Ok(GroupExecution::Buckets(plan))
    }

    fn choose(&self) -> Result<GroupSchedule> {
        // tolerate one workgroup of gaps, otherwise compare against the hash table size
        let dense = self.candidate(GroupStrategy::Dense);
        let threshold = self.context.rows.saturating_mul(2).max(BLOCK);

        if matches!(&dense, Ok(plan) if plan.buckets() <= threshold) {
            return dense;
        }

        let [first, second] = if self.columns.iter().all(|c| c.ordered()) {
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
        let aggregate = Grid {
            rows: self.context.rows,
            lanes: BLOCK,
        };

        let (method, buckets) = schedule_method(strategy, self.keys, &self.columns, aggregate)?;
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
        self.check_bindings(&method, name)?;

        Ok(GroupSchedule {
            method,
            aggregate,
            compact: Grid {
                rows: buckets,
                lanes: BLOCK,
            },
            output: self.output,
            projected: self.projected.clone(),
        })
    }

    fn check_bindings(&self, method: &GroupMethod, name: &str) -> Result<()> {
        let limits = self.context.limits;

        // accumulation binds the table and parameters alongside the input buffers
        let mut bindings = self.input_bindings + 2;

        if let GroupMethod::Sort(sort) = method {
            ensure!(
                (BLOCK + 1) * 4 <= limits.max_workgroup_storage_bytes,
                "insufficient scan memory"
            );

            bindings += 1; // segment ids

            if !sort.digits.is_empty() {
                // permutation input and a separate six-binding radix scatter
                bindings = (bindings + 1).max(6);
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

        ensure!(
            3 + writes + reads <= limits.max_storage_bindings,
            "insufficient storage bindings for group compaction"
        );

        Ok(())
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

pub(super) fn check_key(column: &Column) -> Result<()> {
    ensure!(
        matches!(
            column.field().data_type,
            DataType::Integer {
                kind: IntegerType::I32 | IntegerType::U32,
                ..
            }
        ) || matches!(column.storage(), ColumnStorage::Dictionary { .. }),
        "grouping requires a 32-bit integer key or dictionary codes"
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
    columns: &[&Column],
    grid: Grid,
) -> Result<(GroupMethod, usize)> {
    match strategy {
        GroupStrategy::Dense => {
            let mut buckets = 1usize;
            let mut dimensions = Vec::new();

            for column in columns {
                let domain = column
                    .domain()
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
            grid.rows.checked_mul(2).context("hash size overflow")?,
        )),
        GroupStrategy::Sort => {
            let mut digits = Vec::new();

            if !columns.iter().all(|c| c.ordered()) {
                for (&id, column) in keys.iter().zip(columns).rev() {
                    let (base, span) = column
                        .domain()
                        .map_or((0, u32::MAX), |d| (d.min as u32, (d.max - d.min) as u32));

                    for bit in 0..(32 - span.leading_zeros()) {
                        digits.push(RadixDigit { key: id, base, bit });
                    }
                }
            }

            let mut scans = vec![grid];
            let mut level = grid;

            while level.blocks() > 1 {
                level.rows = level.blocks();
                scans.push(level);
            }

            Ok((GroupMethod::Sort(SortSchedule { digits, scans }), grid.rows))
        }
        GroupStrategy::Auto => anyhow::bail!("expected a concrete grouping strategy"),
    }
}
