use super::{
    Accumulator, AccumulatorSet, AggregateInput, AggregatePlan, AggregateSchedule, Grid,
    GroupExecution, GroupOutput, JoinPlan, OrderedJoinSchedule, PhysicalAggregateOutput,
    RelationSchema, group::projection,
};
use crate::{gpu::GpuLimits, query::logical::ColumnId};
use anyhow::Result;
use std::collections::HashSet;

// Each lane reduces one range serially. Bound the tail latency from skew.
const MAX_SERIAL_ROWS: usize = 256;

pub(super) struct Candidate<'p, 'a> {
    pub join: &'p JoinPlan<'a>,
    pub probe: &'p RelationSchema<'a>,
    pub build: &'p RelationSchema<'a>,
}

impl Candidate<'_, '_> {
    pub fn schedule(
        &self,
        keys: &[ColumnId],
        input: &AggregateInput<'_>,
        states: &AccumulatorSet,
        outputs: &[PhysicalAggregateOutput<'_>],
    ) -> Result<Option<OrderedJoinSchedule>> {
        let Self { join, probe, build } = *self;
        let Some(key) = probe.column(join.probe_key) else {
            return Ok(None);
        };
        // The grouping tuple identifies a unique build row, and no other
        // probe attribute can split that row into multiple groups.
        if !matches!(&join.residuals, super::JoinResiduals::Probe(filters) if filters.is_empty())
            || build.capacity == 0
            || probe.capacity == 0
            || probe.computed
            || probe.indexed
            || !key.info.ordered
            || !key
                .info
                .max_run_length
                .is_some_and(|n| n <= MAX_SERIAL_ROWS)
            || !(keys.contains(&join.build_key) || keys.contains(&join.probe_key))
            || keys
                .iter()
                .any(|&k| k != join.probe_key && build.column(k).is_none())
            || states
                .as_slice()
                .iter()
                .any(|op| matches!(op, Accumulator::CountValid(_)))
        {
            return Ok(None);
        }

        let mut reads = HashSet::from([join.probe_key]);
        for expr in input.predicates.iter().chain(&input.expressions) {
            expr.visit_columns(&mut |id| {
                reads.insert(id);
            });
        }
        if reads.iter().any(|&id| probe.column(id).is_none()) {
            return Ok(None);
        }
        let (output, projected) = projection(keys, outputs)?;
        reads.insert(join.build_key);
        reads.extend(projected.iter().copied());
        for expr in join.probe_predicates.iter().chain(&join.build_predicates) {
            expr.visit_columns(&mut |id| {
                reads.insert(id);
            });
        }
        // Parameters, directory, group counter, input count and output buffers.
        let bindings = 3
            + reads.len()
            + usize::from(build.computed)
            + projected.len()
            + usize::from(output != GroupOutput::Keys);
        Ok(Some(OrderedJoinSchedule {
            index: Grid::block(probe.capacity),
            reduce: Grid::block(build.capacity),
            capacity: build.capacity.min(probe.capacity),
            projected,
            output,
            bindings,
        }))
    }
}

impl OrderedJoinSchedule {
    pub(super) fn fits(&self, states: &AccumulatorSet, limits: GpuLimits) -> bool {
        let words = if self.output == GroupOutput::Keys {
            1
        } else {
            states.words()
        };
        self.bindings <= limits.max_storage_bindings
            && self.capacity as u64 * words as u64 <= limits.max_storage_buffer_bytes / 4
    }
}

impl AggregatePlan<'_> {
    pub(super) fn ordered_join(&self) -> Option<&OrderedJoinSchedule> {
        match &self.schedule {
            AggregateSchedule::Grouped {
                execution: GroupExecution::OrderedJoin(schedule),
                ..
            } => Some(schedule),
            _ => None,
        }
    }
}
