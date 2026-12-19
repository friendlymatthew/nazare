use super::{
    Accumulator, AccumulatorSet, AggregateInput, AggregatePlan, AggregateSchedule, Grid,
    GroupExecution, GroupOutput, Input, JoinPlan, JoinResiduals, JoinStrategy, OrderedJoinSchedule,
    Output, PhysicalAggregateOutput, PhysicalPlan, Pipeline, RelationSchema, group::projection,
};
use crate::{
    gpu::GpuLimits,
    query::{expr::Expr, logical::ColumnId, optimizer::selectivity},
};
use anyhow::Result;
use std::collections::HashSet;

// Each lane visits one range serially. Bound the tail latency from skew.
const MAX_SERIAL_ROWS: usize = 256;

pub(super) struct Candidate<'p, 'a> {
    pub join: &'p JoinPlan<'a>,
    pub probe: &'p RelationSchema<'a>,
    pub build: &'p RelationSchema<'a>,
}

impl Candidate<'_, '_> {
    /// Both range strategies visit each key run serially. Only immutable
    /// probe data can be indexed once and reused across executions.
    fn max_run(&self) -> Option<usize> {
        let Self { join, probe, build } = *self;
        let key = probe.column(join.probe_key)?;
        if build.capacity == 0
            || probe.capacity == 0
            || probe.computed
            || probe.indexed
            || !key.info.ordered
            || !matches!(&join.residuals, JoinResiduals::Probe(p) if p.is_empty())
        {
            return None;
        }
        key.info.max_run_length.filter(|&n| n <= MAX_SERIAL_ROWS)
    }

    pub(super) fn expansion_run(&self) -> Option<usize> {
        // A single reservation per run requires every row to qualify.
        self.max_run()
            .filter(|_| self.join.probe_predicates.is_empty())
    }

    fn prefer_expansion(&self, fraction: f64, limits: GpuLimits) -> bool {
        let Some(run) = self.expansion_run() else {
            return false;
        };
        // Leave headroom for random reads and atomic reservations. Only
        // use estimates for costing, never for output allocation.
        let visits = self.build.capacity as f64 * fraction * run as f64;
        if visits * 2.0 >= self.probe.capacity as f64 {
            return false;
        }

        let join = self.join;
        let mut reads = HashSet::from([join.build_key, join.probe_key]);
        reads.extend(join.columns.iter().copied());
        for expr in &join.build_predicates {
            expr.visit_columns(&mut |id| {
                reads.insert(id);
            });
        }
        // Parameters, index, output counter, optional live count, inputs and outputs.
        let bindings = 3 + usize::from(self.build.computed) + reads.len() + join.columns.len();
        bindings <= limits.max_storage_bindings
            && join.lookup.buckets as u64 <= limits.max_storage_buffer_bytes / 4
    }

    pub fn schedule(
        &self,
        keys: &[ColumnId],
        input: &AggregateInput<'_>,
        states: &AccumulatorSet,
        outputs: &[PhysicalAggregateOutput<'_>],
    ) -> Result<Option<OrderedJoinSchedule>> {
        let Self { join, probe, build } = *self;
        if self.max_run().is_none() {
            return Ok(None);
        }
        // The grouping tuple identifies a unique build row, and no other
        // probe attribute can split that row into multiple groups.
        if !(keys.contains(&join.build_key) || keys.contains(&join.probe_key))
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

// A join may feed several consumers. Preserve order if any path can
// observe it before an aggregate, including a LIMIT or the query result.
impl PhysicalPlan<'_> {
    pub(super) fn required_order(&self) -> Vec<bool> {
        let mut required = vec![false; self.pipelines.len()];
        required[self.root.0] = true;
        for (i, pipeline) in self.pipelines.iter().enumerate().rev() {
            let Input::Intermediate { pipeline: source } = pipeline.input else {
                continue;
            };
            match &pipeline.output {
                Output::Join(join) => {
                    required[source.0] |= required[i];
                    required[join.build.0] |= required[i];
                }
                Output::Aggregate(_) | Output::OrderedJoinAggregate { .. } => {}
                _ => required[source.0] = true,
            }
        }
        required
    }

    /// Run after ordered aggregation has claimed any fusible joins.
    pub(super) fn schedule_range_joins(
        &mut self,
        schemas: &[RelationSchema<'_>],
        limits: GpuLimits,
    ) {
        if !self
            .pipelines
            .iter()
            .any(|p| matches!(p.output, Output::Join(_)))
        {
            return;
        }
        let required = self.required_order();
        let mut fractions = vec![1.0; self.pipelines.len()];
        for (i, &preserve_order) in required.iter().enumerate() {
            let (prior, current) = self.pipelines.split_at_mut(i);
            let Pipeline {
                input: Input::Intermediate { pipeline: probe },
                output: Output::Join(join),
                ..
            } = &mut current[0]
            else {
                continue;
            };
            let build = join.build.0;
            let probe = probe.0;
            // For unique-key joins, assume uniform coverage of surviving keys.
            let kept = fractions[build] * scan_fraction(&prior[build], &join.build_predicates);
            fractions[i] =
                kept * fractions[probe] * scan_fraction(&prior[probe], &join.probe_predicates);
            let candidate = Candidate {
                join,
                build: &schemas[build],
                probe: &schemas[probe],
            };
            if !preserve_order && candidate.prefer_expansion(kept, limits) {
                join.strategy = JoinStrategy::Ordered;
            }
        }
    }
}

fn scan_fraction(pipeline: &Pipeline<'_>, predicates: &[&Expr]) -> f64 {
    let Input::Scan { columns, row_count } = &pipeline.input else {
        return 1.0;
    };
    if predicates.is_empty() || *row_count == 0 {
        return 1.0;
    }
    let inputs = columns.iter().map(|c| (c.output.id, c.column)).collect();
    selectivity::estimate(*row_count, &inputs, predicates).unwrap_or(*row_count as f64)
        / *row_count as f64
}
