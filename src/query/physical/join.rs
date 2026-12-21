use super::{
    AggregatePlan, AggregateSchedule, GroupExecution, GroupMethod, JoinLookup, JoinPlan,
    JoinResiduals, JoinStrategy, RelationSchema, scheduler::SchedulingContext,
};
use crate::{
    gpu::GpuLimits,
    query::{
        expr::{Expr, Read},
        logical::{ColumnId, JoinKey},
    },
};
use anyhow::{Context, Result, ensure};
use std::collections::HashSet;

#[derive(Clone, Copy)]
pub(super) struct Candidate<'p, 'a> {
    pub join: &'p JoinPlan<'a>,
    pub probe: &'p RelationSchema<'a>,
    pub build: &'p RelationSchema<'a>,
}

impl Candidate<'_, '_> {
    /// A matched probe row contributes at most once. Dense buckets reconstruct
    /// keys from their slot, so no later pass needs a materialized pair of rows.
    pub(super) fn direct_bindings(&self, aggregate: &AggregatePlan<'_>) -> Option<usize> {
        let join = self.join;

        if join.pair.is_some()
            || join.select_probe
            || join.strategy != JoinStrategy::Direct
            || self.build.capacity == 0
            || self.probe.capacity == 0
        {
            return None;
        }
        // Lookup table, output, parameters, and possibly a live probe count.
        Some(join.aggregate_reads(aggregate)?.len() + 3 + usize::from(self.probe.computed))
    }
}

impl JoinPlan<'_> {
    fn aggregate_reads(&self, aggregate: &AggregatePlan<'_>) -> Option<HashSet<Read<ColumnId>>> {
        let JoinResiduals::Probe(residuals) = &self.residuals else {
            return None;
        };
        let mut reads = HashSet::from([self.probe_key].map(Read::Column));
        match &aggregate.schedule {
            AggregateSchedule::Reduce { .. } => {}
            AggregateSchedule::Grouped {
                keys,
                execution: GroupExecution::Buckets(groups),
                ..
            } if matches!(groups.method, GroupMethod::Dense(_)) => {
                reads.extend(keys.iter().copied().map(Read::Column));
            }
            _ => return None,
        }
        let input = aggregate.schedule.input();
        for expr in self
            .probe_predicates
            .iter()
            .chain(residuals)
            .chain(&input.predicates)
            .chain(&input.expressions)
        {
            expr.visit_reads(&mut |id| {
                reads.insert(id);
            });
        }
        Some(reads)
    }

    /// When the ordered join feeds only a dense join-aggregate, its run can
    /// be visited directly inside the bucket update. Scalar reductions use
    /// block barriers and require a different per-lane accumulation schedule.
    pub(crate) fn can_stream_into(
        &self,
        join: &JoinPlan<'_>,
        aggregate: &AggregatePlan<'_>,
        computed_build: bool,
        limits: GpuLimits,
    ) -> bool {
        if join.pair.is_some()
            || self.strategy != JoinStrategy::Ordered
            || !matches!(aggregate.schedule, AggregateSchedule::Grouped { .. })
        {
            return false;
        }
        let Some(mut reads) = join.aggregate_reads(aggregate) else {
            return false;
        };
        reads.extend([self.probe_key, self.build_key].map(Read::Column));
        for predicate in &self.build_predicates {
            predicate.visit_reads(&mut |id| {
                reads.insert(id);
            });
        }
        // Directory, direct lookup table, group table, parameters and live build count.
        reads.len() + 4 + usize::from(computed_build) <= limits.max_storage_bindings
    }
}

pub(super) struct LookupChoice {
    pub index: usize,
    pub build_left: bool,
    pub lookup: JoinLookup,
    pub pair: Option<(ColumnId, ColumnId)>,
}

/// Prefer a smaller direct-address table. Ties retain predicate and FROM order.
pub(super) fn choose_lookup(
    left: &SchedulingContext<'_>,
    right: &SchedulingContext<'_>,
    keys: &[JoinKey],
    semi: bool,
    grouped_right: bool,
) -> Result<LookupChoice> {
    ensure!(!keys.is_empty(), "equijoin requires at least one equality");
    let mut best: Option<(usize, bool, JoinLookup)> = None;
    let mut failure = None;
    for (i, key) in keys.iter().enumerate() {
        ensure!(
            left.stored_key(key.left)?.0.ty != crate::DataType::Utf8,
            "text join equalities are unsupported"
        );
        for (context, id, build_left) in [(left, key.left, true), (right, key.right, false)] {
            if semi && build_left {
                continue;
            }
            let candidate = context.stored_key(id).and_then(|(info, _)| {
                let lookup = info.join_domain(context.rows, semi)?;
                ensure!(
                    lookup.buckets as u64 <= context.limits.max_storage_buffer_bytes / 4,
                    "join lookup exceeds storage buffer limit"
                );
                Ok(lookup)
            });
            match candidate {
                Ok(lookup) => {
                    if best
                        .as_ref()
                        .is_none_or(|(_, _, old)| lookup.buckets < old.buckets)
                    {
                        best = Some((i, build_left, lookup));
                    }
                }
                Err(err) => {
                    failure.get_or_insert(err);
                }
            }
        }
    }
    if let Some((index, build_left, lookup)) = best {
        return Ok(LookupChoice {
            index,
            build_left,
            lookup,
            pair: None,
        });
    }
    let [_, second] = keys else {
        return Err(failure.expect("at least one join key")).context("no feasible join build side");
    };
    ensure!(!semi, "expected a single membership key");
    // A grouped correlation produces one row per tuple even when the
    // upper bound on its cardinality exceeds the probe size.
    let build_left = left.rows < right.rows && !grouped_right;
    let (build, pair) = if build_left {
        (left, (second.left, second.right))
    } else {
        (right, (second.right, second.left))
    };
    let lookup = JoinLookup::pair(build.rows).context("pair table exceeds 32-bit indexing")?;
    ensure!(
        (lookup.buckets as u64) < build.limits.max_storage_buffer_bytes / 4,
        "pair table exceeds storage buffer limit"
    );
    Ok(LookupChoice {
        index: 0,
        build_left,
        lookup,
        pair: Some(pair),
    })
}

pub(super) fn schedule_residuals<'a>(
    probe: &RelationSchema<'_>,
    key: ColumnId,
    pair: Option<(ColumnId, ColumnId)>,
    filters: &[&Expr],
    residuals: Vec<&'a Expr>,
    limits: GpuLimits,
) -> Result<JoinResiduals<'a>> {
    let mut reads = HashSet::from([key].map(Read::Column));
    if let Some((_, second)) = pair {
        reads.insert(Read::Column(second));
    }
    for expr in filters {
        expr.visit_reads(&mut |read| {
            reads.insert(read);
        });
    }
    // Pair probes verify both key words against the stored build row.
    let fixed = 5 + usize::from(probe.computed) + 2 * usize::from(pair.is_some());
    ensure!(
        reads.len() + fixed <= limits.max_storage_bindings,
        "insufficient join probe bindings"
    );
    for expr in &residuals {
        expr.visit_reads(&mut |id| {
            reads.insert(id);
        });
    }
    // Lookup, matches, bitmap, offsets, parameters and optional live count.
    if residuals.is_empty() || reads.len() + fixed <= limits.max_storage_bindings {
        return Ok(JoinResiduals::Probe(residuals));
    }

    // Separate filters update the match IDs in place. Reserve parameters,
    // the match buffer and the live count for intermediate probes.
    let budget = limits.max_storage_bindings - 2 - usize::from(probe.computed);
    let mut passes = Vec::new();
    let mut batch = Vec::new();
    reads.clear();
    for expr in residuals {
        let mut columns = HashSet::new();
        expr.visit_reads(&mut |id| {
            columns.insert(id);
        });
        ensure!(
            columns.len() <= budget,
            "join residual exceeds storage binding limit"
        );
        if reads.union(&columns).count() > budget {
            passes.push(std::mem::take(&mut batch));
            reads.clear();
        }
        reads.extend(columns);
        batch.push(expr);
    }
    passes.push(batch);
    Ok(JoinResiduals::Filter(passes))
}

/// A filtered unique build retains either every probe row of a key or none.
/// When the aggregate joins back on that key, the omitted groups cannot
/// contribute. Alias the retained columns instead of scanning the probe again.
pub(super) fn group_input<'a>(
    catalog: &crate::catalog::Catalog,
    pipelines: &[super::Pipeline<'a>],
    id: super::PipelineId,
    schema: &RelationSchema<'a>,
    outer_key: ColumnId,
    group: ColumnId,
    input: &'a crate::query::logical::LogicalPlan,
) -> Option<super::Pipeline<'a>> {
    use super::{Input, Output, Pipeline, ProjectionOutput, ProjectionRows, ProjectionSource};
    use crate::query::logical::LogicalPlan;
    let LogicalPlan::Scan { table, columns, .. } = input else {
        return None;
    };
    let Pipeline {
        input: Input::Intermediate { pipeline },
        output: Output::Join(join),
        ..
    } = &pipelines[id.0]
    else {
        return None;
    };
    if join.semi
        || join.pair.is_some()
        || join.select_probe
        || join.build_predicates.is_empty()
        || !join.probe_predicates.is_empty()
        || !matches!(&join.residuals, JoinResiduals::Probe(p) if p.is_empty())
        || ![join.probe_key, join.build_key].contains(&outer_key)
    {
        return None;
    }
    let Pipeline {
        input: Input::Scan { columns: probe, .. },
        output: Output::Materialize(scan),
        ..
    } = &pipelines[pipeline.0]
    else {
        return None;
    };
    if !matches!(scan.schedule.rows, ProjectionRows::Input) || !scan.writes.is_empty() {
        return None;
    }
    let table = catalog.table_by_id(*table)?;
    let outputs = columns
        .iter()
        .map(|column| {
            let source = table.columns().get(column.source_index)?;
            let probe_id = probe
                .iter()
                .find(|c| std::ptr::eq(c.column, source))?
                .output
                .id;
            let source_id = if column.output.id == group {
                if probe_id != join.probe_key {
                    return None;
                }
                outer_key
            } else {
                probe_id
            };
            let field = schema.column(source_id)?;
            if field.info.ty != column.output.field_ref.data_type {
                return None;
            }
            Some(ProjectionOutput {
                field: &column.output,
                source: ProjectionSource::Existing(source_id),
                domain: field.info.domain,
            })
        })
        .collect::<Option<_>>()?;
    Some(Pipeline::alias(
        Input::Intermediate { pipeline: id },
        outputs,
    ))
}
