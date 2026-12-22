use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{Context, Result, bail, ensure};

use super::{RelationSchema, plan::*, schedule::*};
use crate::{
    query::logical::ColumnId,
    storage::{Column, ColumnStorage},
};

impl<'a> PhysicalPlan<'a> {
    pub fn validate(&self) -> Result<()> {
        self.schemas().map(|_| ())
    }

    /// Only already-validated producers may be referenced.
    pub fn schemas(&self) -> Result<Vec<RelationSchema<'a>>> {
        ensure!(self.root.0 < self.pipelines.len(), "invalid root pipeline");
        let mut schemas = Vec::with_capacity(self.pipelines.len());
        for pipeline in &self.pipelines {
            schemas.push(pipeline.schema(&schemas)?);
        }
        if self
            .pipelines
            .iter()
            .any(|p| matches!(&p.output, Output::Join(j) if j.strategy == JoinStrategy::Ordered))
        {
            for (pipeline, required) in self.pipelines.iter().zip(self.required_order()) {
                if let Output::Join(join) = &pipeline.output {
                    ensure!(
                        !required || join.strategy == JoinStrategy::Direct,
                        "range expansion cannot preserve row order"
                    );
                }
            }
        }
        Ok(schemas)
    }
}

impl RelationSchema<'_> {
    pub(super) fn filtered(
        &self,
        grid: Grid,
        predicates: &[&crate::query::expr::Expr],
    ) -> Result<Self> {
        ensure!(grid == Grid::block(self.capacity), "invalid filter grid");
        ensure!(
            !predicates.is_empty()
                && predicates
                    .iter()
                    .all(|p| p.data_type() == crate::DataType::Boolean),
            "expected filter predicates"
        );
        self.validate_reads(predicates)?;
        Ok(Self {
            computed: self.capacity > 0,
            indexed: self.capacity > 0,
            ..self.clone()
        })
    }
}

impl<'a> Pipeline<'a> {
    pub(super) fn schema(&self, schemas: &[RelationSchema<'a>]) -> Result<RelationSchema<'a>> {
        let schema = match self.input {
            Input::Cte { ref schema, .. } => {
                let Output::Materialize(projection) = &self.output else {
                    bail!("expected CTE alias projection")
                };
                // Separate references may select different rows of the same CTE.
                let mut alias = schema.project(projection)?;
                for column in &mut alias.columns {
                    column.info.dependency = None;
                    column.info.inherited = None;
                }
                alias
            }
            Input::Scan { .. } => self.scan_schema()?,
            Input::Intermediate { pipeline: id } => {
                let input = schemas.get(id.0).context("invalid pipeline dependency")?;
                ensure!(
                    self.definitions.is_empty(),
                    "unexpected intermediate definitions"
                );
                match &self.output {
                    Output::Page { grid, count, .. } => {
                        ensure!(
                            *grid == Grid::block(input.capacity.min(*count as usize).max(1)),
                            "invalid offset grid"
                        );
                        RelationSchema {
                            indexed: true,
                            computed: true,
                            ..input.clone()
                        }
                    }
                    Output::Limit(n) => RelationSchema {
                        // A permutation can still address the entire physical buffer.
                        capacity: if input.indexed {
                            input.capacity
                        } else {
                            input.capacity.min(*n as usize)
                        },
                        computed: input.computed || input.indexed,
                        ..input.clone()
                    },
                    Output::Join(join) => {
                        let (candidate, joined) = input.validate_join(join, schemas)?;
                        if join.strategy == JoinStrategy::Ordered {
                            ensure!(
                                candidate.expansion_run().is_some(),
                                "invalid ordered join expansion"
                            );
                        }
                        joined
                    }
                    Output::DirectJoinAggregate { join, aggregate } => {
                        let (candidate, joined) = input.validate_join(join, schemas)?;
                        ensure!(
                            candidate.direct_bindings(aggregate).is_some(),
                            "invalid direct join aggregate"
                        );
                        joined.aggregate(aggregate)?
                    }
                    Output::OrderedJoinAggregate { join, aggregate } => {
                        let (candidate, joined) = input.validate_join(join, schemas)?;
                        let AggregateSchedule::Grouped {
                            keys,
                            input: args,
                            execution: GroupExecution::OrderedJoin(schedule),
                        } = &aggregate.schedule
                        else {
                            bail!("expected ordered join schedule")
                        };
                        let expected = candidate.schedule(
                            keys,
                            args,
                            &aggregate.accumulators,
                            &aggregate.outputs,
                        )?;
                        ensure!(
                            expected.as_ref() == Some(schedule),
                            "invalid ordered join schedule"
                        );
                        joined.aggregate(aggregate)?
                    }
                    Output::Filter { grid, predicates } => input.filtered(*grid, predicates)?,
                    Output::TopK(top) => {
                        top.order.validate(input)?;
                        ensure!(
                            input.top_k_strategy(&top.order, top.limit) == Some(top.strategy),
                            "invalid top-k schedule"
                        );
                        let mut columns = input.columns.clone();
                        for column in &mut columns {
                            column.info.ordered = false;
                        }
                        RelationSchema {
                            capacity: top.limit as usize,
                            computed: input.computed,
                            indexed: false,
                            columns,
                        }
                    }
                    Output::Order(order) => {
                        order.validate(input)?;
                        RelationSchema {
                            indexed: true,
                            ..input.clone()
                        }
                    }
                    Output::Materialize(plan) => input.project(plan)?,
                    Output::Aggregate(plan) => {
                        ensure!(
                            plan.ordered_join().is_none(),
                            "ordered aggregation requires a join"
                        );
                        input.aggregate(plan)?
                    }
                }
            }
        };
        let mut ids = BTreeSet::new();
        ensure!(
            schema
                .columns
                .iter()
                .all(|column| ids.insert(column.field.id)),
            "duplicate relation column"
        );
        Ok(schema)
    }
}

impl super::group::ColumnInfo {
    pub(super) fn join_domain(&self, capacity: usize, semi: bool) -> Result<JoinLookup> {
        use crate::{DataType, IntegerType};
        ensure!(
            matches!(
                self.ty,
                DataType::Integer {
                    kind: IntegerType::I32 | IntegerType::U32,
                    scale: 0
                }
            ) && !self.nullable,
            "expected non-null 32-bit integer key"
        );
        ensure!(semi || self.unique, "join requires a unique build key");
        if capacity == 0 {
            return Ok(JoinLookup::default());
        }
        let domain = self.domain.context("missing join domain")?;
        let lookup = JoinLookup::new(domain.min as u32, domain.max as u32, self.constant_bits)
            .context("join domain too sparse for direct addressing")?;
        let buckets = lookup.buckets;
        ensure!(
            buckets <= capacity.saturating_mul(16).max(1024) && u32::try_from(buckets).is_ok(),
            "join domain too sparse for direct addressing"
        );
        Ok(lookup)
    }
}

impl<'a> RelationSchema<'a> {
    fn validate_join_predicates(&self, predicates: &[&crate::query::expr::Expr]) -> Result<()> {
        ensure!(
            predicates
                .iter()
                .all(|e| e.data_type() == crate::DataType::Boolean),
            "expected boolean join filters"
        );
        self.validate_reads(predicates)
    }

    fn validate_join<'p>(
        &'p self,
        join: &'p JoinPlan<'a>,
        schemas: &'p [Self],
    ) -> Result<(super::join::Candidate<'p, 'a>, Self)> {
        let build = schemas
            .get(join.build.0)
            .context("invalid join dependency")?;
        let validate = |predicates: &[&crate::query::expr::Expr]| -> Result<()> {
            for predicate in predicates {
                ensure!(
                    predicate.data_type() == crate::DataType::Boolean,
                    "expected boolean join residual"
                );
                let mut valid = true;
                predicate.visit_columns(&mut |id| {
                    valid &= match (self.column(id), build.column(id)) {
                        (Some(c), None) | (None, Some(c)) => !c.info.nullable,
                        _ => false,
                    };
                });
                ensure!(valid, "unknown or nullable join residual operand");
            }
            Ok(())
        };
        match &join.residuals {
            JoinResiduals::Probe(predicates) => validate(predicates)?,
            JoinResiduals::Filter(passes) => {
                ensure!(!passes.is_empty(), "missing join residual passes");
                for predicates in passes {
                    ensure!(!predicates.is_empty(), "empty join residual pass");
                    validate(predicates)?;
                }
            }
        }
        build.validate_join_predicates(&join.build_predicates)?;
        self.validate_join_predicates(&join.probe_predicates)?;
        let build_key = build
            .column(join.build_key)
            .context("missing build key")?
            .info;
        if join.semi {
            ensure!(
                join.strategy == JoinStrategy::Direct
                    && matches!(&join.residuals, JoinResiduals::Probe(p) if p.is_empty())
                    && join.columns.iter().all(|&id| self.column(id).is_some()),
                "semi-join requires a direct lookup without residuals or build payload"
            );
        }
        if let Some((a, b)) = join.pair {
            ensure!(
                !join.semi
                    && join.strategy == JoinStrategy::Direct
                    && JoinLookup::pair(build.capacity) == Some(join.lookup),
                "invalid pair lookup"
            );
            for (x, y) in [(join.build_key, join.probe_key), (a, b)] {
                let x = build.column(x).context("missing build key")?.info;
                let y = self.column(y).context("missing probe key")?.info;
                ensure!(
                    matches!(
                        x.ty,
                        crate::DataType::Integer {
                            kind: crate::IntegerType::I32 | crate::IntegerType::U32,
                            scale: 0
                        }
                    ) && x.ty == y.ty
                        && !x.nullable
                        && !y.nullable,
                    "invalid pair keys"
                );
            }
        } else {
            ensure!(
                build_key.join_domain(build.capacity, join.semi)? == join.lookup,
                "invalid join lookup"
            );
        }
        ensure!(
            !join.select_probe
                || (join.strategy == JoinStrategy::Direct
                    && join.columns.iter().all(|id| self.column(*id).is_some())),
            "invalid probe selection"
        );
        let probe = self
            .column(join.probe_key)
            .context("missing probe key")?
            .info;
        ensure!(
            !probe.nullable && probe.ty == build_key.ty,
            "join key type mismatch"
        );
        ensure!(
            !self.indexed && !build.indexed,
            "expected materialized join inputs"
        );
        // For an inner equijoin the surviving probe key equals the build
        // key, even when the latter is pruned from the output.
        let dependency = Some(super::group::KeyDependency {
            key: join.build_key,
            max_distinct: build.capacity,
        });
        let mut columns = Vec::new();
        for &id in join.columns {
            let mut column = match (self.column(id), build.column(id)) {
                (Some(c), None) => {
                    let mut c = c.clone();
                    if id == join.probe_key && join.pair.is_none() {
                        c.info.inherited = c.info.tightest_dependency();
                        c.info.dependency = dependency;
                    }
                    c
                }
                (None, Some(c)) => {
                    let mut c = c.clone();
                    c.info.unique &= probe.unique && join.pair.is_none();
                    // Repeating build rows preserves their previous bounds. For
                    // a unique single-key lookup, a determinant of the probe
                    // key also determines every fetched build value.
                    c.info.inherited = if join.pair.is_none() {
                        probe
                            .tightest_dependency()
                            .or_else(|| c.info.tightest_dependency())
                    } else {
                        c.info.tightest_dependency()
                    };
                    c.info.dependency = dependency;
                    c
                }
                _ => bail!("invalid join output"),
            };
            ensure!(
                !column.info.nullable
                    && (join.select_probe
                        || column.info.ty.fixed_width_bytes().is_some()
                        || column.info.dictionary),
                "unsupported join payload"
            );
            column.info.ordered = false;
            column.identity = id;
            column.storage = if column.info.ty == crate::DataType::Utf8 {
                super::StorageKind::Text
            } else {
                super::StorageKind::Scalar
            };
            columns.push(column);
        }
        let capacity = if build.capacity == 0 {
            0
        } else {
            self.capacity
        };
        let joined = Self {
            columns,
            capacity,
            computed: capacity != 0,
            indexed: join.select_probe && capacity != 0,
        };
        let candidate = super::join::Candidate {
            join,
            build,
            probe: self,
        };
        Ok((candidate, joined))
    }
}

impl Grid {
    pub(super) fn validate(self, rows: usize) -> Result<()> {
        ensure!(
            self.rows == rows && (1..=u32::MAX as usize).contains(&rows),
            "invalid dispatch row count"
        );
        ensure!((1..=256).contains(&self.lanes), "invalid workgroup size");

        Ok(())
    }
}

impl OrderPass {
    fn validate(&self, schema: &RelationSchema<'_>) -> Result<()> {
        ensure!(!self.keys.is_empty(), "missing order by keys");
        for key in &self.keys {
            ensure!(
                schema.column(key.column).is_some(),
                "invalid order by source"
            );
        }
        Ok(())
    }
}

impl OrderSchedule {
    fn validate(&self, schema: &RelationSchema<'_>) -> Result<()> {
        self.grid.validate(schema.capacity)?;
        ensure!(!self.passes.is_empty(), "missing order by passes");
        for pass in &self.passes {
            pass.validate(schema)?;
        }

        ensure!(
            self.grid.rows > 1 && self.grid.lanes.is_power_of_two() && self.grid.lanes > 1,
            "invalid order by grid"
        );
        ensure!(
            self.merge_widths == super::order::merge_widths(self.grid),
            "invalid merge schedule"
        );

        Ok(())
    }
}

impl AggregatePlan<'_> {
    pub(super) fn validate(
        &self,
        row_count: usize,
        computed: bool,
        source: impl Fn(ColumnId) -> Option<super::group::ColumnInfo>,
    ) -> Result<()> {
        let input = self.schedule.input();
        let states = self.accumulators.as_slice();

        ensure!(
            matches!(states.first(), Some(Accumulator::Count)),
            "missing row count state"
        );

        let valid = |id: ExprId| {
            input
                .expressions
                .get(id.0)
                .is_some_and(|arg| arg.data_type().fixed_width_bytes() == Some(4))
        };

        for &state in &states[1..] {
            let known = match state {
                Accumulator::CountValid(id) => source(id).is_some_and(|c| c.nullable),
                Accumulator::Count => bail!("duplicate row count state"),
                Accumulator::SumProduct {
                    left,
                    right,
                    subtract,
                    ..
                } => {
                    valid(left)
                        && valid(right)
                        && subtract.is_none_or(|(a, b)| valid(a) && valid(b))
                }
                Accumulator::Sum(id, ty) => {
                    valid(id)
                        || matches!(input.expressions.get(id.0),
                    Some(crate::query::expr::Expr::Column { id, data_type }) if *data_type == ty && source(*id).is_some_and(|c| c.total))
                }
                Accumulator::Min(id, _) => valid(id),
                Accumulator::Max(id, ty) => {
                    valid(id)
                        || (matches!(
                            self.schedule,
                            AggregateSchedule::Reduce { .. } | AggregateSchedule::Metadata { .. }
                        ) && matches!(input.expressions.get(id.0), Some(crate::query::expr::Expr::Column { id, data_type }) if *data_type == ty && source(*id).is_some_and(|c| c.total && !c.nullable)))
                }
            };
            ensure!(known, "unknown aggregate expression");
        }

        for output in &self.outputs {
            match output.value {
                FinalizeExpr::State(id) => {
                    ensure!(id.0 < states.len(), "unknown accumulator")
                }
                FinalizeExpr::DivideSum { sum, .. } => ensure!(
                    states.get(sum.0).is_some_and(|s| s.is_sum()),
                    "expected SUM numerator"
                ),
                FinalizeExpr::SumRatio {
                    numerator,
                    denominator,
                    ..
                } => {
                    ensure!(
                        [numerator, denominator]
                            .iter()
                            .all(|id| states.get(id.0).is_some_and(|s| s.is_sum())),
                        "ratio requires two sums"
                    );
                }
                FinalizeExpr::Average { sum, count } => {
                    ensure!(
                        states.get(sum.0).is_some_and(|s| s.is_sum())
                            && states.get(count.0) == Some(&Accumulator::Count),
                        "average requires sum and count states"
                    );
                }
                FinalizeExpr::Key(id) => ensure!(
                    matches!(self.schedule, AggregateSchedule::Grouped { keys, .. } if keys.contains(&id)),
                    "invalid grouping key"
                ),
            }
        }

        match &self.schedule {
            AggregateSchedule::Metadata { values, .. } => {
                ensure!(
                    row_count == 0
                        || (!computed && input.predicates.is_empty() && states.len() == 1),
                    "aggregate requires a reduction"
                );
                ensure!(
                    values.len() == states.len()
                        && values[0] == Some(row_count as u64)
                        && values[1..].iter().all(Option::is_none),
                    "invalid aggregate constants"
                );
            }
            AggregateSchedule::Reduce {
                rows,
                rows_per_lane,
                partials,
                ..
            } => {
                ensure!(
                    rows_per_lane.is_power_of_two()
                        && *rows_per_lane <= 256
                        && u32::try_from(row_count).is_ok()
                        && (*rows_per_lane == 1 || self.accumulators.is_additive()),
                    "invalid reduction batch"
                );
                let mut remaining = row_count.div_ceil(*rows_per_lane);
                for (index, grid) in std::iter::once(rows).chain(partials).enumerate() {
                    ensure!(index == 0 || remaining > 1, "redundant reduction pass");

                    grid.validate(remaining)?;

                    ensure!(
                        grid.lanes.is_power_of_two() && grid.lanes > 1,
                        "invalid reduction width"
                    );

                    remaining = grid.blocks();
                }

                ensure!(remaining == 1, "reduction must produce exactly one state");
            }
            AggregateSchedule::Grouped {
                keys, execution, ..
            } => {
                use super::group::{check_key, group_bound, projection, schedule_method};
                ensure!(
                    !keys.is_empty() && keys.iter().collect::<BTreeSet<_>>().len() == keys.len(),
                    "invalid grouping keys"
                );

                let mut columns = Vec::new();
                for id in *keys {
                    let column = source(*id).context("unknown grouping key")?;
                    ensure!(!column.nullable, "nullable grouping keys are unsupported");
                    check_key(column)?;
                    columns.push(column);
                }

                match execution {
                    // The fused operator validates its schedule against both inputs.
                    GroupExecution::OrderedJoin(_) => {}
                    GroupExecution::Empty => {
                        ensure!(row_count == 0, "nonempty input requires group aggregation")
                    }
                    GroupExecution::Buckets(plan) => {
                        plan.aggregate.validate(row_count)?;
                        if let Some(local) = plan.local {
                            ensure!(
                                matches!(plan.method, GroupMethod::Dense(_))
                                    && local.stripes.is_power_of_two()
                                    && local.stripes <= plan.aggregate.lanes
                                    && plan.buckets() <= plan.aggregate.lanes / local.stripes
                                    && (1..=plan.aggregate.workgroups())
                                        .contains(&local.workgroups),
                                "invalid workgroup-local aggregation"
                            );
                        }
                        ensure!(
                            !plan.dynamic_hash || matches!(plan.method, GroupMethod::Hash),
                            "dynamic sizing requires hash grouping"
                        );

                        let strategy = match plan.method {
                            GroupMethod::Dense(_) => GroupStrategy::Dense,
                            GroupMethod::Hash => GroupStrategy::Hash,
                            GroupMethod::Sort(_) => {
                                ensure!(
                                    plan.aggregate.lanes.is_power_of_two()
                                        && plan.aggregate.lanes > 1,
                                    "invalid scan width"
                                );

                                GroupStrategy::Sort
                            }
                        };

                        let max_groups = group_bound(&columns, row_count);
                        ensure!(
                            plan.max_groups == max_groups,
                            "invalid group cardinality bound"
                        );
                        let (method, buckets) =
                            schedule_method(strategy, keys, &columns, max_groups)?;

                        ensure!(plan.method == method, "invalid grouping method");

                        plan.compact.validate(buckets)?;

                        let (output, projected) = projection(keys, &self.outputs)?;

                        ensure!(
                            plan.output == output && plan.projected == projected,
                            "invalid group output"
                        );
                    }
                }
            }
        }

        Ok(())
    }
}

impl ProjectionPlan<'_> {
    pub(super) fn validate(&self, rows: usize, sources: &HashMap<ColumnId, &Column>) -> Result<()> {
        let schedule = &self.schedule;
        let mut text = BTreeSet::new();

        for (index, write) in self.writes.iter().enumerate() {
            match *write {
                ProjectionWrite::Compute(id) => ensure!(
                    id.0 < self.expressions.len(),
                    "unknown projection expression"
                ),
                ProjectionWrite::Copy(id) => {
                    let column = sources.get(&id).context("unknown copy source")?;
                    if matches!(column.storage(), ColumnStorage::VariableWidth { .. }) {
                        text.insert(WriteId(index));
                    }
                }
            }
        }

        if rows == 0 {
            ensure!(
                matches!(schedule.rows, ProjectionRows::Empty { .. })
                    && schedule.stages.is_empty()
                    && schedule.temps.is_empty()
                    && schedule.aliases.is_empty(),
                "invalid empty projection"
            );

            return Ok(());
        }

        let mut pending: BTreeSet<_> = (0..self.writes.len()).map(WriteId).collect();
        for (&alias, &source) in &schedule.aliases {
            ensure!(
                source < alias && pending.remove(&alias) && pending.contains(&source),
                "invalid write alias"
            );
            let (ProjectionWrite::Copy(a), ProjectionWrite::Copy(b)) =
                (self.writes[alias.0], self.writes[source.0])
            else {
                bail!("only copies can alias storage")
            };

            ensure!(
                sources[&a].buffers(|b| b)? == sources[&b].buffers(|b| b)?,
                "aliased writes must share storage"
            );
        }

        schedule.validate_stages(rows, pending, text)
    }
}

impl ProjectionSchedule<'_> {
    fn validate_stages(
        &self,
        rows: usize,
        mut pending: BTreeSet<WriteId>,
        text: BTreeSet<WriteId>,
    ) -> Result<()> {
        let mut claimed = BTreeSet::new();
        let mut claim = |id: TempId, expected| -> Result<()> {
            ensure!(
                self.temps.get(id.0) == Some(&expected) && claimed.insert(id),
                "invalid or reused temporary {id:?}"
            );
            Ok(())
        };
        let mut selection = None;
        let mut count = None;
        let mut lengths = BTreeMap::new();
        let mut stages = self.stages.iter();

        while let Some((grid, op)) = stages.next() {
            grid.validate(rows)?;

            match op {
                ProjectionOp::Select { selection: s, .. } => {
                    ensure!(
                        count.is_none() && s.lanes == grid.lanes && s.lanes.is_multiple_of(32),
                        "invalid selection"
                    );

                    claim(s.bitmap, Temp::Words(rows.div_ceil(32)))?;
                    claim(s.offsets, Temp::Words(grid.blocks()))?;
                    let total = scan(&mut stages, s.offsets, grid.blocks())?;
                    claim(total, Temp::Words(1))?;
                    count = Some(total);
                    selection = Some(*s);
                }
                ProjectionOp::Project { placement, writes } => {
                    match placement {
                        Placement::Direct => ensure!(
                            matches!(self.rows, ProjectionRows::Input),
                            "invalid direct placement"
                        ),
                        Placement::Selected(s) => {
                            ensure!(selection == Some(*s), "missing selection")
                        }
                        Placement::Atomic { count: id, .. } => {
                            ensure!(
                                self.stages.len() == 1,
                                "atomic writes must share a reservation"
                            );

                            claim(*id, Temp::AtomicCounter)?;
                            count = Some(*id);
                        }
                    }

                    for id in writes {
                        ensure!(
                            !text.contains(id) && pending.remove(id),
                            "invalid or duplicate word write"
                        );
                    }
                }
                ProjectionOp::TextLengths {
                    write,
                    bitmap,
                    lengths: id,
                } => {
                    ensure!(
                        selection.is_some_and(|s| s.bitmap == *bitmap)
                            && text.contains(write)
                            && lengths.insert(*write, *id).is_none(),
                        "invalid text lengths"
                    );

                    claim(*id, Temp::Words(rows))?;
                    claim(scan(&mut stages, *id, rows)?, Temp::ByteCount(*write))?;
                }
                ProjectionOp::ScatterText {
                    write,
                    selection: s,
                    lengths: id,
                } => {
                    ensure!(
                        selection == Some(*s)
                            && lengths.remove(write) == Some(*id)
                            && pending.remove(write),
                        "invalid text scatter"
                    );
                }
                ProjectionOp::Scan { .. } => {
                    bail!("orphan scan stage")
                }
            }
        }

        ensure!(
            pending.is_empty() && lengths.is_empty(),
            "missing projection write"
        );
        ensure!(claimed.len() == self.temps.len(), "unused temporary");

        match self.rows {
            ProjectionRows::Input if count.is_none() => Ok(()),
            ProjectionRows::Computed(id) if count == Some(id) => Ok(()),
            _ => bail!("invalid projection row count"),
        }
    }
}

fn scan(
    stages: &mut std::slice::Iter<'_, (Grid, ProjectionOp<'_>)>,
    values: TempId,
    rows: usize,
) -> Result<TempId> {
    let Some((
        grid,
        ProjectionOp::Scan {
            values: src,
            totals,
        },
    )) = stages.next()
    else {
        bail!("missing scan")
    };
    grid.validate(rows)?;
    ensure!(
        *src == values && grid.lanes > 1 && grid.lanes.is_power_of_two(),
        "invalid scan"
    );
    Ok(*totals)
}
