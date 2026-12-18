use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{Context, Result, bail, ensure};

use super::{plan::*, schedule::*};
use crate::{
    query::logical::ColumnId,
    storage::{Column, ColumnStorage},
};

impl PhysicalPlan<'_> {
    /// check the execution contract without allocating buffers or emitting shaders
    pub fn validate(&self) -> Result<()> {
        let (pipeline, rest) = self
            .pipelines
            .split_first()
            .context("missing scan pipeline")?;
        let Input::Scan { columns, row_count } = &pipeline.input else {
            bail!("first pipeline must read a scan");
        };

        let mut sources = HashMap::new();
        for column in columns {
            ensure!(
                column.column.row_count() == *row_count,
                "scan row count mismatch"
            );
            ensure!(
                sources.insert(column.output.id, column.column).is_none(),
                "duplicate scan column"
            );
        }

        match &pipeline.output {
            Output::Aggregate(plan) => plan.validate(*row_count, &sources),
            Output::Materialize(plan) => plan.validate(*row_count, &sources),
            Output::Order(_) => bail!("order by requires an intermediate input"),
        }?;

        ensure!(rest.len() <= 1, "order by must be terminal");

        if let Some(next) = rest.first() {
            let Input::Intermediate { pipeline: source } = next.input else {
                bail!("expected intermediate input");
            };

            ensure!(source == PipelineId(0), "invalid order by input");
            let Output::Order(order) = &next.output else {
                bail!("expected order by after scan pipeline");
            };

            ensure!(
                next.definitions.is_empty(),
                "unexpected definitions in order pipeline"
            );

            order.validate(pipeline)?;
        }

        Ok(())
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

impl OrderSchedule {
    fn validate(&self, pipeline: &Pipeline<'_>) -> Result<()> {
        self.grid.validate(pipeline.output_capacity()?)?;
        ensure!(!self.passes.is_empty(), "missing order by passes");

        for pass in &self.passes {
            ensure!(!pass.keys.is_empty(), "missing order by keys");

            for key in &pass.keys {
                let available = match (&pipeline.output, key.source) {
                    (Output::Materialize(plan), OrderSource::Projection(index)) => {
                        index < plan.outputs.len()
                    }
                    (Output::Aggregate(plan), source) => plan
                        .outputs
                        .iter()
                        .any(|out| OrderSource::from(out.value) == source),
                    _ => false,
                };
                ensure!(available, "invalid order by source");
            }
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
    fn validate(&self, row_count: usize, sources: &HashMap<ColumnId, &Column>) -> Result<()> {
        let input = self.schedule.input();
        let states = self.accumulators.as_slice();

        ensure!(
            matches!(states.first(), Some(Accumulator::Count)),
            "missing row count state"
        );

        let valid = |id: ExprId| id.0 < input.expressions.len();

        for &state in &states[1..] {
            let known = match state {
                Accumulator::Count => bail!("duplicate row count state"),
                Accumulator::SumProduct { left, right, .. } => valid(left) && valid(right),
                Accumulator::Sum(id, _) | Accumulator::Min(id, _) | Accumulator::Max(id, _) => {
                    valid(id)
                }
            };
            ensure!(known, "unknown aggregate expression");
        }

        for output in &self.outputs {
            match output.value {
                FinalizeExpr::State(id) => {
                    ensure!(id.0 < states.len(), "unknown accumulator")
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
                    row_count == 0 || (input.predicates.is_empty() && states.len() == 1),
                    "aggregate requires a reduction"
                );
                ensure!(
                    values.len() == states.len()
                        && values[0] == Some(row_count as u64)
                        && values[1..].iter().all(Option::is_none),
                    "invalid aggregate constants"
                );
            }
            AggregateSchedule::Reduce { rows, partials, .. } => {
                let mut remaining = row_count;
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
                use super::group::{check_key, projection, schedule_method};
                ensure!(
                    !keys.is_empty() && keys.iter().collect::<BTreeSet<_>>().len() == keys.len(),
                    "invalid grouping keys"
                );

                let mut columns = Vec::new();
                for id in *keys {
                    let column = *sources.get(id).context("unknown grouping key")?;
                    check_key(column)?;
                    columns.push(column);
                }

                match execution {
                    GroupExecution::Empty => {
                        ensure!(row_count == 0, "nonempty input requires group aggregation")
                    }
                    GroupExecution::Buckets(plan) => {
                        plan.aggregate.validate(row_count)?;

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

                        let (method, buckets) =
                            schedule_method(strategy, keys, &columns, plan.aggregate)?;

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
    fn validate(&self, rows: usize, sources: &HashMap<ColumnId, &Column>) -> Result<()> {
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

        for output in &self.outputs {
            match output.source {
                ProjectionSource::Existing(id) => ensure!(
                    sources.contains_key(&id)
                        && !matches!(schedule.rows, ProjectionRows::Computed(_)),
                    "invalid passthrough column"
                ),
                ProjectionSource::Written(id) => {
                    ensure!(id.0 < self.writes.len(), "unknown output write")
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
        let mut temps = TempValidator::new(&self.temps);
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

                    temps.claim(s.bitmap, Temp::Words(rows.div_ceil(32)))?;
                    temps.claim(s.offsets, Temp::Words(grid.blocks()))?;
                    count =
                        Some(temps.scan(&mut stages, s.offsets, grid.blocks(), Temp::Words(1))?);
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

                            temps.claim(*id, Temp::AtomicCounter)?;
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

                    temps.claim(*id, Temp::Words(rows))?;
                    temps.scan(&mut stages, *id, rows, Temp::ByteCount(*write))?;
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
                ProjectionOp::Scan { .. } | ProjectionOp::AddOffsets { .. } => {
                    bail!("orphan scan stage")
                }
            }
        }

        ensure!(
            pending.is_empty() && lengths.is_empty(),
            "missing projection write"
        );
        ensure!(temps.claimed.len() == self.temps.len(), "unused temporary");

        match self.rows {
            ProjectionRows::Input if count.is_none() => Ok(()),
            ProjectionRows::Computed(id) if count == Some(id) => Ok(()),
            _ => bail!("invalid projection row count"),
        }
    }
}

struct TempValidator<'a> {
    temps: &'a [Temp],
    claimed: BTreeSet<TempId>,
}

impl<'a> TempValidator<'a> {
    fn new(temps: &'a [Temp]) -> Self {
        Self {
            temps,
            claimed: BTreeSet::new(),
        }
    }

    fn claim(&mut self, id: TempId, expected: Temp) -> Result<()> {
        ensure!(
            self.temps.get(id.0) == Some(&expected) && self.claimed.insert(id),
            "invalid or reused temporary {id:?}"
        );

        Ok(())
    }

    // each scan consumes block totals until one remains, then applies offsets in reverse order
    fn scan<'p>(
        &mut self,
        stages: &mut std::slice::Iter<'_, (Grid, ProjectionOp<'p>)>,
        values: TempId,
        rows: usize,
        total: Temp,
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

        if grid.blocks() == 1 {
            self.claim(*totals, total)?;
            return Ok(*totals);
        }

        self.claim(*totals, Temp::Words(grid.blocks()))?;

        let result = self.scan(stages, *totals, grid.blocks(), total)?;

        let Some((
            add,
            ProjectionOp::AddOffsets {
                values: dst,
                offsets,
            },
        )) = stages.next()
        else {
            bail!("missing scan offsets")
        };

        ensure!(
            add == grid && *dst == values && offsets == totals,
            "invalid scan offsets"
        );

        Ok(result)
    }
}
