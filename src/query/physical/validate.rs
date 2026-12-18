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
        Ok(schemas)
    }
}

impl<'a> Pipeline<'a> {
    pub(super) fn schema(&self, schemas: &[RelationSchema<'a>]) -> Result<RelationSchema<'a>> {
        let schema = match self.input {
            Input::Scan { .. } => self.scan_schema()?,
            Input::Intermediate { pipeline: id } => {
                let input = schemas.get(id.0).context("invalid pipeline dependency")?;
                ensure!(
                    self.definitions.is_empty(),
                    "unexpected intermediate definitions"
                );
                match &self.output {
                    Output::Filter { grid, predicates } => {
                        ensure!(*grid == Grid::block(input.capacity), "invalid filter grid");
                        ensure!(
                            !predicates.is_empty()
                                && predicates
                                    .iter()
                                    .all(|p| p.data_type() == crate::DataType::Boolean),
                            "expected filter predicates"
                        );
                        input.validate_reads(predicates)?;
                        RelationSchema {
                            computed: input.capacity > 0,
                            indexed: input.capacity > 0,
                            ..input.clone()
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
                    Output::Aggregate(plan) => input.aggregate(plan)?,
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
    fn validate(&self, schema: &RelationSchema<'_>) -> Result<()> {
        self.grid.validate(schema.capacity)?;
        ensure!(!self.passes.is_empty(), "missing order by passes");

        for pass in &self.passes {
            ensure!(!pass.keys.is_empty(), "missing order by keys");

            for key in &pass.keys {
                ensure!(
                    schema.column(key.column).is_some(),
                    "invalid order by source"
                );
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
                Accumulator::SumProduct { left, right, .. } => valid(left) && valid(right),
                Accumulator::Sum(id, ty) => {
                    valid(id)
                        || matches!(input.expressions.get(id.0),
                    Some(crate::query::expr::Expr::Column { id, data_type }) if *data_type == ty && source(*id).is_some_and(|c| c.total))
                }
                Accumulator::Min(id, _) | Accumulator::Max(id, _) => valid(id),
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
                    let column = source(*id).context("unknown grouping key")?;
                    ensure!(!column.nullable, "nullable grouping keys are unsupported");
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
