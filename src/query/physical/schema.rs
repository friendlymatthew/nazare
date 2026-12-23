use super::{group::ColumnInfo, plan::*, schedule::*};
use crate::{
    DataType,
    query::logical::{ColumnId, LogicalField},
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;

/// Storage requirements visible before GPU buffers are assigned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageKind {
    Scalar,
    Text,
    /// All such fields in this relation share one record buffer.
    Shared,
    DeferredAverage,
    DeferredSumRatio,
}

#[derive(Clone, Debug)]
pub struct ColumnSpec<'a> {
    pub field: &'a LogicalField,
    /// Aliases retain distinct output IDs but compare identically.
    pub identity: ColumnId,
    pub storage: StorageKind,
    pub(crate) info: ColumnInfo,
}

#[derive(Clone, Debug)]
pub struct RelationSchema<'a> {
    pub columns: Vec<ColumnSpec<'a>>,
    pub capacity: usize,
    pub computed: bool,
    pub indexed: bool,
}

impl<'a> RelationSchema<'a> {
    pub fn column(&self, id: ColumnId) -> Option<&ColumnSpec<'a>> {
        self.columns.iter().find(|c| c.field.id == id)
    }

    pub(super) fn project(&self, plan: &ProjectionPlan<'a>) -> Result<Self> {
        ensure!(
            plan.writes
                .iter()
                .all(|w| matches!(w, ProjectionWrite::Compute(_)))
                && matches!(
                    plan.schedule.rows,
                    ProjectionRows::Input | ProjectionRows::Empty { .. }
                )
                && plan.schedule.stages.iter().all(|(_, op)| matches!(
                    op,
                    ProjectionOp::Project {
                        placement: Placement::Direct,
                        ..
                    }
                )),
            "invalid intermediate projection schedule"
        );
        plan.validate(self.capacity, &HashMap::new())?;
        self.validate_reads(&plan.expressions)?;
        let mut columns = Vec::new();
        let mut identities = HashMap::new();
        for out in &plan.outputs {
            let field = out.field;
            let spec = match out.source {
                ProjectionSource::Existing(id) => {
                    let source = self.column(id).context("unknown intermediate column")?;
                    ColumnSpec {
                        field,
                        ..source.clone()
                    }
                }
                ProjectionSource::Written(write) => {
                    let ProjectionWrite::Compute(expr) =
                        plan.writes.get(write.0).context("unknown write")?
                    else {
                        bail!("unexpected copy")
                    };
                    let mut info = ColumnInfo::new(plan.expressions[expr.0].data_type());
                    info.domain = out.domain;
                    ColumnSpec {
                        field,
                        info,
                        storage: StorageKind::Scalar,
                        identity: *identities.entry(write.0).or_insert(field.id),
                    }
                }
            };
            ensure!(
                spec.info.ty == field.field_ref.data_type,
                "intermediate column type mismatch"
            );
            columns.push(spec);
        }
        Ok(Self {
            columns,
            capacity: self.capacity,
            computed: self.computed,
            indexed: self.indexed,
        })
    }

    pub(super) fn validate_reads(&self, expressions: &[&crate::query::expr::Expr]) -> Result<()> {
        for expr in expressions {
            let mut valid = true;
            expr.visit_columns(&mut |id| {
                valid &= self.column(id).is_some_and(|col| !col.info.nullable)
            });
            ensure!(valid, "unknown or nullable intermediate operand");
        }
        Ok(())
    }

    pub(super) fn aggregate(&self, plan: &AggregatePlan<'a>) -> Result<Self> {
        let input = plan.schedule.input();
        self.validate_reads(&input.expressions)?;
        self.validate_reads(&input.predicates)?;
        aggregate_schema(plan, self.capacity, self.computed, |id| {
            self.column(id).map(|c| c.info)
        })
    }
}

fn aggregate_schema<'a>(
    plan: &AggregatePlan<'a>,
    rows: usize,
    computed: bool,
    source: impl Fn(ColumnId) -> Option<ColumnInfo>,
) -> Result<RelationSchema<'a>> {
    plan.validate(rows, computed, &source)?;
    let mut columns = Vec::new();
    let mut identities = HashMap::new();
    let global = !matches!(plan.schedule, AggregateSchedule::Grouped { .. });
    let nullable =
        global && (computed || rows == 0 || !plan.schedule.input().predicates.is_empty());
    for out in &plan.outputs {
        let identity = *identities.entry(out.value).or_insert(out.field.id);
        let mut info = ColumnInfo::new(out.field.field_ref.data_type);
        let storage = match out.value {
            FinalizeExpr::Key(id) => {
                info = source(id).context("unknown grouping key")?;
                info.ordered = false;
                info.unique |= matches!(plan.schedule, AggregateSchedule::Grouped { keys, .. } if keys.len()==1);
                stored(out.field)
            }
            FinalizeExpr::State(id) => {
                let state = plan.accumulators.as_slice()[id.0];
                info.nullable = nullable && !state.is_count();
                info.total = state.is_count() || state.is_sum();
                // An extremum is drawn from its input column. Preserve its
                // bounds for arithmetic in the consuming pipeline.
                if let Accumulator::Min(arg, _) | Accumulator::Max(arg, _) = state
                    && let crate::query::expr::Expr::Column { id, .. } =
                        plan.schedule.input().expressions[arg.0]
                {
                    info.domain = source(*id).and_then(|column| column.domain);
                }
                StorageKind::Shared
            }
            FinalizeExpr::Average { .. } => {
                info.nullable = nullable;
                StorageKind::DeferredAverage
            }
            FinalizeExpr::DivideSum { .. } | FinalizeExpr::SumRatio { .. } => {
                info.nullable = nullable;
                StorageKind::DeferredSumRatio
            }
        };
        columns.push(ColumnSpec {
            field: out.field,
            identity,
            storage,
            info,
        });
    }
    let (capacity, computed) = match &plan.schedule {
        AggregateSchedule::Grouped { execution, .. } => match execution {
            GroupExecution::Empty => (0, false),
            GroupExecution::OrderedJoin(plan) => (plan.capacity, true),
            GroupExecution::Buckets(groups) => (groups.output_capacity(), true),
        },
        _ => (1, false),
    };
    Ok(RelationSchema {
        columns,
        capacity,
        computed,
        indexed: false,
    })
}

fn stored(field: &LogicalField) -> StorageKind {
    if field.field_ref.data_type == DataType::Utf8 {
        StorageKind::Text
    } else {
        StorageKind::Scalar
    }
}

impl<'a> Pipeline<'a> {
    pub(super) fn scan_schema(&self) -> Result<RelationSchema<'a>> {
        let Input::Scan {
            columns: inputs,
            row_count,
        } = &self.input
        else {
            bail!("expected scan")
        };
        let mut sources = HashMap::with_capacity(inputs.len());
        for input in inputs {
            ensure!(
                input.column.row_count() == *row_count,
                "scan row count mismatch"
            );
            ensure!(
                sources.insert(input.output.id, input.column).is_none(),
                "duplicate scan column"
            );
        }

        let mut columns = Vec::new();
        let (capacity, computed) = match &self.output {
            Output::Materialize(plan) => {
                plan.validate(*row_count, &sources)?;
                let mut first = HashMap::new();
                let mut identity = |id| -> Result<ColumnId> {
                    let column = *sources.get(&id).context("unknown projection input")?;
                    Ok(*first.entry(std::ptr::from_ref(column)).or_insert(id))
                };
                let mut computed = vec![None; plan.writes.len()];
                for out in &plan.outputs {
                    let identity = match out.source {
                        ProjectionSource::Existing(id) => {
                            ensure!(
                                !matches!(plan.schedule.rows, ProjectionRows::Computed(_)),
                                "invalid passthrough column"
                            );
                            identity(id)?
                        }
                        ProjectionSource::Written(write) => {
                            match plan.writes.get(write.0).context("unknown write")? {
                                ProjectionWrite::Copy(id) => identity(*id)?,
                                ProjectionWrite::Compute(_) => {
                                    *computed[write.0].get_or_insert(out.field.id)
                                }
                            }
                        }
                    };
                    let mut info = sources.get(&identity).map_or_else(
                        || ColumnInfo::new(out.field.field_ref.data_type),
                        |column| ColumnInfo::scan(column),
                    );
                    if !sources.contains_key(&identity) {
                        info.domain = out.domain;
                        info.dictionary = info.ty == DataType::Utf8;
                    }
                    if !matches!(plan.schedule.rows, ProjectionRows::Input) {
                        info.ordered = false;
                    }
                    columns.push(ColumnSpec {
                        info,
                        field: out.field,
                        identity,
                        storage: stored(out.field),
                    });
                }
                match plan.schedule.rows {
                    ProjectionRows::Computed(_) => (*row_count, true),
                    ProjectionRows::Input => (*row_count, false),
                    ProjectionRows::Empty { .. } => (0, false),
                }
            }
            Output::Aggregate(plan) => {
                ensure!(
                    plan.ordered_join().is_none(),
                    "ordered aggregation requires a join"
                );
                return aggregate_schema(plan, *row_count, false, |id| {
                    sources.get(&id).map(|c| ColumnInfo::scan(c))
                });
            }
            Output::Join(_)
            | Output::DirectJoinAggregate { .. }
            | Output::OrderedJoinAggregate { .. }
            | Output::Limit(_)
            | Output::Page { .. }
            | Output::TopK(_) => {
                bail!("expected intermediate input")
            }
            Output::Filter { .. } => bail!("standalone filter requires an intermediate input"),
            Output::Order(_) => bail!("order by requires an intermediate input"),
        };
        Ok(RelationSchema {
            columns,
            capacity,
            computed,
            indexed: false,
        })
    }
}
