use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};

use super::{
    RelationSchema,
    aggregate::AggregatePlanner,
    expr::{ExprRange, literal_domain, result_range, scan_domain},
    plan::*,
    projection::ProjectionPlanner,
    scheduler::SchedulingContext,
};
use crate::{
    catalog::{Catalog, TableId},
    gpu::GpuLimits,
    query::{
        expr::Expr,
        logical::{
            AggregateOutput, AggregateValue, Assignment, ColumnId, JoinKey, LogicalField,
            LogicalPlan, ScanColumn,
        },
    },
    storage::ColumnDomain,
};

struct Binding<'a> {
    definition: Option<&'a Expr>,
    domain: Option<ColumnDomain>,
}

// defer output planning until the pipeline's consumer is known
pub(super) struct Rows<'a> {
    input: Input<'a>,
    intermediate: Option<RelationSchema<'a>>,
    pub(super) predicates: Vec<&'a Expr>,
    fields: Vec<&'a LogicalField>,
    columns: HashMap<ColumnId, Binding<'a>>,
    checked: Vec<&'a Expr>,
    definitions: BTreeMap<ColumnId, &'a Expr>,
}

impl<'a> Rows<'a> {
    fn intermediate(id: PipelineId, schema: &RelationSchema<'a>) -> Self {
        let columns = schema
            .columns
            .iter()
            .map(|c| {
                (
                    c.field.id,
                    Binding {
                        definition: None,
                        domain: c
                            .info
                            .domain
                            .or_else(|| super::expr::integer_bounds(c.field.field_ref.data_type)),
                    },
                )
            })
            .collect();
        Self {
            input: Input::Intermediate { pipeline: id },
            intermediate: Some(schema.clone()),
            predicates: Vec::new(),
            fields: schema.columns.iter().map(|c| c.field).collect(),
            columns,
            checked: Vec::new(),
            definitions: BTreeMap::new(),
        }
    }

    pub(super) fn context(&self, mut limits: GpuLimits) -> Result<SchedulingContext<'_>> {
        // Checked expressions share one atomic flag, including when wide
        // projections must be split across multiple dispatches.
        if !self.checked.is_empty() {
            limits.max_storage_bindings = limits.max_storage_bindings.saturating_sub(1);
        }
        if let Some(schema) = &self.intermediate {
            return Ok(SchedulingContext::intermediate(
                schema,
                &self.definitions,
                limits,
            ));
        }
        SchedulingContext::new(&self.input, &self.definitions, limits)
    }

    // Intermediate inputs (especially joins) may repeat a source row.
    pub(super) fn scan_abs_sum(&self, id: ColumnId) -> Option<u64> {
        let Input::Scan { columns, .. } = &self.input else {
            return None;
        };
        columns.iter().find(|c| c.output.id == id)?.column.abs_sum
    }

    pub(super) fn row_count(&self) -> Result<usize> {
        if let Some(schema) = &self.intermediate {
            return Ok(schema.capacity);
        }
        let Input::Scan { row_count, .. } = self.input else {
            anyhow::bail!("unknown input row count")
        };

        Ok(row_count)
    }

    pub(super) fn count_valid(&self, expr: &Expr) -> Result<Accumulator> {
        // All nullable fields of one global reduction share its contributing count.
        // Strict expressions are valid exactly when their nullable inputs are.
        let mut count = Accumulator::Count;
        let mut valid = true;
        expr.visit_columns(
            &mut |id| match self.intermediate.as_ref().and_then(|s| s.column(id)) {
                Some(column) if column.info.nullable => count = Accumulator::CountValid(id),
                Some(_) => (),
                None => valid = false,
            },
        );
        ensure!(valid, "unknown COUNT operand");
        if count != Accumulator::Count {
            ensure!(
                expr.is_strict(),
                "COUNT over nullable boolean logic is unsupported"
            );
        }
        Ok(count)
    }

    pub(super) fn resolve(&mut self, expr: &'a Expr) -> Result<Option<ColumnDomain>> {
        let ExprRange::Word(domain) = self.range(expr)? else {
            anyhow::bail!("integer arithmetic may overflow a 32-bit value")
        };

        Ok(domain)
    }

    // Only the consumer of the outer expression can accept a wide result.
    pub(super) fn range(&mut self, expr: &'a Expr) -> Result<ExprRange> {
        let domain = match expr {
            Expr::Column { id, .. } => {
                let binding = self.columns.get(id).context("unknown column")?;

                if let Some(definition) = binding.definition {
                    self.definitions.insert(*id, definition);
                }

                binding.domain
            }
            Expr::Binary {
                left,
                op,
                right,
                result_type,
            } => {
                let a = self.resolve(left)?;
                let b = self.resolve(right)?;
                let range = result_range(*op, *result_type, a, b)?;
                if matches!(range, ExprRange::Wide(_)) {
                    // No arithmetic executes on a known-empty input.
                    if matches!(self.row_count(), Ok(0)) {
                        return Ok(ExprRange::Word(None));
                    }
                    // The extrema may belong to different rows, or be filtered
                    // out. Check only evaluated rows and bound successful values
                    // by the word type, including inside SUM and AVG.
                    if matches!(result_type, crate::DataType::Integer { scale: 0, .. }) {
                        self.checked.push(expr);
                        return Ok(ExprRange::Word(super::expr::integer_bounds(*result_type)));
                    }
                }
                return Ok(range);
            }
            Expr::Unary {
                op: crate::query::expr::UnaryOp::Year,
                expr,
                ..
            } => {
                // Every complete year has between 365 and 366 days.
                self.resolve(expr)?.map(|d| ColumnDomain {
                    min: 1970 + d.min.div_euclid(365).min(d.min.div_euclid(366)),
                    max: 1970 + d.max.div_euclid(365).max(d.max.div_euclid(366)),
                })
            }
            Expr::Unary { expr, .. } | Expr::Cast { expr, .. } => {
                self.resolve(expr)?;
                None
            }
            Expr::Dictionary { code, .. } => self.resolve(code)?,
            Expr::Case {
                branches,
                otherwise,
            } => {
                let mut domain = self.resolve(otherwise)?;
                for (condition, result) in branches {
                    self.resolve(condition)?;
                    domain = domain
                        .zip(self.resolve(result)?)
                        .map(|(a, b)| ColumnDomain {
                            min: a.min.min(b.min),
                            max: a.max.max(b.max),
                        });
                }
                domain
            }
            Expr::Literal(value) => literal_domain(value),
        };

        Ok(ExprRange::Word(domain))
    }

    fn finish(self, output: Output<'a>) -> Pipeline<'a> {
        Pipeline {
            input: self.input,
            checked: self.checked,
            definitions: self.definitions,
            output,
        }
    }
}

impl<'a> Pipeline<'a> {
    // Alias columns with fresh query IDs while retaining the producer's
    // storage identities. This projection has no writes or dispatches.
    pub(super) fn alias(input: Input<'a>, outputs: Vec<ProjectionOutput<'a>>) -> Self {
        Self {
            input,
            checked: Vec::new(),
            definitions: BTreeMap::new(),
            output: Output::Materialize(ProjectionPlan {
                outputs,
                expressions: vec![],
                writes: vec![],
                schedule: Default::default(),
            }),
        }
    }
}

pub struct PhysicalPlanner<'a> {
    catalog: &'a Catalog,
    compaction: Compaction,
    grouping: GroupStrategy,
    limits: GpuLimits,
}

impl<'a> PhysicalPlanner<'a> {
    pub fn new(catalog: &'a Catalog) -> Self {
        Self {
            catalog,
            compaction: Compaction::Stable,
            grouping: GroupStrategy::Auto,
            limits: GpuLimits::default(),
        }
    }

    pub fn with_limits(mut self, limits: GpuLimits) -> Self {
        self.limits = limits;
        self
    }

    /// atomic strategies may reorder matching rows
    pub fn with_compaction(mut self, compaction: Compaction) -> Self {
        self.compaction = compaction;
        self
    }

    pub fn with_group_strategy(mut self, strategy: GroupStrategy) -> Self {
        self.grouping = strategy;
        self
    }

    pub fn plan<'plan>(&self, logical: &'plan LogicalPlan) -> Result<PhysicalPlan<'plan>>
    where
        'a: 'plan,
    {
        let mut planned = Vec::new();
        let mut relations = Vec::new();
        let mut body = logical;
        if let LogicalPlan::WithInputs {
            inputs,
            body: outer,
        } = logical
        {
            for (kind, input) in inputs {
                super::subquery::validate_slots(input, &planned)?;
                let (mut plan, schema) = self.plan_query(input, &relations)?;
                let mut layout = super::SubqueryLayout::plan(*kind, &schema, self.limits)?;
                if let super::SubqueryLayout::Lookup { filter, .. } = &mut layout
                    && let Some((scan, build)) = self.lookup_filter(input)?
                {
                    // Build directly from the scan, skipping selection and key compaction.
                    plan = self.plan_query(scan, &relations)?.0;
                    *filter = Some(build);
                }
                relations.push(matches!(layout, super::SubqueryLayout::Relation).then_some(schema));
                planned.push((layout, plan));
            }
            body = outer;
        }
        super::subquery::validate_slots(body, &planned)?;
        let (mut plan, _) = self.plan_query(body, &relations)?;
        plan.inputs = planned;
        Ok(plan)
    }

    fn lookup_filter(
        &self,
        node: &'a LogicalPlan,
    ) -> Result<Option<(&'a LogicalPlan, super::subquery::LookupFilter<'a>)>> {
        let LogicalPlan::Projection { input, assignments } = node else {
            return Ok(None);
        };
        let LogicalPlan::Filter {
            input: scan,
            predicate,
        } = input.as_ref()
        else {
            return Ok(None);
        };
        if !matches!(scan.as_ref(), LogicalPlan::Scan { .. }) {
            return Ok(None);
        }
        let column = |a: &Assignment| match a.expr {
            Expr::Column { id, .. } => Some(id),
            _ => None,
        };
        let (key, value) = match assignments.as_slice() {
            [a] if let Some(id) = column(a) => (id, None),
            [a, b] if let (Some(id), Some(v)) = (column(a), column(b)) => (id, Some(v)),
            _ => return Ok(None),
        };
        let rows = self.plan_rows(input)?;
        if !rows.checked.is_empty()
            || !rows
                .context(self.limits)?
                .lookup_filter_fits(key, &rows.predicates, true, value)?
        {
            return Ok(None);
        }
        Ok(Some((
            scan,
            super::subquery::LookupFilter {
                predicate,
                key,
                value,
            },
        )))
    }

    fn plan_query<'plan>(
        &self,
        logical: &'plan LogicalPlan,
        relations: &[Option<RelationSchema<'plan>>],
    ) -> Result<(PhysicalPlan<'plan>, RelationSchema<'plan>)>
    where
        'a: 'plan,
    {
        // Fuse scan-side projections and filters up to the first blocking operator.
        let mut stages = Vec::new();
        let mut node = logical;
        while let LogicalPlan::Limit { input, .. }
        | LogicalPlan::OrderBy { input, .. }
        | LogicalPlan::Aggregate { input, .. }
        | LogicalPlan::Filter { input, .. }
        | LogicalPlan::Projection { input, .. } = node
        {
            stages.push(node);
            node = input;
        }
        let end = stages
            .iter()
            .rposition(|op| {
                matches!(
                    op,
                    LogicalPlan::Limit { .. }
                        | LogicalPlan::OrderBy { .. }
                        | LogicalPlan::Aggregate { .. }
                )
            })
            .map_or(0, |i| match stages[i] {
                // Grouping by a derived key requires its materialized value.
                LogicalPlan::Aggregate { keys, .. }
                    if keys.is_empty()
                        || !stages[i + 1..]
                            .iter()
                            .any(|op| matches!(op, LogicalPlan::Projection { .. })) =>
                {
                    i
                }
                _ => i + 1,
            });
        let mut schemas = Vec::new();
        let mut pipelines = Vec::new();
        let mut expansions = Vec::new();
        if matches!(
            node,
            LogicalPlan::InnerJoin { .. } | LogicalPlan::Cte { .. }
        ) {
            self.plan_join_tree(node, &mut pipelines, &mut schemas, relations)?;
            expansions =
                super::ordered_join::preferred_expansions(&pipelines, &schemas, self.limits);
        } else {
            let base = stages.get(end).copied().unwrap_or(node);
            let pipeline = self.plan_node(base)?;
            stages.truncate(end);
            schemas.push(pipeline.schema(&[])?);
            pipelines.push(pipeline);
        }
        let mut filters = Vec::new();
        let mut stages = stages.into_iter().rev().peekable();
        while let Some(stage) = stages.next() {
            let id = PipelineId(pipelines.len() - 1);
            let schema = &schemas[id.0];
            if let LogicalPlan::Filter { predicate, .. } = stage {
                filters.push(predicate);
                if matches!(
                    stages.peek(),
                    Some(LogicalPlan::Filter { .. } | LogicalPlan::Aggregate { .. })
                ) {
                    continue;
                }
            }
            let mut rows = Rows::intermediate(id, schema);
            for predicate in filters.drain(..) {
                rows.resolve(predicate)?;
                rows.predicates.push(predicate);
            }
            let output = match stage {
                LogicalPlan::Limit {
                    count, offset: 0, ..
                } => Output::Limit(*count),
                LogicalPlan::Limit { count, offset, .. } => {
                    let context = rows.context(self.limits)?;
                    let grid = super::Grid::block(schema.capacity.min(*count as usize).max(1));
                    context.check_words(grid.rows)?;
                    ensure!(
                        3 + context.row_bindings() <= self.limits.max_storage_bindings,
                        "insufficient storage bindings for offset"
                    );
                    Output::Page {
                        grid,
                        count: *count,
                        offset: *offset,
                    }
                }
                LogicalPlan::Filter { .. } => {
                    let grid = rows.context(self.limits)?.filter_grid(&rows.predicates)?;
                    Output::Filter {
                        grid,
                        predicates: std::mem::take(&mut rows.predicates),
                    }
                }
                LogicalPlan::OrderBy { keys, .. } => {
                    let Some(schedule) = schema.schedule_order(keys, self.limits)? else {
                        continue;
                    };
                    if let Some(LogicalPlan::Limit { count, offset, .. }) = stages.peek()
                        && let Some(limit) = count.checked_add(*offset)
                        && *count != 0
                        && let Some(strategy) = schema.top_k_strategy(&schedule, limit)
                        // Gather needs parameters, winners and a source/destination pair.
                        && self.limits.max_storage_bindings >= 4 + usize::from(schema.computed) + usize::from(schema.indexed)
                    {
                        // Top-K supplies the ordered prefix. Keep the page stage to skip its first rows.
                        if *offset == 0 {
                            stages.next();
                        }
                        Output::TopK(super::TopKSchedule {
                            order: schedule,
                            strategy,
                            limit,
                        })
                    } else {
                        Output::Order(schedule)
                    }
                }
                LogicalPlan::Projection { assignments, .. } => {
                    self.bind_projection(&mut rows, assignments)?;
                    self.materialize(&mut rows)?
                }
                LogicalPlan::Aggregate { keys, outputs, .. } => {
                    // The root of this join tree is private to the next stage.
                    let candidate = match &pipelines[id.0] {
                        Pipeline {
                            input: Input::Intermediate { pipeline },
                            output: Output::Join(join),
                            ..
                        } => Some(super::join::Candidate {
                            join,
                            probe: &schemas[pipeline.0],
                            build: &schemas[join.build.0],
                        }),
                        _ => None,
                    };
                    let aggregate = AggregatePlanner::new(keys, &mut rows).plan(
                        outputs,
                        self.grouping,
                        self.limits,
                        candidate,
                    )?;
                    let direct = self.grouping == GroupStrategy::Auto
                        && !expansions.contains(&id.0)
                        && candidate
                            .and_then(|c| c.direct_bindings(&aggregate))
                            .is_some_and(|n| {
                                n + usize::from(
                                    !rows.checked.is_empty() || !pipelines[id.0].checked.is_empty(),
                                ) <= self.limits.max_storage_bindings
                            });
                    if direct || aggregate.ordered_join().is_some() {
                        let mut pipeline = pipelines.pop().unwrap();
                        pipeline.checked.extend(rows.checked);
                        let Output::Join(join) = pipeline.output else {
                            unreachable!()
                        };
                        let aggregate = Box::new(aggregate);
                        pipeline.output = if direct {
                            Output::DirectJoinAggregate { join, aggregate }
                        } else {
                            Output::OrderedJoinAggregate { join, aggregate }
                        };
                        schemas.pop();
                        schemas.push(pipeline.schema(&schemas)?);
                        pipelines.push(pipeline);
                        continue;
                    }
                    Output::Aggregate(aggregate)
                }
                _ => unreachable!(),
            };
            let pipeline = rows.finish(output);
            schemas.push(pipeline.schema(&schemas)?);
            pipelines.push(pipeline);
        }
        let mut plan = PhysicalPlan {
            root: PipelineId(pipelines.len() - 1),
            inputs: Vec::new(),
            late_text: Vec::new(),
            pipelines,
        };
        plan.schedule_range_joins(&expansions);
        Ok((plan, schemas.pop().context("missing root schema")?))
    }

    fn cte_reference(
        slot: usize,
        columns: &'a [ScanColumn],
        relations: &[Option<RelationSchema<'a>>],
    ) -> Result<Pipeline<'a>> {
        let schema = relations
            .get(slot)
            .and_then(Option::as_ref)
            .context("invalid CTE input slot")?;
        let outputs = columns
            .iter()
            .map(|column| {
                let source = schema
                    .columns
                    .get(column.source_index)
                    .context("invalid CTE column")?;
                Ok(ProjectionOutput {
                    field: &column.output,
                    source: ProjectionSource::Existing(source.field.id),
                    domain: source.info.domain,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Pipeline::alias(
            Input::Cte {
                slot,
                schema: Box::new(schema.clone()),
            },
            outputs,
        ))
    }

    fn append_pipeline(
        pipeline: Pipeline<'a>,
        pipelines: &mut Vec<Pipeline<'a>>,
        schemas: &mut Vec<RelationSchema<'a>>,
    ) -> Result<Rows<'a>> {
        let id = PipelineId(pipelines.len());
        schemas.push(pipeline.schema(schemas)?);
        pipelines.push(pipeline);
        Ok(Rows::intermediate(id, &schemas[id.0]))
    }

    fn reuse_probe_groups(
        &self,
        left: &Rows<'a>,
        right: &'a LogicalPlan,
        keys: &[JoinKey],
        pipelines: &mut Vec<Pipeline<'a>>,
        schemas: &mut Vec<RelationSchema<'a>>,
    ) -> Option<Pipeline<'a>> {
        let Input::Intermediate { pipeline } = left.input else {
            return None;
        };
        let LogicalPlan::Aggregate {
            input,
            keys: groups,
            outputs,
        } = right
        else {
            return None;
        };
        let ([key], [group]) = (keys, groups.as_slice()) else {
            return None;
        };
        if !outputs.iter().any(|o| {
            o.field.id == key.right && matches!(o.value, AggregateValue::Key(k) if k == *group)
        }) {
            return None;
        }
        let alias = super::join::group_input(
            self.catalog,
            pipelines,
            pipeline,
            &schemas[pipeline.0],
            key.left,
            *group,
            input,
        )?;
        // A live row count costs an extra binding. Keep the original scan
        // available until the aggregate fits on this device.
        let schema = alias.schema(schemas).ok()?;
        let rows = Rows::intermediate(PipelineId(pipelines.len()), &schema);
        let aggregate = self.plan_aggregate(rows, groups, outputs).ok()?;
        pipelines.push(alias);
        schemas.push(schema);
        Some(aggregate)
    }

    fn plan_join_tree(
        &self,
        node: &'a LogicalPlan,
        pipelines: &mut Vec<Pipeline<'a>>,
        schemas: &mut Vec<RelationSchema<'a>>,
        relations: &[Option<RelationSchema<'a>>],
    ) -> Result<Rows<'a>> {
        let LogicalPlan::InnerJoin {
            distinct_right,
            left,
            right,
            keys,
            predicates,
            columns,
        } = node
        else {
            // Keep filters pending until we know which kernel will consume them.
            let mut base = node;
            let mut predicates = Vec::new();
            while let LogicalPlan::Filter { predicate, input } = base {
                predicates.push(predicate);
                base = input;
            }
            let pipeline = match base {
                LogicalPlan::Aggregate {
                    input,
                    keys,
                    outputs,
                } => {
                    let rows = self.plan_join_tree(input, pipelines, schemas, relations)?;
                    if let Some(aggregate) = self.filtered_hash(
                        input,
                        &rows.predicates,
                        keys,
                        outputs,
                        pipelines,
                        schemas,
                    ) {
                        aggregate
                    } else {
                        self.plan_aggregate(rows, keys, outputs)?
                    }
                }
                LogicalPlan::Cte { slot, columns, .. } => {
                    Self::cte_reference(*slot, columns, relations)?
                }
                _ => return self.plan_rows(node),
            };

            let mut rows = Self::append_pipeline(pipeline, pipelines, schemas)?;
            for predicate in predicates {
                rows.resolve(predicate)?;
                rows.predicates.push(predicate);
            }
            return Ok(rows);
        };
        let grouped_right = matches!(right.as_ref(), LogicalPlan::Aggregate { .. });
        let left = self.plan_join_tree(left, pipelines, schemas, relations)?;
        let right = match self.reuse_probe_groups(&left, right, keys, pipelines, schemas) {
            Some(aggregate) => Self::append_pipeline(aggregate, pipelines, schemas)?,
            None => self.plan_join_tree(right, pipelines, schemas, relations)?,
        };
        if *distinct_right {
            ensure!(
                keys.len() == 1 && predicates.is_empty(),
                "EXISTS requires one correlated equality and no cross-table residuals"
            );
        }
        let super::join::LookupChoice {
            index: chosen,
            build_left,
            lookup,
            pair,
        } = super::join::choose_lookup(
            &left.context(self.limits)?,
            &right.context(self.limits)?,
            keys,
            *distinct_right,
            grouped_right,
        )?;
        let key = &keys[chosen];
        let residuals = keys
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != chosen && pair.is_none())
            .map(|(_, k)| &k.predicate)
            .chain(predicates)
            .collect::<Vec<_>>();
        let mut checked = Vec::new();
        let mut finish = |mut rows: Rows<'a>, key, build| -> Result<_> {
            checked.extend_from_slice(&rows.checked);
            let fits = rows.context(self.limits)?.lookup_filter_fits(
                key,
                &rows.predicates,
                build,
                pair.map(|(a, b)| if build { a } else { b }),
            )?;
            if let Input::Intermediate { pipeline } = rows.input {
                ensure!(fits, "insufficient bindings for intermediate join filter");
                return Ok((pipeline, key, rows.predicates));
            }
            let filters = if fits {
                std::mem::take(&mut rows.predicates)
            } else {
                Vec::new()
            };
            // Without predicates this projection simply references scan buffers.
            let output = self.materialize(&mut rows)?;
            let pipeline = rows.finish(output);
            let id = PipelineId(pipelines.len());
            schemas.push(pipeline.schema(schemas)?);
            pipelines.push(pipeline);
            Ok((id, key, filters))
        };
        let l = finish(left, key.left, build_left)?;
        let r = finish(right, key.right, !build_left)?;
        let ((build, build_key, build_predicates), (probe, probe_key, probe_predicates)) =
            if build_left { (l, r) } else { (r, l) };
        // Apply the same arithmetic range checks as single-input filters.
        if !predicates.is_empty() {
            let mut pair = Rows::intermediate(probe, &schemas[probe.0]);
            pair.columns
                .extend(Rows::intermediate(build, &schemas[build.0]).columns);
            for predicate in predicates {
                pair.resolve(predicate)?;
            }
            checked.extend(pair.checked);
        }
        // A multi-block scan can amortize a persistent table. Never retain
        // filtered row buffers, intermediate outputs or subquery inputs.
        let prepare_lookup = checked.is_empty()
            && pair.is_none()
            && matches!(pipelines[build.0].input, Input::Scan { row_count, .. } if super::Grid::block(row_count).blocks() > 1)
            && matches!(&pipelines[build.0].output, Output::Materialize(plan) if plan.writes.is_empty())
            && build_predicates.iter().all(|predicate| {
                let mut local = true;
                predicate.visit_reads(&mut |read| {
                    local &= matches!(read, crate::query::expr::Read::Column(_))
                });
                local
            });
        let residuals = super::join::schedule_residuals(
            &schemas[probe.0],
            probe_key,
            pair,
            &probe_predicates,
            residuals,
            self.limits,
        )?;
        let pipeline = Pipeline {
            input: Input::Intermediate { pipeline: probe },
            checked,
            definitions: BTreeMap::new(),
            output: Output::Join(JoinPlan {
                strategy: JoinStrategy::Direct,
                prepare_lookup,
                pair_bitmap_words: if pair.is_some() {
                    lookup.pair_bitmap_words(
                        schemas[probe.0].capacity,
                        self.limits.max_storage_buffer_bytes,
                    )
                } else {
                    0
                },
                semi: *distinct_right,
                pair,
                select_probe: columns
                    .iter()
                    .all(|id| schemas[probe.0].column(*id).is_some())
                    && columns.iter().any(|id| {
                        schemas[probe.0].column(*id).is_some_and(|c| {
                            c.info.ty == crate::DataType::Utf8 && !c.info.dictionary
                        })
                    }),
                build,
                build_key,
                probe_key,
                build_predicates,
                probe_predicates,
                residuals,
                columns,
                lookup,
            }),
        };
        Self::append_pipeline(pipeline, pipelines, schemas)
    }

    // A selective membership test can leave very few live groups. Compact row
    // IDs first so hashing clears and visits only a GPU-sized prefix. Keep the
    // fused plan when indexing needs too many bindings or cannot shrink the table.
    fn filtered_hash(
        &self,
        mut input: &'a LogicalPlan,
        predicates: &[&'a Expr],
        keys: &'a [ColumnId],
        outputs: &'a [AggregateOutput],
        pipelines: &mut Vec<Pipeline<'a>>,
        schemas: &mut Vec<RelationSchema<'a>>,
    ) -> Option<Pipeline<'a>> {
        use super::{AggregateSchedule, GroupExecution};
        use crate::query::expr::UnaryOp;

        if self.grouping != GroupStrategy::Auto
            || !predicates.iter().any(|p| {
                matches!(
                    p,
                    Expr::Unary {
                        op: UnaryOp::InSet(_),
                        ..
                    }
                )
            })
        {
            return None;
        }
        while let LogicalPlan::Filter { input: child, .. } = input {
            input = child;
        }
        if !matches!(input, LogicalPlan::Scan { .. }) {
            return None;
        }

        // The unfiltered projection aliases the original scan buffers.
        let scan = self.plan_node(input).ok()?;
        let schema = scan.schema(schemas).ok()?;
        let mut rows = Rows::intermediate(PipelineId(pipelines.len()), &schema);
        for predicate in predicates {
            rows.resolve(predicate).ok()?;
        }
        let grid = rows
            .context(self.limits)
            .ok()?
            .filter_grid(predicates)
            .ok()?;
        let filter = rows.finish(Output::Filter {
            grid,
            predicates: predicates.to_vec(),
        });
        let filtered = schema.filtered(grid, predicates).ok()?;
        let rows = Rows::intermediate(PipelineId(pipelines.len() + 1), &filtered);
        let pipeline = self.plan_aggregate(rows, keys, outputs).ok()?;
        let Output::Aggregate(aggregate) = &pipeline.output else {
            return None;
        };
        let AggregateSchedule::Grouped {
            execution: GroupExecution::Buckets(groups),
            ..
        } = &aggregate.schedule
        else {
            return None;
        };
        if !groups.dynamic_hash {
            return None;
        }
        pipelines.extend([scan, filter]);
        schemas.extend([schema, filtered]);
        Some(pipeline)
    }

    fn plan_node(&self, node: &'a LogicalPlan) -> Result<Pipeline<'a>> {
        match node {
            LogicalPlan::Aggregate {
                input,
                keys,
                outputs,
            } => self.plan_aggregate(self.plan_rows(input)?, keys, outputs),
            _ => {
                let mut rows = self.plan_rows(node)?;
                let output = self.materialize(&mut rows)?;
                Ok(rows.finish(output))
            }
        }
    }

    fn materialize(&self, rows: &mut Rows<'a>) -> Result<Output<'a>> {
        let predicates = std::mem::take(&mut rows.predicates);
        let compaction = (!predicates.is_empty()).then_some(self.compaction);
        let fields = rows.fields.iter().map(|&field| {
            let binding = &rows.columns[&field.id];
            (field, binding.definition, binding.domain)
        });
        let projection = ProjectionPlanner::new(compaction).plan(
            fields,
            rows.context(self.limits)?,
            predicates,
        )?;
        Ok(Output::Materialize(projection))
    }

    fn plan_rows(&self, node: &'a LogicalPlan) -> Result<Rows<'a>> {
        match node {
            LogicalPlan::WithInputs { .. }
            | LogicalPlan::Cte { .. }
            | LogicalPlan::Limit { .. }
            | LogicalPlan::InnerJoin { .. } => {
                anyhow::bail!("expected pipeline boundary")
            }
            LogicalPlan::Scan { table, columns, .. } => self.plan_scan(*table, columns),
            LogicalPlan::Filter { input, predicate } => self.plan_filter(input, predicate),
            LogicalPlan::Projection { input, assignments } => {
                let mut rows = self.plan_rows(input)?;
                self.bind_projection(&mut rows, assignments)?;
                Ok(rows)
            }
            LogicalPlan::Aggregate { .. } => {
                anyhow::bail!("cannot fuse aggregation into a scan")
            }
            LogicalPlan::OrderBy { .. } => anyhow::bail!("cannot fuse order by into a scan"),
        }
    }

    fn plan_aggregate(
        &self,
        mut rows: Rows<'a>,
        keys: &'a [ColumnId],
        outputs: &'a [AggregateOutput],
    ) -> Result<Pipeline<'a>> {
        let aggregate = AggregatePlanner::new(keys, &mut rows).plan(
            outputs,
            self.grouping,
            self.limits,
            None,
        )?;

        Ok(rows.finish(Output::Aggregate(aggregate)))
    }

    fn plan_filter(&self, input: &'a LogicalPlan, predicate: &'a Expr) -> Result<Rows<'a>> {
        let mut rows = self.plan_rows(input)?;
        rows.resolve(predicate)?;
        rows.predicates.push(predicate);

        Ok(rows)
    }

    fn bind_projection(&self, rows: &mut Rows<'a>, assignments: &'a [Assignment]) -> Result<()> {
        rows.fields.clear();

        for assignment in assignments {
            let field = &assignment.output;
            ensure!(
                assignment.expr.data_type() == field.field_ref.data_type,
                "projection type mismatch"
            );

            // resolve aliases once and reject forward references before binding the output
            if matches!(assignment.expr, Expr::Column { id, .. } if id == field.id && rows.columns.contains_key(&id))
            {
                rows.fields.push(field);
                continue;
            }
            let binding = match &assignment.expr {
                Expr::Column { id, .. } => {
                    let source = rows.columns.get(id).context("unknown column")?;

                    Binding {
                        definition: source.definition.or(Some(&assignment.expr)),
                        domain: source.domain,
                    }
                }
                expr => Binding {
                    definition: Some(expr),
                    domain: rows.resolve(expr)?,
                },
            };
            ensure!(
                rows.columns.insert(field.id, binding).is_none(),
                "duplicate column id"
            );

            rows.fields.push(field);
        }

        Ok(())
    }

    fn plan_scan(&self, table_id: TableId, columns: &'a [ScanColumn]) -> Result<Rows<'a>> {
        let table = self
            .catalog
            .table_by_id(table_id)
            .context("scan table no longer exists")?;

        let mut physical_columns = Vec::with_capacity(columns.len());
        let mut bindings = HashMap::with_capacity(columns.len());

        for scan in columns {
            let column = table
                .columns()
                .get(scan.source_index)
                .context("scan column index out of bounds")?;

            ensure!(
                column.field().data_type == scan.output.field_ref.data_type,
                "scan column type mismatch"
            );

            let binding = Binding {
                definition: None,
                domain: scan_domain(column),
            };
            ensure!(
                bindings.insert(scan.output.id, binding).is_none(),
                "duplicate column id"
            );

            physical_columns.push(PhysicalColumn {
                output: &scan.output,
                column,
            });
        }

        Ok(Rows {
            intermediate: None,
            input: Input::Scan {
                columns: physical_columns,
                row_count: table.row_count(),
            },
            predicates: Vec::new(),
            fields: columns.iter().map(|column| &column.output).collect(),
            columns: bindings,
            checked: Vec::new(),
            definitions: BTreeMap::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::physical::{ProjectionOp, ProjectionRows};
    use crate::{
        DataType, IntegerType,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer},
        storage::{Column, Field, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};
    use std::ptr;

    fn places() -> Result<Catalog> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let population = Field {
            name: "population".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        catalog.register(
            "places",
            Table::new([
                Column::upload_fixed(&gpu, population, &[2_000_000i32, 9_000_000])?,
                Column::upload_utf8(&gpu, "city", &["Paris", "London"])?,
                Column::upload_utf8(&gpu, "country", &["France", "England"])?,
            ])?,
        )?;

        Ok(catalog)
    }

    fn optimize(catalog: &Catalog, sql: &str) -> Result<LogicalPlan> {
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        Ok(optimizer(Binder::new(catalog).try_bind(&statement)?))
    }

    #[test]
    fn reuse_only_complete_probe_groups() -> Result<()> {
        let mut catalog = Catalog::default();
        let gpu = GpuContext::noop();
        let column = |name: &str, values: &[i32]| {
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                values,
            )
        };
        catalog.register(
            "sales",
            Table::new([column("sku", &[1, 1, 2])?, column("qty", &[2, 6, 3])?])?,
        )?;
        catalog.register("items", Table::new([column("id", &[1, 2])?])?)?;
        for (filter, scans) in [("", 2), ("AND s.qty > 1", 3)] {
            let sql = format!(
                "SELECT sum(s.qty) FROM sales s JOIN items i ON i.id=s.sku
                WHERE i.id=1 {filter} AND s.qty < (
                    SELECT 0.5 * avg(t.qty) FROM sales t WHERE t.sku=i.id)"
            );
            let logical = optimize(&catalog, &sql)?;
            let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
            assert_eq!(
                plan.pipelines
                    .iter()
                    .filter(|p| matches!(p.input, Input::Scan { .. }))
                    .count(),
                scans,
                "{sql}"
            );
        }
        Ok(())
    }

    #[test]
    fn grouped_cte_is_shared_by_scalar_and_join() -> Result<()> {
        let mut catalog = Catalog::default();
        let field = Field {
            name: "population".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "places",
            Table::new([Column::upload_fixed(
                &GpuContext::noop(),
                field,
                &[1i32, 1, 2],
            )?])?,
        )?;
        let mut logical = optimize(
            &catalog,
            "with totals as (
            select population as k, sum(population) as total from places group by k
        ) select population, total from places, totals
          where population = k and total = (select max(total) from totals)",
        )?;
        let planner = PhysicalPlanner::new(&catalog);
        let plan = planner.plan(&logical)?;
        use crate::query::physical::SubqueryLayout;
        let [
            (SubqueryLayout::Relation, producer),
            (SubqueryLayout::Scalar, scalar),
        ] = plan.inputs.as_slice()
        else {
            panic!("expected one shared producer and its scalar reduction");
        };
        assert_eq!(producer.pipelines.len(), 1);
        for consumer in [scalar, &plan] {
            assert_eq!(
                consumer
                    .pipelines
                    .iter()
                    .filter(|p| matches!(p.input, Input::Cte { slot: 0, .. }))
                    .count(),
                1
            );
        }

        let LogicalPlan::WithInputs { inputs, .. } = &mut logical else {
            unreachable!()
        };
        inputs.swap(0, 1);
        assert!(
            planner
                .plan(&logical)
                .unwrap_err()
                .to_string()
                .contains("invalid CTE input slot")
        );
        Ok(())
    }

    const MEMBERSHIP: &str =
        "select count(*) from places where population in (select population from places)";

    #[test]
    fn lookup_build_reads_scan_predicates_when_bindings_fit() -> Result<()> {
        use super::super::SubqueryLayout;
        let catalog = places()?;
        for sql in [
            "select a.population, count(b.city) from places a left join places b
             on a.population=b.population and b.city like '%Paris%' group by a.population",
            "select population from places a where not exists (select * from places b
             where b.population=a.population and b.population<>a.population and b.city like '%Paris%')",
        ] {
            let logical = optimize(&catalog, sql)?;
            let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
            let SubqueryLayout::Lookup { filter: Some(build), .. } = plan.inputs[0].0 else {
                panic!("expected fused lookup build");
            };
            let rows = PhysicalPlanner::new(&catalog);
            let LogicalPlan::WithInputs { inputs, .. } = &logical else { unreachable!() };
            let LogicalPlan::Projection { input, .. } = &inputs[0].1 else { unreachable!() };
            let scan = rows.plan_rows(input)?;
            // Parameters, lookup, key and both text buffers. The repeated key
            // in the second query must only consume one binding.
            for (max_storage_bindings, fits) in [(4, false), (5, true)] {
                let context = scan.context(GpuLimits { max_storage_bindings, ..GpuContext::noop().limits() })?;
                assert_eq!(context.lookup_filter_fits(build.key, &[build.predicate], true, build.value)?, fits);
            }
        }
        Ok(())
    }

    #[test]
    fn keyed_inputs_must_fit_device() -> Result<()> {
        let catalog = places()?;
        for sql in [
            "select a.population, count(b.city) from places a left join places b on a.population=b.population group by a.population",
            "select population from places a where not exists (select * from places b where b.population=a.population and b.population<>a.population)",
        ] {
            let logical = optimize(&catalog, sql)?;
            let limits = GpuLimits {
                max_storage_buffer_bytes: 1024,
                ..GpuContext::noop().limits()
            };
            let error = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)
                .unwrap_err();
            assert!(
                error.to_string().contains("lookup exceeds device limit"),
                "{error}"
            );
        }
        Ok(())
    }

    #[test]
    fn pair_bitmap_respects_probe_count_and_storage_budget() {
        let lookup = JoinLookup::pair(17).unwrap();
        // 34 slots, duplicate flag and two bitmap words.
        assert_eq!(lookup.pair_bitmap_words(35, 37 * 4), 2);
        assert_eq!(lookup.pair_bitmap_words(35, 37 * 4 - 1), 0);
        assert_eq!(lookup.pair_bitmap_words(34, 37 * 4), 0);
        let large = JoinLookup::pair((u32::MAX / 2) as usize).unwrap();
        assert_eq!(large.pair_bitmap_words(u32::MAX as usize, u64::MAX), 0);
    }

    #[test]
    fn sparse_membership_must_fit_device() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(&catalog, MEMBERSHIP)?;
        let limits = GpuLimits {
            max_storage_buffer_bytes: 1024,
            ..GpuContext::noop().limits()
        };
        let error = PhysicalPlanner::new(&catalog)
            .with_limits(limits)
            .plan(&logical)
            .unwrap_err();
        assert!(
            error.to_string().contains("membership bitmap exceeds"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn membership_build_and_consumer_budget_the_bitmap() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(&catalog, MEMBERSHIP)?;
        let planner = |max_storage_bindings| {
            PhysicalPlanner::new(&catalog).with_limits(GpuLimits {
                max_storage_bindings,
                ..GpuContext::noop().limits()
            })
        };
        // Building needs three bindings. Reduction also needs its own result buffer.
        for (budget, operation) in [(2, "membership bitmap"), (3, "reduction")] {
            let error = planner(budget).plan(&logical).unwrap_err();
            assert!(error.to_string().contains(operation), "{error}");
        }
        let plan = planner(4).plan(&logical)?;
        assert!(matches!(
            plan.inputs[0].0,
            crate::query::physical::SubqueryLayout::Bitmap {
                base: 2_000_000,
                size: 7_000_001,
                byte_len: 875_004
            }
        ));
        Ok(())
    }

    #[test]
    fn nested_inputs_require_earlier_slots_of_the_right_kind() -> Result<()> {
        let catalog = places()?;
        let mut nested = optimize(
            &catalog,
            "select count(*) from places where population in
            (select population from places where population in (select population from places))",
        )?;
        let planner = PhysicalPlanner::new(&catalog);
        planner.plan(&nested)?;
        let LogicalPlan::WithInputs { inputs, .. } = &mut nested else {
            unreachable!()
        };
        inputs.swap(0, 1);
        let error = planner.plan(&nested).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid Membership input slot 0"),
            "{error}"
        );

        let scalar = optimize(
            &catalog,
            "select population from places group by population
            having sum(population) > (select sum(population) from places)",
        )?;
        let LogicalPlan::WithInputs { mut inputs, .. } = scalar else {
            unreachable!()
        };
        let LogicalPlan::WithInputs { inputs: slots, .. } = &mut nested else {
            unreachable!()
        };
        slots.swap(0, 1);
        slots[0] = inputs.pop().unwrap();
        let error = planner.plan(&nested).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid Membership input slot 0"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn membership_filters_group_keys_before_hashing() -> Result<()> {
        use crate::query::physical::{AggregateSchedule, GroupExecution};
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let column = |name: &str, values: &[i32]| {
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                values,
            )
        };
        catalog.register(
            "items",
            Table::new([
                column("id", &[5000, 1, 5000])?,
                column("vendor", &[2, 1, 2])?,
                column("qty", &[1, 2, 3])?,
            ])?,
        )?;
        let logical = optimize(
            &catalog,
            "
            select id from items o where id in (select id from items where qty = 2)
            and qty > (select 0.5 * sum(i.qty) from items i where i.vendor = o.vendor and i.id = o.id)",
        )?;
        let limits = GpuLimits {
            max_storage_bindings: 16,
            ..gpu.limits()
        };
        for (strategy, dynamic) in [(GroupStrategy::Auto, true), (GroupStrategy::Hash, false)] {
            let plan = PhysicalPlanner::new(&catalog)
                .with_group_strategy(strategy)
                .with_limits(limits)
                .plan(&logical)?;
            crate::compiler::compile(&plan, limits)?;
            let (index, aggregate) = plan
                .pipelines
                .iter()
                .enumerate()
                .find_map(|(i, p)| match &p.output {
                    Output::Aggregate(a) => Some((i, a)),
                    _ => None,
                })
                .expect("grouped inner input");
            let AggregateSchedule::Grouped {
                execution: GroupExecution::Buckets(group),
                input,
                ..
            } = &aggregate.schedule
            else {
                panic!("expected buckets")
            };
            assert_eq!(group.dynamic_hash, dynamic);
            assert_eq!(input.predicates.is_empty(), dynamic);
            if dynamic {
                assert!(
                    matches!(&plan.pipelines[index-1].output, Output::Filter {predicates,..} if predicates.len()==1)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn group_bound_survives_repeated_build_rows_and_dimension_lookups() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let column = |name: &str, values: &[i32]| {
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                values,
            )
        };
        catalog.register(
            "people",
            Table::new([
                column("person", &[1, 2, 3])?,
                column("country", &[1, 2, 1])?,
                column("balance", &[20, 10, 20])?,
            ])?,
        )?;
        catalog.register(
            "sales",
            Table::new([
                column("sale", &[1, 2, 3, 4, 5])?,
                column("buyer", &[1, 2, 1, 3, 1])?,
            ])?,
        )?;
        catalog.register(
            "items",
            Table::new([
                column("parent", &[1, 2, 3, 4, 5].repeat(16))?,
                column("item", &(0..80).collect::<Vec<_>>())?,
            ])?,
        )?;
        catalog.register(
            "countries",
            Table::new([column("code", &[1, 2])?, column("region", &[10, 30])?])?,
        )?;
        for (extra, capacity) in [("region", 3), ("sale", 5), ("item", 80)] {
            let logical = optimize(
                &catalog,
                &format!(
                    "select person, balance, {extra}, count(*) from people
                 join sales on person = buyer join items on sale = parent
                 join countries on country = code
                 group by person, balance, {extra}"
                ),
            )?;
            let plan = PhysicalPlanner::new(&catalog)
                .with_limits(GpuLimits {
                    max_storage_bindings: 16,
                    ..gpu.limits()
                })
                .with_group_strategy(GroupStrategy::Hash)
                .plan(&logical)?;
            assert_eq!(plan.schemas()?[plan.root.0].capacity, capacity, "{extra}");
        }
        Ok(())
    }

    #[test]
    fn unique_build_bounds_group_storage_but_not_the_input_grid() -> Result<()> {
        use crate::query::physical::{AggregateSchedule, GroupExecution, GroupMethod};
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = |name: &str| Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "orders",
            Table::new([
                Column::upload_fixed(&gpu, field("id"), &[1i32, 2, 3])?,
                Column::upload_fixed(
                    &gpu,
                    Field {
                        name: "day".into(),
                        data_type: DataType::Date,
                    },
                    &[100i32, 3000, 100],
                )?,
            ])?,
        )?;
        catalog.register(
            "lines",
            Table::new([
                Column::upload_packed(&gpu, field("fk"), &[3, 1, 2, 3].repeat(256))?,
                Column::upload_fixed(&gpu, field("line"), &(0..1024i32).collect::<Vec<_>>())?,
            ])?,
        )?;

        // The fact column fits, but a hash table sized from 1024 rows would not.
        let limits = GpuLimits {
            max_storage_buffer_bytes: 4096,
            max_storage_bindings: 9,
            ..gpu.limits()
        };
        let logical = optimize(
            &catalog,
            "select fk, day, count(*) as n from orders join lines on id = fk
            group by fk, day order by n desc limit 2",
        )?;
        let mut plan = PhysicalPlanner::new(&catalog)
            .with_limits(limits)
            .plan(&logical)?;
        crate::compiler::compile(&plan, limits)?;
        let schemas = plan.schemas()?;
        assert_eq!(schemas[2].capacity, 1024);
        assert_eq!(schemas[3].capacity, 3);
        let Output::Aggregate(aggregate) = &mut plan.pipelines[3].output else {
            panic!("expected aggregate")
        };
        let AggregateSchedule::Grouped {
            execution: GroupExecution::Buckets(group),
            ..
        } = &mut aggregate.schedule
        else {
            panic!("expected buckets")
        };
        assert_eq!(group.method, GroupMethod::Hash);
        assert!(group.dynamic_hash);
        assert_eq!(
            (
                group.aggregate.rows,
                group.buckets(),
                group.output_capacity()
            ),
            (1024, 6, 3)
        );
        group.max_groups = 2;
        assert!(plan.validate().is_err());

        // Compaction fits exactly without the extra live bucket count.
        let tight = GpuLimits {
            max_storage_bindings: 8,
            ..limits
        };
        let plan = PhysicalPlanner::new(&catalog)
            .with_limits(tight)
            .plan(&logical)?;
        let Output::Aggregate(aggregate) = &plan.pipelines[3].output else {
            panic!()
        };
        let AggregateSchedule::Grouped {
            execution: GroupExecution::Buckets(group),
            ..
        } = &aggregate.schedule
        else {
            panic!()
        };
        assert_eq!(group.method, GroupMethod::Hash);
        assert!(!group.dynamic_hash);
        crate::compiler::compile(&plan, tight)?;

        // The same order can have many distinct line numbers.
        let logical = optimize(
            &catalog,
            "select fk, count(*) from orders join lines on id = fk group by fk, day, line",
        )?;
        let plan = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Hash)
            .plan(&logical)?;
        assert_eq!(plan.schemas()?[plan.root.0].capacity, 1024);
        Ok(())
    }

    #[test]
    fn join_filters_fuse_per_side_within_the_binding_limit() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let column = |name: &str, values: &[i32]| {
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                values,
            )
        };
        catalog.register(
            "dim",
            Table::new([
                column("id", &[3, 1])?,
                Column::upload_dictionary(&gpu, "label", &["a", "b"])?,
            ])?,
        )?;
        catalog.register(
            "facts",
            Table::new([
                column("fk", &[1, 3, 3])?,
                column("x", &[2, 3, 4])?,
                column("y", &[1, 2, 3])?,
                column("z", &[1, 1, 0])?,
            ])?,
        )?;
        // The right input must build. The probe reads four columns, with
        // two references to x sharing a single binding.
        let logical = optimize(
            &catalog,
            "select x from facts join dim on fk = id
            where label = 'a' and x > y and z = 1 and x < 10",
        )?;
        for budget in [8, 9] {
            let limits = GpuLimits {
                max_storage_bindings: budget,
                ..gpu.limits()
            };
            let mut plan = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?;
            let schemas = plan.schemas()?;
            assert_eq!(schemas[0].computed, budget == 8);
            assert!(!schemas[1].computed);
            crate::compiler::compile(&plan, limits)?;
            let Output::Join(join) = &mut plan.pipelines[2].output else {
                panic!("expected join")
            };
            assert_eq!(join.build, PipelineId(1));
            assert_eq!(join.build_predicates.len(), 1);
            assert_eq!(join.probe_predicates.len(), if budget == 8 { 0 } else { 3 });
            join.probe_predicates.push(join.build_predicates[0]);
            assert!(plan.validate().is_err());
        }
        Ok(())
    }

    #[test]
    fn lookup_removes_only_proven_constant_bits() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = || Field {
            name: "id".into(),
            data_type: DataType::integer(IntegerType::U32, 0),
        };
        catalog.register(
            "keys",
            Table::new([Column::upload_packed(
                &gpu,
                field(),
                &[8, 9, 10, 11, 40, 41, 42, 43],
            )?])?,
        )?;
        catalog.register(
            "facts",
            Table::new([Column::upload_fixed(&gpu, field(), &[8u32, 8, 0, 40])?])?,
        )?;
        let logical = optimize(
            &catalog,
            "select k.id from keys k join facts f on k.id = f.id",
        )?;
        let mut plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let Output::Join(join) = &mut plan.pipelines[2].output else {
            panic!()
        };
        assert_eq!(
            join.lookup,
            JoinLookup {
                buckets: 8,
                base: 0,
                removed: 28,
                expected: 8
            }
        );
        join.lookup.expected = 0;
        assert!(plan.validate().is_err());
        assert_eq!(
            JoinLookup::new(1, 180_000_000, 24).unwrap().buckets,
            45_000_000
        );
        assert_eq!(JoinLookup::new(1, 7, !7).unwrap().removed, 0);
        assert!(JoinLookup::new(0, u32::MAX, 0).is_none());
        Ok(())
    }

    #[test]
    fn explicit_join_scope_and_predicate_routing() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        catalog.register(
            "t",
            Table::new([Column::upload_fixed(
                &gpu,
                Field {
                    name: "id".into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                &[1i32, 2, 3],
            )?])?,
        )?;
        let bind = |sql| {
            let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
            Binder::new(&catalog).try_bind(&statement)
        };
        let invalid = "select a.id from t a, t b join t c on a.id=c.id where a.id=b.id";
        assert!(
            bind(invalid)
                .unwrap_err()
                .to_string()
                .contains("unknown table qualifier")
        );

        let sql = "select a.id from t a, t b join t c on c.id=b.id and b.id > 1
                   where a.id=c.id and c.id < 3";
        let bound = bind(sql)?;
        let LogicalPlan::Projection { input, .. } = &bound else {
            panic!()
        };
        let LogicalPlan::InnerJoin {
            right,
            keys,
            predicates,
            ..
        } = &**input
        else {
            panic!()
        };
        assert!(keys.is_empty());
        assert_eq!(predicates.len(), 1);
        assert!(
            matches!(&**right, LogicalPlan::InnerJoin {keys,predicates,..}
            if keys.is_empty() && predicates.len()==1)
        );
        let logical = optimizer(bound);
        let planner = PhysicalPlanner::new(&catalog);
        let plan = planner.plan(&logical)?;
        let Output::Join(first) = &plan.pipelines[2].output else {
            panic!()
        };
        assert_eq!(first.build_predicates.len(), 1);
        assert_eq!(first.probe_predicates.len(), 1);
        plan.validate()?;
        let residual = optimizer(bind("select a.id from t a join t b on a.id > b.id")?);
        assert!(
            planner
                .plan(&residual)
                .unwrap_err()
                .to_string()
                .contains("equijoin")
        );
        Ok(())
    }

    #[test]
    fn join_dependencies_and_key_proofs() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = |name: &str| Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        catalog.register(
            "keys",
            Table::new([
                Column::upload_fixed(&gpu, field("id"), &[3i32, 1, 2])?,
                Column::upload_dictionary(&gpu, "label", &["x", "x", "y"])?,
            ])?,
        )?;
        catalog.register(
            "facts",
            Table::new([
                Column::upload_packed(&gpu, field("id"), &[1, 2, 3])?,
                Column::upload_packed(&gpu, field("fk"), &[1, 1, 2])?,
                Column::upload_fixed(&gpu, field("sparse"), &[i32::MIN, 0, i32::MAX])?,
            ])?,
        )?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(
            &catalog,
            "select f.id from keys k, facts f, facts g
            where k.id = f.fk and f.id = g.fk and k.label = 'x' and g.id > 1",
        )?;
        let mut plan = planner.plan(&logical)?;
        let schemas = plan.schemas()?;
        for i in [0, 1, 3] {
            let Output::Materialize(projection) = &plan.pipelines[i].output else {
                panic!("expected scan")
            };
            assert!(projection.schedule.stages.is_empty());
        }
        let Output::Join(first) = &plan.pipelines[2].output else {
            panic!("expected join")
        };
        assert_eq!(first.build_predicates.len(), 1);
        // The first join drops the build key and filter-only label.
        assert_eq!(schemas[2].columns.len(), 1);
        assert!(schemas[2].columns[0].info.unique);
        assert!(!schemas[4].columns[0].info.unique);
        crate::compiler::compile(&plan, gpu.limits())?;
        let Output::Join(join) = &mut plan.pipelines[4].output else {
            panic!("expected join")
        };
        assert_eq!(join.build, PipelineId(2));
        assert_eq!(join.probe_predicates.len(), 1);
        join.build = PipelineId(4);
        assert!(plan.validate().is_err());

        // A unique but sparse first equality must not hide a usable second key.
        let logical = optimize(
            &catalog,
            "select a.id from facts a join facts b on a.sparse=b.sparse and a.id=b.fk",
        )?;
        let plan = planner.plan(&logical)?;
        let Output::Join(join) = &plan.pipelines[2].output else {
            panic!("expected join")
        };
        assert_eq!(join.build, PipelineId(0));
        assert!(matches!(&join.residuals, JoinResiduals::Probe(exprs) if exprs.len() == 1));

        for (sql, reason) in [
            (
                "select id from keys k join facts f on k.id = f.fk",
                "ambiguous",
            ),
            ("select * from keys, facts", "at least one equality"),
            (
                "select * from facts a join facts b on a.fk = b.fk",
                "unique",
            ),
            (
                "select * from keys a join keys b on a.id > b.id",
                "equijoin",
            ),
            (
                "select * from keys a join keys b on a.id = b.id where a.label = b.label",
                "text join",
            ),
            (
                "select * from facts a join facts b on a.sparse = b.sparse",
                "sparse",
            ),
            ("select id from facts limit -1", "limit"),
        ] {
            let failure = match optimize(&catalog, sql) {
                Ok(logical) => planner.plan(&logical).unwrap_err(),
                Err(error) => error,
            };
            assert!(
                format!("{failure:#}").contains(reason),
                "{sql}: {failure:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn aggregate_fuses_nested_projections_predicates_and_ignores_input_order() -> Result<()> {
        let catalog = places()?;
        let planner = PhysicalPlanner::new(&catalog);
        for sql in [
            "select sum(v + 1) from (select population as v from
             (select population from places group by population) t where population > 1) u",
            "select sum(v) from (select population + 1 as v from
             (select population from places group by population) t where population > 1 order by v) u",
            "select sum(v) from (select x + 1 as v from
             (select population as x from places group by population) t) u where v > 1",
        ] {
            let logical = optimize(&catalog, sql)?;
            let plan = planner.plan(&logical)?;
            assert_eq!(plan.pipelines.len(), 2, "{sql}");
            let Output::Aggregate(aggregate) = &plan.pipelines[1].output else { panic!("{sql}") };
            assert_eq!(aggregate.schedule.input().predicates.len(), 1);
            assert_eq!(aggregate.schedule.input().expressions.len(), 1);
            plan.validate()?;
        }
        Ok(())
    }

    #[test]
    fn grouping_keeps_computed_keys_and_final_order_only() -> Result<()> {
        let catalog = places()?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(
            &catalog,
            "select bucket, count(*) from
            (select population % 3 as bucket, city from places order by city) t
            group by bucket order by bucket",
        )?;
        let plan = planner.plan(&logical)?;
        assert_eq!(plan.pipelines.len(), 3);
        assert!(matches!(plan.pipelines[0].output, Output::Materialize(_)));
        assert!(matches!(plan.pipelines[1].output, Output::Aggregate(_)));
        assert!(matches!(plan.pipelines[2].output, Output::Order(_)));
        let Input::Scan { columns, .. } = &plan.pipelines[0].input else {
            panic!()
        };
        assert_eq!(columns.len(), 1);
        Ok(())
    }

    #[test]
    fn standalone_filter_preserves_storage_and_validates_its_grid() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select city from
            (select city, population from places order by city) t where population > 3000000",
        )?;
        let mut plan = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let schemas = plan.schemas()?;
        let filter = plan
            .pipelines
            .iter()
            .position(|p| matches!(p.output, Output::Filter { .. }))
            .unwrap();
        let schema = &schemas[filter];
        assert!(schema.indexed && schema.computed);
        assert_eq!(schema.capacity, 2);
        assert_eq!(schema.columns.len(), schemas[filter - 1].columns.len());
        for (a, b) in schema.columns.iter().zip(&schemas[filter - 1].columns) {
            assert_eq!(a.identity, b.identity);
            assert_eq!(a.storage, b.storage);
        }
        let Output::Filter { grid, .. } = &mut plan.pipelines[filter].output else {
            unreachable!()
        };
        grid.rows -= 1;
        assert!(plan.validate().is_err());
        Ok(())
    }

    #[test]
    fn order_by_resolves_final_outputs_after_projection_folding() -> Result<()> {
        let catalog = places()?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(
            &catalog,
            "select city as place, population from places order by place, 2 desc",
        )?;
        let plan = planner.plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #3 = city
            #4 = population
          Materialize
            No dispatch
            Outputs
              place = Existing(#3)
              population = Existing(#4)
        Pipeline 1
          Read pipeline 0
          OrderBy
            #3 ASC
            #4 DESC
            BitonicSort rows=2 lanes=2 groups=1
        ");

        let global = optimize(&catalog, "select count(*) as n from places order by n")?;
        assert_eq!(planner.plan(&global)?.pipelines.len(), 1);

        let hidden = optimize(&catalog, "select city from places order by country")?;
        let plan = planner.plan(&hidden)?;
        let schemas = plan.schemas()?;
        assert_eq!(schemas[plan.root.0].columns.len(), 1);
        assert_eq!(schemas[plan.root.0].columns[0].field.field_ref.name, "city");
        for sql in [
            "select city from places order by missing",
            "select city, country as city from places order by city",
            "select city from places order by 0",
            "select city from places order by 2",
            "select population from places order by population + 1",
        ] {
            assert!(optimize(&catalog, sql).is_err(), "{sql}");
        }

        Ok(())
    }

    #[test]
    fn validates_order_pipeline_dependency() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let key = Column::upload_packed(&gpu, group_key(IntegerType::U32), &[2, 1])?;
        catalog.register("items", Table::new([key])?)?;

        let logical = optimize(&catalog, "select k from items order by k")?;
        let mut plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        for id in [1, 2] {
            plan.pipelines[1].input = Input::Intermediate {
                pipeline: PipelineId(id),
            };

            assert!(plan.validate().is_err());
        }

        plan.pipelines.swap(0, 1);
        assert!(plan.validate().is_err());

        Ok(())
    }

    #[test]
    fn validates_order_by_capacity_keys_and_merge_passes() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let key = Column::upload_packed(&gpu, group_key(IntegerType::U32), &[1; 513])?;
        catalog.register("items", Table::new([key])?)?;

        let logical = optimize(&catalog, "select k from items order by k")?;
        let planner = PhysicalPlanner::new(&catalog);
        let mut plan = planner.plan(&logical)?;
        let Output::Order(order) = &mut plan.pipelines[1].output else {
            panic!("expected order pipeline")
        };

        assert_eq!(order.merge_widths, [256, 512]);
        order.merge_widths.pop();

        assert!(plan.validate().is_err());

        let mut plan = planner.plan(&logical)?;
        let Output::Order(order) = &mut plan.pipelines[1].output else {
            panic!("expected order pipeline")
        };

        order.passes[0].keys[0].column = ColumnId(u32::MAX);
        assert!(plan.validate().is_err());

        let limits = GpuLimits {
            max_storage_buffer_bytes: 512,
            ..Default::default()
        };

        let error = planner.with_limits(limits).plan(&logical).unwrap_err();
        assert!(error.to_string().contains("order by"), "{error}");

        Ok(())
    }

    #[test]
    fn integer_products_must_fit_before_aggregation() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = |kind| Field {
            name: "x".into(),
            data_type: DataType::integer(kind, 0),
        };
        for (name, values) in [
            ("small", &[46_340i32][..]),
            ("large", &[46_341][..]),
            ("extremes", &[i32::MIN, i32::MIN][..]),
        ] {
            let column = Column::upload_fixed(&gpu, field(IntegerType::I32), values)?;
            catalog.register(name, Table::new([column])?)?;
        }
        let unsigned = Column::upload_fixed(&gpu, field(IntegerType::U32), &[0, u32::MAX])?;
        catalog.register("uints", Table::new([unsigned])?)?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(&catalog, "select sum(x*x) from small")?;
        let plan = planner.plan(&logical)?;
        assert!(plan.pipelines[0].checked.is_empty());
        let Output::Aggregate(aggregate) = &plan.pipelines[0].output else {
            panic!("expected aggregate")
        };
        assert!(matches!(
            aggregate.accumulators.as_slice()[1],
            Accumulator::Sum(..)
        ));
        for sql in [
            "select sum(x*x) from large",
            "select avg(x*x) from large",
            "select sum(x*x) from uints",
            "select sum(50000*50000) from small",
            "select x*x as square from large",
            "select count(*) from large where x*x < 0",
            "select sum(x*x) from extremes",
            "select avg(x*x) from extremes",
            "select x-1 as difference from uints",
            "select count(*) from uints where x+1 = 0",
            "select min(x*x) from uints",
            "select 2147483647+1 as result from small",
        ] {
            let logical = optimize(&catalog, sql)?;
            let plan = planner.plan(&logical)?;
            assert!(!plan.pipelines[0].checked.is_empty(), "{sql}");
        }
        Ok(())
    }

    #[test]
    fn scaled_products_use_absolute_scan_totals_without_assuming_cancellation() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let price = || Field {
            name: "price".into(),
            data_type: DataType::integer(IntegerType::I32, 2),
        };
        // The worst row repeated three times would exceed i64. Only two
        // rows contribute, and even their absolute total fits.
        let values = [1_000_000_000i32, -1_000_000_000, 0];
        catalog.register(
            "items",
            Table::new([Column::upload_fixed(&gpu, price(), &values)?])?,
        )?;
        catalog.register(
            "packed",
            Table::new([Column::upload_packed(
                &gpu,
                price(),
                &[1_000_000_000, 0, 0],
            )?])?,
        )?;
        let planner = PhysicalPlanner::new(&catalog);
        for sql in [
            "select sum(price * 0.02 * 20000000.01) from items",
            "select avg(20000000.01 * (price * 0.02)) from packed where price > 0",
        ] {
            planner.plan(&optimize(&catalog, sql)?)?;
        }

        // Negative rows must not cancel positive ones when bounding a
        // filtered sum. Two squared i32 minima already exceed i64::MAX.
        let values = [i32::MIN, i32::MIN, i32::MAX, i32::MAX];
        catalog.register(
            "extremes",
            Table::new([Column::upload_fixed(&gpu, price(), &values)?])?,
        )?;
        let sql = "select sum(price * price) from extremes where price < 0";
        let logical = optimize(&catalog, sql)?;
        let error = PhysicalPlanner::new(&catalog).plan(&logical).unwrap_err();
        assert!(
            error.to_string().contains("integer sum may overflow"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn widens_only_the_final_scaled_product_and_reuses_its_factors() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let price = Field {
            name: "price".into(),
            data_type: DataType::integer(IntegerType::I32, 2),
        };

        let values = [-1_000_000_000i32, 1_000_000_000, 1_000_000_000];

        catalog.register(
            "items",
            Table::new([Column::upload_fixed(&gpu, price, &values)?])?,
        )?;

        let planner = PhysicalPlanner::new(&catalog);

        let logical = optimize(
            &catalog,
            "select sum(price * 0.02) as net, sum(price * 0.02 * 1.08) as charge,
                    avg(price * 0.02 * 1.08) as mean from items where price > 0",
        )?;

        let plan = planner.plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=3
            #0 = price
          GlobalAggregate
            Filter (#0 > 0.00) + ReduceRows rows=3 lanes=128 groups=1
            Expressions
              $0 = (#0 * 0.02)
              $1 = 1.08
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = SUM(WideProduct($0, $1))
            Outputs
              net = @1
              charge = @2
              mean = AVG(@2, @0)
        ");

        let Output::Aggregate(aggregate) = &plan.pipelines[0].output else {
            panic!("expected aggregate")
        };

        let states = aggregate.accumulators.as_slice();

        assert_eq!(
            states[1].data_type(),
            DataType::integer(IntegerType::I64, 4)
        );
        assert_eq!(
            states[2].data_type(),
            DataType::integer(IntegerType::I64, 6)
        );

        for sql in [
            "select sum(price + 15000000.01) from items",
            "select sum(price * 0.03 * 2) from items",
            "select sum(21474836.47 * 21474836.47) from items",
            "select sum(price * 0.03), min(price * 0.03) from items",
            "select max(price * 0.03) from items",
            "select (price * -3) / 10 as reduced from items",
            "select price from items where price + 0.001 > 0",
        ] {
            let logical = optimize(&catalog, sql)?;
            let error = planner.plan(&logical).unwrap_err();
            assert!(error.to_string().contains("overflow"), "{sql}: {error}");
        }

        Ok(())
    }

    #[test]
    fn global_and_grouped_counts_share_the_same_physical_output() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let key = Field {
            name: "k".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_packed(&gpu, key, &[1, 2, 1])?;
        catalog.register("items", Table::new([column])?)?;

        let planner = PhysicalPlanner::new(&catalog);
        let sql = "select count(*) as n, count(k) as copies from items";
        let global = optimize(&catalog, sql)?;

        insta::assert_snapshot!(planner.plan(&global)?, @"
        Pipeline 0
          Scan rows=3
          GlobalAggregate
            Metadata @0=3
            Accumulators
              @0 = COUNT(*)
            Outputs
              n = @0
              copies = @0
        ");

        // the key is needed to form groups even though it isn't projected
        let grouped = optimize(&catalog, &format!("{sql} group by k"))?;

        insta::assert_snapshot!(planner.plan(&grouped)?, @"
        Pipeline 0
          Scan rows=3
            #0 = k
          GroupedAggregate key=#0
            Dense base=1 buckets=2 capacity=2
            AggregateRows rows=3 lanes=256 groups=1
            CompactBuckets States rows=2 lanes=256 groups=1
            Accumulators
              @0 = COUNT(*)
            Outputs
              n = @0
              copies = @0
        ");

        Ok(())
    }

    #[test]
    fn empty_aggregates_have_explicit_constant_results() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &[] as &[i32])?;
        catalog.register("orders", Table::new([column])?)?;

        let logical = optimize(
            &catalog,
            "select count(*) as n, sum(qty) as total from orders",
        )?;

        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=0
            #0 = qty
          GlobalAggregate
            Metadata @0=0 @1=NULL
            Expressions
              $0 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
            Outputs
              n = @0
              total = @1
        ");

        Ok(())
    }

    #[test]
    fn splits_writes_at_the_binding_limit() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population + 1 as a, population + 2 as b from places",
        )?;
        let mut limits = GpuContext::noop().limits();

        limits.max_storage_bindings = 3;

        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);

        insta::assert_snapshot!(planner.plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Project [w0] rows=2 lanes=256 groups=1
            Project [w1] rows=2 lanes=256 groups=1
            Expressions
              $0 = (#0 + 1)
              $1 = (#0 + 2)
            Writes
              w0 = Compute($0)
              w1 = Compute($1)
            Outputs
              a = Written(w0)
              b = Written(w1)
        ");

        Ok(())
    }

    #[test]
    fn schedules_reduction_across_workgroups() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "qty".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &vec![1i32; 16385])?;
        catalog.register("orders", Table::new([column])?)?;

        let logical = optimize(
            &catalog,
            "select sum(qty) as total, count(*) as n from orders where qty > 0",
        )?;

        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=16385
            #0 = qty
          GlobalAggregate
            Filter (#0 > 0) + ReduceRows rows=16385 lanes=128 groups=129
            ReducePartials rows=129 lanes=128 groups=2
            ReducePartials rows=2 lanes=128 groups=1
            Expressions
              $0 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
            Outputs
              total = @1
              n = @0
        ");

        Ok(())
    }

    #[test]
    fn atomic_projection_fuses_filter_and_writes() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population, population * 2 as doubled from places where population > 0",
        )?;
        let planner = PhysicalPlanner::new(&catalog).with_compaction(Compaction::WorkgroupAtomic);

        insta::assert_snapshot!(planner.plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Filter (#0 > 0) + WorkgroupAtomic [w1, w0] rows=2 lanes=256 groups=1
            RowCount t0
            Expressions
              $0 = (#0 * 2)
            Writes
              w0 = Copy(#0)
              w1 = Compute($0)
            Outputs
              population = Written(w0)
              doubled = Written(w1)
        ");

        Ok(())
    }

    #[test]
    fn averages_share_sum_and_count_in_any_output_order() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select avg(population * 2) as mean, count(*) as n, sum(population * 2) as total,
                    avg(population * 2) as repeated, avg(population) as other
             from places where population > 0",
        )?;

        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GlobalAggregate
            Filter (#0 > 0) + ReduceRows rows=2 lanes=128 groups=1
            Expressions
              $0 = (#0 * 2)
              $1 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = SUM($1)
            Outputs
              mean = AVG(@1, @0)
              n = @0
              total = @1
              repeated = AVG(@1, @0)
              other = AVG(@2, @0)
        ");

        Ok(())
    }

    #[test]
    fn plans_filtered_aggregates() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select sum(population * 2) as total, min(population) as smallest,
                    max(population * 2) as largest, sum(population * 2) as repeated
             from places where population > 3000000",
        )?;

        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GlobalAggregate
            Filter (#0 > 3000000) + ReduceRows rows=2 lanes=128 groups=1
            Expressions
              $0 = (#0 * 2)
              $1 = #0
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = MIN($1)
              @3 = MAX($0)
            Outputs
              total = @1
              smallest = @2
              largest = @3
              repeated = @1
        ");

        Ok(())
    }

    #[test]
    fn plans_projected_group_key() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select sum(population) as total, population as size, count(*) as n,
                    sum(population * 2) as doubled, sum(population) as repeated
             from places group by population",
        )?;

        // the full domain needs five words per bucket even with only two input rows
        let mut limits = GpuLimits {
            max_storage_buffer_bytes: 128 << 20,
            ..Default::default()
        };

        let error = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Dense)
            .with_limits(limits)
            .plan(&logical)
            .unwrap_err();

        assert!(error.to_string().contains("dense group table"), "{error}");

        limits.max_storage_buffer_bytes = 7_000_001 * 5 * 4;

        let plan = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Dense)
            .with_limits(limits)
            .plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          GroupedAggregate key=#0
            Dense base=2000000 buckets=7000001 capacity=2
            AggregateRows rows=2 lanes=256 groups=1
            CompactBuckets KeysAndStates rows=7000001 lanes=256 groups=27344
            Expressions
              $0 = #0
              $1 = (#0 * 2)
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
              @2 = SUM($1)
            Outputs
              total = @1
              size = #0
              n = @0
              doubled = @2
              repeated = @1
        ");

        Ok(())
    }

    fn grouped_items(gpu: &GpuContext, key: Column) -> Result<Catalog> {
        let value = Field {
            name: "v".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let values = Column::upload_packed(gpu, value, &vec![1; key.row_count()])?;
        let mut catalog = Catalog::default();
        catalog.register("items", Table::new([key, values])?)?;

        Ok(catalog)
    }

    fn group_key(kind: IntegerType) -> Field {
        Field {
            name: "k".into(),
            data_type: DataType::integer(kind, 0),
        }
    }

    #[test]
    fn automatic_grouping_accounts_for_order_and_table_limits() -> Result<()> {
        let gpu = GpuContext::noop();
        let plan = |keys: &[i32], bytes| -> Result<String> {
            let column = Column::upload_fixed(&gpu, group_key(IntegerType::I32), keys)?;
            let catalog = grouped_items(&gpu, column)?;
            let logical = optimize(&catalog, "select k, count(*) from items group by k")?;
            let limits = GpuLimits {
                max_storage_buffer_bytes: bytes,
                ..Default::default()
            };

            Ok(PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?
                .to_string())
        };

        let sparse = [1024, 0, 1024, 0];
        assert!(plan(&[0, 1, 1, 2], 64)?.contains("Dense base=0 buckets=3"));
        insta::assert_snapshot!(plan(&sparse, 64)?, @"
        Pipeline 0
          Scan rows=4
            #0 = k
          GroupedAggregate key=#0
            Hash buckets=8 capacity=4
            AggregateRows rows=4 lanes=256 groups=1
            CompactBuckets KeysAndStates rows=8 lanes=256 groups=1
            Accumulators
              @0 = COUNT(*)
            Outputs
              k = #0
              count(*) = @0
        ");
        assert!(plan(&[0, 0, 1024, 1024], 64)?.contains("Sort radix_passes=0"));
        assert!(plan(&sparse, 32)?.contains("Sort radix_passes=11"));
        assert!(plan(&sparse, 31).is_err());

        Ok(())
    }

    #[test]
    fn dense_groups_fuse_filters_and_share_states_across_sort_keys() -> Result<()> {
        let gpu = GpuContext::noop();
        let key = Column::upload_fixed(&gpu, group_key(IntegerType::I32), &[-3i32, 2, -3, 1])?;
        let catalog = grouped_items(&gpu, key)?;

        let logical = optimize(
            &catalog,
            "select k, sum(v * 2) as total, avg(v * 2) as mean, count(*) as n
            from items where v > 0 group by k order by mean desc, total, k, n, mean",
        )?;

        let mut limits = GpuLimits {
            max_storage_buffer_bytes: 6 * 3 * 4,
            max_storage_bindings: 5,
            ..Default::default()
        };

        let mut plan = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Dense)
            .with_limits(limits)
            .plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=4
            #0 = k
            #1 = v
          GroupedAggregate key=#0
            Dense base=-3 buckets=6 capacity=4
            Filter (#1 > 0) + AggregateRows rows=4 lanes=256 groups=1
            CompactBuckets KeysAndStates rows=6 lanes=256 groups=1
            Expressions
              $0 = (#1 * 2)
            Accumulators
              @0 = COUNT(*)
              @1 = SUM($0)
            Outputs
              k = #0
              total = @1
              mean = AVG(@1, @0)
              n = @0
        Pipeline 1
          Read pipeline 0
          OrderBy
            Pass 0
            #3 ASC
            #2 ASC
            #5 ASC
            BitonicSort rows=4 lanes=4 groups=1
            Pass 1
            #4 DESC
            BitonicSort rows=4 lanes=4 groups=1
        ");

        let Output::Order(order) = &mut plan.pipelines[1].output else {
            panic!("expected order pipeline")
        };

        order.passes[1].keys[0].column = ColumnId(u32::MAX);
        assert!(plan.validate().is_err());

        limits.max_storage_bindings = 4;

        let error = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Dense)
            .with_limits(limits)
            .plan(&logical)
            .unwrap_err();

        assert!(error.to_string().contains("group compaction"), "{error}");

        limits.max_storage_bindings = 3;

        let error = PhysicalPlanner::new(&catalog)
            .with_group_strategy(GroupStrategy::Dense)
            .with_limits(limits)
            .plan(&logical)
            .unwrap_err();

        assert!(error.to_string().contains("dense aggregation"), "{error}");

        Ok(())
    }

    #[test]
    fn dense_keys_use_the_observed_unsigned_base() -> Result<()> {
        let gpu = GpuContext::noop();
        let key =
            Column::upload_packed(&gpu, group_key(IntegerType::U32), &[u32::MAX, u32::MAX - 1])?;
        let catalog = grouped_items(&gpu, key)?;
        let logical = optimize(&catalog, "select k from items group by k")?;
        let mut plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = k
          GroupedAggregate key=#0
            Dense base=4294967294 buckets=2 capacity=2
            AggregateRows rows=2 lanes=256 groups=1
            CompactBuckets Keys rows=2 lanes=256 groups=1
            Accumulators
              @0 = COUNT(*)
            Outputs
              k = #0
        ");

        use crate::query::physical::{AggregateSchedule, GroupExecution};

        let Output::Aggregate(aggregate) = &mut plan.pipelines[0].output else {
            unreachable!()
        };

        let AggregateSchedule::Grouped {
            execution: GroupExecution::Buckets(dense),
            ..
        } = &mut aggregate.schedule
        else {
            unreachable!()
        };

        dense.compact.rows = 1;
        assert!(plan.validate().is_err());

        Ok(())
    }

    #[test]
    fn empty_grouped_input_has_no_groups_or_dispatches() -> Result<()> {
        let gpu = GpuContext::noop();
        let key = Column::upload_fixed::<i32>(&gpu, group_key(IntegerType::I32), &[])?;
        let catalog = grouped_items(&gpu, key)?;
        let logical = optimize(&catalog, "select k, count(*) as n from items group by k")?;

        insta::assert_snapshot!(PhysicalPlanner::new(&catalog).plan(&logical)?, @"
        Pipeline 0
          Scan rows=0
            #0 = k
          GroupedAggregate key=#0
            Empty groups=0
            Accumulators
              @0 = COUNT(*)
            Outputs
              k = #0
              n = @0
        ");

        Ok(())
    }

    #[test]
    fn dense_grouping_requires_a_proven_addressable_domain() -> Result<()> {
        let gpu = GpuContext::noop();
        let key = || group_key(IntegerType::I32);

        for (column, expected) in [
            (
                Column::fixed_width(key(), gpu.upload_buffer(&[1i32, 2])?)?,
                "known key bounds",
            ),
            (
                Column::upload_fixed(&gpu, key(), &[i32::MIN, i32::MAX])?,
                "32-bit indexing",
            ),
            (
                Column::upload_fixed(&gpu, group_key(IntegerType::I64), &[1i64])?,
                "32-bit integer key",
            ),
        ] {
            let catalog = grouped_items(&gpu, column)?;
            let logical = optimize(&catalog, "select count(*) from items group by k")?;
            let error = PhysicalPlanner::new(&catalog)
                .with_group_strategy(GroupStrategy::Dense)
                .plan(&logical)
                .unwrap_err();

            assert!(error.to_string().contains(expected), "{error}");
        }

        Ok(())
    }

    #[test]
    fn plans_optimized_scan() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select country, city, country as name from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #3 = country
            #4 = city
            #5 = country
          Materialize
            No dispatch
            Outputs
              country = Existing(#3)
              city = Existing(#4)
              name = Existing(#5)
        ");

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };

        let Input::Scan { columns, row_count } = &pipeline.input else {
            panic!("expected scan");
        };

        assert_eq!(*row_count, 2);

        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };

        assert!(matches!(projection.schedule.rows, ProjectionRows::Input));
        assert_eq!(projection.outputs.len(), columns.len());

        let LogicalPlan::Scan {
            columns: outputs, ..
        } = &logical
        else {
            panic!("expected folded projection");
        };

        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 3);

        for (i, source) in [2, 1, 2].into_iter().enumerate() {
            assert!(ptr::eq(projection.outputs[i].field, columns[i].output));
            assert!(ptr::eq(columns[i].output, &outputs[i].output));
            assert!(ptr::eq(columns[i].column, &stored[source]));
        }

        assert_ne!(columns[0].output.id, columns[2].output.id);
        assert_eq!(columns[2].output.field_ref.name, "name");

        Ok(())
    }

    #[test]
    fn plans_filtered_projection() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(&catalog, "select city from places where country = 'France'")?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @r#"
        Pipeline 0
          Scan rows=2
            #1 = city
            #2 = country
          Materialize
            Filter (#2 = "France") + Select bitmap=t0 offsets=t1 rows=2 lanes=256 groups=1
            Scan t1 totals=t2 rows=1 lanes=256 groups=1
            TextLengths w0 lengths=t3 rows=2 lanes=256 groups=1
            Scan t3 totals=t4 rows=2 lanes=256 groups=1
            ScatterText w0 lengths=t3 rows=2 lanes=256 groups=1
            RowCount t2
            Writes
              w0 = Copy(#1)
            Outputs
              city = Written(w0)
        "#);

        let [pipeline] = plan.pipelines.as_slice() else {
            panic!("expected one pipeline");
        };

        let Input::Scan { columns, .. } = &pipeline.input else {
            panic!("expected scan");
        };

        let stored = catalog.table_by_name("places").unwrap().columns();
        assert_eq!(columns.len(), 2);
        assert!(ptr::eq(columns[0].column, &stored[1]));
        assert!(ptr::eq(columns[1].column, &stored[2]));

        let LogicalPlan::Projection { assignments, .. } = &logical else {
            panic!("expected projection")
        };

        let [assignment] = assignments.as_slice() else {
            panic!("expected a single assignment")
        };

        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };

        assert_eq!(projection.outputs.len(), 1);
        assert!(ptr::eq(projection.outputs[0].field, &assignment.output));
        assert!(
            matches!(projection.schedule.stages.first(), Some((_,ProjectionOp::Select {predicates,..})) if predicates.len()==1)
        );
        assert_eq!(assignment.output.field_ref.name, "city");
        assert!(matches!(assignment.expr, Expr::Column {id,..} if id == columns[0].output.id));

        Ok(())
    }

    #[test]
    fn borrows_projection_including_computed_values() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select city as place, population > 3000000 as large, city from places",
        )?;
        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
            #1 = city
          Materialize
            Project [w0] rows=2 lanes=256 groups=1
            Expressions
              $0 = (#0 > 3000000)
            Writes
              w0 = Compute($0)
            Outputs
              place = Existing(#1)
              large = Written(w0)
              city = Existing(#1)
        ");

        let pipeline = &plan.pipelines[0];

        let LogicalPlan::Projection { assignments, .. } = &logical else {
            panic!("expected a projection");
        };

        let Output::Materialize(projection) = &pipeline.output else {
            panic!("expected materialization")
        };

        assert_eq!(projection.outputs.len(), 3);
        assert!(ptr::eq(projection.outputs[1].field, &assignments[1].output));
        assert!(matches!(projection.schedule.rows, ProjectionRows::Input));
        assert!(ptr::eq(projection.expressions[0], &assignments[1].expr));

        Ok(())
    }

    #[test]
    fn filtered_aliases_share_copy_and_compute_writes() -> Result<()> {
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population, population * 2 as a, population as size, population * 2 as b
             from places where population > 1",
        )?;

        let plan = PhysicalPlanner::new(&catalog).plan(&logical)?;

        insta::assert_snapshot!(plan, @"
        Pipeline 0
          Scan rows=2
            #0 = population
          Materialize
            Filter (#0 > 1) + Select bitmap=t0 offsets=t1 rows=2 lanes=256 groups=1
            Scan t1 totals=t2 rows=1 lanes=256 groups=1
            Scatter [w1, w0] rows=2 lanes=256 groups=1
            RowCount t2
            Expressions
              $0 = (#0 * 2)
            Writes
              w0 = Copy(#0)
              w1 = Compute($0)
            Outputs
              population = Written(w0)
              a = Written(w1)
              size = Written(w0)
              b = Written(w1)
        ");

        Ok(())
    }

    #[test]
    fn validates_reduction_dependencies_before_lowering() -> Result<()> {
        use crate::query::physical::AggregateSchedule;
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &[1i32; 129])?;
        catalog.register("items", Table::new([column])?)?;

        let logical = optimize(&catalog, "select sum(x) from items")?;
        let planner = PhysicalPlanner::new(&catalog);

        for (lanes, expected) in [
            (0, "workgroup size"),
            (64, "row count"),
            (128, "exactly one state"),
        ] {
            let mut plan = planner.plan(&logical)?;
            let Output::Aggregate(aggregate) = &mut plan.pipelines[0].output else {
                unreachable!()
            };

            let AggregateSchedule::Reduce { rows, partials, .. } = &mut aggregate.schedule else {
                unreachable!()
            };

            if lanes == rows.lanes {
                partials.clear();
            } else {
                rows.lanes = lanes;
            }

            let error = plan.validate().unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }

        Ok(())
    }

    #[test]
    fn rejects_broken_projection_schedules() -> Result<()> {
        use crate::query::physical::{ProjectionSchedule, TempId, WriteId};
        let catalog = places()?;
        let logical = optimize(
            &catalog,
            "select population from places where population > 0",
        )?;
        let planner = PhysicalPlanner::new(&catalog);

        let reject = |change: fn(&mut ProjectionSchedule<'_>), expected: &str| -> Result<()> {
            let mut plan = planner.plan(&logical)?;
            let Output::Materialize(projection) = &mut plan.pipelines[0].output else {
                unreachable!()
            };

            change(&mut projection.schedule);

            let error = plan.validate().unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");

            Ok(())
        };

        reject(
            |s| {
                let ProjectionOp::Select { selection, .. } = &mut s.stages[0].1 else {
                    unreachable!()
                };

                selection.bitmap = TempId(usize::MAX);
            },
            "temporary",
        )?;
        reject(
            |s| {
                let ProjectionOp::Project { writes, .. } = &mut s.stages[2].1 else {
                    unreachable!()
                };

                writes.push(WriteId(0));
            },
            "duplicate word write",
        )?;
        reject(
            |s| {
                s.stages.pop();
            },
            "missing projection write",
        )?;
        reject(
            |s| {
                s.stages.remove(1);
            },
            "missing scan",
        )?;
        reject(
            |s| {
                s.aliases.insert(WriteId(0), WriteId(1));
            },
            "write alias",
        )?;

        Ok(())
    }

    #[test]
    fn schedulers_respect_device_limits() -> Result<()> {
        let catalog = places()?;
        let aggregate = optimize(
            &catalog,
            "select sum(population), max(population) from places where population > 0",
        )?;
        let projection = optimize(
            &catalog,
            "select population from places where population > 0",
        )?;
        let metadata = optimize(&catalog, "select count(*) from places")?;
        let mut limits = GpuLimits {
            max_storage_bindings: 3,
            ..Default::default()
        };

        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);

        planner.plan(&aggregate)?;

        assert!(
            planner
                .plan(&projection)
                .unwrap_err()
                .to_string()
                .contains("bindings")
        );
        limits.max_storage_bindings = 2;

        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);

        assert!(
            planner
                .plan(&aggregate)
                .unwrap_err()
                .to_string()
                .contains("bindings")
        );
        planner.plan(&metadata)?;

        let limits = GpuLimits {
            max_storage_buffer_bytes: 12,
            ..Default::default()
        };

        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);

        assert!(
            planner
                .plan(&aggregate)
                .unwrap_err()
                .to_string()
                .contains("planned buffer")
        );

        let limits = GpuLimits {
            max_workgroup_storage_bytes: 1024,
            ..Default::default()
        };

        let planner = PhysicalPlanner::new(&catalog).with_limits(limits);

        for logical in [&aggregate, &projection] {
            let error = planner.plan(logical).unwrap_err();
            assert!(error.to_string().contains("workgroup memory"), "{error}");
        }

        Ok(())
    }

    #[test]
    fn rejects_invalid_projection_bindings_during_planning() -> Result<()> {
        let catalog = places()?;
        let planner = PhysicalPlanner::new(&catalog);
        let logical = optimize(&catalog, "select population * 2 as doubled from places")?;

        let check = |modify: fn(&mut Vec<Assignment>), expected: &str| {
            let mut invalid = logical.clone();
            let LogicalPlan::Projection { assignments, .. } = &mut invalid else {
                panic!("expected projection")
            };

            modify(assignments);
            assert_eq!(planner.plan(&invalid).unwrap_err().to_string(), expected);
        };

        check(|a| a[0].expr = Expr::from(&a[0].output), "unknown column");
        check(|a| a.push(a[0].clone()), "duplicate column id");
        check(
            |a| a[0].expr = Expr::Literal(true.into()),
            "projection type mismatch",
        );

        Ok(())
    }

    #[test]
    fn rejects_invalid_scan() -> Result<()> {
        let mut catalog = places()?;
        let logical = optimize(&catalog, "select city from places")?;

        for (index, expected) in [(usize::MAX, "out of bounds"), (0, "type mismatch")] {
            let mut invalid = logical.clone();
            let LogicalPlan::Scan { columns, .. } = &mut invalid else {
                panic!("expected scan");
            };

            columns[0].source_index = index;

            let error = PhysicalPlanner::new(&catalog).plan(&invalid).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }

        catalog.remove("places").unwrap();

        let error = PhysicalPlanner::new(&catalog).plan(&logical).unwrap_err();
        assert!(error.to_string().contains("no longer exists"), "{error}");

        Ok(())
    }
}
