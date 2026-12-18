use super::{plan::*, schedule::*, scheduler::BLOCK};
use crate::{DataType, gpu::GpuLimits, query::logical::OrderKey};
use anyhow::{Context, Result, bail, ensure};

pub(super) struct OrderPlanner<'a> {
    pipeline: &'a Pipeline<'a>,
    limits: GpuLimits,
}

struct ResolvedKey {
    column: OrderColumn,
    data_type: DataType,
}

impl<'a> OrderPlanner<'a> {
    pub(super) fn new(pipeline: &'a Pipeline<'a>, limits: GpuLimits) -> Self {
        Self { pipeline, limits }
    }

    pub(super) fn plan(&self, keys: &[OrderKey]) -> Result<Option<OrderSchedule>> {
        if keys.is_empty() {
            return Ok(None);
        }

        let columns = self.resolve_keys(keys)?;
        let rows = self.pipeline.output_capacity()?;

        if rows <= 1 {
            return Ok(None);
        }

        // TODO: Like GroupPlanner::choose, use key types, estimated result size and
        // GPU limits to choose between bitonic sort with merges and radix sort.
        let lanes = rows.min(BLOCK).next_power_of_two();

        ensure!(
            (lanes + 1) * 4 <= self.limits.max_workgroup_storage_bytes,
            "insufficient workgroup memory for order by"
        );
        ensure!(
            rows as u64 <= self.limits.max_storage_buffer_bytes / 4,
            "order by exceeds storage buffer limit"
        );

        let grid = Grid { rows, lanes };

        Ok(Some(OrderSchedule {
            passes: self.schedule_passes(columns, grid)?,
            grid,
            merge_widths: merge_widths(grid),
        }))
    }

    fn resolve_keys(&self, keys: &[OrderKey]) -> Result<Vec<ResolvedKey>> {
        let mut columns = Vec::with_capacity(keys.len());
        let mut projections = Vec::new();
        let mut aggregates = Vec::new();

        for key in keys {
            let (source, data_type) = match &self.pipeline.output {
                Output::Order(_) => bail!("cannot order an ordered pipeline"),
                Output::Materialize(plan) => {
                    let (index, out) = plan
                        .outputs
                        .iter()
                        .enumerate()
                        .find(|(_, out)| out.field.id == key.column)
                        .context("unknown order by output")?;

                    let identity = self.projection_identity(plan, out.source)?;

                    if projections.contains(&identity) {
                        continue;
                    }

                    projections.push(identity);

                    (
                        OrderSource::Projection(index),
                        out.field.field_ref.data_type,
                    )
                }
                Output::Aggregate(plan) => {
                    let out = plan
                        .outputs
                        .iter()
                        .find(|out| out.field.id == key.column)
                        .context("unknown order by output")?;

                    if aggregates.contains(&out.value) {
                        continue;
                    }

                    aggregates.push(out.value);

                    (OrderSource::from(out.value), out.field.field_ref.data_type)
                }
            };

            columns.push(ResolvedKey {
                column: OrderColumn {
                    source,
                    descending: key.descending,
                },
                data_type,
            });
        }

        Ok(columns)
    }

    // Projection folding can give one stored column several logical ids. Use
    // the first id for deduplication while preserving the selected output slot.
    fn projection_identity(
        &self,
        plan: &ProjectionPlan<'_>,
        source: ProjectionSource,
    ) -> Result<ProjectionSource> {
        let id = match source {
            ProjectionSource::Existing(id) => id,
            ProjectionSource::Written(write) => match plan.writes[write.0] {
                ProjectionWrite::Copy(id) => id,
                ProjectionWrite::Compute(_) => return Ok(source),
            },
        };

        let Input::Scan { columns, .. } = &self.pipeline.input else {
            bail!("expected scan input")
        };

        let stored = columns
            .iter()
            .find(|c| c.output.id == id)
            .context("unknown order by input")?;
        let first = columns
            .iter()
            .find(|c| std::ptr::eq(c.column, stored.column))
            .unwrap();

        Ok(ProjectionSource::Existing(first.output.id))
    }

    fn schedule_passes(&self, mut columns: Vec<ResolvedKey>, grid: Grid) -> Result<Vec<OrderPass>> {
        let computed = match &self.pipeline.output {
            Output::Order(_) => bail!("cannot order an ordered pipeline"),
            Output::Aggregate(_) => true,
            Output::Materialize(p) => matches!(p.schedule.rows, ProjectionRows::Computed(_)),
        };

        // Parameters, destination, merge source and optional live row count.
        let fixed = 2 + usize::from(grid.blocks() > 1) + usize::from(computed);
        let budget = self.limits.max_storage_bindings.saturating_sub(fixed);
        let mut passes = Vec::new();

        // Consume the least significant keys first. Each later pass needs one
        // binding for the previous rank to break ties.
        while !columns.is_empty() {
            let mut used = usize::from(!passes.is_empty());
            let mut states_bound = false;
            let mut keys = Vec::new();

            while let Some(key) = columns.last() {
                // All accumulator states share one buffer. Text needs offsets and
                // bytes, or dictionary codes and the label table.
                let cost = match key.column.source {
                    OrderSource::State(_) => usize::from(!states_bound),
                    _ if key.data_type == DataType::Utf8 => 2,
                    _ => 1,
                };

                if used + cost > budget {
                    break;
                }

                used += cost;
                states_bound |= matches!(key.column.source, OrderSource::State(_));
                keys.push(columns.pop().unwrap().column);
            }

            ensure!(
                !keys.is_empty(),
                "insufficient storage bindings for order by"
            );

            keys.reverse();
            passes.push(OrderPass { keys });
        }

        Ok(passes)
    }
}

pub(super) fn merge_widths(grid: Grid) -> Vec<u32> {
    std::iter::successors(Some(grid.lanes as u32), |width| width.checked_mul(2))
        .take_while(|&width| (width as usize) < grid.rows)
        .collect()
}
