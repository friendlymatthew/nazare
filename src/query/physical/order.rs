use super::{RelationSchema, StorageKind, schedule::*, scheduler::BLOCK};
use crate::{gpu::GpuLimits, query::logical::OrderKey};
use anyhow::{Context, Result, ensure};

impl RelationSchema<'_> {
    pub(super) fn top_k_strategy(&self, order: &OrderSchedule, limit: u32) -> Option<TopKStrategy> {
        let k = limit as usize;
        // A full sort avoids copying the payload when most rows survive.
        // Raw text needs a separate byte compaction pass.
        if k == 0
            || k > self.capacity / 2
            || order.passes.len() != 1
            || self
                .columns
                .iter()
                .any(|c| c.storage == StorageKind::Text && !c.info.dictionary)
        {
            return None;
        }
        if k <= order.grid.lanes / 2 {
            Some(TopKStrategy::Block {
                width: k.next_power_of_two(),
            })
        } else {
            Some(TopKStrategy::Merge)
        }
    }

    pub(super) fn schedule_order(
        &self,
        keys: &[OrderKey],
        limits: GpuLimits,
    ) -> Result<Option<OrderSchedule>> {
        if keys.is_empty() {
            return Ok(None);
        }

        let mut columns = Vec::with_capacity(keys.len());
        let mut seen = std::collections::HashSet::new();
        for &key in keys {
            let spec = self.column(key.column).context("unknown order by output")?;
            if seen.insert(spec.identity) {
                columns.push((key, spec.storage));
            }
        }
        let rows = self.capacity;

        if rows <= 1 {
            return Ok(None);
        }

        // TODO: Like GroupPlanner::choose, use key types, estimated result size and
        // GPU limits to choose between bitonic sort with merges and radix sort.
        let grid = Grid {
            rows,
            lanes: rows.min(BLOCK).next_power_of_two(),
        };
        grid.check_shared(limits, 1, "order by")?;
        ensure!(
            rows as u64 <= limits.max_storage_buffer_bytes / 4,
            "order by exceeds storage buffer limit"
        );

        // Parameters, destination, merge source and optional live row count.
        let fixed = 2
            + usize::from(grid.blocks() > 1)
            + usize::from(self.computed)
            + usize::from(self.indexed);
        let budget = limits.max_storage_bindings.saturating_sub(fixed);
        let mut passes = Vec::new();

        // Consume the least significant keys first. Each later pass needs one
        // binding for the previous rank to break ties.
        while !columns.is_empty() {
            let mut used = usize::from(!passes.is_empty());
            let mut shared_bound = false;
            let mut keys = Vec::new();

            while let Some(&(key, storage)) = columns.last() {
                let cost = match storage {
                    StorageKind::Shared => usize::from(!shared_bound),
                    StorageKind::Text => 2,
                    StorageKind::Scalar | StorageKind::DeferredAverage => 1,
                    StorageKind::DeferredSumRatio => {
                        anyhow::bail!("ordering by a SUM ratio is unsupported")
                    }
                };

                if used + cost > budget {
                    break;
                }

                used += cost;
                shared_bound |= storage == StorageKind::Shared;
                keys.push(key);
                columns.pop();
            }

            ensure!(
                !keys.is_empty(),
                "insufficient storage bindings for order by"
            );

            keys.reverse();
            passes.push(OrderPass { keys });
        }

        Ok(Some(OrderSchedule {
            passes,
            grid,
            merge_widths: merge_widths(grid),
        }))
    }
}

pub(super) fn merge_widths(grid: Grid) -> Vec<u32> {
    std::iter::successors(Some(grid.lanes as u32), |width| width.checked_mul(2))
        .take_while(|&width| (width as usize) < grid.rows)
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::{
        DataType, IntegerType,
        catalog::Catalog,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
        storage::{Column, Field, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    #[test]
    fn only_rejects_a_sum_ratio_when_it_needs_comparison() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "k".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        let column = Column::upload_fixed(&gpu, field, &[1i32, 2, 3, 4])?;
        catalog.register("items", Table::new([column])?)?;

        let plan = |suffix: &str| -> Result<()> {
            let sql = format!(
                "SELECT avg(k) AS mean_value, sum(k) / sum(k) AS share FROM items {suffix}"
            );
            let statement = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
            let logical = optimizer(Binder::new(&catalog).try_bind(&statement)?);
            let physical = PhysicalPlanner::new(&catalog).plan(&logical)?;
            physical.validate()
        };

        plan("ORDER BY share")?;
        plan("GROUP BY k ORDER BY mean_value LIMIT 1")?;
        for suffix in [
            "GROUP BY k ORDER BY share",
            "GROUP BY k ORDER BY mean_value, share LIMIT 1",
        ] {
            let err = plan(suffix).unwrap_err();
            assert_eq!(err.to_string(), "ordering by a SUM ratio is unsupported");
        }
        Ok(())
    }
}
