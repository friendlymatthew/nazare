use super::{RelationSchema, StorageKind, schedule::*, scheduler::BLOCK};
use crate::{gpu::GpuLimits, query::logical::OrderKey};
use anyhow::{Context, Result, ensure};

impl RelationSchema<'_> {
    pub(super) fn supports_top_k(&self, grid: Grid, limit: u32) -> bool {
        // At least four candidate lists must fit in the next workgroup.
        // Variable-length payloads need a separate byte compaction pass.
        limit > 0
            && limit as usize <= grid.lanes / 4
            && self
                .columns
                .iter()
                .all(|c| c.storage != StorageKind::Text || c.info.dictionary)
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
                    StorageKind::Scalar | StorageKind::Deferred => 1,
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
