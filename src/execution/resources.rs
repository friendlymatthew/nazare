use crate::{
    compiler::{CompiledPlan, Initialization, Resource},
    gpu::{GpuContext, RawBuffer, Scratch, best_fit},
};
use anyhow::{Context, Result};

#[derive(Clone, Copy, Debug)]
struct Lifetime {
    id: usize,
    first_use: usize,
    last_use: usize,
}

fn lifetimes(plan: &CompiledPlan) -> Result<Vec<Lifetime>> {
    let mut times: Vec<_> = (0..plan.resources.len())
        .map(|id| Lifetime {
            id,
            first_use: usize::MAX,
            last_use: 0,
        })
        .collect();

    for (step, dispatch) in plan.dispatches.iter().enumerate() {
        for id in &dispatch.bindings {
            let span = times.get_mut(id.0).context("unknown shader buffer")?;
            span.first_use = span.first_use.min(step);
            span.last_use = step;
        }
    }

    for id in plan.output.buffers() {
        times
            .get_mut(id.0)
            .context("unknown output buffer")?
            .last_use = plan.dispatches.len();
    }

    for (i, resource) in plan.resources.iter().enumerate() {
        if matches!(
            resource,
            Resource::Scratch {
                initialization: Initialization::CheckedLookup | Initialization::CheckedArithmetic,
                ..
            }
        ) {
            times[i].last_use = plan.dispatches.len();
        }
    }
    Ok(times)
}

struct ScratchSlot<'a> {
    allocation: Scratch<'a>,
    available_after: usize,
}

pub(super) struct Resources<'a> {
    pub buffers: Vec<RawBuffer>,
    pub clear: Vec<RawBuffer>,
    _scratch: Vec<ScratchSlot<'a>>,
}

impl<'a> Resources<'a> {
    pub fn allocate(gpu: &'a GpuContext, plan: &CompiledPlan) -> Result<Self> {
        if plan.dispatches.is_empty()
            && matches!(plan.output.row_count(), crate::compiler::RowCount::Known(0))
        {
            return Ok(Self {
                buffers: Vec::new(),
                clear: Vec::new(),
                _scratch: Vec::new(),
            });
        }

        let mut slots: Vec<ScratchSlot<'a>> = Vec::new();
        let mut clear = Vec::new();
        let mut buffers = vec![None; plan.resources.len()];

        let mut order = lifetimes(plan)?;

        order.sort_unstable_by_key(|span| (span.first_use, span.id));

        for span in order {
            let id = span.id;
            let (bytes, init) = match &plan.resources[id] {
                Resource::Existing(buffer) => {
                    buffers[id] = Some(buffer.clone());
                    continue;
                }
                Resource::Data(bytes) => {
                    buffers[id] = Some(gpu.upload_buffer(bytes)?.into_raw());
                    continue;
                }
                Resource::Index { byte_len, .. } => {
                    // This buffer survives every execution. Never alias it with scratch.
                    let allocation = Scratch::acquire(gpu, *byte_len)?;
                    buffers[id] = Some(allocation.buffer.clone());
                    slots.push(ScratchSlot {
                        allocation,
                        available_after: usize::MAX,
                    });
                    continue;
                }
                Resource::Scratch {
                    byte_len,
                    initialization,
                } => (*byte_len, *initialization),
            };

            anyhow::ensure!(
                span.first_use != usize::MAX,
                "scratch resource has no dispatch"
            );

            // clears run before dispatch, so zeroed buffers need a fresh slot
            let eligible = slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| {
                    init == Initialization::Uninitialized && slot.available_after < span.first_use
                })
                .map(|(i, slot)| (i, &slot.allocation.buffer));

            let buffer = if let Some(index) = best_fit(bytes, eligible) {
                let slot = &mut slots[index];
                slot.available_after = span.last_use;
                slot.allocation.buffer.view(bytes)
            } else {
                let allocation = Scratch::acquire(gpu, bytes)?;
                let buffer = allocation.buffer.clone();

                if init != Initialization::Uninitialized {
                    clear.push(buffer.clone());
                }

                slots.push(ScratchSlot {
                    allocation,
                    available_after: span.last_use,
                });

                buffer
            };

            buffers[id] = Some(buffer);
        }

        let buffers = buffers
            .into_iter()
            .collect::<Option<_>>()
            .context("missing resource")?;

        Ok(Self {
            buffers,
            clear,
            _scratch: slots,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DataType,
        compiler::{
            BufferId, BufferLayout, Dispatch, MaterializedColumn, Relation, RelationColumn,
            RowCount,
        },
        storage::Field,
    };

    #[test]
    fn lifetimes_follow_dispatches_and_pin_all_result_buffers() -> Result<()> {
        let dispatch = |ids: &[usize]| Dispatch {
            source: String::new(),
            bindings: ids.iter().copied().map(BufferId).collect(),
            parameters: vec![],
            workgroups: 1,
        };

        let plan = CompiledPlan {
            resources: (0..5)
                .map(|_| Resource::Scratch {
                    byte_len: 4,
                    initialization: Initialization::Uninitialized,
                })
                .collect(),
            dispatches: vec![dispatch(&[1, 2, 3, 4]), dispatch(&[4]), dispatch(&[0])],
            output: Relation {
                rows: crate::compiler::Rows {
                    capacity: 1,
                    count: RowCount::Computed(BufferId(1)),
                    indices: None,
                    source_count: None,
                },
                columns: vec![RelationColumn {
                    id: crate::query::logical::ColumnId::test(0),
                    field: Field {
                        name: "text".into(),
                        data_type: DataType::Utf8,
                    }
                    .into(),
                    value: crate::compiler::ColumnValue::Stored(MaterializedColumn {
                        layout: BufferLayout::Utf8 {
                            offsets: BufferId(0),
                            values: BufferId(2),
                            byte_count: Some(BufferId(3)),
                            in_result_order: false,
                        },
                        dictionary: None,
                    }),
                }],
            },
        };

        let spans = lifetimes(&plan)?;
        assert_eq!(spans[0].first_use, 2);
        assert!(spans[..4].iter().all(|span| span.last_use == 3));
        assert_eq!(spans[4].last_use, 1);

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn reuse_respects_last_use_clears_and_readback() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let dispatch = |ids: &[usize]| Dispatch {
            source: String::new(),
            bindings: ids.iter().copied().map(BufferId).collect(),
            parameters: vec![],
            workgroups: 1,
        };

        let plan = CompiledPlan {
            resources: (0..5)
                .map(|i| Resource::Scratch {
                    byte_len: 4,
                    initialization: if i == 4 {
                        Initialization::Zeroed
                    } else {
                        Initialization::Uninitialized
                    },
                })
                .collect(),
            dispatches: vec![dispatch(&[0, 1]), dispatch(&[1, 2]), dispatch(&[3, 4])],
            output: Relation {
                columns: vec![],
                rows: crate::compiler::Rows {
                    capacity: 1,
                    count: RowCount::Computed(BufferId(0)),
                    indices: None,
                    source_count: None,
                },
            },
        };

        let resources = Resources::allocate(&gpu, &plan)?;
        let b = &resources.buffers;

        assert_eq!(resources._scratch.len(), 4);
        assert_ne!(b[1], b[2]);
        assert_eq!(b[1], b[3]);
        assert_ne!(b[0], b[3]);
        assert_ne!(b[2], b[4]);

        Ok(())
    }
}
