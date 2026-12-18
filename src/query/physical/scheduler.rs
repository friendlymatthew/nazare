use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result, ensure};

use super::{group::GroupPlanner, plan::*, schedule::*};
use crate::{
    gpu::{GpuLimits, RawBuffer},
    query::{expr::Expr, logical::ColumnId},
    storage::{Column, ColumnBuffers},
};

pub(super) const BLOCK: usize = 256;
pub(crate) const REDUCE_BLOCK: usize = 128;

pub(super) struct AggregateScheduler<'ctx> {
    strategy: GroupStrategy,
    context: SchedulingContext<'ctx>,
}

impl<'ctx> AggregateScheduler<'ctx> {
    pub(super) fn new(strategy: GroupStrategy, context: SchedulingContext<'ctx>) -> Self {
        Self { context, strategy }
    }

    pub(super) fn plan<'a>(
        self,
        keys: &'a [ColumnId],
        input: AggregateInput<'a>,
        states: &AccumulatorSet,
        outputs: &[PhysicalAggregateOutput<'_>],
    ) -> Result<AggregateSchedule<'a>> {
        let rows = self.context.rows;
        if !keys.is_empty() {
            let execution = GroupPlanner::new(self.context, keys, &input, states, outputs)?
                .plan(self.strategy)?;
            return Ok(AggregateSchedule::Grouped {
                input,
                keys,
                execution,
            });
        }
        if rows == 0 || (input.predicates.is_empty() && states.as_slice() == [Accumulator::Count]) {
            let values = states
                .as_slice()
                .iter()
                .map(|state| match state {
                    Accumulator::Count => Some(rows as u64),
                    Accumulator::Reduce(..) => None,
                })
                .collect();
            return Ok(AggregateSchedule::Metadata { input, values });
        }

        let rows = Grid {
            rows,
            lanes: REDUCE_BLOCK,
        };
        let reads = self.context.aggregate_reads(&input);
        let limits = self.context.limits;
        // rows bind their inputs, partials bind the previous pass, both write state and read params
        let bindings = reads.len().max(usize::from(rows.blocks() > 1)) + 2;
        ensure!(
            bindings <= limits.max_storage_bindings,
            "insufficient storage bindings for reduction"
        );
        let width = states.words();
        ensure!(
            (rows.lanes * width + 1) * 4 <= limits.max_workgroup_storage_bytes,
            "too many aggregate values for workgroup memory"
        );
        self.context.check_words(rows.blocks() * width)?;
        let mut len = rows.blocks();
        let mut partials = Vec::new();
        while len > 1 {
            let grid = Grid {
                rows: len,
                lanes: REDUCE_BLOCK,
            };
            partials.push(grid);
            len = grid.blocks();
        }
        Ok(AggregateSchedule::Reduce {
            input,
            rows,
            partials,
        })
    }
}

// count shared input allocations once, even when two columns alias one buffer
#[derive(Default)]
struct Inputs<'a>(HashMap<&'a RawBuffer, usize>);

impl<'a> Inputs<'a> {
    fn register(&mut self, buffer: &'a RawBuffer) -> usize {
        let next = self.0.len();
        *self.0.entry(buffer).or_insert(next)
    }
}

struct Source<'a> {
    column: &'a Column,
    buffers: ColumnBuffers<usize>,
}

pub(super) struct SchedulingContext<'a> {
    pub(super) rows: usize,
    sources: HashMap<ColumnId, Source<'a>>,
    definitions: &'a BTreeMap<ColumnId, &'a Expr>,
    pub(super) limits: GpuLimits,
}

impl<'a> SchedulingContext<'a> {
    pub(super) fn new(
        input: &'a Input<'_>,
        definitions: &'a BTreeMap<ColumnId, &'a Expr>,
        limits: GpuLimits,
    ) -> Result<Self> {
        let Input::Scan { columns, row_count } = input else {
            anyhow::bail!("only scans produce rows")
        };
        let mut inputs = Inputs::default();
        let mut sources = HashMap::new();
        for column in columns {
            let buffers = column.column.buffers(|buffer| inputs.register(buffer))?;
            sources.insert(
                column.output.id,
                Source {
                    column: column.column,
                    buffers,
                },
            );
        }
        ensure!(inputs.0.keys().all(|b| b.byte_len().max(1).next_multiple_of(4) <= limits.max_storage_buffer_bytes), "input exceeds storage buffer limit");
        Ok(Self {
            rows: *row_count,
            sources,
            definitions,
            limits,
        })
    }

    fn reads(&self, expr: &Expr, inputs: &mut HashSet<usize>) {
        expr.visit_columns(&mut |id| {
            if let Some(definition) = self.definitions.get(&id) {
                self.reads(definition, inputs);
            } else if let ColumnBuffers::Words(buffer, _) = self.sources[&id].buffers {
                inputs.insert(buffer);
            }
        });
    }

    pub(super) fn aggregate_reads(&self, input: &AggregateInput<'_>) -> HashSet<usize> {
        let mut reads = HashSet::new();
        for expr in input.predicates.iter().chain(&input.expressions) {
            self.reads(expr, &mut reads);
        }
        reads
    }

    pub(super) fn group_key(&self, key: ColumnId) -> Result<(&'a Column, usize)> {
        let source = self.sources.get(&key).context("unknown grouping key")?;
        let ColumnBuffers::Words(buffer, _) = source.buffers else {
            anyhow::bail!("grouping requires a stored fixed-width or packed key")
        };
        Ok((source.column, buffer))
    }

    pub(super) fn check_words(&self, words: usize) -> Result<()> {
        ensure!(
            words as u64 <= self.limits.max_storage_buffer_bytes / 4,
            "planned buffer exceeds storage buffer limit"
        );
        Ok(())
    }
}

pub(super) struct ProjectionScheduler<'ctx, 'plan> {
    context: SchedulingContext<'ctx>,
    grid: Grid,
    schedule: ProjectionSchedule<'plan>,
}

impl<'ctx, 'plan> ProjectionScheduler<'ctx, 'plan> {
    pub(super) fn new(context: SchedulingContext<'ctx>) -> Self {
        Self {
            grid: Grid {
                rows: context.rows,
                lanes: BLOCK,
            },
            context,
            schedule: ProjectionSchedule::default(),
        }
    }

    pub(super) fn plan(
        mut self,
        compaction: Option<Compaction>,
        predicates: Vec<&'plan Expr>,
        expressions: &[&Expr],
        writes: &[ProjectionWrite],
    ) -> Result<ProjectionSchedule<'plan>> {
        let grid = self.grid;
        if grid.rows == 0 {
            self.schedule.rows = ProjectionRows::Empty { predicates };
            return Ok(self.schedule);
        }

        let limits = self.context.limits;
        let mut computed = Vec::new();
        let mut copies = Vec::new();
        let mut text = Vec::new();
        let mut seen = HashMap::new();
        for (index, write) in writes.iter().enumerate() {
            let id = WriteId(index);
            match *write {
                ProjectionWrite::Compute(expr) => {
                    self.context.check_words(grid.rows)?;
                    let mut inputs = HashSet::new();
                    self.context.reads(expressions[expr.0], &mut inputs);
                    computed.push((id, inputs));
                }
                ProjectionWrite::Copy(column) => {
                    let source = self.context.sources[&column].buffers;
                    let first = *seen.entry(source).or_insert(id);
                    if first != id {
                        self.schedule.aliases.insert(id, first);
                        continue;
                    }
                    match source {
                        ColumnBuffers::Words(buffer, _) => {
                            copies.push((id, HashSet::from([buffer])))
                        }
                        ColumnBuffers::Text(..) => text.push(id),
                    }
                }
            }
        }
        computed.extend(copies);

        let mut inputs = HashSet::new();
        for predicate in &predicates {
            self.context.reads(predicate, &mut inputs);
        }

        // one parameter binding per kernel, plus selection data or an atomic counter
        match compaction {
            None => self.project(None, computed)?,
            Some(Compaction::Stable) => {
                ensure!(
                    inputs.len() + 3 <= limits.max_storage_bindings,
                    "insufficient storage bindings for selection"
                );
                ensure!(
                    text.is_empty() || limits.max_storage_bindings >= 8,
                    "insufficient storage bindings for text scatter"
                );
                // the scan prefix array and the uniform block count share workgroup storage
                ensure!(
                    (BLOCK + 1) * 4 <= limits.max_workgroup_storage_bytes,
                    "insufficient workgroup memory for scan"
                );
                self.context.check_words(grid.rows.div_ceil(32))?;
                if !text.is_empty() {
                    self.context.check_words(grid.rows)?;
                }
                let selection = self.select(grid, predicates);
                self.project(Some(selection), computed)?;
                for write in text {
                    self.text(grid, selection, write);
                }
            }
            Some(mode) => {
                ensure!(
                    text.is_empty(),
                    "variable-width output requires stable compaction"
                );
                ensure!(
                    mode != Compaction::WorkgroupAtomic || limits.max_workgroup_storage_bytes >= 12,
                    "insufficient workgroup memory for atomic compaction"
                );
                // atomic writes must share a single reservation
                let writes: Vec<_> = computed
                    .into_iter()
                    .map(|(id, reads)| {
                        inputs.extend(reads);
                        id
                    })
                    .collect();
                ensure!(
                    inputs.len() + writes.len() + 2 <= limits.max_storage_bindings,
                    "atomic writes must share a single reservation"
                );
                let count = self.temp(Temp::AtomicCounter);
                self.schedule.rows = ProjectionRows::Computed(count);
                let placement = Placement::Atomic {
                    count,
                    predicates,
                    local: mode == Compaction::WorkgroupAtomic,
                };
                self.schedule
                    .stages
                    .push((grid, ProjectionOp::Project { placement, writes }));
            }
        }
        Ok(self.schedule)
    }

    fn project(
        &mut self,
        selection: Option<Selection>,
        writes: Vec<(WriteId, HashSet<usize>)>,
    ) -> Result<()> {
        let grid = self.grid;
        let fixed = if selection.is_some() { 3 } else { 1 };
        let mut inputs = HashSet::new();
        let mut emit = |writes| {
            let placement = selection.map_or(Placement::Direct, Placement::Selected);
            self.schedule
                .stages
                .push((grid, ProjectionOp::Project { placement, writes }));
        };
        let mut batch = Vec::new();
        for (write, reads) in writes {
            if fixed + inputs.union(&reads).count() + batch.len() + 1
                > self.context.limits.max_storage_bindings
            {
                ensure!(
                    fixed + reads.len() < self.context.limits.max_storage_bindings,
                    "insufficient storage bindings for a projected column"
                );
                emit(std::mem::take(&mut batch));
                inputs.clear();
            }
            inputs.extend(reads);
            batch.push(write);
        }
        if !batch.is_empty() {
            emit(batch);
        }
        Ok(())
    }

    fn temp(&mut self, temp: Temp) -> TempId {
        let id = TempId(self.schedule.temps.len());
        self.schedule.temps.push(temp);
        id
    }

    fn scan(&mut self, rows: usize, values: TempId, total: TempId) {
        let grid = Grid { rows, lanes: BLOCK };
        let blocks = grid.blocks();
        let totals = if blocks == 1 {
            total
        } else {
            self.temp(Temp::Words(blocks))
        };
        self.schedule
            .stages
            .push((grid, ProjectionOp::Scan { values, totals }));
        if blocks > 1 {
            self.scan(blocks, totals, total);
            self.schedule.stages.push((
                grid,
                ProjectionOp::AddOffsets {
                    values,
                    offsets: totals,
                },
            ));
        }
    }

    fn select(&mut self, grid: Grid, predicates: Vec<&'plan Expr>) -> Selection {
        let selection = Selection {
            lanes: grid.lanes,
            bitmap: self.temp(Temp::Words(grid.rows.div_ceil(32))),
            offsets: self.temp(Temp::Words(grid.blocks())),
        };
        self.schedule.stages.push((
            grid,
            ProjectionOp::Select {
                selection,
                predicates,
            },
        ));
        let count = self.temp(Temp::Words(1));
        self.schedule.rows = ProjectionRows::Computed(count);
        self.scan(grid.blocks(), selection.offsets, count);
        selection
    }

    fn text(&mut self, grid: Grid, selection: Selection, write: WriteId) {
        let lengths = self.temp(Temp::Words(grid.rows));
        let bytes = self.temp(Temp::ByteCount(write));
        self.schedule.stages.push((
            grid,
            ProjectionOp::TextLengths {
                write,
                bitmap: selection.bitmap,
                lengths,
            },
        ));
        self.scan(grid.rows, lengths, bytes);
        self.schedule.stages.push((
            grid,
            ProjectionOp::ScatterText {
                write,
                selection,
                lengths,
            },
        ));
    }
}
