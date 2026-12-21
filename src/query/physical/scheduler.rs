use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Context, Result, ensure};

use super::{
    RelationSchema, StorageKind,
    group::{ColumnInfo, GroupPlanner},
    plan::*,
    schedule::*,
};
use crate::{
    gpu::{GpuLimits, RawBuffer},
    query::{
        expr::{Expr, Read},
        logical::ColumnId,
    },
    storage::ColumnBuffers,
};

pub(super) const BLOCK: usize = 256;
pub(crate) const REDUCE_BLOCK: usize = 128;

// count shared input allocations once, even when two columns alias one buffer
#[derive(Default)]
struct Inputs<'a>(HashMap<&'a RawBuffer, usize>);

impl<'a> Inputs<'a> {
    fn register(&mut self, buffer: &'a RawBuffer) -> usize {
        let next = self.0.len();
        *self.0.entry(buffer).or_insert(next)
    }
}

struct Source {
    column: ColumnInfo,
    binding: Option<usize>,
    scan: Option<ColumnBuffers<usize>>,
}

pub(super) struct SchedulingContext<'a> {
    pub(super) rows: usize,
    sources: HashMap<ColumnId, Source>,
    pub(super) computed: bool,
    pub(super) indexed: bool,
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
                    column: ColumnInfo::scan(column.column),
                    binding: match buffers {
                        ColumnBuffers::Words(id, _) => Some(id),
                        _ => None,
                    },
                    scan: Some(buffers),
                },
            );
        }

        ensure!(inputs.0.keys().all(|b| b.byte_len().max(1).next_multiple_of(4) <= limits.max_storage_buffer_bytes), "input exceeds storage buffer limit");

        Ok(Self {
            rows: *row_count,
            computed: false,
            indexed: false,
            sources,
            definitions,
            limits,
        })
    }

    pub(super) fn intermediate(
        schema: &RelationSchema<'_>,
        definitions: &'a BTreeMap<ColumnId, &'a Expr>,
        limits: GpuLimits,
    ) -> Self {
        // Reserve binding zero for the packed state record. Aliases share IDs.
        let mut ids = HashMap::new();
        let sources = schema
            .columns
            .iter()
            .map(|column| {
                let next = ids.len() + 1;
                let binding = if column.storage == StorageKind::Shared {
                    0
                } else {
                    *ids.entry(column.identity).or_insert(next)
                };
                (
                    column.field.id,
                    Source {
                        column: column.info,
                        binding: Some(binding),
                        scan: None,
                    },
                )
            })
            .collect();
        Self {
            rows: schema.capacity,
            computed: schema.computed,
            indexed: schema.indexed,
            sources,
            definitions,
            limits,
        }
    }

    pub(super) fn row_bindings(&self) -> usize {
        usize::from(self.computed) + usize::from(self.indexed)
    }

    pub(super) fn filter_grid(&self, predicates: &[&Expr]) -> Result<Grid> {
        let grid = Grid::block(self.rows);
        if self.rows != 0 {
            self.check_words(self.rows)?;
            grid.check_shared(self.limits, 1, "filter")?;
            let mut reads = HashSet::new();
            for expr in predicates {
                self.reads(expr, &mut reads);
            }
            // Selection writes the bitmap and block counts. Scatter reads both.
            let select = reads.len() + self.row_bindings() + 3;
            let scatter = 4 + usize::from(self.indexed);
            ensure!(
                select.max(scatter) <= self.limits.max_storage_bindings,
                "insufficient storage bindings for filter"
            );
        }
        Ok(grid)
    }

    fn reads(&self, expr: &Expr, inputs: &mut HashSet<Read<usize>>) {
        expr.visit_reads(&mut |read| match read {
            Read::Column(id) => {
                if let Some(definition) = self.definitions.get(&id) {
                    self.reads(definition, inputs);
                } else if let Some(ColumnBuffers::Text(offsets, bytes)) = self.sources[&id].scan {
                    inputs.extend([offsets, bytes].map(Read::Column));
                } else if let Some(buffer) = self.sources[&id].binding {
                    inputs.insert(Read::Column(buffer));
                }
            }
            Read::Input(slot, kind) => {
                inputs.insert(Read::Input(slot, kind));
            }
        });
    }

    pub(super) fn join_filter_fits(
        &self,
        key: ColumnId,
        predicates: &[&Expr],
        build: bool,
        pair: Option<(ColumnId, ColumnId)>,
    ) -> Result<bool> {
        let (_, binding) = self.stored_key(key)?;
        let mut reads = HashSet::from([Read::Column(binding)]);
        if let Some((a, b)) = pair {
            reads.insert(Read::Column(self.stored_key(if build { a } else { b })?.1));
        }
        for predicate in predicates {
            self.reads(predicate, &mut reads);
        }
        // Both kernels bind parameters and the lookup. Probing additionally
        // writes matching IDs, the selection bitmap and per-block totals.
        let fixed = if build {
            2
        } else {
            5 + 2 * usize::from(pair.is_some())
        };
        Ok(reads.len() + fixed + self.row_bindings() <= self.limits.max_storage_bindings)
    }

    pub(super) fn aggregate_reads(
        &self,
        input: &AggregateInput<'_>,
        states: &AccumulatorSet,
    ) -> HashSet<Read<usize>> {
        let mut reads = HashSet::new();
        for expr in input.predicates.iter().chain(&input.expressions) {
            self.reads(expr, &mut reads);
        }

        for state in states.as_slice() {
            if let Accumulator::CountValid(id) = state {
                reads.extend(self.sources[id].binding.map(Read::Column));
            }
        }
        reads
    }

    pub(super) fn stored_key(&self, key: ColumnId) -> Result<(ColumnInfo, usize)> {
        let source = self.sources.get(&key).context("unknown key column")?;
        let Some(buffer) = source.binding else {
            anyhow::bail!("expected a stored fixed-width or packed key")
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

impl SchedulingContext<'_> {
    pub(super) fn aggregate<'a>(
        self,
        strategy: GroupStrategy,
        keys: &'a [ColumnId],
        input: AggregateInput<'a>,
        states: &AccumulatorSet,
        outputs: &[PhysicalAggregateOutput<'_>],
    ) -> Result<AggregateSchedule<'a>> {
        let rows = self.rows;

        if !keys.is_empty() {
            let execution =
                GroupPlanner::new(self, keys, &input, states, outputs)?.plan(strategy)?;

            return Ok(AggregateSchedule::Grouped {
                input,
                keys,
                execution,
            });
        }

        if rows == 0
            || (!self.computed
                && input.predicates.is_empty()
                && states.as_slice() == [Accumulator::Count])
        {
            let mut values = vec![None; states.as_slice().len()];
            values[0] = Some(rows as u64);
            return Ok(AggregateSchedule::Metadata { input, values });
        }

        // Amortize the shared reduction while retaining at least 32 full
        // workgroups. Extrema need first-value initialization instead.
        const BATCH: usize = 32;
        const MIN_BLOCKS: usize = 32;
        let rows_per_lane = if rows >= MIN_BLOCKS * REDUCE_BLOCK * BATCH && states.is_additive() {
            BATCH
        } else {
            1
        };
        let rows = Grid {
            rows: rows.div_ceil(rows_per_lane),
            lanes: REDUCE_BLOCK,
        };

        let reads = self.aggregate_reads(&input, states);
        let limits = self.limits;

        // rows bind their inputs, partials bind the previous pass, both write state and read params
        let bindings = (reads.len() + self.row_bindings()).max(usize::from(rows.blocks() > 1)) + 2;

        ensure!(
            bindings <= limits.max_storage_bindings,
            "insufficient storage bindings for reduction"
        );

        let width = states.words();

        rows.check_shared(limits, width, "reduction")?;
        self.check_words(rows.blocks() * width)?;

        Ok(AggregateSchedule::Reduce {
            input,
            rows,
            rows_per_lane,
            partials: rows.levels().skip(1).collect(),
        })
    }

    pub(super) fn projection<'plan>(
        self,
        compaction: Option<Compaction>,
        predicates: Vec<&'plan Expr>,
        expressions: &[&Expr],
        writes: &[ProjectionWrite],
    ) -> Result<ProjectionSchedule<'plan>> {
        let grid = Grid::block(self.rows);
        let mut schedule = ProjectionSchedule::default();

        if grid.rows == 0 {
            schedule.rows = ProjectionRows::Empty { predicates };
            return Ok(schedule);
        }

        let limits = self.limits;
        let mut computed = Vec::new();
        let mut copies = Vec::new();
        let mut text = Vec::new();
        let mut seen = HashMap::new();

        for (index, write) in writes.iter().enumerate() {
            let id = WriteId(index);

            match *write {
                ProjectionWrite::Compute(expr) => {
                    self.check_words(grid.rows)?;
                    let mut inputs = HashSet::new();

                    self.reads(expressions[expr.0], &mut inputs);
                    computed.push((id, inputs));
                }
                ProjectionWrite::Copy(column) => {
                    let source = self.sources[&column]
                        .scan
                        .context("copy requires scan buffers")?;
                    let first = *seen.entry(source).or_insert(id);

                    if first != id {
                        schedule.aliases.insert(id, first);
                        continue;
                    }

                    match source {
                        ColumnBuffers::Words(buffer, _) => {
                            copies.push((id, HashSet::from([Read::Column(buffer)])))
                        }
                        ColumnBuffers::Text(..) => text.push(id),
                    }
                }
            }
        }

        computed.extend(copies);

        let mut inputs = HashSet::new();
        for predicate in &predicates {
            self.reads(predicate, &mut inputs);
        }

        // one parameter binding per kernel, plus selection data or an atomic counter
        match compaction {
            None => schedule.project(
                grid,
                limits
                    .max_storage_bindings
                    .saturating_sub(self.row_bindings()),
                None,
                computed,
            )?,
            Some(Compaction::Stable) => {
                ensure!(
                    inputs.len() + 3 <= limits.max_storage_bindings,
                    "insufficient storage bindings for selection"
                );
                ensure!(
                    text.is_empty() || limits.max_storage_bindings >= 8,
                    "insufficient storage bindings for text scatter"
                );

                grid.check_shared(limits, 1, "scan")?;
                self.check_words(grid.rows.div_ceil(32))?;

                if !text.is_empty() {
                    self.check_words(grid.rows)?;
                }

                let selection = schedule.select(grid, predicates);

                schedule.project(grid, limits.max_storage_bindings, Some(selection), computed)?;

                for write in text {
                    schedule.text(grid, selection, write);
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

                let count = schedule.temp(Temp::AtomicCounter);

                schedule.rows = ProjectionRows::Computed(count);

                let placement = Placement::Atomic {
                    count,
                    predicates,
                    local: mode == Compaction::WorkgroupAtomic,
                };

                schedule
                    .stages
                    .push((grid, ProjectionOp::Project { placement, writes }));
            }
        }

        Ok(schedule)
    }
}

impl<'plan> ProjectionSchedule<'plan> {
    fn project(
        &mut self,
        grid: Grid,
        budget: usize,
        selection: Option<Selection>,
        writes: Vec<(WriteId, HashSet<Read<usize>>)>,
    ) -> Result<()> {
        let fixed = if selection.is_some() { 3 } else { 1 };
        let mut inputs = HashSet::new();

        let mut emit = |writes| {
            let placement = selection.map_or(Placement::Direct, Placement::Selected);

            self.stages
                .push((grid, ProjectionOp::Project { placement, writes }));
        };

        let mut batch = Vec::new();
        for (write, reads) in writes {
            if fixed + inputs.union(&reads).count() + batch.len() + 1 > budget {
                ensure!(
                    fixed + reads.len() < budget,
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
        let id = TempId(self.temps.len());
        self.temps.push(temp);
        id
    }

    fn scan(&mut self, rows: usize, values: TempId, total: Temp) -> TempId {
        let totals = self.temp(total);
        let grid = Grid::block(rows);
        self.stages
            .push((grid, ProjectionOp::Scan { values, totals }));
        totals
    }

    fn select(&mut self, grid: Grid, predicates: Vec<&'plan Expr>) -> Selection {
        let selection = Selection {
            lanes: grid.lanes,
            bitmap: self.temp(Temp::Words(grid.rows.div_ceil(32))),
            offsets: self.temp(Temp::Words(grid.blocks())),
        };

        self.stages.push((
            grid,
            ProjectionOp::Select {
                selection,
                predicates,
            },
        ));

        let count = self.scan(grid.blocks(), selection.offsets, Temp::Words(1));
        self.rows = ProjectionRows::Computed(count);
        selection
    }

    fn text(&mut self, grid: Grid, selection: Selection, write: WriteId) {
        let lengths = self.temp(Temp::Words(grid.rows));

        self.stages.push((
            grid,
            ProjectionOp::TextLengths {
                write,
                bitmap: selection.bitmap,
                lengths,
            },
        ));
        self.scan(grid.rows, lengths, Temp::ByteCount(write));
        self.stages.push((
            grid,
            ProjectionOp::ScatterText {
                write,
                selection,
                lengths,
            },
        ));
    }
}
