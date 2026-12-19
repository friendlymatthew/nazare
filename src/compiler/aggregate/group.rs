use anyhow::{Context, Result, ensure};

use super::{AccumulatorLayout, Reduction, emit_expressions, sort};
use crate::compiler::{
    AggregateKey, AggregateState, BufferId, BufferLayout, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
};
use crate::query::{
    logical::ColumnId,
    physical::{
        Accumulator, AggregateInput, GroupExecution, GroupMethod, GroupOutput, GroupSchedule,
    },
};

pub(super) struct GroupResult {
    pub keys: Vec<AggregateKey>,
    pub states: Vec<AggregateState>,
    pub row_count: RowCount,
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    keys: &[ColumnId],
    input: &AggregateInput<'_>,
    execution: &GroupExecution,
    layout: &AccumulatorLayout,
) -> Result<GroupResult> {
    let GroupExecution::Buckets(schedule) = execution else {
        super::validate_input(compiler, input)?;

        return Ok(GroupResult {
            keys: Vec::new(),
            states: Vec::new(),
            row_count: RowCount::Known(0),
        });
    };

    let stride = layout.width + schedule.method.header_words();
    let words = schedule.buckets() * stride;

    ensure!(
        u32::try_from(words).is_ok()
            && words as u64 * 4 <= compiler.limits.max_storage_buffer_bytes,
        "group table exceeds storage buffer limit"
    );

    let bytes = words as u64 * 4;
    let (buffer, active) = match compiler.context.input.rows.count {
        RowCount::Computed(rows) if schedule.dynamic_hash => {
            let buffer = compiler.scratch(bytes);
            let active = clear_hash_prefix(compiler, schedule, rows, buffer, stride)?;
            (buffer, Some(active))
        }
        _ => (compiler.zeroed_scratch(bytes), None),
    };
    let table = BucketTable {
        buffer,
        active,
        stride,
        schedule,
        layout,
        keys,
    };

    table.accumulate(compiler, input)?;

    table.compact(compiler)
}

// At most one new group per live input row. Keep the same 50% load
// bound as the static plan, including when the input shrinks between runs.
fn clear_hash_prefix(
    compiler: &mut Compiler<'_>,
    schedule: &GroupSchedule,
    rows: BufferId,
    buffer: BufferId,
    stride: usize,
) -> Result<BufferId> {
    let active = compiler.scratch(4);
    let mut size = KernelBuilder::new(crate::query::physical::Grid { rows: 1, lanes: 1 })?;
    let live = size.bind(rows, Access::Read)?;
    let bound = size.parameter(u32::try_from(schedule.max_groups)?);
    let out = size.bind(active, Access::ReadWrite)?;
    size.emit(format_args!(
        "{out}[0] = 2u * max(1u, min({live}[0], {bound}));"
    ));
    compiler.dispatches.push(size.finish()?);

    let mut clear = KernelBuilder::new(schedule.compact)?;
    clear.guard_rows(RowCount::Computed(active))?;
    let table = clear.bind(buffer, Access::ReadWrite)?;
    clear.emit(format_args!(
        "for (var i = 0u; i < {stride}u; i++) {{
            {table}[row * {stride}u + i] = 0u;
        }}"
    ));
    compiler.dispatches.push(clear.finish()?);
    Ok(active)
}

struct BucketTable<'a> {
    active: Option<BufferId>,
    buffer: BufferId,
    stride: usize,
    schedule: &'a GroupSchedule,
    layout: &'a AccumulatorLayout,
    keys: &'a [ColumnId],
}

impl BucketTable<'_> {
    fn accumulate(&self, compiler: &mut Compiler<'_>, input: &AggregateInput<'_>) -> Result<()> {
        let mut kernel = KernelBuilder::new(self.schedule.aggregate)?;
        kernel.guard_rows(compiler.context.input.rows.count)?;

        if let GroupMethod::Sort(plan) = &self.schedule.method {
            let sorted = sort::compile(compiler, self.keys, plan, self.schedule.aggregate)?;
            sorted.bind(&mut kernel, self.stride)?;
        } else {
            kernel.map_row(compiler.context.input.rows.indices)?;
        }

        if !input.predicates.is_empty() {
            let condition = expr::condition(&compiler.context, &input.predicates, &mut kernel)?;
            kernel.emit(format_args!("if !({condition}) {{ continue; }}"));
        }

        emit_expressions(compiler, &mut kernel, input)?;

        let stride = self.stride;
        let table = kernel.bind(self.buffer, Access::Atomic)?;

        match &self.schedule.method {
            GroupMethod::Dense(dimensions) => {
                kernel.emit("var slot = 0u;");

                for (i, (&id, dim)) in self.keys.iter().zip(dimensions).enumerate() {
                    let source = kernel.source_row;
                    let value = compiler.context.load_word(&mut kernel, id, source)?;
                    let base = kernel.parameter(dim.base as u32);

                    if i == 0 {
                        kernel.emit(format_args!("slot = {value} - {base};"));
                    } else {
                        let radix = kernel.parameter(dim.radix as u32);
                        kernel.emit(format_args!("slot = slot * {radix} + ({value} - {base});"));
                    }
                }

                kernel.emit(format_args!("let start = slot * {stride}u;"));
            }
            GroupMethod::Hash => self.probe(compiler, &mut kernel, &table)?,
            GroupMethod::Sort(_) => {
                let source = kernel.source_row;

                kernel.emit(format_args!(
                    "atomicStore(&{table}[bucket], {source} + 1u);
                    let start = bucket + 1u;"
                ));
            }
        }

        kernel.emit(format_args!("atomicAdd(&{table}[start], 1u);"));

        for reduction in &self.layout.reductions {
            reduction.update_bucket(compiler, &mut kernel, &table)?;
        }

        compiler.dispatches.push(kernel.finish()?);

        Ok(())
    }

    // publish a single immutable row reference, so competing lanes never wait for a key copy
    fn probe(
        &self,
        compiler: &Compiler<'_>,
        kernel: &mut KernelBuilder,
        table: &str,
    ) -> Result<()> {
        let capacity = match self.active {
            Some(id) => kernel.live_count(RowCount::Computed(id))?,
            None => kernel.parameter(self.schedule.buckets() as u32),
        };
        let stride = self.stride;
        let mut comparisons = Vec::new();

        kernel.emit("var hash = 2166136261u;");

        for (i, &id) in self.keys.iter().enumerate() {
            let value = compiler.context.load_word(kernel, id, kernel.source_row)?;
            let other = compiler.context.load_word(kernel, id, "other")?;

            kernel.emit(format_args!(
                "let key{i} = {value}; hash = (hash ^ key{i}) * 16777619u;"
            ));
            comparisons.push(format!("key{i} == {other}"));
        }

        let source = kernel.source_row;
        let equal = comparisons.join(" && ");

        kernel.emit(format_args!(
            "hash ^= hash >> 16u;
            var slot = hash % {capacity};
            loop {{
                let claim = atomicCompareExchangeWeak(&{table}[slot * {stride}u], 0u, {source} + 1u);
                if claim.exchanged {{ break; }}
                if claim.old_value == 0u {{ continue; }}
                let other = claim.old_value - 1u;
                if {equal} {{ break; }}
                slot = (slot + 1u) % {capacity};
            }}
            let start = slot * {stride}u + 1u;"
        ));

        Ok(())
    }

    fn compact(&self, compiler: &mut Compiler<'_>) -> Result<GroupResult> {
        let mut kernel = KernelBuilder::new(self.schedule.compact)?;
        if let Some(active) = self.active {
            kernel.guard_rows(RowCount::Computed(active))?;
        }
        let groups = compiler.zeroed_scratch(4);
        let table = kernel.bind(self.buffer, Access::Read)?;
        let size = kernel.bind(groups, Access::Atomic)?;
        let header = self.schedule.method.header_words();

        kernel.emit(format_args!(
            "let bucket = row * {}u;
            let start = bucket + {header}u;
            let count = {table}[start];
            if count == 0u {{ continue; }}
            let dst = atomicAdd(&{size}[0], 1u);",
            self.stride
        ));

        let capacity = self.schedule.output_capacity();
        let mut keys = Vec::new();

        for &id in &self.schedule.projected {
            let value = match &self.schedule.method {
                GroupMethod::Dense(dimensions) => {
                    let i = self
                        .keys
                        .iter()
                        .position(|&key| key == id)
                        .context("missing dense dimension")?;

                    let divisor: usize = dimensions[i + 1..].iter().map(|dim| dim.radix).product();
                    let mut digit = "row".to_string();

                    if divisor > 1 {
                        digit = format!("({digit} / {})", kernel.parameter(divisor as u32));
                    }

                    if i > 0 {
                        digit = format!(
                            "({digit} % {})",
                            kernel.parameter(dimensions[i].radix as u32)
                        );
                    }

                    let base = kernel.parameter(dimensions[i].base as u32);

                    format!("{digit} + {base}")
                }
                _ => compiler.context.load_word(
                    &mut kernel,
                    id,
                    &format!("({table}[bucket] - 1u)"),
                )?,
            };

            let values = compiler.scratch(capacity as u64 * 4);
            let out = kernel.bind(values, Access::ReadWrite)?;

            kernel.emit(format_args!("{out}[dst] = {value};"));

            let mut column = compiler.input_column(id)?;

            column.value.layout = BufferLayout::Words { values, bits: 32 };
            keys.push(AggregateKey { id, column });
        }

        let mut states = Vec::new();

        if self.schedule.output != GroupOutput::Keys {
            let values = compiler.scratch(self.layout.bytes(capacity));
            let out = kernel.bind(values, Access::ReadWrite)?;

            kernel.emit(format_args!(
                "let record = dst * {}u;
                {out}[record] = count;",
                self.layout.width
            ));

            for r in &self.layout.reductions {
                let i = r.offset;
                let mask = r.order_mask();

                kernel.emit(format_args!(
                    "{out}[record + {i}u] = {table}[start + {i}u] ^ {mask}u;"
                ));

                if r.op.is_sum() {
                    let hi = i + 1;

                    kernel.emit(format_args!(
                        "{out}[record + {hi}u] = {table}[start + {hi}u];"
                    ));
                }
            }

            states = self.layout.bind(values);
        }

        compiler.dispatches.push(kernel.finish()?);

        Ok(GroupResult {
            keys,
            states,
            row_count: RowCount::Computed(groups),
        })
    }
}

impl Reduction {
    // map signed order to unsigned and reverse minima so zero is always the identity
    fn order_mask(&self) -> u32 {
        if self.op.is_sum() {
            return 0;
        }

        let sign = if self.signed { 1 << 31 } else { 0 };

        if matches!(self.op, Accumulator::Min(..)) {
            !sign
        } else {
            sign
        }
    }

    fn update_bucket(
        &self,
        compiler: &Compiler<'_>,
        kernel: &mut KernelBuilder,
        table: &str,
    ) -> Result<()> {
        let i = self.offset;
        let (value, high) = self.input_words(compiler, kernel)?;

        if self.op.is_count() {
            kernel.emit(format_args!("atomicAdd(&{table}[start + {i}u], {value});"));
        } else if self.op.is_sum() {
            // each atomic add observes its own predecessor, so each carry is counted once
            let hi = i + 1;

            kernel.emit(format_args!(
                "let old{i} = atomicAdd(&{table}[start + {i}u], {value});
                    let carry{i} = select(0u, 1u, old{i} + {value} < old{i});
                    atomicAdd(&{table}[start + {hi}u], {high} + carry{i});"
            ));
        } else {
            let mask = self.order_mask();

            kernel.emit(format_args!(
                "atomicMax(&{table}[start + {i}u], {value} ^ {mask}u);"
            ));
        }
        Ok(())
    }
}
