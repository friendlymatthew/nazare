//! A sorted probe key gives a single contiguous range per unique build key.
//! Index the immutable ranges once and reduce each matched range in one lane.
use super::{AccumulatorLayout, emit_expressions, finalize};
use crate::compiler::{
    AggregateKey, BufferId, BufferLayout, OutputColumn, Relation, Resource, RowCount,
    compile::{Compiler, PipelineContext},
    expr, join,
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{
    Accumulator, AggregatePlan, AggregateSchedule, Grid, GroupExecution, GroupOutput, JoinPlan,
};
use anyhow::{Result, ensure};

pub(in crate::compiler) fn ordered_join(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    join: &JoinPlan<'_>,
    plan: &AggregatePlan<'_>,
) -> Result<Relation> {
    let AggregateSchedule::Grouped {
        input,
        execution: GroupExecution::OrderedJoin(group),
        ..
    } = &plan.schedule
    else {
        anyhow::bail!("missing ordered join schedule")
    };
    let probe = compiler.context.input;
    let capacity = group.capacity;
    ensure!(
        join.lookup.buckets as u64 * 4 <= compiler.limits.max_storage_buffer_bytes,
        "join index exceeds buffer limit"
    );
    let BufferLayout::Words { values, .. } = compiler.context.column(join.probe_key)?.layout else {
        anyhow::bail!("expected stored range key")
    };
    ensure!(
        matches!(compiler.resources[values.0], Resource::Existing(_)),
        "range index requires immutable input"
    );
    let layout = AccumulatorLayout::new(plan);
    let index = range_index(compiler, join, group.index)?;
    let mut kernel = KernelBuilder::new(group.reduce)?;
    kernel.guard_rows(build.rows.count)?;
    let context = PipelineContext {
        input: build,
        build: None,
        definitions: compiler.context.definitions,
    };
    if !join.build_predicates.is_empty() {
        let keep = expr::condition(&context, &join.build_predicates, &mut kernel)?;
        kernel.emit(format_args!("if !({keep}) {{ continue; }}"));
    }
    let slot = join::key(&mut kernel, build, join.build_key, join.lookup, false)?;
    let directory = kernel.bind(index, Access::Read)?;
    let key = context.load_word(&mut kernel, join.build_key, "row")?;
    let current = compiler
        .context
        .load_word(&mut kernel, join.probe_key, "fact")?;
    let end = kernel.parameter(u32::try_from(probe.rows.capacity)?);
    let width = layout.width;
    kernel.emit(format_args!(
        "let entry = {directory}[{slot}];
        if entry == 0u {{ continue; }}
        var acc: array<u32, {width}>;
        for (var fact = entry - 1u; fact < {end}; fact++) {{
            if {current} != {key} {{ break; }}"
    ));
    kernel.source_row = "fact";
    for predicates in [&join.probe_predicates, &input.predicates] {
        if !predicates.is_empty() {
            let keep = expr::condition(&compiler.context, predicates, &mut kernel)?;
            kernel.emit(format_args!("if !({keep}) {{ continue; }}"));
        }
    }
    emit_expressions(compiler, &mut kernel, input)?;
    accumulate(compiler, &mut kernel, &layout)?;
    let groups = compiler.zeroed_scratch(4);
    let count = kernel.bind(groups, Access::Atomic)?;
    kernel.emit(format_args!(
        "    acc[0]++;
        }}
        if acc[0] == 0u {{ continue; }}
        let dst = atomicAdd(&{count}[0], 1u);"
    ));
    let mut projected = Vec::new();
    for &id in &group.projected {
        let source = if id == join.probe_key {
            join.build_key
        } else {
            id
        };
        let word = context.load_word(&mut kernel, source, "row")?;
        let values = compiler.scratch(capacity as u64 * 4);
        let out = kernel.bind(values, Access::ReadWrite)?;
        kernel.emit(format_args!("{out}[dst] = {word};"));
        let column = if id == join.probe_key {
            probe.column(id)?
        } else {
            build.column(id)?
        };
        let mut value = context.column(source)?.clone();
        value.layout = BufferLayout::Words { values, bits: 32 };
        projected.push(AggregateKey {
            id,
            column: OutputColumn {
                field: column.field.clone(),
                value,
            },
        });
    }
    let states = if group.output == GroupOutput::Keys {
        Vec::new()
    } else {
        let values = compiler.scratch(layout.bytes(capacity));
        let out = kernel.bind(values, Access::ReadWrite)?;
        kernel.emit(format_args!(
            "for (var i = 0u; i < {width}u; i++) {{ {out}[dst * {width}u + i] = acc[i]; }}"
        ));
        layout.bind(values)
    };
    let dispatch = kernel.finish()?;
    ensure!(
        dispatch.bindings.len() < group.bindings,
        "ordered join exceeded planned bindings"
    );
    compiler.dispatches.push(dispatch);
    finalize(
        plan,
        capacity,
        states,
        projected,
        RowCount::Computed(groups),
    )
}

// Each lane owns its accumulator. Word zero is incremented after the
// updates so min/max can initialize from the first surviving row.
fn accumulate(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    layout: &AccumulatorLayout,
) -> Result<()> {
    for reduction in &layout.reductions {
        let i = reduction.offset;
        let (lo, hi) = reduction.input_words(compiler, kernel)?;
        if reduction.op.is_sum() {
            let j = i + 1;
            kernel.emit(format_args!(
                "{{ let old = acc[{i}]; acc[{i}] += {lo};
                    acc[{j}] += {hi} + u32(acc[{i}] < old); }}"
            ));
        } else {
            let op = if matches!(reduction.op, Accumulator::Min(..)) {
                "min"
            } else {
                "max"
            };
            let ty = if reduction.signed { "i32" } else { "u32" };
            kernel.emit(format_args!(
                "acc[{i}] = select(u32({op}({ty}(acc[{i}]), {ty}({lo}))), {lo}, acc[0] == 0u);"
            ));
        }
    }
    Ok(())
}

fn range_index(compiler: &mut Compiler<'_>, join: &JoinPlan<'_>, grid: Grid) -> Result<BufferId> {
    let probe = compiler.context.input;
    let mut kernel = KernelBuilder::new(grid)?;
    let current = compiler
        .context
        .load_word(&mut kernel, join.probe_key, "row")?;
    let prior = compiler
        .context
        .load_word(&mut kernel, join.probe_key, "(row - 1u)")?;
    kernel.emit(format_args!(
        "if row > 0u && {current} == {prior} {{ continue; }}"
    ));
    let slot = join::key(&mut kernel, probe, join.probe_key, join.lookup, true)?;
    let n = kernel.parameter(u32::try_from(join.lookup.buckets)?);
    let index = BufferId(compiler.resources.len());
    let out = kernel.bind(index, Access::ReadWrite)?;
    kernel.emit(format_args!(
        "let slot = {slot};
        if slot < {n} {{ {out}[slot] = row + 1u; }}"
    ));
    compiler.resources.push(Resource::Index {
        byte_len: join.lookup.buckets as u64 * 4,
        build: kernel.finish()?,
    });
    Ok(index)
}
