//! A sorted probe key gives a single contiguous range per unique build key.
//! Index the immutable ranges once and reduce each matched range in one lane.
use super::{AccumulatorLayout, emit_expressions, finalize};
use crate::compiler::{
    AggregateKey, BufferLayout, OutputColumn, Relation, RowCount,
    compile::{Compiler, PipelineContext},
    expr,
    kernel::{Access, KernelBuilder},
    range,
};
use crate::query::physical::{
    Accumulator, AggregatePlan, AggregateSchedule, GroupExecution, GroupOutput, JoinPlan,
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
    let layout = AccumulatorLayout::new(plan);
    let (mut kernel, range::Run { end, current, key }) =
        range::lookup(compiler, build, join, group.index, group.reduce)?;
    let context = PipelineContext {
        input: build,
        build: None,
        definitions: compiler.context.definitions,
    };
    let width = layout.width;
    kernel.emit(format_args!(
        "        var acc: array<u32, {width}>;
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
