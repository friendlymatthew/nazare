mod argument;
pub(super) use argument::WIDE_PRODUCT;
mod group;
mod ordered;
mod sort;
pub(super) use ordered::ordered_join;

use anyhow::{Context, Result, ensure};

use super::{
    AggregateState, BufferId, BufferLayout, ColumnValue, MaterializedColumn, Relation,
    RelationColumn, RowCount, Rows,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{
    Accumulator, AggregateInput, AggregatePlan, AggregateSchedule, FinalizeExpr, Grid,
};

// word zero counts contributing rows and each sum occupies two words
struct AccumulatorLayout {
    width: usize,
    states: Vec<(Accumulator, usize)>,
    reductions: Vec<Reduction>,
}

struct Reduction {
    op: Accumulator,
    signed: bool,
    wide_input: bool,
    offset: usize,
}

impl AccumulatorLayout {
    fn new(plan: &AggregatePlan<'_>) -> Self {
        let mut offset = 0;
        let mut states = Vec::with_capacity(plan.accumulators.as_slice().len());
        let mut reductions = Vec::new();

        for &accumulator in plan.accumulators.as_slice() {
            let ty = accumulator.data_type();
            states.push((accumulator, offset));

            if accumulator != Accumulator::Count {
                reductions.push(Reduction {
                    op: accumulator,
                    signed: ty.is_signed_integer(),
                    wide_input: matches!(accumulator, Accumulator::Sum(id, _) | Accumulator::Max(id, _) if plan.schedule.input().expressions[id.0].data_type().fixed_width_bytes() == Some(8)),
                    offset,
                });
            }

            offset += accumulator.words();
        }

        Self {
            width: offset,
            states,
            reductions,
        }
    }

    fn bytes(&self, records: usize) -> u64 {
        records as u64 * self.width as u64 * 4
    }

    fn bind(&self, values: BufferId) -> Vec<AggregateState> {
        self.states
            .iter()
            .map(|&(op, offset)| AggregateState {
                data_type: op.data_type(),
                layout: BufferLayout::Aggregate {
                    values,
                    offset,
                    stride: self.width,
                    is_count: op.is_count(),
                },
            })
            .collect()
    }
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    plan: &AggregatePlan<'_>,
    capacity: usize,
) -> Result<Relation> {
    let layout = AccumulatorLayout::new(plan);
    let (states, keys, row_count) = match &plan.schedule {
        AggregateSchedule::Metadata { input, values } => {
            validate_input(compiler, input)?;

            let states = layout
                .states
                .iter()
                .zip(values)
                .map(|(&(op, _), &value)| AggregateState {
                    data_type: op.data_type(),
                    layout: BufferLayout::Constant(value),
                })
                .collect();

            (states, Vec::new(), RowCount::Known(1))
        }
        AggregateSchedule::Reduce {
            input,
            rows,
            rows_per_lane,
            partials,
        } => {
            let mut state = pass(
                compiler,
                *rows,
                &layout,
                ReductionInput::Rows(input, *rows_per_lane),
            )?;
            for &grid in partials {
                state = pass(compiler, grid, &layout, ReductionInput::Partials(state))?;
            }

            (layout.bind(state), Vec::new(), RowCount::Known(1))
        }
        AggregateSchedule::Grouped {
            input,
            keys,
            execution,
        } => {
            let result = group::compile(compiler, keys, input, execution, &layout)?;
            (result.states, result.keys, result.row_count)
        }
    };

    finalize(plan, capacity, states, keys, row_count)
}

fn finalize(
    plan: &AggregatePlan<'_>,
    capacity: usize,
    states: Vec<AggregateState>,
    keys: Vec<super::AggregateKey>,
    row_count: RowCount,
) -> Result<Relation> {
    let mut columns = Vec::with_capacity(plan.outputs.len());
    for output in &plan.outputs {
        let value = if capacity == 0 {
            ColumnValue::Stored(MaterializedColumn {
                layout: BufferLayout::Constant(None),
                dictionary: None,
            })
        } else {
            match output.value {
                FinalizeExpr::Key(id) => {
                    let key = keys
                        .iter()
                        .find(|key| key.id == id)
                        .context("missing group key")?;
                    ColumnValue::Stored(key.column.value.clone())
                }
                FinalizeExpr::State(id) => ColumnValue::Stored(MaterializedColumn {
                    layout: states[id.0].layout,
                    dictionary: None,
                }),
                FinalizeExpr::DivideSum {
                    sum,
                    divisor,
                    scale,
                } => ColumnValue::SumRatio {
                    numerator: states[sum.0],
                    denominator: AggregateState {
                        data_type: crate::DataType::integer(crate::IntegerType::U64, scale),
                        layout: BufferLayout::Constant(Some(divisor)),
                    },
                    factor: 1,
                },
                FinalizeExpr::SumRatio {
                    numerator,
                    denominator,
                    factor,
                } => ColumnValue::SumRatio {
                    numerator: states[numerator.0],
                    denominator: states[denominator.0],
                    factor,
                },
                FinalizeExpr::Average { sum, count } => ColumnValue::Average {
                    sum: states[sum.0],
                    count: states[count.0],
                },
            }
        };
        columns.push(RelationColumn {
            id: output.field.id,
            field: output.field.field_ref.clone(),
            value,
        });
    }
    Ok(Relation {
        columns,
        rows: Rows {
            capacity,
            count: row_count,
            indices: None,
            source_count: None,
        },
    })
}

enum ReductionInput<'a> {
    Rows(&'a AggregateInput<'a>, usize),
    Partials(BufferId),
}

fn pass(
    compiler: &mut Compiler<'_>,
    grid: Grid,
    layout: &AccumulatorLayout,
    input: ReductionInput<'_>,
) -> Result<BufferId> {
    let width = layout.width;
    grid.check_shared(compiler.limits, width, "reduction")?;
    let blocks = grid.blocks();
    let bytes = layout.bytes(blocks);

    ensure!(
        bytes <= compiler.limits.max_storage_buffer_bytes,
        "aggregate partials exceed storage buffer limit"
    );

    let output = compiler.scratch(bytes);
    let mut kernel = KernelBuilder::new(grid)?;

    match input {
        ReductionInput::Partials(input) => {
            let src = kernel.bind(input, Access::Read)?;

            kernel.emit(format_args!(
                "
                    if row < params[0] {{
                        for (var i = 0u; i < {width}u; i++) {{
                            state[lane][i] = {src}[row * {width}u + i];
                        }}
                    }} else {{
                        state[lane][0] = 0u;
                    }}"
            ));
        }
        ReductionInput::Rows(input, batch) => {
            load_rows(compiler, &mut kernel, input, layout, batch)?
        }
    }

    reduce(&mut kernel, &layout.reductions, width, output)?;

    let lanes = grid.lanes;
    let globals = format!("var<workgroup> state: array<array<u32, {width}>, {lanes}>;");

    compiler.dispatches.push(kernel.finish_blocks(&globals)?);

    Ok(output)
}

fn validate_input(compiler: &Compiler<'_>, input: &AggregateInput<'_>) -> Result<()> {
    expr::validate(&compiler.context, &input.predicates)?;
    let mut kernel = KernelBuilder::new(Grid { rows: 0, lanes: 1 })?;
    emit_expressions(compiler, &mut kernel, input)
}

fn emit_expressions(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    input: &AggregateInput<'_>,
) -> Result<()> {
    for (id, arg) in input.expressions.iter().enumerate() {
        let word = if arg.data_type().fixed_width_bytes() == Some(8) {
            expr::wide_integer(arg, &compiler.context, kernel)?
        } else {
            expr::lower_word(arg, &compiler.context, kernel)?
        };
        kernel.emit(format_args!("let expr{id} = {word};"));
    }

    Ok(())
}

fn load_rows(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    input: &AggregateInput<'_>,
    layout: &AccumulatorLayout,
    batch: usize,
) -> Result<()> {
    // In a batched pass params[0] counts lanes, so the last tile needs
    // the original row count for its bounds check.
    let count = match compiler.context.input.rows.count {
        RowCount::Known(n) if batch > 1 => kernel.parameter(u32::try_from(n)?),
        count => kernel.live_count(count)?,
    };
    if batch > 1 {
        let lanes = kernel.lanes();
        let width = layout.width;
        let tile = lanes * batch;
        kernel.emit(format_args!(
            "var subtotal: array<u32, {width}>;
            for (var i = 0u; i < {batch}u; i++) {{
                let row = block * {tile}u + lane + i * {lanes}u;
                if row >= {count} {{ break; }}"
        ));
    } else {
        kernel.emit(format_args!("state[lane][0] = 0u; if row < {count} {{"));
    }
    kernel.map_row(compiler.context.input.rows.indices)?;
    if let Some(probe) = &compiler.probe {
        probe.emit(&compiler.context, kernel)?;
        kernel.emit("if hit != 0u {");
    }
    if !input.predicates.is_empty() {
        let filter = expr::condition(&compiler.context, &input.predicates, kernel)?;
        kernel.emit(format_args!("if {filter} {{"));
    }
    kernel.emit(if batch > 1 {
        "subtotal[0]++;"
    } else {
        "state[lane][0] = 1u;"
    });
    emit_expressions(compiler, kernel, input)?;

    for reduction in &layout.reductions {
        let offset = reduction.offset;
        let (low, high) = reduction.input_words(compiler, kernel)?;

        if batch > 1 {
            kernel.emit(format_args!("subtotal[{offset}] += {low};"));
            if reduction.op.words() == 2 {
                kernel.emit(format_args!(
                    "subtotal[{}] += {high} + u32(subtotal[{offset}] < {low});",
                    offset + 1
                ));
            }
        } else {
            kernel.emit(format_args!("state[lane][{offset}] = {low};"));
            if reduction.op.words() == 2 {
                kernel.emit(format_args!("state[lane][{}] = {high};", offset + 1));
            }
        }
    }

    if !input.predicates.is_empty() {
        kernel.emit("}");
    }
    if compiler.probe.is_some() {
        kernel.emit("}");
    }
    kernel.emit("}");
    if batch > 1 {
        kernel.emit("state[lane] = subtotal;");
    }

    Ok(())
}

fn reduce(
    kernel: &mut KernelBuilder,
    reductions: &[Reduction],
    width: usize,
    output: BufferId,
) -> Result<()> {
    let out = kernel.bind(output, Access::ReadWrite)?;

    kernel.emit(format_args!(
        "
        for (var step = {}u; step > 0u; step /= 2u) {{
            workgroupBarrier();
            if lane < step {{
                let other = lane + step;
                if state[other][0] != 0u {{
                    if state[lane][0] == 0u {{
                        state[lane] = state[other];
                    }} else {{
                        state[lane][0] += state[other][0];",
        kernel.lanes() / 2
    ));

    for reduction in reductions {
        let i = reduction.offset;

        if reduction.op.is_count() {
            kernel.emit(format_args!("state[lane][{i}] += state[other][{i}];"));
        } else if reduction.op.is_sum() {
            let hi = i + 1;

            kernel.emit(format_args!(
                "
                        let low{i} = state[lane][{i}] + state[other][{i}];
                        let carry{i} = select(0u, 1u, low{i} < state[lane][{i}]);
                        state[lane][{hi}] += state[other][{hi}] + carry{i};
                        state[lane][{i}] = low{i};"
            ));
        } else if reduction.wide_input {
            let hi = i + 1;
            let ty = if reduction.signed { "i32" } else { "u32" };
            kernel.emit(format_args!("
                if {ty}(state[other][{hi}]) > {ty}(state[lane][{hi}]) ||
                    (state[other][{hi}] == state[lane][{hi}] && state[other][{i}] > state[lane][{i}]) {{
                    state[lane][{i}] = state[other][{i}];
                    state[lane][{hi}] = state[other][{hi}];
                }}"));
        } else {
            let op = if matches!(reduction.op, Accumulator::Min(..)) {
                "min"
            } else {
                "max"
            };

            let ty = if reduction.signed { "i32" } else { "u32" };

            kernel.emit(format_args!("
                        state[lane][{i}] = u32({op}({ty}(state[lane][{i}]), {ty}(state[other][{i}])));"));
        }
    }

    kernel.emit(format_args!(
        "
                    }}
                }}
            }}
        }}
        if lane == 0u {{
            for (var i = 0u; i < {width}u; i++) {{
                {out}[block * {width}u + i] = state[0][i];
            }}
        }}"
    ));

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::physical::REDUCE_BLOCK as BLOCK;
    use crate::{
        DataType, IntegerType, ScalarValue,
        catalog::Catalog,
        compiler::{self, CompiledPlan, snapshot},
        execution::PreparedQuery,
        gpu::GpuContext,
        query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
        storage::{Column, Field, Table},
    };
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn plan(gpu: &GpuContext, values: &[i32], sql: &str) -> Result<CompiledPlan> {
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(gpu, field, values)?;
        catalog.register("numbers", Table::new([column])?)?;

        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);

        compiler::compile(
            &PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?,
            gpu.limits(),
        )
    }

    #[test]
    fn reduction_uses_the_planned_lane_count() -> Result<()> {
        use crate::query::physical::Output;

        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &[1i32; 32])?;
        catalog.register("numbers", Table::new([column])?)?;

        let stmt = Parser::parse_sql(&GenericDialect, "select sum(x) from numbers")?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
        let mut physical = PhysicalPlanner::new(&catalog).plan(&logical)?;
        let Output::Aggregate(plan) = &mut physical.pipelines[0].output else {
            panic!("expected aggregate")
        };

        let AggregateSchedule::Reduce { rows, .. } = &mut plan.schedule else {
            panic!("expected reduction")
        };

        rows.lanes = 64;

        let compiled = compiler::compile(&physical, gpu.limits())?;

        let [dispatch] = compiled.dispatches.as_slice() else {
            panic!("expected one pass")
        };

        compiler::kernel::validate(dispatch);
        assert!(dispatch.source.contains("@workgroup_size(64)"));
        assert!(dispatch.source.contains("state: array<array<u32, 3>, 64>"));
        assert!(dispatch.source.contains("var step = 32u"));

        if let Output::Aggregate(plan) = &mut physical.pipelines[0].output
            && let AggregateSchedule::Reduce { rows_per_lane, .. } = &mut plan.schedule
        {
            *rows_per_lane = 0;
        }
        assert!(physical.validate().is_err());
        Ok(())
    }

    #[test]
    fn large_reductions_batch_only_additive_states() -> Result<()> {
        let gpu = GpuContext::noop();
        let input = vec![1i32; 131_073];
        let sum = plan(&gpu, &input, "select sum(x) from numbers")?;
        assert!(sum.dispatches[0].workgroups < (input.len() / BLOCK) as u32);
        for pass in &sum.dispatches {
            compiler::kernel::validate(pass);
        }
        let mixed = plan(&gpu, &input, "select sum(x), min(x) from numbers")?;
        assert_eq!(
            mixed.dispatches[0].workgroups,
            input.len().div_ceil(BLOCK) as u32
        );
        Ok(())
    }

    #[test]
    fn nullable_count_survives_projection_fusion() -> Result<()> {
        let gpu = GpuContext::noop();
        let sql = "select count(*), count(v) from
            (select m + 1 as v from (select min(x) as m from numbers where x < 0) t) u";
        let compiled = plan(&gpu, &[1, 2], sql)?;
        snapshot::render(&compiled);
        assert_eq!(compiled.dispatches.len(), 2);
        let layouts: Vec<_> = compiled.output.layouts().collect();
        assert!(matches!(
            layouts.as_slice(),
            [
                BufferLayout::Aggregate {
                    is_count: true,
                    offset: 0,
                    ..
                },
                BufferLayout::Aggregate {
                    is_count: true,
                    offset: 1,
                    ..
                },
            ]
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn counts_over_empty_aggregate_constants() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let compiled = plan(
            &gpu,
            &[],
            "select count(*), count(m), count(a), count(n) from
            (select min(x) as m, avg(x) as a, count(*) as n from numbers) t",
        )?;
        let mut query = PreparedQuery::new(&gpu, compiled)?;
        assert_eq!(
            query.execute()?.rows,
            [[1u64, 0, 0, 1].map(ScalarValue::from)]
        );
        Ok(())
    }

    #[test]
    fn count_uses_metadata_and_filtered_aggregates_share_a_reduction() -> Result<()> {
        let gpu = GpuContext::noop();
        let input = [2; BLOCK + 1];

        let count = plan(&gpu, &input, "select count(*) as n from numbers")?;
        assert!(count.dispatches.is_empty() && count.resources.is_empty());

        let n = &count.output.columns[0];
        assert_eq!(n.field.name, "n");
        assert_eq!(
            n.value.stored().unwrap().layout,
            BufferLayout::Constant(Some(129))
        );

        let fused = plan(
            &gpu,
            &input,
            "select count(*), sum(x * 2), min(x), max(x) from numbers where x > 1",
        )?;

        let (summary, _) = snapshot::render(&fused);

        insta::assert_snapshot!(summary, @"
        b0: input 516 bytes
        b1: scratch 40 bytes Uninitialized
        b2: scratch 20 bytes Uninitialized

        dispatches: 2
        0: shader 0 groups=2 bindings=[b0, b1] params=[129, 1, 2]
        1: shader 1 groups=1 bindings=[b1, b2] params=[2]

        rows: Known(1)
        count(*) Integer { kind: U64, scale: 0 }: Aggregate { values: BufferId(2), offset: 0, stride: 5, is_count: true }
        sum(x * 2) Integer { kind: I64, scale: 0 }: Aggregate { values: BufferId(2), offset: 1, stride: 5, is_count: false }
        min(x) Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 3, stride: 5, is_count: false }
        max(x) Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 4, stride: 5, is_count: false }
        ");

        Ok(())
    }

    #[test]
    fn distinct_reductions_share_a_local_expression() -> Result<()> {
        let gpu = GpuContext::noop();
        let compiled = plan(
            &gpu,
            &[2; BLOCK + 1],
            "select sum(x * 2), max(x * 2) from numbers where x > 1",
        )?;

        // only the input and the two partial reduction buffers are needed
        assert_eq!(compiled.resources.len(), 3);

        let [first, merge] = compiled.dispatches.as_slice() else {
            panic!("expected one input pass and one merge");
        };

        assert_eq!(first.parameters, [129, 1, 2]);
        assert!(!merge.source.contains("expr0"));

        let (_, wgsl) = snapshot::render(&compiled);

        let locals = wgsl
            .lines()
            .map(str::trim)
            .filter(|line| line.contains("expr0"))
            .collect::<Vec<_>>()
            .join("\n");

        insta::assert_snapshot!(locals, @"
        let expr0 = bitcast<u32>((i32(buf0[row]) * i32(params[2])));
        state[lane][1] = expr0;
        state[lane][2] = select(0u, 0xffffffffu, expr0 >= 0x80000000u);
        state[lane][3] = expr0;
        ");

        Ok(())
    }

    #[test]
    fn repeated_functions_share_state_across_aliases() -> Result<()> {
        let gpu = GpuContext::noop();
        let compiled = plan(
            &gpu,
            &[1, 2],
            "select sum(x + 1) as a, min(x), sum(x + 1) as b, max(x), sum(x) from numbers",
        )?;

        let outputs = &compiled.output.columns;
        assert_eq!(outputs[0].field.name, "a");
        assert_eq!(outputs[2].field.name, "b");
        assert_eq!(compiled.output.layouts().count(), 4);
        for (out, expected) in outputs.iter().zip([1, 3, 1, 4, 5]) {
            let state = out.value.stored().unwrap();
            let BufferLayout::Aggregate { offset, .. } = state.layout else {
                panic!("expected aggregate state")
            };

            assert_eq!(offset, expected);
        }

        Ok(())
    }

    #[test]
    fn average_reuses_the_same_reduction_and_buffers() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &[3i32; BLOCK + 1])?;
        catalog.register("numbers", Table::new([column])?)?;

        let compile = |outputs: &str| -> Result<CompiledPlan> {
            let sql = format!("select {outputs} from numbers where x > 1");
            let stmt = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
            let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(gpu.limits())
                .plan(&logical)?;

            compiler::compile(&physical, gpu.limits())
        };

        let baseline = compile("sum(x * 2), count(*)")?;
        assert_eq!(baseline.dispatches.len(), 2);

        for outputs in [
            "avg(x * 2)",
            "sum(x * 2), avg(x * 2), count(x)",
            "avg(x * 2), count(*), avg(x * 2), sum(x * 2)",
        ] {
            let compiled = compile(outputs)?;
            assert_eq!(compiled.dispatches, baseline.dispatches);
            assert_eq!(compiled.resources, baseline.resources);
        }

        Ok(())
    }

    #[test]
    fn dense_count_compacts_only_occupied_buckets() -> Result<()> {
        let gpu = GpuContext::noop();
        let sql = "select x, count(*) as n, count(*) as again from numbers where x <> 0 group by x";
        let compiled = plan(&gpu, &[-2, 0, 1, 1], sql)?;
        let (summary, wgsl) = snapshot::render(&compiled);

        insta::assert_snapshot!(summary, @"
        b0: input 16 bytes
        b1: scratch 16 bytes Zeroed
        b2: scratch 4 bytes Zeroed
        b3: scratch 16 bytes Uninitialized
        b4: scratch 16 bytes Uninitialized

        dispatches: 2
        0: shader 0 groups=1 bindings=[b0, b1] params=[4, 0, 4294967294]
        1: shader 1 groups=1 bindings=[b1, b2, b3, b4] params=[4, 4294967294]

        rows: Computed(BufferId(2))
        x Integer { kind: I32, scale: 0 }: Words { values: BufferId(3), bits: 32 }
        n Integer { kind: U64, scale: 0 }: Aggregate { values: BufferId(4), offset: 0, stride: 1, is_count: true }
        again Integer { kind: U64, scale: 0 }: Aggregate { values: BufferId(4), offset: 0, stride: 1, is_count: true }
        ");
        insta::assert_snapshot!(wgsl, @"
        // shader 0
        @group(0) @binding(0) var<storage, read> buf0: array<u32>;
        @group(0) @binding(1) var<storage, read_write> buf1: array<atomic<u32>>;
        @group(0) @binding(2) var<storage, read> params: array<u32>;

        @compute @workgroup_size(256)
        fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
            let stride = groups.x * 256u;
            var row = gid.x;
            loop {
                if row >= params[0] { break; }
                if !((i32(buf0[row]) != i32(params[1]))) { continue; }
        var slot = 0u;
        slot = buf0[row] - params[2];
        let start = slot * 1u;
        atomicAdd(&buf1[start], 1u);

                continuing {
                    row += stride;
                    break if row < stride;
                }
            }
        }

        // shader 1
        @group(0) @binding(0) var<storage, read> buf0: array<u32>;
        @group(0) @binding(1) var<storage, read_write> buf1: array<atomic<u32>>;
        @group(0) @binding(2) var<storage, read_write> buf2: array<u32>;
        @group(0) @binding(3) var<storage, read_write> buf3: array<u32>;
        @group(0) @binding(4) var<storage, read> params: array<u32>;

        @compute @workgroup_size(256)
        fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) groups: vec3u) {
            let stride = groups.x * 256u;
            var row = gid.x;
            loop {
                if row >= params[0] { break; }
                let bucket = row * 1u;
                    let start = bucket + 0u;
                    let count = buf0[start];
                    if count == 0u { continue; }
                    let dst = atomicAdd(&buf1[0], 1u);
        buf2[dst] = row + params[1];
        let record = dst * 1u;
                        buf3[record] = count;

                continuing {
                    row += stride;
                    break if row < stride;
                }
            }
        }
        ");

        let empty = plan(&gpu, &[], sql)?;
        assert!(empty.dispatches.is_empty());
        assert_eq!(empty.output.row_count(), RowCount::Known(0));
        snapshot::render(&plan(
            &gpu,
            &[1],
            "select x, sum(x) from numbers group by x",
        )?);

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn dense_count_resets_buckets_and_group_count_between_runs() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut input = vec![-300; 1025];

        input.extend([0, 1, 1]);

        let sql = "select x, count(*) from numbers where x <> 0 group by x";
        let mut query = PreparedQuery::new(&gpu, plan(&gpu, &input, sql)?)?;

        for _ in 0..2 {
            let rows = query.execute()?.rows;

            assert_eq!(rows.len(), 2);
            assert!(rows.contains(&vec![
                ScalarValue::from(-300i32),
                ScalarValue::from(1025u64)
            ]));
            assert!(rows.contains(&vec![ScalarValue::from(1i32), ScalarValue::from(2u64)]));
        }

        for values in [&[][..], &[0, 0]] {
            let compiled = plan(&gpu, values, sql)?;

            assert!(
                PreparedQuery::new(&gpu, compiled)?
                    .execute()?
                    .rows
                    .is_empty()
            );
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn dense_count_preserves_high_unsigned_keys() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::U32, 0),
        };

        let input = [u32::MAX, u32::MAX - 8, u32::MAX];
        let column = Column::upload_fixed(&gpu, field, &input)?;
        catalog.register("numbers", Table::new([column])?)?;

        let mut query = crate::execution::prepare(
            &gpu,
            &catalog,
            "select x, count(*) from numbers group by x",
        )?;

        let rows = query.execute()?.rows;
        assert_eq!(rows.len(), 2);
        assert!(rows.contains(&vec![ScalarValue::from(u32::MAX), ScalarValue::from(2u64)]));
        assert!(rows.contains(&vec![
            ScalarValue::from(u32::MAX - 8),
            ScalarValue::from(1u64)
        ]));

        Ok(())
    }

    #[test]
    fn unsupported_aggregate_forms_fail_during_binding() -> Result<()> {
        let gpu = GpuContext::noop();

        for sql in [
            "select x, sum(x) from numbers",
            "select count(distinct x) from numbers",
            "select sum(*) from numbers",
            "select avg(*) from numbers",
            "select avg(distinct x) from numbers",
            "select avg(x > 0) from numbers",
            "select sum(max(x)) from numbers",
            "select min(x) over () from numbers",
            "select count(missing) from numbers",
        ] {
            assert!(plan(&gpu, &[1], sql).is_err(), "{sql}");
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn batched_reduction_masks_the_tail_and_preserves_signed_carries() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut input = vec![i32::MIN; 131_073];
        input[0] = 0;
        *input.last_mut().unwrap() = i32::MAX;
        let compiled = plan(
            &gpu,
            &input,
            "select count(*), sum(x), avg(x) from numbers where x <> 0",
        )?;
        assert!(compiled.dispatches[0].workgroups < (input.len() / BLOCK) as u32);
        let total = input.iter().map(|&x| i64::from(x)).sum::<i64>();
        let count = (input.len() - 1) as u64;
        let mut query = PreparedQuery::new(&gpu, compiled)?;
        for _ in 0..2 {
            assert_eq!(
                query.execute()?.rows,
                [[
                    ScalarValue::from(count),
                    ScalarValue::from(total),
                    ScalarValue::F64(total as f64 / count as f64)
                ]]
            );
        }
        let empty = plan(
            &gpu,
            &input,
            "select count(*), sum(x) from numbers where x = 42",
        )?;
        let result = PreparedQuery::new(&gpu, empty)?.execute()?;
        assert_eq!(result.rows[0][0], ScalarValue::from(0u64));
        assert!(result.rows[0][1].is_null());
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn reductions_preserve_signed_carries_across_passes() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut input = vec![i32::MIN; BLOCK * BLOCK + 1];

        input[0] = i32::MAX;

        let compiled = plan(
            &gpu,
            &input,
            "select sum(x), min(x), max(x), count(*), avg(x) from numbers",
        )?;

        assert_eq!(compiled.dispatches.len(), 3);

        let mut query = PreparedQuery::new(&gpu, compiled)?;
        let total = input.iter().map(|&n| i64::from(n)).sum::<i64>();

        for _ in 0..2 {
            assert_eq!(
                query.execute()?.rows,
                [[
                    ScalarValue::from(total),
                    ScalarValue::from(i32::MIN),
                    ScalarValue::from(i32::MAX),
                    ScalarValue::from(input.len() as u64),
                    ScalarValue::F64(total as f64 / input.len() as f64)
                ]]
            );
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn unsigned_reductions_skip_empty_blocks() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let mut input = vec![0u32; BLOCK * 3 + 1];

        input[BLOCK] = u32::MAX;
        input[BLOCK * 3] = 2;

        let field = Field {
            name: "x".into(),
            data_type: DataType::integer(IntegerType::U32, 0),
        };

        let column = Column::upload_fixed(&gpu, field, &input)?;
        catalog.register("numbers", Table::new([column])?)?;

        let mut query = crate::execution::prepare(
            &gpu,
            &catalog,
            "select sum(x), min(x), max(x), count(x), avg(x) from numbers where x > 0",
        )?;

        assert_eq!(
            query.execute()?.rows,
            [[
                ScalarValue::from(u64::from(u32::MAX) + 2),
                ScalarValue::from(2u32),
                ScalarValue::from(u32::MAX),
                ScalarValue::from(2u64),
                ScalarValue::F64(2147483648.5)
            ]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn average_preserves_the_scale_of_signed_inputs() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let price = Field {
            name: "price".into(),
            data_type: DataType::integer(IntegerType::I32, 2),
        };

        let column = Column::upload_fixed(&gpu, price, &[-350i32, 125])?;
        catalog.register("items", Table::new([column])?)?;

        let mut query =
            crate::execution::prepare(&gpu, &catalog, "select avg(price), sum(price) from items")?;
        let result = query.execute()?;

        assert_eq!(result.fields[0].data_type, DataType::Float64);
        assert_eq!(
            result.rows,
            [[
                ScalarValue::F64(-1.125),
                ScalarValue::I64 {
                    units: -225,
                    scale: 2
                }
            ]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn empty_table_needs_no_reduction() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let compiled = plan(
            &gpu,
            &[],
            "select count(*), sum(x), min(x), max(x), avg(x) from numbers",
        )?;

        assert!(compiled.dispatches.is_empty());

        let result = PreparedQuery::new(&gpu, compiled)?.execute()?;
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0][0], ScalarValue::from(0u64));
        assert!(result.rows[0][1..].iter().all(ScalarValue::is_null));

        Ok(())
    }
}
