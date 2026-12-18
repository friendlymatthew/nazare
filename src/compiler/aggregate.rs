use std::fmt::Write;

use anyhow::{Context, Result, ensure};

use super::{
    AggregateOutput, AggregateState, BufferId, BufferLayout, OutputLayout, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
};
use crate::{
    DataType, IntegerType,
    query::{
        expr::Expr,
        physical::{
            Accumulator, AggregateInput, AggregatePlan, AggregateSchedule, ExprId, Grid,
            ReductionOp,
        },
    },
};

// word zero counts contributing rows and each sum occupies two words
struct AccumulatorLayout {
    width: usize,
    states: Vec<(DataType, usize)>,
    reductions: Vec<Reduction>,
}

struct Reduction {
    op: ReductionOp,
    argument: ExprId,
    signed: bool,
    offset: usize,
}

impl AccumulatorLayout {
    fn new(plan: &AggregatePlan<'_>) -> Result<Self> {
        let mut width = 1;
        let mut states = Vec::with_capacity(plan.accumulators.len());
        let mut reductions = Vec::new();

        for &accumulator in &plan.accumulators {
            match accumulator {
                Accumulator::Count => states.push((DataType::integer(IntegerType::U64, 0), 0)),
                Accumulator::Reduce(op, argument) => {
                    let expr = plan
                        .schedule
                        .input()
                        .expressions
                        .get(argument.0)
                        .context("unknown aggregate expression")?;
                    let ty = match op {
                        ReductionOp::Sum => expr
                            .data_type()
                            .sum_type()
                            .context("invalid sum argument")?,
                        ReductionOp::Min | ReductionOp::Max => expr.data_type(),
                    };
                    states.push((ty, width));
                    reductions.push(Reduction {
                        op,
                        argument,
                        signed: signed(expr),
                        offset: width,
                    });
                    width += accumulator.words();
                }
            }
        }

        Ok(Self {
            width,
            states,
            reductions,
        })
    }
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    plan: &AggregatePlan<'_>,
) -> Result<OutputLayout> {
    let layout = AccumulatorLayout::new(plan)?;
    let states = match &plan.schedule {
        AggregateSchedule::Metadata { input, values } => {
            expr::validate(compiler, &input.predicates)?;
            expr::validate(compiler, &input.expressions)?;
            layout
                .states
                .iter()
                .zip(values)
                .map(|(&(data_type, _), &value)| AggregateState {
                    data_type,
                    layout: BufferLayout::Constant(value),
                })
                .collect()
        }
        AggregateSchedule::Reduce {
            input,
            rows,
            partials,
        } => {
            let mut state = pass(compiler, *rows, &layout, ReductionInput::Rows(input))?;
            for &grid in partials {
                state = pass(compiler, grid, &layout, ReductionInput::Partials(state))?;
            }
            layout
                .states
                .iter()
                .map(|&(data_type, offset)| AggregateState {
                    data_type,
                    layout: BufferLayout::Aggregate {
                        values: state,
                        offset,
                        stride: layout.width,
                    },
                })
                .collect()
        }
        AggregateSchedule::Grouped { .. } => {
            anyhow::bail!("grouped aggregation execution is not supported yet")
        }
    };

    let outputs = plan
        .outputs
        .iter()
        .map(|output| AggregateOutput {
            field: output.field.field_ref.clone(),
            value: output.value,
        })
        .collect();

    Ok(OutputLayout::Aggregate {
        states,
        outputs,
        row_count: RowCount::Known(1),
    })
}

enum ReductionInput<'a> {
    Rows(&'a AggregateInput<'a>),
    Partials(BufferId),
}

fn pass(
    compiler: &mut Compiler<'_>,
    grid: Grid,
    layout: &AccumulatorLayout,
    input: ReductionInput<'_>,
) -> Result<BufferId> {
    let width = layout.width;
    ensure!(
        grid.lanes * width * 4 + 4 <= compiler.limits.max_workgroup_storage_bytes,
        "too many aggregate values for workgroup memory"
    );
    ensure!(
        grid.lanes.is_power_of_two(),
        "reduction requires a power-of-two workgroup size"
    );
    let blocks = grid.blocks();
    let bytes = (blocks * width * 4) as u64;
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
        ReductionInput::Rows(input) => load_rows(compiler, &mut kernel, input, layout)?,
    }

    reduce(&mut kernel, &layout.reductions, width, output)?;
    let lanes = grid.lanes;
    let globals = format!("var<workgroup> state: array<array<u32, {width}>, {lanes}>;");
    compiler.dispatches.push(kernel.finish_blocks(&globals)?);
    Ok(output)
}

fn load_rows(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    input: &AggregateInput<'_>,
    layout: &AccumulatorLayout,
) -> Result<()> {
    let mut condition = String::from("row < params[0]");

    for predicate in &input.predicates {
        write!(
            condition,
            " && ({})",
            expr::lower(predicate, compiler, kernel)?
        )
        .unwrap();
    }

    kernel.emit(format_args!(
        "state[lane][0] = 0u;
        if {condition} {{
            state[lane][0] = 1u;"
    ));

    for (id, arg) in input.expressions.iter().enumerate() {
        let value = expr::lower(arg, compiler, kernel)?;
        let word = expr::encode_word(&value, arg.data_type())?;
        kernel.emit(format_args!("let expr{id} = {word};"));
    }

    for reduction in &layout.reductions {
        let offset = reduction.offset;
        let id = reduction.argument.0;
        kernel.emit(format_args!("state[lane][{offset}] = expr{id};"));

        if reduction.op == ReductionOp::Sum {
            let high = sum_high_word(reduction.signed, &format!("expr{id}"));
            kernel.emit(format_args!("state[lane][{}] = {high};", offset + 1));
        }
    }

    kernel.emit("}");

    Ok(())
}

// sign extend each input before adding the carry from the low word
fn sum_high_word(signed: bool, low: &str) -> String {
    if signed {
        format!("select(0u, 0xffffffffu, {low} >= 0x80000000u)")
    } else {
        "0u".into()
    }
}

fn signed(arg: &Expr) -> bool {
    matches!(
        arg.data_type(),
        DataType::Integer {
            kind: IntegerType::I32,
            ..
        }
    )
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
        match reduction.op {
            ReductionOp::Sum => {
                let hi = i + 1;

                kernel.emit(format_args!(
                    "
                        let low{i} = state[lane][{i}] + state[other][{i}];
                        let carry{i} = select(0u, 1u, low{i} < state[lane][{i}]);
                        state[lane][{hi}] += state[other][{hi}] + carry{i};
                        state[lane][{i}] = low{i};"
                ));
            }
            ReductionOp::Min | ReductionOp::Max => {
                let op = if reduction.op == ReductionOp::Min {
                    "min"
                } else {
                    "max"
                };
                let ty = if reduction.signed { "i32" } else { "u32" };

                kernel.emit(format_args!("
                        state[lane][{i}] = u32({op}({ty}(state[lane][{i}]), {ty}(state[other][{i}])));"));
            }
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
        ScalarValue,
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
        Ok(())
    }

    #[test]
    fn count_uses_metadata_and_filtered_aggregates_share_a_reduction() -> Result<()> {
        let gpu = GpuContext::noop();
        let input = [2; BLOCK + 1];

        let count = plan(&gpu, &input, "select count(*) as n from numbers")?;
        assert!(count.dispatches.is_empty() && count.resources.is_empty());
        let OutputLayout::Aggregate {
            states, outputs, ..
        } = &count.output
        else {
            panic!("expected aggregate")
        };
        assert_eq!(outputs[0].field.name, "n");
        assert_eq!(states[0].layout, BufferLayout::Constant(Some(129)));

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
        @0 Integer { kind: U64, scale: 0 }: Aggregate { values: BufferId(2), offset: 0, stride: 5 }
        @1 Integer { kind: I64, scale: 0 }: Aggregate { values: BufferId(2), offset: 1, stride: 5 }
        @2 Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 3, stride: 5 }
        @3 Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 4, stride: 5 }
        count(*) Integer { kind: U64, scale: 0 }: State(AccumulatorId(0))
        sum(x * 2) Integer { kind: I64, scale: 0 }: State(AccumulatorId(1))
        min(x) Integer { kind: I32, scale: 0 }: State(AccumulatorId(2))
        max(x) Integer { kind: I32, scale: 0 }: State(AccumulatorId(3))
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

        let OutputLayout::Aggregate {
            states, outputs, ..
        } = &compiled.output
        else {
            panic!("expected aggregate")
        };
        assert_eq!(outputs[0].field.name, "a");
        assert_eq!(outputs[2].field.name, "b");
        assert_eq!(outputs[0].value, outputs[2].value);
        assert_eq!(states.len(), 5);
        for (state, expected) in states.iter().zip([0, 1, 3, 4, 5]) {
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
