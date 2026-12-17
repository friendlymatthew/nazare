use std::fmt::Write;

use anyhow::{Result, ensure};

use super::{
    BufferId, BufferLayout, MaterializedColumn, OutputColumn, OutputLayout, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
};
use crate::{
    DataType, IntegerType,
    query::{
        expr::Expr,
        logical::{AggregateFunction, AggregateOutput, AggregateValue},
        physical::AggregateStrategy,
    },
};

const BLOCK: usize = 128;

// word zero counts contributing rows even when count is omitted from select
pub(super) struct AccumulatorPlan<'a> {
    pub width: usize,
    pub reductions: Vec<Reduction<'a>>,
    pub outputs: Vec<Source>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    Key,
    State(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ReductionOp {
    Sum,
    Min,
    Max,
}

pub(super) struct Reduction<'a> {
    pub op: ReductionOp,
    pub argument: &'a Expr,
    pub offset: usize,
}

impl<'a> AccumulatorPlan<'a> {
    fn new(outputs: &'a [AggregateOutput]) -> Self {
        let mut plan = Self {
            width: 1,
            reductions: Vec::new(),
            outputs: Vec::with_capacity(outputs.len()),
        };

        for output in outputs {
            let source = match &output.value {
                AggregateValue::Key(_) => Source::Key,
                AggregateValue::Function(function) => Source::State(plan.register(function)),
            };

            plan.outputs.push(source);
        }

        plan
    }

    fn register(&mut self, function: &'a AggregateFunction) -> usize {
        let (op, argument) = match function {
            AggregateFunction::Count => return 0,
            AggregateFunction::Sum(arg) => (ReductionOp::Sum, arg),
            AggregateFunction::Min(arg) => (ReductionOp::Min, arg),
            AggregateFunction::Max(arg) => (ReductionOp::Max, arg),
        };

        if let Some(existing) = self
            .reductions
            .iter()
            .find(|r| r.op == op && r.argument == argument)
        {
            return existing.offset;
        }

        let offset = self.width;
        self.width += match op {
            ReductionOp::Sum => 2,
            ReductionOp::Min | ReductionOp::Max => 1,
        };

        self.reductions.push(Reduction {
            op,
            argument,
            offset,
        });
        offset
    }
}

pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    rows: usize,
    predicates: &[&Expr],
    strategy: AggregateStrategy,
    outputs: &[AggregateOutput],
) -> Result<OutputLayout> {
    let plan = AccumulatorPlan::new(outputs);

    let (layouts, row_count) = match strategy {
        AggregateStrategy::Global => {
            let layouts = global(compiler, rows, predicates, &plan)?;
            (layouts, RowCount::Known(1))
        }
        AggregateStrategy::Grouped { .. } => {
            anyhow::bail!("grouped aggregation execution is not supported yet")
        }
    };

    ensure!(
        outputs.len() == layouts.len(),
        "aggregate output count mismatch"
    );

    let mut columns = Vec::with_capacity(outputs.len());

    for (output, layout) in outputs.iter().zip(layouts) {
        columns.push(OutputColumn {
            field: output.field.field_ref.clone(),
            value: MaterializedColumn {
                layout,
                dictionary: None,
            },
        });
    }

    Ok(OutputLayout { columns, row_count })
}

fn global(
    compiler: &mut Compiler<'_>,
    rows: usize,
    predicates: &[&Expr],
    plan: &AccumulatorPlan<'_>,
) -> Result<Vec<BufferLayout>> {
    let width = plan.width;
    let reductions = &plan.reductions;

    let values = if rows == 0 {
        // validate predicates even when the table has no rows to dispatch
        load_rows(
            compiler,
            &mut KernelBuilder::new(BLOCK as u32)?,
            predicates,
            reductions,
        )?;

        None
    } else if width == 1 && predicates.is_empty() {
        None
    } else {
        // reserve space for the uniform block count in finish_blocks
        ensure!(
            BLOCK * width * 4 + 4 <= 16384,
            "too many aggregate values for workgroup memory"
        );

        let mut len = rows;
        let mut input = None;

        loop {
            let blocks = len.div_ceil(BLOCK);
            let bytes = (blocks * width * 4) as u64;
            ensure!(
                bytes <= compiler.limits.max_storage_buffer_bytes,
                "aggregate partials exceed storage buffer limit"
            );

            let output = compiler.scratch(bytes);
            let mut kernel = KernelBuilder::new(BLOCK as u32)?;

            if let Some(input) = input {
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
            } else {
                load_rows(compiler, &mut kernel, predicates, reductions)?;
            }

            reduce(&mut kernel, reductions, width, output)?;
            let globals = format!("var<workgroup> state: array<array<u32, {width}>, {BLOCK}>;");
            compiler
                .dispatches
                .push(kernel.finish_blocks(len, &globals)?);

            if blocks == 1 {
                break Some(output);
            }

            len = blocks;
            input = Some(output);
        }
    };

    plan.outputs
        .iter()
        .map(|source| {
            let Source::State(offset) = *source else {
                anyhow::bail!("global aggregation has no grouping key");
            };

            Ok(match values {
                Some(values) => BufferLayout::Aggregate {
                    values,
                    offset,
                    stride: width,
                },
                None => BufferLayout::Constant((offset == 0).then_some(rows as u64)),
            })
        })
        .collect()
}

fn load_rows(
    compiler: &Compiler<'_>,
    kernel: &mut KernelBuilder,
    predicates: &[&Expr],
    reductions: &[Reduction<'_>],
) -> Result<()> {
    let mut condition = String::from("row < params[0]");

    for predicate in predicates {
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

    for reduction in reductions {
        let arg = reduction.argument;

        let offset = reduction.offset;
        let value = expr::lower(arg, compiler, kernel)?;
        let word = expr::encode_word(&value, arg.data_type())?;
        kernel.emit(format_args!("state[lane][{offset}] = {word};"));

        if reduction.op == ReductionOp::Sum {
            let high = sum_high_word(arg, &format!("state[lane][{offset}]"));
            kernel.emit(format_args!("state[lane][{}] = {high};", offset + 1));
        }
    }

    kernel.emit("}");

    Ok(())
}

// sign extend each input before adding the carry from the low word
pub(super) fn sum_high_word(arg: &Expr, low: &str) -> String {
    if signed(arg) {
        format!("select(0u, 0xffffffffu, {low} >= 0x80000000u)")
    } else {
        "0u".into()
    }
}

pub(super) fn signed(arg: &Expr) -> bool {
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
    reductions: &[Reduction<'_>],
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
        BLOCK / 2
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
                let arg = reduction.argument;
                let op = if reduction.op == ReductionOp::Min {
                    "min"
                } else {
                    "max"
                };
                let ty = if signed(arg) { "i32" } else { "u32" };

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
            &PhysicalPlanner::new(&catalog).plan(&logical)?,
            gpu.limits(),
        )
    }

    #[test]
    fn count_uses_metadata_and_filtered_aggregates_share_a_reduction() -> Result<()> {
        let gpu = GpuContext::noop();
        let input = [2; BLOCK + 1];

        let count = plan(&gpu, &input, "select count(*) as n from numbers")?;
        assert!(count.dispatches.is_empty() && count.resources.is_empty());
        assert_eq!(count.output.columns[0].field.name, "n");
        assert_eq!(
            count.output.columns[0].value.layout,
            BufferLayout::Constant(Some(129))
        );

        let fused = plan(
            &gpu,
            &input,
            "select count(*), sum(x * 2), min(x), max(x) from numbers where x > 1",
        )?;
        let (summary, _) = snapshot::render(&fused);

        insta::assert_snapshot!(summary, @r"
        b0: input 516 bytes
        b1: scratch 40 bytes Uninitialized
        b2: scratch 20 bytes Uninitialized

        dispatches: 2
        0: shader 0 groups=2 bindings=[b0, b1] params=[129, 1, 2]
        1: shader 1 groups=1 bindings=[b1, b2] params=[2]

        rows: Known(1)
        count(*) Integer { kind: U64, scale: 0 }: Aggregate { values: BufferId(2), offset: 0, stride: 5 }
        sum(x * 2) Integer { kind: I64, scale: 0 }: Aggregate { values: BufferId(2), offset: 1, stride: 5 }
        min(x) Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 3, stride: 5 }
        max(x) Integer { kind: I32, scale: 0 }: Aggregate { values: BufferId(2), offset: 4, stride: 5 }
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

        let columns = &compiled.output.columns;
        assert_eq!(columns[0].field.name, "a");
        assert_eq!(columns[2].field.name, "b");

        for (column, expected) in columns.iter().zip([1, 3, 1, 4, 5]) {
            let BufferLayout::Aggregate { offset, .. } = column.value.layout else {
                panic!("expected aggregate state");
            };
            assert_eq!(offset, expected);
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
            "select sum(x), min(x), max(x), count(*) from numbers",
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
                    ScalarValue::from(input.len() as u64)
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
            "select sum(x), min(x), max(x), count(x) from numbers where x > 0",
        )?;

        assert_eq!(
            query.execute()?.rows,
            [[
                ScalarValue::from(u64::from(u32::MAX) + 2),
                ScalarValue::from(2u32),
                ScalarValue::from(u32::MAX),
                ScalarValue::from(2u64)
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
            "select count(*), sum(x), min(x), max(x) from numbers",
        )?;
        assert!(compiled.dispatches.is_empty());

        let result = PreparedQuery::new(&gpu, compiled)?.execute()?;
        assert_eq!(result.rows.len(), 1);
        assert_eq!(result.rows[0][0], ScalarValue::from(0u64));
        assert!(result.rows[0][1..].iter().all(ScalarValue::is_null));

        Ok(())
    }
}
