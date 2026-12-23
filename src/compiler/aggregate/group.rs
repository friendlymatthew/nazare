use anyhow::{Context, Result, ensure};
use std::fmt::Write;

use super::{AccumulatorLayout, Reduction, emit_expressions, sort};
use crate::compiler::{
    AggregateKey, AggregateState, BufferId, BufferLayout, RowCount,
    compile::Compiler,
    expr,
    kernel::{Access, KernelBuilder},
    range,
};
use crate::query::{
    logical::ColumnId,
    physical::{
        Accumulator, AggregateInput, Grid, GroupExecution, GroupMethod, GroupOutput, GroupSchedule,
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
        let mut kernel = if let Some((build, join)) = compiler.context.expansion {
            let index = Grid::block(compiler.context.input.rows.capacity);
            let grid = Grid {
                rows: build.rows.capacity,
                lanes: self.schedule.aggregate.lanes,
            };
            let (mut kernel, run) = range::lookup(compiler, build, join, index, grid)?;
            run.begin(&mut kernel);
            kernel
        } else {
            let mut kernel = KernelBuilder::new(self.schedule.aggregate)?;
            kernel.guard_rows(compiler.context.input.rows.count)?;
            kernel
        };

        if let GroupMethod::Sort(plan) = &self.schedule.method {
            let sorted = sort::compile(compiler, self.keys, plan, self.schedule.aggregate)?;
            sorted.bind(&mut kernel, self.stride)?;
        } else {
            kernel.map_row(compiler.context.input.rows.indices)?;
        }

        if let Some(probe) = &compiler.probe {
            probe.emit(&compiler.context, &mut kernel)?;
            kernel.emit("if hit == 0u { continue; }");
        }

        if !input.predicates.is_empty() {
            let condition = expr::condition(&compiler.context, &input.predicates, &mut kernel)?;
            kernel.emit(format_args!("if !({condition}) {{ continue; }}"));
        }

        emit_expressions(compiler, &mut kernel, input)?;

        let stride = self.stride;
        let global = kernel.bind(self.buffer, Access::Atomic)?;
        let table = if let Some(local) = self.schedule.local {
            let words = self.schedule.buckets() * stride * local.stripes;
            ensure!(
                words * 4 <= compiler.limits.max_workgroup_storage_bytes,
                "local group tables exceed workgroup memory"
            );
            // WGSL initializes workgroup variables to zero before invocation.
            kernel.include(&format!(
                "var<workgroup> partial: array<atomic<u32>, {words}>;"
            ));
            "partial"
        } else {
            &global
        };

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

                if let Some(local) = self.schedule.local {
                    kernel.emit(format_args!(
                        "slot += (gid.x % {}u) * {}u;",
                        local.stripes,
                        self.schedule.buckets()
                    ));
                }
                kernel.emit(format_args!("let start = slot * {stride}u;"));
            }
            GroupMethod::Hash => self.probe(compiler, &mut kernel, table)?,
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
            reduction.update_bucket(compiler, &mut kernel, table)?;
        }

        if compiler.context.expansion.is_some() {
            kernel.emit("}");
        }
        let dispatch = if let Some(local) = self.schedule.local {
            let epilogue = self.merge_partials(&global, local.stripes)?;
            let mut dispatch = kernel.finish_with_epilogue(&epilogue)?;
            dispatch.workgroups = local.workgroups;
            dispatch
        } else {
            kernel.finish()?
        };
        compiler.dispatches.push(dispatch);
        Ok(())
    }

    fn merge_partials(&self, table: &str, stripes: usize) -> Result<String> {
        let buckets = self.schedule.buckets();
        let stride = self.stride;
        let lanes = self.schedule.aggregate.lanes;
        let records = buckets * stripes;
        // The barrier must be outside the grid-stride loop: filters and
        // partial blocks can give lanes different iteration counts.
        let mut code = format!(
            "workgroupBarrier();
            let lane = gid.x % {lanes}u;
            if lane < {records}u {{
                let src = lane * {stride}u;
                let dst = (lane % {buckets}u) * {stride}u;
                let count = atomicLoad(&partial[src]);
                if count != 0u {{
                    atomicAdd(&{table}[dst], count);"
        );
        for r in &self.layout.reductions {
            let i = r.offset;
            let lo = format!("atomicLoad(&partial[src + {i}u])");
            if r.op.is_sum() {
                let hi = i + 1;
                writeln!(code, "let lo{i} = {lo};
                    let old{i} = atomicAdd(&{table}[dst + {i}u], lo{i});
                    let carry{i} = u32(old{i} + lo{i} < old{i});
                    atomicAdd(&{table}[dst + {hi}u], atomicLoad(&partial[src + {hi}u]) + carry{i});")?;
            } else if r.op.is_count() {
                writeln!(code, "atomicAdd(&{table}[dst + {i}u], {lo});")?;
            } else {
                // Partial extrema already have the unsigned order mask applied.
                writeln!(code, "atomicMax(&{table}[dst + {i}u], {lo});")?;
            }
        }
        code.push_str("}}\n");
        Ok(code)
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

#[cfg(test)]
mod tests {
    use crate::{
        DataType, IntegerType, ScalarValue,
        catalog::Catalog,
        compiler::{self, CompiledPlan, snapshot},
        execution::PreparedQuery,
        gpu::GpuContext,
        query::{
            binder::Binder,
            logical::LogicalPlan,
            optimizer::optimizer,
            physical::{GroupStrategy, PhysicalPlanner},
        },
        storage::{Column, Field, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    const STRATEGIES: [GroupStrategy; 3] = [
        GroupStrategy::Dense,
        GroupStrategy::Hash,
        GroupStrategy::Sort,
    ];
    const QUERY: &str = "select label, k, count(*), sum(v), avg(v), min(v), max(v), sum(v)
    from items where k <> 0 group by k, label";
    const WIDE_SUMS: &str = "select sum(v * -655.37), avg(v * -655.37), sum(655.37 * v)
    from items where k <> 0";

    fn field(name: &str, kind: IntegerType) -> Field {
        Field {
            name: name.into(),
            data_type: DataType::integer(kind, 0),
        }
    }

    fn items(gpu: &GpuContext, repeats: usize) -> Result<Catalog> {
        let mut catalog = Catalog::default();
        let keys = [-2, 1, 0, -2, 1, -2].repeat(repeats);
        let labels = ["a", "a", "b", "a", "a", "b"].repeat(repeats);
        let values = [i32::MIN, i32::MAX, 30, -1, i32::MAX, 0].repeat(repeats);

        catalog.register(
            "items",
            Table::new([
                Column::upload_fixed(gpu, field("k", IntegerType::I32), &keys)?,
                Column::upload_dictionary(gpu, "label", &labels)?,
                Column::upload_fixed(gpu, field("v", IntegerType::I32), &values)?,
            ])?,
        )?;

        Ok(catalog)
    }

    fn compile(
        gpu: &GpuContext,
        catalog: &Catalog,
        strategy: GroupStrategy,
        sql: &str,
    ) -> Result<CompiledPlan> {
        compile_with(gpu, catalog, strategy, sql, optimizer)
    }

    fn compile_with(
        gpu: &GpuContext,
        catalog: &Catalog,
        strategy: GroupStrategy,
        sql: &str,
        rewrite: fn(LogicalPlan) -> LogicalPlan,
    ) -> Result<CompiledPlan> {
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = rewrite(Binder::new(catalog).try_bind(&stmt)?);
        let physical = PhysicalPlanner::new(catalog)
            .with_group_strategy(strategy)
            .with_limits(gpu.limits())
            .plan(&logical)?;

        compiler::compile(&physical, gpu.limits())
    }

    #[test]
    fn local_group_shader_handles_mixed_states() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = items(&gpu, 44_001)?;
        let plan = compile(&gpu, &catalog, GroupStrategy::Auto, QUERY)?;
        snapshot::render(&plan);
        assert!(plan.dispatches[0].source.contains("workgroupBarrier()"));
        assert_eq!(plan.dispatches[0].workgroups, 64);
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn local_groups_match_direct_groups_across_repeated_executions() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        // Non-multiple of the lane count, composite keys with gaps, and
        // positive and negative values that require low-word carries.
        let catalog = items(&gpu, 44_001)?;
        for sql in [
            format!("{QUERY} order by k, label"),
            "select k, sum(v * -65.53), avg(v * -65.53) from items group by k order by k".into(),
            "select k, count(*) from items group by k order by k".into(),
            "select label, sum(v) from items where k = 9 group by label".into(),
        ] {
            let direct = compile(&gpu, &catalog, GroupStrategy::Dense, &sql)?;
            let local = compile(&gpu, &catalog, GroupStrategy::Auto, &sql)?;
            assert!(!direct.dispatches[0].source.contains("workgroupBarrier()"));
            assert!(local.dispatches[0].source.contains("workgroupBarrier()"));
            let expected = PreparedQuery::new(&gpu, direct)?.execute()?.to_rows();
            let mut query = PreparedQuery::new(&gpu, local)?;
            for _ in 0..3 {
                assert_eq!(query.execute()?.to_rows(), expected, "{sql}");
            }
        }
        Ok(())
    }

    #[test]
    fn validate_group_shaders_without_gpu() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = items(&gpu, 100)?;

        for strategy in STRATEGIES {
            let compiled = compile(&gpu, &catalog, strategy, QUERY)?;
            snapshot::render(&compiled);

            assert_eq!(compiled.output.columns.len(), 8);
            assert_eq!(compiled.output.layouts().count(), 6);
            assert!(matches!(
                compiled.output.columns[4].value,
                compiler::ColumnValue::Average { .. }
            ));

            let hidden = compile(
                &gpu,
                &catalog,
                strategy,
                "select label from items group by label, k",
            )?;

            snapshot::render(&hidden);
            assert_eq!(hidden.output.layouts().count(), 1);
        }

        Ok(())
    }

    #[test]
    fn intermediate_groups_compile_with_computed_keys_and_empty_inputs() -> Result<()> {
        let gpu = GpuContext::noop();
        let populated = items(&gpu, 100)?;
        let empty = items(&gpu, 0)?;
        let filtered = compile(
            &gpu,
            &empty,
            GroupStrategy::Auto,
            "select k from (select k, count(*) as n from items group by k) t where n > 1",
        )?;
        assert!(filtered.dispatches.is_empty());
        assert_eq!(filtered.output.row_count(), compiler::RowCount::Known(0));
        for strategy in STRATEGIES {
            let plan = compile(
                &gpu,
                &populated,
                strategy,
                "select bucket, count(*), sum(low) from
             (select k + 2 as bucket, lo as low from
              (select k, min(v) as lo from items group by k) t) derived group by bucket",
            )?;
            snapshot::render(&plan);

            let plan = compile(&gpu, &empty, strategy,
            "select sum(total), sum(n), sum(bumped), count(*) from
             (select total, n, lo + 1 as bumped from
              (select k, sum(v) as total, count(*) as n, min(k) as lo from items group by k) t) derived")?;
            assert!(plan.dispatches.is_empty());
            assert!(matches!(
                plan.output.row_count(),
                compiler::RowCount::Known(1)
            ));
            for (column, expected) in plan.output.columns.iter().zip([None, None, None, Some(0)]) {
                assert_eq!(
                    column.value.stored().unwrap().layout,
                    compiler::BufferLayout::Constant(expected)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn wide_products_share_one_helper_and_only_run_on_input_rows() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = items(&gpu, 100)?;

        for suffix in ["", " group by k"] {
            let sql = format!("{WIDE_SUMS}{suffix}");
            let plan = compile(&gpu, &catalog, GroupStrategy::Auto, &sql)?;

            let [rows, finish] = plan.dispatches.as_slice() else {
                panic!("expected two passes")
            };

            compiler::kernel::validate(rows);
            compiler::kernel::validate(finish);

            assert_eq!(rows.source.matches("fn wide_product(").count(), 1);
            assert_eq!(rows.source.matches("= wide_product(").count(), 2);
            assert!(!finish.source.contains("wide_product"));
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn wide_products_preserve_signs_and_carries_across_reductions() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;

        let expected = |total: i64, count: u32| {
            let units = total * -65_537;

            vec![
                ScalarValue::I64 { units, scale: 2 },
                ScalarValue::F64(units as f64 / f64::from(count) / 100.0),
                ScalarValue::I64 {
                    units: -units,
                    scale: 2,
                },
            ]
        };

        let a = (i64::from(i32::MIN) - 1) * 100;
        let b = i64::from(i32::MAX) * 200;
        let plan = compile(&gpu, &catalog, GroupStrategy::Auto, WIDE_SUMS)?;
        let global = PreparedQuery::new(&gpu, plan)?.execute()?;

        assert_eq!(global.to_rows(), [expected(a + b, 500)]);

        for strategy in STRATEGIES {
            let sql = format!("{WIDE_SUMS} group by k");
            let plan = compile(&gpu, &catalog, strategy, &sql)?;
            let rows = PreparedQuery::new(&gpu, plan)?.execute()?.to_rows();

            assert_eq!(rows.len(), 2);
            assert!(rows.contains(&expected(a, 300)), "{strategy:?}: {rows:?}");
            assert!(rows.contains(&expected(b, 200)), "{strategy:?}: {rows:?}");
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn wide_unsigned_product_preserves_the_top_bit() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let price = Field {
            name: "price".into(),
            data_type: DataType::integer(IntegerType::U32, 2),
        };

        let column = Column::upload_fixed(&gpu, price, &[u32::MAX])?;
        catalog.register("items", Table::new([column])?)?;

        let sql = "select sum(price * price) from items";
        let plan = compile(&gpu, &catalog, GroupStrategy::Auto, sql)?;
        let rows = PreparedQuery::new(&gpu, plan)?.execute()?.to_rows();

        assert_eq!(
            rows,
            [[ScalarValue::U64 {
                units: u64::from(u32::MAX).pow(2),
                scale: 4
            }]]
        );

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn order_by_compares_group_labels_and_exact_averages_for_every_strategy() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let labels = ["z", "aa", "a", "aa", "z", "é"];
        let values = [i32::MAX, i32::MAX, i32::MAX, i32::MAX - 1, i32::MAX, -1];

        catalog.register(
            "items",
            Table::new([
                Column::upload_dictionary(&gpu, "label", &labels)?,
                Column::upload_fixed(&gpu, field("v", IntegerType::I32), &values)?,
            ])?,
        )?;

        for strategy in STRATEGIES {
            for (order, expected) in [
                ("label", ["a", "aa", "z", "é"]),
                ("mean desc, label", ["a", "z", "aa", "é"]),
                ("total, label", ["é", "a", "aa", "z"]),
            ] {
                let sql = format!(
                    "select label, avg(v) as mean, sum(v) as total from items group by label order by {order}"
                );
                let plan = compile(&gpu, &catalog, strategy, &sql)?;
                let result = PreparedQuery::new(&gpu, plan)?.execute()?;
                let labels: Vec<_> = result.columns()[0]
                    .iter()
                    .map(crate::ScalarValue::from)
                    .collect();

                assert_eq!(
                    labels,
                    expected.map(ScalarValue::from),
                    "{strategy:?} {order}"
                );
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn all_strategies_agree_on_composite_keys_and_signed_carries() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;

        let expected = |label: &str, key: i32, count: u64, sum: i64, min: i32, max: i32| {
            vec![
                ScalarValue::from(label),
                key.into(),
                count.into(),
                sum.into(),
                ScalarValue::F64(sum as f64 / count as f64),
                min.into(),
                max.into(),
                sum.into(),
            ]
        };

        for strategy in STRATEGIES {
            let mut query = PreparedQuery::new(&gpu, compile(&gpu, &catalog, strategy, QUERY)?)?;
            for _ in 0..2 {
                let rows = query.execute()?.to_rows();

                assert_eq!(rows.len(), 3, "{strategy:?}: {rows:?}");

                for row in [
                    expected("a", -2, 200, -214748364900, i32::MIN, -1),
                    expected("a", 1, 200, 429496729400, i32::MAX, i32::MAX),
                    expected("b", -2, 100, 0, 0, 0),
                ] {
                    assert!(rows.contains(&row), "{strategy:?}: {rows:?}");
                }
            }
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn colliding_packed_keys_preserve_unsigned_extrema() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;

        // all four keys start at slot zero in the sixteen-bucket hash table
        let keys = [49, 1, 33, 17, 17, 33, 1, 49];
        let values = [0, u32::MAX, 2, 3, 4, 5, u32::MAX, 7];
        let mut catalog = Catalog::default();

        catalog.register(
            "items",
            Table::new([
                Column::upload_packed(&gpu, field("k", IntegerType::U32), &keys)?,
                Column::upload_fixed(&gpu, field("v", IntegerType::U32), &values)?,
            ])?,
        )?;

        let sql = "select k, sum(v), min(v), max(v) from items group by k";

        for strategy in STRATEGIES {
            let mut query = PreparedQuery::new(&gpu, compile(&gpu, &catalog, strategy, sql)?)?;
            let rows = query.execute()?.to_rows();

            assert_eq!(rows.len(), 4);

            for i in 0..4 {
                let (a, b) = (values[i], values[7 - i]);
                let sum = u64::from(a) + u64::from(b);

                assert!(
                    rows.contains(&vec![
                        keys[i].into(),
                        sum.into(),
                        a.min(b).into(),
                        a.max(b).into()
                    ]),
                    "{strategy:?}: {rows:?}"
                );
            }

            let filtered = "select count(*) from items where k > 50 group by k";
            let compiled = compile(&gpu, &catalog, strategy, filtered)?;

            assert!(PreparedQuery::new(&gpu, compiled)?.execute()?.is_empty());
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn grouped_revenue_reuses_a_filtered_product_across_strategies() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();

        catalog.register(
            "orders",
            Table::new([
                Column::upload_dictionary(
                    &gpu,
                    "region",
                    &["east", "west", "east", "west", "east"],
                )?,
                Column::upload_dictionary(&gpu, "category", &["a", "a", "a", "b", "b"])?,
                Column::upload_fixed(&gpu, field("price", IntegerType::I32), &[2i32, 7, 3, 2, 9])?,
                Column::upload_packed(
                    &gpu,
                    field("quantity", IntegerType::I32),
                    &[10, 5, 7, 9, 3],
                )?,
            ])?,
        )?;

        let sql = "select region, category, count(*), sum(price * quantity),
        avg(price * quantity), min(price), max(price)
        from orders where quantity > 5 group by region, category";

        for strategy in STRATEGIES {
            let compiled = compile(&gpu, &catalog, strategy, sql)?;
            let aggregate = &compiled.dispatches[compiled.dispatches.len() - 2];

            assert_eq!(aggregate.source.matches("let expr").count(), 2);

            let rows = PreparedQuery::new(&gpu, compiled)?.execute()?.to_rows();
            assert_eq!(rows.len(), 2);
            assert!(rows.contains(&vec![
                "east".into(),
                "a".into(),
                2u64.into(),
                41i64.into(),
                ScalarValue::F64(20.5),
                2i32.into(),
                3i32.into()
            ]));
            assert!(rows.contains(&vec![
                "west".into(),
                "b".into(),
                1u64.into(),
                18i64.into(),
                ScalarValue::F64(18.0),
                2i32.into(),
                2i32.into()
            ]));
        }

        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn intermediate_groups_preserve_live_rows_dictionaries_and_wide_totals() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;
        let sql = "select label, sum(n), sum(total), sum(lo + 1)
        from (select label, k, count(*) as n, sum(v) as total, min(k) as lo
              from items where k <> 0 group by label, k order by k desc) t
        group by label order by label";
        let expected = vec![
            vec![
                ScalarValue::from("a"),
                ScalarValue::from(400u64),
                ScalarValue::from((i32::MAX as i64 - 2) * 100),
                ScalarValue::from(1i64),
            ],
            vec![
                ScalarValue::from("b"),
                ScalarValue::from(100u64),
                ScalarValue::from(0i64),
                ScalarValue::from(-1i64),
            ],
        ];
        for strategy in STRATEGIES {
            let plan = compile(&gpu, &catalog, strategy, sql)?;
            let mut prepared = PreparedQuery::new(&gpu, plan)?;
            for _ in 0..2 {
                assert_eq!(prepared.execute()?.to_rows(), expected, "{strategy:?}");
            }
            let empty = sql.replace("k <> 0", "k > 100");
            let plan = compile(&gpu, &catalog, strategy, &empty)?;
            assert!(PreparedQuery::new(&gpu, plan)?.execute()?.is_empty());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn radix_and_order_respect_live_rows_across_scan_levels() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        // Three scan levels at capacity, with a partial final workgroup.
        let ids: Vec<i32> = (0..65_539).rev().collect();
        let keys: Vec<_> = ids.iter().map(|i| i % 7).collect();
        catalog.register(
            "facts",
            Table::new([
                Column::upload_fixed(&gpu, field("id", IntegerType::I32), &ids)?,
                Column::upload_fixed(&gpu, field("k", IntegerType::I32), &keys)?,
            ])?,
        )?;
        for n in [0, 1, 255, 256, 257, 65_537] {
            let sql = format!(
                "select k, count(*) from (select k, id from facts where id < {n} order by id) t group by k order by k"
            );
            let plan = compile_with(
                &gpu,
                &catalog,
                GroupStrategy::Sort,
                &sql,
                std::convert::identity,
            )?;
            let mut prepared = PreparedQuery::new(&gpu, plan)?;
            let expected: Vec<_> = (0..n.min(7))
                .map(|key| {
                    vec![
                        ScalarValue::from(key),
                        ScalarValue::from(((n - key + 6) / 7) as u64),
                    ]
                })
                .collect();
            for _ in 0..2 {
                assert_eq!(prepared.execute()?.to_rows(), expected, "live rows {n}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn ordered_dynamic_input_spans_reduction_and_radix_blocks() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;
        let sql = "select k, count(*), sum(k + 1) from
        (select k from items where k <> 0 order by k desc) t group by k order by k";
        for strategy in STRATEGIES {
            let plan = compile_with(&gpu, &catalog, strategy, sql, std::convert::identity)?;
            let rows = PreparedQuery::new(&gpu, plan)?.execute()?.to_rows();
            assert_eq!(
                rows,
                [
                    [
                        ScalarValue::from(-2i32),
                        ScalarValue::from(300u64),
                        ScalarValue::from(-300i64)
                    ],
                    [
                        ScalarValue::from(1i32),
                        ScalarValue::from(200u64),
                        ScalarValue::from(400i64)
                    ],
                ],
                "{strategy:?}"
            );
        }
        let plan = compile_with(
            &gpu,
            &catalog,
            GroupStrategy::Auto,
            "select count(*), sum(k) from (select k from items where k <> 0 order by k) t",
            std::convert::identity,
        )?;
        assert_eq!(
            PreparedQuery::new(&gpu, plan)?.execute()?.to_rows(),
            [[ScalarValue::from(500u64), ScalarValue::from(-400i64)]]
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn sparse_row_ids_survive_multiple_blocks_and_regrouping() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;
        let sql = "select k, count(*), sum(bumped) from
        (select k, k + 1 as bumped from
            (select k from items where k <> 0 order by k desc) ordered_rows
         where k < 0) selected_rows group by k";
        for strategy in STRATEGIES {
            let plan = compile_with(&gpu, &catalog, strategy, sql, std::convert::identity)?;
            let mut query = PreparedQuery::new(&gpu, plan)?;
            for _ in 0..2 {
                assert_eq!(
                    query.execute()?.to_rows(),
                    [[
                        ScalarValue::from(-2i32),
                        ScalarValue::from(300u64),
                        ScalarValue::from(-300i64)
                    ]],
                    "{strategy:?}"
                );
            }
        }
        let sql = "select k from
        (select k, sum(v) as total, count(*) as n from items group by k) grouped
        where n >= 200 and total < -4294967296";
        let plan = compile(&gpu, &catalog, GroupStrategy::Auto, sql)?;
        assert_eq!(
            PreparedQuery::new(&gpu, plan)?.execute()?.to_rows(),
            [[ScalarValue::from(-2i32)]]
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn top_k_gathers_dictionary_keys_and_shared_averages() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = items(&gpu, 100)?;
        let sql = "select label,k,count(*),sum(v),avg(v) as mean,avg(v) as other
        from items group by label,k order by mean desc,label,k";
        let full = compile(&gpu, &catalog, GroupStrategy::Hash, sql)?;
        let top = compile(
            &gpu,
            &catalog,
            GroupStrategy::Hash,
            &format!("{sql} limit 3"),
        )?;
        assert!(top.output.rows.indices.is_none());
        let expected = PreparedQuery::new(&gpu, full)?.execute()?;
        let actual = PreparedQuery::new(&gpu, top)?.execute()?;
        assert_eq!(actual.to_rows(), expected.to_rows()[..3]);
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn hash_prefix_handles_empty_sparse_and_full_joins_on_reuse() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = Catalog::default();
        let ids: Vec<i32> = (0..1024).collect();
        catalog.register(
            "keys",
            Table::new([Column::upload_fixed(
                &gpu,
                field("id", IntegerType::I32),
                &ids,
            )?])?,
        )?;
        catalog.register(
            "facts",
            Table::new([Column::upload_fixed(
                &gpu,
                field("fk", IntegerType::I32),
                &ids.repeat(2),
            )?])?,
        )?;
        for n in [0, 1, 13, 1024] {
            let sql = format!(
                "select fk, sum(id) from keys join facts on id = fk where id < {n} group by fk order by fk"
            );
            let plan = compile(&gpu, &catalog, GroupStrategy::Hash, &sql)?;
            let mut query = PreparedQuery::new(&gpu, plan)?;
            let expected = (0..n)
                .map(|i| vec![ScalarValue::from(i), ScalarValue::from(i64::from(i) * 2)])
                .collect::<Vec<_>>();
            for _ in 0..3 {
                assert_eq!(query.execute()?.to_rows(), expected, "{sql}");
            }
        }
        Ok(())
    }

    fn range_catalog(gpu: &GpuContext, facts: &[(u32, i32)]) -> Result<Catalog> {
        let mut catalog = Catalog::default();
        catalog.register(
            "orders",
            Table::new([
                Column::upload_packed(
                    gpu,
                    field("id", IntegerType::I32),
                    &[40, 8, 9, 10, 11, 41, 42, 43],
                )?,
                Column::upload_dictionary(gpu, "label", &["a", "b", "a", "a", "b", "c", "c", "b"])?,
            ])?,
        )?;
        let (keys, values): (Vec<_>, Vec<_>) = facts.iter().copied().unzip();
        catalog.register(
            "lines",
            Table::new([
                Column::upload_packed(gpu, field("fk", IntegerType::I32), &keys)?,
                Column::upload_fixed(gpu, field("v", IntegerType::I32), &values)?,
            ])?,
        )?;
        Ok(catalog)
    }

    fn has_index(plan: &CompiledPlan) -> bool {
        plan.resources
            .iter()
            .any(|r| matches!(r, compiler::Resource::Index { .. }))
    }

    #[test]
    fn range_join_requires_short_sorted_runs_and_one_group_per_key() -> Result<()> {
        let gpu = GpuContext::noop();
        let sql = "select fk, count(*) from orders join lines on id=fk group by fk";
        for (facts, fused) in [
            (vec![(8, 0); 256], true),
            (vec![(8, 0); 257], false),
            (vec![(8, 0), (9, 1), (8, 2)], false),
        ] {
            let catalog = range_catalog(&gpu, &facts)?;
            let plan = compile(&gpu, &catalog, GroupStrategy::Auto, sql)?;
            assert_eq!(has_index(&plan), fused);
            if fused {
                assert_eq!(plan.dispatches.len(), 1);
            }
            snapshot::render(&plan);
        }
        let catalog = range_catalog(&gpu, &[(8, 2), (8, 3), (10, 4)])?;
        for sql in [
            "select label, count(*) from orders join lines on id=fk group by label",
            "select fk, v, count(*) from orders join lines on id=fk group by fk,v",
            "select fk, sum(id) from orders join lines on id=fk group by fk",
            "select fk, count(*) from orders join lines on id=fk and id > v group by fk",
        ] {
            let plan = compile(&gpu, &catalog, GroupStrategy::Auto, sql)?;
            assert!(!has_index(&plan), "{sql}");
            snapshot::render(&plan);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn ordered_join_matches_unordered_groups_across_executions() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut facts = vec![
            (0, 7),
            (8, i32::MAX),
            (8, i32::MAX),
            (8, -9),
            (9, 0),
            (10, -5),
            (12, 50),
            (32, 40),
            (40, -7),
            (41, 4),
            (43, 6),
            (43, 9),
        ];
        let ordered = range_catalog(&gpu, &facts)?;
        facts.reverse();
        let unordered = range_catalog(&gpu, &facts)?;
        for sql in [
            "select fk,label,count(*),sum(v),min(v),max(v),avg(v) from orders join lines on id=fk
         where v <> 0 and label <> 'c' group by fk,label order by fk",
            "select id,sum(v * 655.37) as s from orders join lines on id=fk group by id order by s desc limit 2",
            "select id from orders join lines on id=fk group by id order by id",
            "select fk,count(*) from orders join lines on id=fk where v > 0 and v < 0 group by fk",
        ] {
            let reference = compile(&gpu, &unordered, GroupStrategy::Hash, sql)?;
            assert!(!has_index(&reference));
            let expected = PreparedQuery::new(&gpu, reference)?.execute()?.to_rows();
            let fused = compile(&gpu, &ordered, GroupStrategy::Auto, sql)?;
            assert!(has_index(&fused), "{sql}");
            let mut query = PreparedQuery::new(&gpu, fused)?;
            for _ in 0..3 {
                assert_eq!(query.execute()?.to_rows(), expected, "{sql}");
            }
        }
        Ok(())
    }

    #[test]
    fn range_join_falls_back_when_combined_bindings_exceed_device_limits() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = range_catalog(&gpu, &[(8, 1), (8, 3), (10, 2)])?;
        let sql = "select fk,label,sum(v) from orders join lines on id=fk group by fk,label";
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&statement)?);
        for max_storage_bindings in [8, 16] {
            let limits = crate::gpu::GpuLimits {
                max_storage_bindings,
                ..gpu.limits()
            };
            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?;
            let plan = compiler::compile(&physical, limits)?;
            assert_eq!(has_index(&plan), max_storage_bindings == 16);
            snapshot::render(&plan);
        }
        Ok(())
    }

    #[test]
    fn ordered_join_is_an_explicit_auto_strategy() -> Result<()> {
        use crate::query::physical::{AggregateSchedule, GroupExecution, Output};
        let gpu = GpuContext::noop();
        let catalog = range_catalog(&gpu, &[(8, 1), (8, 2), (9, 3)])?;
        let sql = "select fk,count(*) from orders join lines on id=fk group by fk";
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
        let mut physical = PhysicalPlanner::new(&catalog).plan(&logical)?;
        assert_eq!(physical.pipelines.len(), 3);
        assert!(physical.to_string().contains("OrderedJoinAggregate"));
        let Output::OrderedJoinAggregate { aggregate, .. } = &mut physical.pipelines[2].output
        else {
            panic!()
        };
        let AggregateSchedule::Grouped {
            execution: GroupExecution::OrderedJoin(schedule),
            ..
        } = &mut aggregate.schedule
        else {
            panic!()
        };
        assert_eq!(schedule.index.rows, 3);
        assert_eq!(schedule.reduce.rows, 8);
        schedule.bindings -= 1;
        assert!(physical.validate().is_err());
        for strategy in STRATEGIES {
            let physical = PhysicalPlanner::new(&catalog)
                .with_group_strategy(strategy)
                .plan(&logical)?;
            assert!(matches!(physical.pipelines[2].output, Output::Join(_)));
            assert!(matches!(physical.pipelines[3].output, Output::Aggregate(_)));
            let compiled = compiler::compile(&physical, gpu.limits())?;
            assert!(!has_index(&compiled));
            snapshot::render(&compiled);
        }
        Ok(())
    }
}
