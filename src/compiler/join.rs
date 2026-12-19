use super::{
    BufferLayout, ColumnValue, MaterializedColumn, Relation, RelationColumn, RowCount, Rows,
    compact,
    compile::{Compiler, PipelineContext},
    expr,
    kernel::{Access, KernelBuilder},
    scan,
};
use crate::query::{
    logical::ColumnId,
    physical::{Grid, JoinLookup, JoinPlan, JoinResiduals},
};
use anyhow::{Context, Result, ensure};

pub(super) fn key(
    kernel: &mut KernelBuilder,
    input: &Relation,
    id: ColumnId,
    lookup: JoinLookup,
    probe: bool,
) -> Result<String> {
    let column = input.column(id)?;
    let layout = column.value.stored().context("expected stored key")?.layout;
    let (word, width) = kernel.load_fixed(layout, column.field.data_type, kernel.source_row)?;
    ensure!(width == 1, "expected one-word key");
    let base = kernel.parameter(lookup.base);
    if lookup.removed == 0 {
        return Ok(format!("({word} - {base})"));
    }
    let shift = lookup.removed.count_ones();
    let low = kernel.parameter((1 << lookup.removed.trailing_zeros()) - 1);
    let mask = kernel.parameter(u32::MAX >> shift);
    let shift = kernel.parameter(shift);
    kernel.emit(format_args!(
        "let raw_key = {word};
         let packed_key = (raw_key & {low}) | ((raw_key >> {shift}) & ~{low});"
    ));
    let bucket = format!("((packed_key - {base}) & {mask})");
    if probe {
        // Otherwise two distinct probe keys could alias a single build slot.
        let removed = kernel.parameter(lookup.removed);
        let expected = kernel.parameter(lookup.expected);
        Ok(format!(
            "select(0xffffffffu, {bucket}, (raw_key & {removed}) == {expected})"
        ))
    } else {
        Ok(bucket)
    }
}

/// Direct addressing is safe because the planner proves uniqueness before
/// emitting the build. Each probe contributes at most one output row.
pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    plan: &JoinPlan<'_>,
    capacity: usize,
) -> Result<Relation> {
    let probe = compiler.context.input;
    let build_context = PipelineContext {
        input: build,
        build: None,
        definitions: compiler.context.definitions,
    };
    let pair = PipelineContext {
        input: probe,
        build: Some((build, "build_row")),
        definitions: compiler.context.definitions,
    };
    let grid = Grid::block(capacity);
    let mut columns = Vec::new();
    let mut payloads = Vec::new();
    for &id in plan.columns {
        let (column, row) = match probe.column(id) {
            Ok(c) => (c, "row"),
            Err(_) => (build.column(id)?, "build_row"),
        };
        let value = column
            .value
            .stored()
            .context("expected stored join column")?;
        // Packed values (including packed i64) occupy a single word after
        // unpacking. Preserve the actual stored width for result decoding.
        let bits = match value.layout {
            BufferLayout::Words { bits, .. } => bits.max(32),
            BufferLayout::Constant(None) if capacity == 0 => 32,
            _ => anyhow::bail!("expected fixed-width join payload"),
        };
        let bytes = capacity as u64 * u64::from(bits / 8);
        ensure!(
            bytes <= compiler.limits.max_storage_buffer_bytes,
            "join output exceeds buffer limit"
        );
        let layout = if capacity == 0 {
            BufferLayout::Constant(None)
        } else {
            let values = compiler.scratch(bytes);
            payloads.push((column, row, value.layout, values));
            BufferLayout::Words { values, bits }
        };
        columns.push(RelationColumn {
            id,
            field: column.field.clone(),
            value: ColumnValue::Stored(MaterializedColumn {
                layout,
                dictionary: value.dictionary.clone(),
            }),
        });
    }
    let mut output = Relation {
        columns,
        rows: Rows {
            capacity,
            count: RowCount::Known(0),
            indices: None,
            source_count: None,
        },
    };
    if capacity == 0 {
        expr::validate(&build_context, &plan.build_predicates)?;
        expr::validate(&compiler.context, &plan.probe_predicates)?;
        match &plan.residuals {
            JoinResiduals::Probe(predicates) => expr::validate(&pair, predicates)?,
            JoinResiduals::Filter(passes) => {
                for predicates in passes {
                    expr::validate(&pair, predicates)?;
                }
            }
        }
        return Ok(output);
    }
    ensure!(
        plan.lookup.buckets.max(capacity) as u64 <= compiler.limits.max_storage_buffer_bytes / 4,
        "join scratch exceeds storage buffer limit"
    );
    ensure!(
        probe.rows.indices.is_none() && build.rows.indices.is_none(),
        "expected materialized join inputs"
    );
    let table = compiler.zeroed_scratch(plan.lookup.buckets as u64 * 4);
    let mut insert = KernelBuilder::new(Grid::block(build.rows.capacity))?;
    insert.guard_rows(build.rows.count)?;
    if !plan.build_predicates.is_empty() {
        let keep = expr::condition(&build_context, &plan.build_predicates, &mut insert)?;
        insert.emit(format_args!("if !({keep}) {{ continue; }}"));
    }
    let bucket = key(&mut insert, build, plan.build_key, plan.lookup, false)?;
    let lookup = insert.bind(table, Access::ReadWrite)?;
    insert.emit(format_args!("{lookup}[{bucket}] = row + 1u;"));
    compiler.dispatches.push(insert.finish()?);

    // Mark matches in probe order and save the build row for the gather.
    let bitmap = compiler.scratch(capacity.div_ceil(32) as u64 * 4);
    let offsets = compiler.scratch(grid.blocks() as u64 * 4);
    let matches = compiler.scratch(capacity as u64 * 4);
    let count = compiler.scratch(4);
    let mut mark = KernelBuilder::new(grid)?;
    let rows = probe.rows.count;
    mark.guard_rows(rows)?;
    let n = mark.row_limit().to_owned();
    // Keep rejected lanes participating in the selection barriers.
    let keep = if plan.probe_predicates.is_empty() {
        format!("row < {n}")
    } else {
        let condition = expr::condition(&compiler.context, &plan.probe_predicates, &mut mark)?;
        format!("row < {n} && ({condition})")
    };
    mark.emit(format_args!("var hit = 0u; if {keep} {{"));
    let bucket = key(&mut mark, probe, plan.probe_key, plan.lookup, true)?;
    let lookup = mark.bind(table, Access::Read)?;
    let ids = mark.bind(matches, Access::ReadWrite)?;
    let size = mark.parameter(u32::try_from(plan.lookup.buckets)?);
    mark.emit(format_args!(
        "let bucket = {bucket};
            if bucket < {size} {{ hit = {lookup}[bucket]; }}"
    ));
    match &plan.residuals {
        JoinResiduals::Probe(predicates) => {
            if !predicates.is_empty() {
                let keep = expr::condition(&pair, predicates, &mut mark)?;
                mark.emit(format_args!(
                    "if hit != 0u {{
                        let build_row = hit - 1u;
                        if !({keep}) {{ hit = 0u; }}
                    }}"
                ));
            }
            mark.emit(format_args!(
                "            if hit != 0u {{ {ids}[row] = hit - 1u; }}
        }}"
            ));
            compiler
                .dispatches
                .push(compact::select(mark, "hit != 0u", bitmap, offsets)?);
        }
        JoinResiduals::Filter(passes) => {
            // Record every lane, including misses. Keep the one-based lookup
            // encoding until all predicates have had a chance to reject it.
            mark.emit(format_args!("}} {ids}[row] = hit;"));
            compiler.dispatches.push(mark.finish()?);
            for predicates in passes {
                let mut filter = KernelBuilder::new(grid)?;
                filter.guard_rows(rows)?;
                let ids = filter.bind(matches, Access::ReadWrite)?;
                let keep = expr::condition(&pair, predicates, &mut filter)?;
                filter.emit(format_args!(
                    "let hit = {ids}[row];
                    if hit == 0u {{ continue; }}
                    let build_row = hit - 1u;
                    if !({keep}) {{ {ids}[row] = 0u; }}"
                ));
                compiler.dispatches.push(filter.finish()?);
            }
            let mut select = KernelBuilder::new(grid)?;
            select.guard_rows(rows)?;
            let ids = select.bind(matches, Access::ReadWrite)?;
            select.emit(format_args!(
                "var hit = 0u;
                if row < {} {{
                    hit = {ids}[row];
                    if hit != 0u {{ {ids}[row] = hit - 1u; }}
                }}",
                select.row_limit().to_owned()
            ));
            compiler
                .dispatches
                .push(compact::select(select, "hit != 0u", bitmap, offsets)?);
        }
    }
    scan::prefix_blocks(compiler, grid, offsets, count, rows)?;

    // Bitmap, offsets, match IDs, parameters and an optional live count.
    let fixed = 4 + usize::from(matches!(rows, RowCount::Computed(_)));
    let batch = compiler.limits.max_storage_bindings.saturating_sub(fixed) / 2;
    ensure!(batch > 0, "insufficient join bindings");
    for chunk in payloads.chunks(batch) {
        let mut gather = KernelBuilder::new(grid)?;
        gather.guard_rows(rows)?;
        compact::selected(&mut gather, grid.lanes, bitmap, offsets)?;
        let ids = gather.bind(matches, Access::Read)?;
        gather.emit(format_args!("let build_row = {ids}[row];"));
        for &(column, row, layout, values) in chunk {
            let (word, width) = gather.load_fixed(layout, column.field.data_type, row)?;
            let dst = gather.bind(values, Access::ReadWrite)?;
            if width == 1 {
                gather.emit(format_args!("{dst}[dst] = {word};"));
            } else {
                gather.emit(format_args!(
                    "{dst}[2u*dst] = ({word}).x; {dst}[2u*dst+1u] = ({word}).y;"
                ));
            }
        }
        compiler.dispatches.push(gather.finish()?);
    }
    output.rows.count = RowCount::Computed(count);
    Ok(output)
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
            optimizer::optimizer,
            physical::{JoinResiduals, Output, PhysicalPlanner},
        },
        storage::{Column, Field, Table},
    };
    use anyhow::Result;
    use sqlparser::{dialect::GenericDialect, parser::Parser};

    fn catalog(gpu: &GpuContext) -> Result<Catalog> {
        let field = |name: &str, kind| Field {
            name: name.into(),
            data_type: DataType::integer(kind, 0),
        };
        let int =
            |name, values: &[i32]| Column::upload_fixed(gpu, field(name, IntegerType::I32), values);
        let wide = |values: &[i64]| Column::upload_fixed(gpu, field("v", IntegerType::I64), values);
        let mut catalog = Catalog::default();
        catalog.register(
            "dim",
            Table::new([
                int("id", &[30, 10, 20])?,
                int("a", &[2, 1, 1])?,
                int("b", &[0, 1, 0])?,
                int("c", &[1, 1, 0])?,
                wide(&[-9_000_000_000, 5, 1])?,
            ])?,
        )?;
        // First three hit the lookup but fail a different equality each.
        catalog.register(
            "facts",
            Table::new([
                int("seq", &[1, 2, 3, 4, 5, 6, 7])?,
                int("fk", &[10, 30, 20, 20, 99, 30, 10])?,
                int("a", &[2, 2, 1, 1, 1, 2, 1])?,
                int("b", &[1, 1, 0, 0, 1, 0, 1])?,
                int("c", &[1, 1, 1, 0, 1, 1, 1])?,
                wide(&[6, 6, 6, 1, 6, -8_000_000_000, 6])?,
            ])?,
        )?;
        Ok(catalog)
    }

    fn plans(gpu: &GpuContext) -> Result<Vec<CompiledPlan>> {
        let catalog = catalog(gpu)?;
        let mut plans = Vec::new();
        for sql in [
            "select seq from dim d join facts f on d.a=f.a and f.b=d.b and d.c=f.c and f.fk=d.id and d.v<f.v",
            "select seq from facts f, dim d where d.id=f.fk and d.v<f.v and d.a=f.a and d.b=f.b and d.c=f.c",
        ] {
            let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
            let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
            for bindings in [8, 16] {
                let mut limits = gpu.limits();
                limits.max_storage_bindings = bindings;
                let physical = PhysicalPlanner::new(&catalog)
                    .with_limits(limits)
                    .plan(&logical)?;
                let join = physical
                    .pipelines
                    .iter()
                    .find_map(|p| match &p.output {
                        Output::Join(join) => Some(join),
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(join.columns.len(), 1);
                match &join.residuals {
                    JoinResiduals::Probe(exprs) => assert_eq!((bindings, exprs.len()), (16, 4)),
                    JoinResiduals::Filter(passes) => assert_eq!((bindings, passes.len()), (8, 2)),
                }
                plans.push(compiler::compile(&physical, limits)?);
            }
        }
        Ok(plans)
    }

    #[test]
    fn jointly_unique_columns_still_require_a_unique_lookup_key() -> Result<()> {
        let catalog = catalog(&GpuContext::noop())?;
        let sql = "select l.id from dim l join dim r on l.a=r.a and l.b=r.b";
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
        let err = PhysicalPlanner::new(&catalog).plan(&logical).unwrap_err();
        assert!(format!("{err:#}").contains("unique build key"));
        Ok(())
    }

    #[test]
    fn validate_join_residual_shaders() -> Result<()> {
        for plan in plans(&GpuContext::noop())? {
            snapshot::render(&plan);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn join_residuals_preserve_probe_order_across_executions() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        for plan in plans(&gpu)? {
            let mut query = PreparedQuery::new(&gpu, plan)?;
            for _ in 0..2 {
                assert_eq!(
                    query.execute()?.rows,
                    [6, 7].map(|units| [ScalarValue::I32 { units, scale: 0 }])
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn chained_join_handles_empty_and_partial_live_blocks() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let mut catalog = catalog(&gpu)?;
        // One more block than the first level of the prefix scan can cover.
        let lanes = crate::query::physical::Grid::block(1).lanes as i32;
        let capacity = lanes * lanes + lanes;
        let column = |name: &str, value: &dyn Fn(i32) -> i32| {
            let values = (1..=capacity).map(value).collect::<Vec<_>>();
            Column::upload_fixed(
                &gpu,
                Field {
                    name: name.into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                &values,
            )
        };
        catalog.register(
            "events",
            Table::new([
                column("seq", &|i| i)?,
                column("fk", &|_| 30)?,
                column("a", &|i| if i % lanes == 1 { 2 } else { 1 })?,
                column("b", &|_| 0)?,
                column("c", &|_| 1)?,
            ])?,
        )?;

        for live in [0, lanes, lanes + 1, lanes * lanes + 1] {
            let sql = format!(
                "select e.seq, d.id, e.a from events e
            join dim first_dim on e.fk=first_dim.id
            join dim d on e.fk=d.id and e.a=d.a and e.b=d.b and e.c=d.c
            where e.seq <= {live}"
            );
            let stmt = Parser::parse_sql(&GenericDialect, &sql)?.remove(0);
            let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
            let int = |units| ScalarValue::I32 { units, scale: 0 };
            let expected = (1..=live)
                .step_by(lanes as usize)
                .map(|i| vec![int(i), int(30), int(2)])
                .collect::<Vec<_>>();
            // Eight bindings require two residual passes and one payload per gather.
            for bindings in [8, 16] {
                let mut limits = gpu.limits();
                limits.max_storage_bindings = bindings;
                let physical = PhysicalPlanner::new(&catalog)
                    .with_limits(limits)
                    .plan(&logical)?;
                let compiled = compiler::compile(&physical, limits)?;
                let mut query = PreparedQuery::new(&gpu, compiled)?;
                for _ in 0..2 {
                    assert_eq!(
                        query.execute()?.rows,
                        expected,
                        "{live} rows, {bindings} bindings"
                    );
                }
            }
        }
        Ok(())
    }
}
