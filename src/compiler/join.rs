use super::{
    BufferId, BufferLayout, ColumnValue, MaterializedColumn, Relation, RelationColumn, RowCount,
    Rows, compact,
    compile::{Compiler, PipelineContext},
    expr,
    kernel::{Access, KernelBuilder},
    range, scan,
};
use crate::{
    DataType,
    query::physical::{Grid, JoinLookup, JoinPlan, JoinResiduals, JoinStrategy},
};
use anyhow::{Context, Result, ensure};

pub(super) enum Side {
    Build,
    Probe,
}

pub(super) fn key(
    kernel: &mut KernelBuilder,
    context: &PipelineContext<'_>,
    plan: &JoinPlan<'_>,
    side: Side,
) -> Result<String> {
    let id = match side {
        Side::Build => plan.build_key,
        Side::Probe => plan.probe_key,
    };
    let word = context.load_word(kernel, id, kernel.source_row)?;
    Ok(bucket(kernel, plan.lookup, &word, side))
}

pub(super) fn bucket(
    kernel: &mut KernelBuilder,
    lookup: JoinLookup,
    word: &str,
    side: Side,
) -> String {
    let base = kernel.parameter(lookup.base);
    if lookup.removed == 0 {
        return format!("({word} - {base})");
    }
    let shift = lookup.removed.count_ones();
    let low = kernel.parameter((1 << lookup.removed.trailing_zeros()) - 1);
    let mask = kernel.parameter(u32::MAX >> shift);
    let shift = kernel.parameter(shift);
    kernel.include(
        "fn packed_bucket(key: u32, low: u32, shift: u32, base: u32, mask: u32) -> u32 {
            let packed = (key & low) | ((key >> shift) & ~low);
            return (packed - base) & mask;
        }",
    );
    let bucket = format!("packed_bucket({word}, {low}, {shift}, {base}, {mask})");
    if matches!(side, Side::Probe) {
        // Otherwise two distinct probe keys could alias a single build slot.
        let removed = kernel.parameter(lookup.removed);
        let expected = kernel.parameter(lookup.expected);
        format!("select(0xffffffffu, {bucket}, ({word} & {removed}) == {expected})")
    } else {
        bucket
    }
}

struct Payload {
    side: Side,
    layout: BufferLayout,
    data_type: DataType,
    values: BufferId,
}

impl Payload {
    fn write(&self, kernel: &mut KernelBuilder, probe_row: &str, build_row: &str) -> Result<()> {
        let row = match self.side {
            Side::Build => build_row,
            Side::Probe => probe_row,
        };
        let (word, width) = kernel.load_fixed(self.layout, self.data_type, row)?;
        let dst = kernel.bind(self.values, Access::ReadWrite)?;
        if width == 1 {
            kernel.emit(format_args!("{dst}[dst] = {word};"));
        } else {
            kernel.emit(format_args!(
                "{dst}[2u*dst] = ({word}).x; {dst}[2u*dst+1u] = ({word}).y;"
            ));
        }
        Ok(())
    }
}

/// Each build key owns a disjoint run, so the probe capacity bounds the
/// result even when reservations complete in arbitrary order.
fn expand(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    plan: &JoinPlan<'_>,
    grid: Grid,
    payloads: &[Payload],
) -> Result<RowCount> {
    let (mut kernel, range::Run { end, current, key }) = range::lookup(
        compiler,
        build,
        plan,
        grid,
        Grid::block(build.rows.capacity),
    )?;
    let count = compiler.zeroed_scratch(4);
    let counter = kernel.bind(count, Access::Atomic)?;
    kernel.emit(format_args!(
        "let first = entry - 1u;
         let range_key = {key};
         var fact = first;
         while fact < {end} && {current} == range_key {{ fact++; }}
         if fact == first {{ continue; }}
         let stop = fact;
         let base = atomicAdd(&{counter}[0], stop - first);
         for (fact = first; fact < stop; fact++) {{
             let dst = base + (fact - first);"
    ));
    for payload in payloads {
        payload.write(&mut kernel, "fact", "row")?;
    }
    kernel.emit(format_args!("}}"));
    compiler.dispatches.push(kernel.finish()?);
    Ok(RowCount::Computed(count))
}

// Mix both words before probing. Slot zero holds a duplicate flag that
// travels with the normal output metadata, avoiding a separate submission.
const PAIR_HASH: &str = "
fn pair_hash(a: u32, b: u32) -> u32 {
    var h = a * 0x9e3779b9u ^ b * 0x85ebca6bu;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    return h ^ (h >> 15u);
}";

pub(super) fn build_table(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    plan: &JoinPlan<'_>,
) -> Result<BufferId> {
    ensure!(
        plan.lookup.buckets as u64 <= compiler.limits.max_storage_buffer_bytes / 4,
        "join lookup exceeds storage buffer limit"
    );
    let build_context =
        PipelineContext::new(build, compiler.context.definitions, compiler.context.inputs);
    let bytes = plan.lookup.buckets as u64 * 4;
    let table = if plan.pair.is_some() {
        let bytes = bytes + 4 + 4 * plan.pair_bitmap_words as u64;
        ensure!(
            bytes <= compiler.limits.max_storage_buffer_bytes,
            "pair table exceeds buffer limit"
        );
        compiler.allocate(bytes, super::Initialization::CheckedLookup)
    } else {
        compiler.zeroed_scratch(bytes)
    };
    let mut insert = KernelBuilder::new(Grid::block(build.rows.capacity))?;
    insert.guard_rows(build.rows.count)?;
    if !plan.build_predicates.is_empty() {
        let keep = expr::condition(&build_context, &plan.build_predicates, &mut insert)?;
        insert.emit(format_args!("if !({keep}) {{ continue; }}"));
    }
    if let Some((second, _)) = plan.pair {
        let lookup = insert.bind(table, Access::Atomic)?;
        let a = build_context.load_word(&mut insert, plan.build_key, "row")?;
        let b = build_context.load_word(&mut insert, second, "row")?;
        let x = build_context.load_word(&mut insert, plan.build_key, "other")?;
        let y = build_context.load_word(&mut insert, second, "other")?;
        let size = insert.parameter(plan.lookup.buckets as u32);
        insert.include(PAIR_HASH);
        insert.emit(format_args!(
            "
            let a = {a}; let b = {b};
            var slot = pair_hash(a,b) % {size};"
        ));
        if plan.pair_bitmap_words > 0 {
            // Mark the original slot even when a collision displaces the entry.
            insert.emit(format_args!(
                "atomicOr(&{lookup}[{size} + 1u + (slot >> 5u)], 1u << (slot & 31u));"
            ));
        }
        insert.emit(format_args!(
            "
            loop {{
                let claim = atomicCompareExchangeWeak(&{lookup}[slot+1u], 0u, row+1u);
                if claim.exchanged {{ break; }}
                if claim.old_value != 0u {{
                    let other = claim.old_value - 1u;
                    if {x} == a && {y} == b {{
                        atomicStore(&{lookup}[0], 1u);
                        break;
                    }}
                    slot = (slot + 1u) % {size};
                }}
            }}"
        ));
        compiler.dispatches.push(insert.finish()?);
        return Ok(table);
    }
    let bucket = key(&mut insert, &build_context, plan, Side::Build)?;
    if plan.semi {
        // Concurrent inner duplicates all publish the same membership bit.
        let lookup = insert.bind(table, Access::Atomic)?;
        insert.emit(format_args!("atomicStore(&{lookup}[{bucket}], 1u);"));
    } else {
        let lookup = insert.bind(table, Access::ReadWrite)?;
        insert.emit(format_args!("{lookup}[{bucket}] = row + 1u;"));
    }
    let build = insert.finish()?;
    if plan.prepare_lookup {
        ensure!(
            build.bindings.iter().all(|id| *id == table
                || matches!(
                    compiler.resources[id.0],
                    super::Resource::Existing(_) | super::Resource::Data(_)
                )),
            "prepared lookup requires immutable inputs"
        );
        compiler.resources[table.0] = super::Resource::Index {
            byte_len: bytes,
            build,
        };
    } else {
        compiler.dispatches.push(build);
    }

    Ok(table)
}

pub(super) struct Probe<'a> {
    pub join: &'a JoinPlan<'a>,
    pub table: BufferId,
}

impl Probe<'_> {
    fn lookup(&self, context: &PipelineContext<'_>, kernel: &mut KernelBuilder) -> Result<()> {
        if let Some((second, probe)) = self.join.pair {
            let a = context.load_word(kernel, self.join.probe_key, "row")?;
            let b = context.load_word(kernel, probe, "row")?;
            let build = context.build.context("pair lookup needs build columns")?;
            let source = PipelineContext::new(build, context.definitions, context.inputs);
            let x = source.load_word(kernel, self.join.build_key, "other")?;
            let y = source.load_word(kernel, second, "other")?;
            let size = kernel.parameter(self.join.lookup.buckets as u32);
            let lookup = kernel.bind(self.table, Access::Read)?;
            kernel.include(PAIR_HASH);
            kernel.emit(format_args!(
                "
                let a = {a}; let b = {b};
                var slot = pair_hash(a,b) % {size};"
            ));
            if self.join.pair_bitmap_words > 0 {
                kernel.emit(format_args!(
                    "if ({lookup}[{size} + 1u + (slot >> 5u)] & (1u << (slot & 31u))) != 0u {{"
                ));
            }
            kernel.emit(format_args!(
                "
                loop {{
                    let entry = {lookup}[slot+1u];
                    if entry == 0u {{ break; }}
                    let other = entry - 1u;
                    if {x} == a && {y} == b {{ hit = entry; break; }}
                    slot = (slot+1u) % {size};
                }}"
            ));
            if self.join.pair_bitmap_words > 0 {
                kernel.emit("}");
            }
            return Ok(());
        }
        let bucket = key(kernel, context, self.join, Side::Probe)?;
        let lookup = kernel.bind(self.table, Access::Read)?;
        let size = kernel.parameter(u32::try_from(self.join.lookup.buckets)?);
        kernel.emit(format_args!(
            "let bucket = {bucket};
             if bucket < {size} {{ hit = {lookup}[bucket]; }}"
        ));
        Ok(())
    }

    /// Mask misses instead of returning: reduction lanes must all reach barriers.
    pub(super) fn emit(
        &self,
        context: &PipelineContext<'_>,
        kernel: &mut KernelBuilder,
    ) -> Result<()> {
        let JoinResiduals::Probe(predicates) = &self.join.residuals else {
            anyhow::bail!("fused join requires single-pass residuals")
        };
        kernel.emit("var hit = 0u;");
        if !self.join.probe_predicates.is_empty() {
            let keep = expr::condition(context, &self.join.probe_predicates, kernel)?;
            kernel.emit(format_args!("if {keep} {{"));
        }
        self.lookup(context, kernel)?;
        if !self.join.probe_predicates.is_empty() {
            kernel.emit("}");
        }
        check_residuals(context, predicates, kernel)?;
        kernel.emit("let build_row = hit - 1u;");
        Ok(())
    }
}

fn check_residuals(
    context: &PipelineContext<'_>,
    predicates: &[&crate::query::expr::Expr],
    kernel: &mut KernelBuilder,
) -> Result<()> {
    if !predicates.is_empty() {
        let keep = expr::condition(context, predicates, kernel)?;
        kernel.emit(format_args!(
            "if hit != 0u {{
                let build_row = hit - 1u;
                if !({keep}) {{ hit = 0u; }}
            }}"
        ));
    }
    Ok(())
}

/// A unique build key or a membership-only lookup guarantees that each
/// probe contributes at most one output row.
pub(super) fn compile(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    plan: &JoinPlan<'_>,
    capacity: usize,
) -> Result<Relation> {
    let probe = compiler.context.input;
    let pair = PipelineContext {
        build: Some(build),
        ..compiler.context
    };
    let grid = Grid::block(capacity);
    let mut columns = Vec::new();
    let mut payloads = Vec::new();
    for &id in plan.columns {
        if plan.select_probe {
            columns.push(probe.column(id)?.clone());
            continue;
        }
        let (column, side) = match probe.column(id) {
            Ok(c) => (c, Side::Probe),
            Err(_) => (build.column(id)?, Side::Build),
        };
        // Matching keys are equal. Read the probe's key in its own storage
        // format so a key-only build needs no row IDs during gather.
        let (source, side) = if id == plan.build_key && plan.strategy == JoinStrategy::Direct {
            (probe.column(plan.probe_key)?, Side::Probe)
        } else {
            (column, side)
        };
        let value = source
            .value
            .stored()
            .context("expected stored join column")?;
        // Packed values (including packed i64) occupy a single word after
        // unpacking. Preserve the actual stored width for result decoding.
        let bits = match value.layout {
            BufferLayout::Words { bits, .. } => bits.max(32),
            BufferLayout::Aggregate { is_count, .. } => {
                if !is_count && column.field.data_type.fixed_width_bytes() == Some(8) {
                    64
                } else {
                    32
                }
            }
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
            payloads.push(Payload {
                side,
                layout: value.layout,
                data_type: column.field.data_type,
                values,
            });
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
        let build_context =
            PipelineContext::new(build, compiler.context.definitions, compiler.context.inputs);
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
        capacity as u64 <= compiler.limits.max_storage_buffer_bytes / 4,
        "join scratch exceeds storage buffer limit"
    );
    ensure!(
        probe.rows.indices.is_none() && build.rows.indices.is_none(),
        "expected materialized join inputs"
    );
    if plan.strategy == JoinStrategy::Ordered {
        output.rows.count = expand(compiler, build, plan, grid, &payloads)?;
        return Ok(output);
    }
    let table = build_table(compiler, build, plan)?;

    // Mark matches in probe order and save the build row for the gather.
    let bitmap = compiler.scratch(capacity.div_ceil(32) as u64 * 4);
    let offsets = compiler.scratch(grid.blocks() as u64 * 4);
    let matches = payloads
        .iter()
        .any(|p| matches!(p.side, Side::Build))
        .then(|| compiler.scratch(capacity as u64 * 4));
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
    Probe { join: plan, table }.lookup(&pair, &mut mark)?;
    match &plan.residuals {
        JoinResiduals::Probe(predicates) => {
            check_residuals(&pair, predicates, &mut mark)?;
            if let Some(matches) = matches {
                let ids = mark.bind(matches, Access::ReadWrite)?;
                mark.emit(format_args!("if hit != 0u {{ {ids}[row] = hit - 1u; }}"));
            }
            mark.emit("}");
            compiler
                .dispatches
                .push(compact::select(mark, "hit != 0u", bitmap, offsets)?);
        }
        JoinResiduals::Filter(passes) => {
            // Record every lane, including misses. Keep the one-based lookup
            // encoding until all predicates have had a chance to reject it.
            let matches = matches.unwrap_or_else(|| compiler.scratch(capacity as u64 * 4));
            let ids = mark.bind(matches, Access::ReadWrite)?;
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

    if plan.select_probe {
        let indices = compiler.scratch(capacity as u64 * 4);
        let mut gather = KernelBuilder::new(grid)?;
        gather.guard_rows(rows)?;
        compact::selected(&mut gather, grid.lanes, bitmap, offsets)?;
        let dest = gather.bind(indices, Access::ReadWrite)?;
        gather.emit(format_args!("{dest}[dst] = row;"));
        compiler.dispatches.push(gather.finish()?);
        output.rows.indices = Some(indices);
        output.rows.source_count = Some(rows);
    }
    // Bitmap, offsets, match IDs, parameters and an optional live count.
    let fixed = 4 + usize::from(matches!(rows, RowCount::Computed(_)));
    let batch = compiler.limits.max_storage_bindings.saturating_sub(fixed) / 2;
    ensure!(batch > 0, "insufficient join bindings");
    for chunk in payloads.chunks(batch) {
        let mut gather = KernelBuilder::new(grid)?;
        gather.guard_rows(rows)?;
        compact::selected(&mut gather, grid.lanes, bitmap, offsets)?;
        if let Some(matches) = matches {
            let ids = gather.bind(matches, Access::Read)?;
            gather.emit(format_args!("let build_row = {ids}[row];"));
        }
        for payload in chunk {
            payload.write(&mut gather, "row", "build_row")?;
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
            physical::{JoinResiduals, JoinStrategy, Output, PhysicalPlanner},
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

    const FUSED_CASES: &[&str] = &[
        "select count(*), sum(f.seq + d.a), min(d.id), max(f.b), avg(f.seq)
         from facts f join dim d on f.fk=d.id and f.b=d.b where f.seq>1 and d.a>0",
        "select d.a, f.b, sum(d.id), count(*), sum(f.seq)
         from facts f join dim d on f.fk=d.id and f.v>d.v group by d.a,f.b order by d.a,f.b",
        "select count(*), sum(d.a) from facts f join dim d on f.fk=d.id where f.seq<0",
        "select count(*),sum(d.a) from facts f join dim d on f.fk=d.id
         join dim e on f.fk=e.id and d.a=e.a where f.seq>2",
    ];

    fn aggregate_plan(
        catalog: &Catalog,
        sql: &str,
        limits: crate::gpu::GpuLimits,
        fuse: bool,
    ) -> Result<CompiledPlan> {
        use crate::query::physical::GroupStrategy;
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(catalog).try_bind(&statement)?);
        let mut planner = PhysicalPlanner::new(catalog).with_limits(limits);
        if !fuse {
            planner = planner.with_group_strategy(GroupStrategy::Dense);
        }
        let physical = planner.plan(&logical)?;
        assert_eq!(
            physical
                .pipelines
                .iter()
                .any(|p| matches!(p.output, Output::DirectJoinAggregate { .. })),
            fuse,
            "{sql}"
        );
        let plan = compiler::compile(&physical, limits)?;
        snapshot::render(&plan);
        Ok(plan)
    }

    #[test]
    fn only_scan_local_builds_can_run_during_preparation() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut catalog = catalog(&gpu)?;
        let ids: Vec<i32> = (0..1024).collect();
        catalog.register(
            "keys",
            Table::new([Column::upload_fixed(
                &gpu,
                Field {
                    name: "id".into(),
                    data_type: DataType::integer(IntegerType::I32, 0),
                },
                &ids,
            )?])?,
        )?;
        for (predicate, expected) in [("k.id > 5", true), ("k.id in (select id from dim)", false)] {
            let sql =
                format!("select count(*) from facts f join keys k on f.fk=k.id where {predicate}");
            let plan = aggregate_plan(&catalog, &sql, gpu.limits(), true)?;
            assert_eq!(
                plan.resources
                    .iter()
                    .any(|r| matches!(r, compiler::Resource::Index { .. })),
                expected,
                "{sql}"
            );
        }
        Ok(())
    }

    #[test]
    fn key_only_build_skips_match_ids() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = catalog(&gpu)?;
        for (payload, buffers) in [("d.id", 1), ("d.a", 2)] {
            let sql = format!("select {payload} from facts f join dim d on f.fk=d.id");
            let plan = aggregate_plan(&catalog, &sql, gpu.limits(), false)?;
            // Seven probe rows need one payload buffer and, only for a
            // non-key build payload, a second buffer of build row IDs.
            assert_eq!(
                plan.resources
                    .iter()
                    .filter(|r| matches!(r, compiler::Resource::Scratch { byte_len: 28, .. }))
                    .count(),
                buffers
            );
        }
        Ok(())
    }

    #[test]
    fn direct_aggregation_skips_gather() -> Result<()> {
        let gpu = GpuContext::noop();
        let catalog = catalog(&gpu)?;
        let mut limits = gpu.limits();
        limits.max_storage_bindings = 16;
        for sql in FUSED_CASES {
            let fused = aggregate_plan(&catalog, sql, limits, true)?;
            let ordinary = aggregate_plan(&catalog, sql, limits, false)?;
            assert!(fused.dispatches.len() < ordinary.dispatches.len());
        }
        Ok(())
    }

    #[test]
    fn direct_aggregation_respects_device_limits() -> Result<()> {
        let gpu = GpuContext::noop();
        let sql = "select sum(f.seq),sum(f.a),sum(d.a),sum(d.b),sum(d.c)
                   from facts f join dim d on f.fk=d.id";
        let catalog = catalog(&gpu)?;
        let statement = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&statement)?);
        for bindings in [8, 9] {
            let mut limits = gpu.limits();
            limits.max_storage_bindings = bindings;
            let physical = PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)?;
            let fused = physical
                .pipelines
                .iter()
                .any(|p| matches!(p.output, Output::DirectJoinAggregate { .. }));
            assert_eq!(fused, bindings == 9);
            snapshot::render(&compiler::compile(&physical, limits)?);
            if fused {
                // A plan may be compiled against tighter limits than it was planned with.
                limits.max_storage_buffer_bytes = 4;
                let err = compiler::compile(&physical, limits).unwrap_err();
                assert!(
                    err.to_string()
                        .contains("join lookup exceeds storage buffer limit"),
                    "{err}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn direct_aggregation_matches_materialized_joins_on_reuse() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = catalog(&gpu)?;
        for sql in FUSED_CASES {
            let ordinary = aggregate_plan(&catalog, sql, gpu.limits(), false)?;
            let expected = PreparedQuery::new(&gpu, ordinary)?.execute()?.rows;
            let mut fused =
                PreparedQuery::new(&gpu, aggregate_plan(&catalog, sql, gpu.limits(), true)?)?;
            for _ in 0..3 {
                assert_eq!(fused.execute()?.rows, expected, "{sql}");
            }
        }
        Ok(())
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
    fn composite_lookup_checks_binding_and_storage_limits() -> Result<()> {
        let catalog = catalog(&GpuContext::noop())?;
        let sql = "select l.id from dim l join dim r on l.a=r.a and l.b=r.b";
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(&catalog).try_bind(&stmt)?);
        let limits = crate::gpu::GpuLimits {
            max_storage_bindings: 9,
            ..Default::default()
        };
        let planner = |limits| {
            PhysicalPlanner::new(&catalog)
                .with_limits(limits)
                .plan(&logical)
        };
        compiler::compile(&planner(limits)?, limits)?;
        for (bindings, bytes, message) in [(8, 1024, "bindings"), (9, 24, "pair table")] {
            let limits = crate::gpu::GpuLimits {
                max_storage_bindings: bindings,
                max_storage_buffer_bytes: bytes,
                ..limits
            };
            assert!(planner(limits).unwrap_err().to_string().contains(message));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn pair_lookups_match_both_components_and_reject_duplicate_build_pairs() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let catalog = catalog(&gpu)?;
        let mut query = crate::execution::prepare(
            &gpu,
            &catalog,
            "select f.seq, d.id from facts f join dim d on f.a=d.a and f.b=d.b order by f.seq",
        )?;
        for _ in 0..2 {
            let rows = query.execute()?.rows;
            assert_eq!(
                rows,
                [[3, 20], [4, 20], [5, 10], [6, 30], [7, 10]]
                    .map(|row| row.map(|units| ScalarValue::I32 { units, scale: 0 }))
            );
        }
        let mut duplicate = crate::execution::prepare(
            &gpu,
            &catalog,
            "select count(*) from facts l join facts r on l.a=r.a and l.b=r.b",
        )?;
        for _ in 0..2 {
            assert!(
                duplicate
                    .execute()
                    .unwrap_err()
                    .to_string()
                    .contains("unique build pairs")
            );
        }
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

    fn runs(gpu: &GpuContext, keys: &[u32]) -> Result<Catalog> {
        let mut catalog = Catalog::default();
        let field = |name: &str| Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        };
        // Keys 9..12 would collide with 1..4 if compressed slots were
        // accepted without checking the constant bits.
        catalog.register(
            "dim",
            Table::new([
                Column::upload_packed(gpu, field("id"), &[33, 34, 35, 36, 1, 2, 3, 4])?,
                Column::upload_fixed(gpu, field("weight"), &[10i32, 20, 30, 40, 50, 60, 70, 80])?,
            ])?,
        )?;
        catalog.register(
            "facts",
            Table::new([
                Column::upload_packed(gpu, field("fk"), keys)?,
                Column::upload_fixed(gpu, field("v"), &vec![1i32; keys.len()])?,
            ])?,
        )?;
        Ok(catalog)
    }

    fn chained_groups(gpu: &GpuContext, bindings: usize, empty: bool) -> Result<CompiledPlan> {
        let keys = (1..=36)
            .filter(|&i| i != 34)
            .flat_map(|i| [i, i])
            .collect::<Vec<_>>();
        let catalog = runs(gpu, &keys)?;
        let sql = format!(
            "select f.v, count(*), sum(d.weight), sum(e.id), sum(e.weight)
            from dim d join facts f on d.id=f.fk
            join dim e on f.v=e.id and d.weight <= e.weight
            where d.id >= {} group by f.v",
            if empty { 37 } else { 33 }
        );
        let mut limits = gpu.limits();
        limits.max_storage_bindings = bindings;
        let compiled = aggregate_plan(&catalog, &sql, limits, true)?;
        assert!(
            compiled
                .resources
                .iter()
                .any(|r| matches!(r, compiler::Resource::Index { .. }))
        );
        Ok(compiled)
    }

    #[test]
    fn streamed_expansion_respects_the_combined_binding_budget() -> Result<()> {
        let gpu = GpuContext::noop();
        let separate = chained_groups(&gpu, 9, false)?;
        let streamed = chained_groups(&gpu, 10, false)?;
        assert_eq!(streamed.dispatches.len() + 1, separate.dispatches.len());
        assert!(streamed.resources.len() < separate.resources.len());
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn streamed_expansion_handles_missing_runs_and_empty_groups() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        for empty in [false, true] {
            let separate = chained_groups(&gpu, 9, empty)?;
            let expected = PreparedQuery::new(&gpu, separate)?.execute()?.rows;
            assert_eq!(expected.is_empty(), empty);
            let mut query = PreparedQuery::new(&gpu, chained_groups(&gpu, 16, empty)?)?;
            for _ in 0..3 {
                assert_eq!(query.execute()?.rows, expected);
            }
        }
        Ok(())
    }

    const SUM: &str = "select sum(v + weight) from dim join facts on id=fk where id>=33";

    fn join_plan(
        gpu: &GpuContext,
        catalog: &Catalog,
        sql: &str,
        bindings: usize,
        expected: JoinStrategy,
    ) -> Result<CompiledPlan> {
        let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
        let logical = optimizer(Binder::new(catalog).try_bind(&stmt)?);
        let mut limits = gpu.limits();
        limits.max_storage_bindings = bindings;
        let plan = PhysicalPlanner::new(catalog)
            .with_limits(limits)
            .plan(&logical)?;
        let (Output::Join(join) | Output::DirectJoinAggregate { join, .. }) =
            &plan.pipelines[2].output
        else {
            panic!("expected a join or a direct join aggregate")
        };
        assert_eq!(join.strategy, expected, "{sql}");
        let compiled = compiler::compile(&plan, limits)?;
        assert_eq!(
            compiled
                .resources
                .iter()
                .any(|r| matches!(r, compiler::Resource::Index { .. })),
            expected == JoinStrategy::Ordered
        );
        Ok(compiled)
    }

    #[test]
    fn expansion_requires_short_sorted_runs_and_an_unordered_consumer() -> Result<()> {
        let gpu = GpuContext::noop();
        let mut sorted = (1..=36).flat_map(|id| [id, id]).collect::<Vec<_>>();
        let catalog = runs(&gpu, &sorted)?;
        snapshot::render(&join_plan(&gpu, &catalog, SUM, 16, JoinStrategy::Ordered)?);
        join_plan(&gpu, &catalog, SUM, 8, JoinStrategy::Direct)?;
        for sql in [
            "select v from dim join facts on id=fk where id>=33 limit 2",
            "select weight from dim join facts on id=fk where id>=33",
            "select sum(v) from dim join facts on id=fk and v<weight where id>=33",
            "select sum(v) from dim join facts on id=fk where id>=33 and v>0",
        ] {
            join_plan(&gpu, &catalog, sql, 16, JoinStrategy::Direct)?;
        }
        sorted.swap(0, 2);
        join_plan(&gpu, &runs(&gpu, &sorted)?, SUM, 16, JoinStrategy::Direct)?;
        join_plan(
            &gpu,
            &runs(&gpu, &[36; 257])?,
            SUM,
            16,
            JoinStrategy::Direct,
        )?;
        let dense = (1..=4)
            .chain(33..=36)
            .flat_map(|id| [id, id])
            .collect::<Vec<_>>();
        join_plan(
            &gpu,
            &runs(&gpu, &dense)?,
            "select sum(v) from dim join facts on id=fk",
            16,
            JoinStrategy::Direct,
        )?;
        Ok(())
    }

    #[test]
    #[ignore = "requires a gpu"]
    fn expansion_matches_direct_for_gaps_aliases_and_empty_results() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::try_new())?;
        let keys = (1..=36)
            .filter(|&i| i != 34)
            .flat_map(|i| [i, i])
            .collect::<Vec<_>>();
        let catalog = runs(&gpu, &keys)?;
        for sql in [
            SUM,
            "select sum(v + weight) from dim join facts on id=fk where id<=4",
            "select sum(v + weight) from dim join facts on id=fk where id=34",
        ] {
            let direct = join_plan(&gpu, &catalog, sql, 8, JoinStrategy::Direct)?;
            let ordered = join_plan(&gpu, &catalog, sql, 16, JoinStrategy::Ordered)?;
            let expected = PreparedQuery::new(&gpu, direct)?.execute()?.rows;
            let mut query = PreparedQuery::new(&gpu, ordered)?;
            for _ in 0..3 {
                assert_eq!(query.execute()?.rows, expected, "{sql}");
            }
        }
        Ok(())
    }
}
