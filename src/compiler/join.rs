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
