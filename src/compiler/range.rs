//! A prepared directory maps a key to the first row of its immutable probe
//! run. Both expansion and reduction drive lookups from live build rows.
use super::{
    BufferId, BufferLayout, Relation, Resource,
    compile::{Compiler, PipelineContext},
    expr,
    join::{self, Side},
    kernel::{Access, KernelBuilder},
};
use crate::query::physical::{Grid, JoinPlan};
use anyhow::{Result, ensure};

/// Both loop forms must stop at the probe boundary or a key change.
/// A compressed slot alone does not prove a hit.
pub(super) struct Run {
    pub end: String,
    pub current: String,
    pub key: String,
}

impl Run {
    /// Continue advances the fact row. Workgroup barriers belong outside this loop.
    pub fn begin(self, kernel: &mut KernelBuilder) {
        let Self { end, current, key } = self;
        kernel.emit(format_args!(
            "for (var fact = entry - 1u; fact < {end}; fact++) {{
                if {current} != {key} {{ break; }}"
        ));
        kernel.source_row = "fact";
    }
}

/// Skip empty slots and expose the one-based entry to the probe loop.
pub(super) fn lookup(
    compiler: &mut Compiler<'_>,
    build: &Relation,
    join: &JoinPlan<'_>,
    index_grid: Grid,
    build_grid: Grid,
) -> Result<(KernelBuilder, Run)> {
    let probe = compiler.context.input;
    let index = range_index(compiler, join, index_grid)?;
    let mut kernel = KernelBuilder::new(build_grid)?;
    kernel.guard_rows(build.rows.count)?;
    let context =
        PipelineContext::new(build, compiler.context.definitions, compiler.context.inputs);
    if !join.build_predicates.is_empty() {
        let keep = expr::condition(&context, &join.build_predicates, &mut kernel)?;
        kernel.emit(format_args!("if !({keep}) {{ continue; }}"));
    }
    let slot = join::key(&mut kernel, &context, join, Side::Build)?;
    let directory = kernel.bind(index, Access::Read)?;
    let key = context.load_word(&mut kernel, join.build_key, "row")?;
    let current = compiler
        .context
        .load_word(&mut kernel, join.probe_key, "fact")?;
    let end = kernel.parameter(u32::try_from(probe.rows.capacity)?);
    kernel.emit(format_args!(
        "let entry = {directory}[{slot}];
        if entry == 0u {{ continue; }}"
    ));
    Ok((kernel, Run { end, current, key }))
}

fn range_index(compiler: &mut Compiler<'_>, join: &JoinPlan<'_>, grid: Grid) -> Result<BufferId> {
    let byte_len = join.lookup.buckets as u64 * 4;
    ensure!(
        byte_len <= compiler.limits.max_storage_buffer_bytes,
        "join index exceeds buffer limit"
    );
    let BufferLayout::Words { values, .. } = compiler.context.column(join.probe_key)?.layout else {
        anyhow::bail!("expected stored range key")
    };
    ensure!(
        matches!(compiler.resources[values.0], Resource::Existing(_)),
        "range index requires immutable input"
    );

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
    let slot = join::key(&mut kernel, &compiler.context, join, Side::Probe)?;
    let n = kernel.parameter(u32::try_from(join.lookup.buckets)?);
    let index = BufferId(compiler.resources.len());
    let out = kernel.bind(index, Access::ReadWrite)?;
    kernel.emit(format_args!(
        "let slot = {slot};
        if slot < {n} {{ {out}[slot] = row + 1u; }}"
    ));
    compiler.resources.push(Resource::Index {
        byte_len,
        build: kernel.finish()?,
    });
    Ok(index)
}
