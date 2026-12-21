use super::PreparedQuery;
use crate::{
    catalog::Catalog,
    compiler::compile,
    gpu::GpuContext,
    query::{
        binder::Binder,
        optimizer::{optimizer, reorder_joins},
        physical::{LateText, PhysicalPlanner},
    },
};
use anyhow::{Result, bail};
use sqlparser::{dialect::GenericDialect, parser::Parser};

pub fn prepare<'a>(gpu: &'a GpuContext, catalog: &Catalog, sql: &str) -> Result<PreparedQuery<'a>> {
    let statements = Parser::parse_sql(&GenericDialect, sql)?;
    let [statement] = statements.as_slice() else {
        bail!("expected one query");
    };

    let mut logical = Binder::new(catalog).try_bind(statement)?;
    let late_text = LateText::extract(&mut logical, catalog);
    let logical = optimizer(logical);
    let planner = PhysicalPlanner::new(catalog).with_limits(gpu.limits());
    let lower = |plan| {
        let mut physical = planner.plan(plan)?;
        physical.late_text = late_text.clone();
        compile(&physical, gpu.limits())
    };
    // Estimates cannot guarantee a direct-address lookup or a legal binding
    // layout. Retry the written order before allocating any GPU resources.
    let compiled = match reorder_joins(&logical, catalog).as_ref().map(lower) {
        Some(Ok(compiled)) => compiled,
        _ => lower(&logical)?,
    };

    PreparedQuery::new(gpu, compiled)
}
