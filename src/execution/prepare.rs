use super::PreparedQuery;
use crate::{
    catalog::Catalog,
    compiler::compile,
    gpu::GpuContext,
    query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
};
use anyhow::{Result, bail};
use sqlparser::{dialect::GenericDialect, parser::Parser};

pub fn prepare<'a>(gpu: &'a GpuContext, catalog: &Catalog, sql: &str) -> Result<PreparedQuery<'a>> {
    let statements = Parser::parse_sql(&GenericDialect, sql)?;
    let [statement] = statements.as_slice() else {
        bail!("expected one query");
    };

    let logical = optimizer(Binder::new(catalog).try_bind(statement)?);
    let physical = PhysicalPlanner::new(catalog)
        .with_limits(gpu.limits())
        .plan(&logical)?;

    PreparedQuery::new(gpu, compile(&physical, gpu.limits())?)
}
