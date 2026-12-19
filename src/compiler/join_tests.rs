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
