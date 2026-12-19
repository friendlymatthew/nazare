use super::*;
use crate::{
    ScalarValue,
    execution::prepare,
    gpu::GpuContext,
    query::{binder::Binder, optimizer::optimizer, physical::PhysicalPlanner},
    storage::{Field, Table},
};
use anyhow::Result;
use sqlparser::{dialect::GenericDialect, parser::Parser};

fn bind(catalog: &Catalog, sql: &str) -> Result<LogicalPlan> {
    let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
    Ok(optimizer(Binder::new(catalog).try_bind(&stmt)?))
}

fn int(gpu: &GpuContext, name: &str, values: &[i32]) -> Result<Column> {
    Column::upload_fixed(
        gpu,
        Field {
            name: name.into(),
            data_type: DataType::integer(IntegerType::I32, 0),
        },
        values,
    )
}

#[test]
fn equivalence_merges_disjoint_chains_and_detects_cycles() {
    let [a, b, c, d, e] = [1, 2, 3, 4, 5].map(ColumnId::test);
    let mut classes = Equalities::default();
    assert!(classes.connect(d, c));
    assert!(classes.connect(b, a));
    assert!(!classes.equivalent(a, d));
    assert!(classes.connect(d, b));
    assert!(classes.equivalent(a, c));
    assert!(!classes.connect(c, a));
    assert!(!classes.equivalent(a, e));
}

#[test]
fn region_filter_reaches_customer_through_supplier_equality() -> Result<()> {
    let gpu = GpuContext::noop();
    let mut catalog = Catalog::default();
    let col = |name, values: &[i32]| int(&gpu, name, values);
    catalog.register(
        "region",
        Table::new([
            col("r_regionkey", &[1, 2])?,
            Column::upload_dictionary(&gpu, "r_name", &["ASIA", "EUROPE"])?,
        ])?,
    )?;
    catalog.register(
        "nation",
        Table::new([
            col("n_nationkey", &[1, 2, 3, 4])?,
            col("n_regionkey", &[1, 1, 2, 2])?,
            Column::upload_dictionary(&gpu, "n_name", &["a", "b", "c", "d"])?,
        ])?,
    )?;
    catalog.register(
        "customer",
        Table::new([
            col("c_custkey", &(1..=16).collect::<Vec<_>>())?,
            col("c_nationkey", &[1, 2, 3, 4].repeat(4))?,
        ])?,
    )?;
    catalog.register(
        "orders",
        Table::new([
            col("o_orderkey", &(1..=64).collect::<Vec<_>>())?,
            col("o_custkey", &(1..=16).cycle().take(64).collect::<Vec<_>>())?,
            Column::upload_fixed(
                &gpu,
                Field {
                    name: "o_orderdate".into(),
                    data_type: DataType::Date,
                },
                &[8000i32, 9000, 9500, 10000].repeat(16),
            )?,
        ])?,
    )?;
    catalog.register(
        "lineitem",
        Table::new([
            col(
                "l_orderkey",
                &(1..=64).cycle().take(256).collect::<Vec<_>>(),
            )?,
            col("l_suppkey", &[1, 2, 3, 4].repeat(64))?,
            col("l_extendedprice", &[10; 256])?,
            col("l_discount", &[0; 256])?,
        ])?,
    )?;
    catalog.register(
        "supplier",
        Table::new([
            col("s_suppkey", &(1..=8).collect::<Vec<_>>())?,
            col("s_nationkey", &[1, 2, 3, 4].repeat(2))?,
        ])?,
    )?;

    let logical = bind(
        &catalog,
        include_str!("../../../../benches/queries/tpch/q5.sql"),
    )?;
    let mut reordered = reorder_joins(&logical, &catalog).expect("lower cost order");
    let mut graph = Graph::default();
    graph
        .collect(join_root(&mut reordered).unwrap(), &catalog)
        .unwrap();
    let names = graph
        .inputs
        .iter()
        .map(|input| {
            let mut node = input.plan;
            while let LogicalPlan::Filter { input, .. } = node {
                node = input;
            }
            let LogicalPlan::Scan { qualifier, .. } = node else {
                unreachable!()
            };
            qualifier.as_str()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "region", "nation", "customer", "orders", "lineitem", "supplier"
        ]
    );
    assert_eq!(graph.keys.len(), 6);
    assert_eq!(graph.inputs[0].rows, 1.);
    assert!((graph.inputs[3].rows - 64. * 365. / 2001.).abs() < 1e-9);
    assert!(reorder_joins(&reordered, &catalog).is_none());
    PhysicalPlanner::new(&catalog)
        .plan(&reordered)?
        .validate()?;
    Ok(())
}

#[test]
#[ignore = "requires a gpu"]
fn sparse_inferred_lookup_falls_back_to_the_written_order() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    let sparse = [i32::MIN, 0, i32::MAX];
    catalog.register(
        "a",
        Table::new([int(&gpu, "fk", &[1; 64])?, int(&gpu, "cid", &[1; 64])?])?,
    )?;
    catalog.register(
        "b",
        Table::new([
            int(&gpu, "id", &[1, 2, 3, 4, 5, 6])?,
            int(&gpu, "k", &sparse.repeat(2))?,
        ])?,
    )?;
    catalog.register(
        "c",
        Table::new([int(&gpu, "id", &[1, 2, 3])?, int(&gpu, "k", &sparse)?])?,
    )?;
    let sql = "select count(*) from a,b,c where a.fk=b.id and a.cid=c.id and b.k=c.k";
    let logical = bind(&catalog, sql)?;
    let alternative = reorder_joins(&logical, &catalog).unwrap();
    let error = PhysicalPlanner::new(&catalog)
        .plan(&alternative)
        .unwrap_err();
    assert!(format!("{error:#}").contains("sparse"));
    assert_eq!(
        prepare(&gpu, &catalog, sql)?.execute()?.rows,
        [[ScalarValue::from(64u64)]]
    );
    Ok(())
}

#[test]
#[ignore = "requires a gpu"]
fn reordered_aliases_keep_cross_input_predicates_and_output_order() -> Result<()> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let mut catalog = Catalog::default();
    catalog.register("dim", Table::new([int(&gpu, "id", &[1, 2, 3, 4])?])?)?;
    catalog.register(
        "facts",
        Table::new([
            int(&gpu, "x", &[1, 2, 3, 4, 1, 1, 1, 5])?,
            int(&gpu, "y", &[2, 1, 2, 1, 1, 2, 3, 2])?,
        ])?,
    )?;
    let sql = "select b.id, a.id from facts f
               join dim a on a.id=f.x
               join dim b on b.id=f.y and a.id<b.id where 2>=b.id";
    let logical = bind(&catalog, sql)?;
    let alternative = reorder_joins(&logical, &catalog).unwrap();
    let physical = PhysicalPlanner::new(&catalog).plan(&alternative)?;
    let compiled = crate::compiler::compile(&physical, gpu.limits())?;
    let rows = crate::execution::PreparedQuery::new(&gpu, compiled)?
        .execute()?
        .rows;
    let expected = vec![vec![ScalarValue::from(2i32), ScalarValue::from(1i32)]; 2];
    assert_eq!(rows, expected);

    // An unsupported filter estimate leaves the existing plan in place.
    let unknown = bind(&catalog, &sql.replace("2>=b.id", "b.id<>3"))?;
    assert!(reorder_joins(&unknown, &catalog).is_none());
    Ok(())
}
