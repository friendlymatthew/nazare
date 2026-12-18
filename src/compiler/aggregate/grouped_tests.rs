use crate::{
    DataType, IntegerType, ScalarValue,
    catalog::Catalog,
    compiler::{self, CompiledPlan, snapshot},
    execution::PreparedQuery,
    gpu::GpuContext,
    query::{
        binder::Binder,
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
    let stmt = Parser::parse_sql(&GenericDialect, sql)?.remove(0);
    let logical = optimizer(Binder::new(catalog).try_bind(&stmt)?);
    let physical = PhysicalPlanner::new(catalog)
        .with_group_strategy(strategy)
        .with_limits(gpu.limits())
        .plan(&logical)?;
    compiler::compile(&physical, gpu.limits())
}

#[test]
fn validate_group_shaders_without_gpu() -> Result<()> {
    let gpu = GpuContext::noop();
    let catalog = items(&gpu, 100)?;
    for strategy in STRATEGIES {
        let compiled = compile(&gpu, &catalog, strategy, QUERY)?;
        snapshot::render(&compiled);
        let compiler::OutputLayout::Aggregate { keys, states, .. } = &compiled.output else {
            unreachable!()
        };
        assert_eq!(keys.len(), 2);
        assert_eq!(states.len(), 4);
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
            let rows = query.execute()?.rows;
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
        let rows = query.execute()?.rows;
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
        assert!(
            PreparedQuery::new(&gpu, compiled)?
                .execute()?
                .rows
                .is_empty()
        );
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
            Column::upload_dictionary(&gpu, "region", &["east", "west", "east", "west", "east"])?,
            Column::upload_dictionary(&gpu, "category", &["a", "a", "a", "b", "b"])?,
            Column::upload_fixed(&gpu, field("price", IntegerType::I32), &[2i32, 7, 3, 2, 9])?,
            Column::upload_packed(&gpu, field("quantity", IntegerType::I32), &[10, 5, 7, 9, 3])?,
        ])?,
    )?;
    let sql = "select region, category, count(*), sum(price * quantity),
        avg(price * quantity), min(price), max(price)
        from orders where quantity > 5 group by region, category";
    for strategy in STRATEGIES {
        let compiled = compile(&gpu, &catalog, strategy, sql)?;
        let aggregate = &compiled.dispatches[compiled.dispatches.len() - 2];
        assert_eq!(aggregate.source.matches("let expr").count(), 2);
        let rows = PreparedQuery::new(&gpu, compiled)?.execute()?.rows;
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
