use anyhow::{Context, Result, ensure};
use nazare::Database;

#[path = "../benches/harness/mod.rs"]
pub mod harness;
use harness::{Worker, clickbench, tpch};

fn check(db: &Database<'_>, duckdb: &mut Worker, q: u32, sql: &str) -> Result<()> {
    let prepared = db.prepare(sql)?;

    // Public plan inspection must work for nested queries as well as simple scans.
    let _ = prepared.plan();
    let result = pollster::block_on(prepared.execute())?;

    duckdb.verify(q, sql, &result.rows)
}

#[test]
fn tpch() -> Result<()> {
    let folder = harness::folder("NAZARE_TPCH", "data/tpch/sf1/ordered")?;
    let gpu = pollster::block_on(tpch::context(&folder, wgpu::Features::SHADER_INT64))?;

    let mut db = Database::new(&gpu)?;
    let mut queries = pollster::block_on(tpch::load(&gpu, &mut db, &folder))?;

    queries.sort_by_key(|&(q, _)| q);

    ensure!(
        queries.iter().map(|x| x.0).eq(1..=22),
        "expected TPC-H Q1–22"
    );

    let mut duckdb = Worker::duckdb("tpch", &folder)?;

    for (q, sql) in queries {
        check(&db, &mut duckdb, q, sql).with_context(|| format!("TPC-H Q{q}"))?;
    }

    Ok(())
}

#[test]
fn clickbench() -> Result<()> {
    let folder = harness::folder("NAZARE_HITS", "data/clickbench")?;
    let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
    let mut db = Database::new(&gpu)?;

    pollster::block_on(clickbench::load(&gpu, &mut db, &folder))?;

    let mut duckdb = Worker::duckdb("clickbench", &folder)?;

    // Only these official statements use columns in the eight-field projection.
    let official = harness::queries::clickbench::COMPATIBILITY;

    for q in [1, 30] {
        let sql = official
            .lines()
            .nth(q - 1)
            .context("missing ClickBench SQL")?;

        check(&db, &mut duckdb, q as u32, sql).with_context(|| format!("ClickBench Q{q}"))?;
    }

    for (q, sql) in harness::queries::clickbench::analytical() {
        check(&db, &mut duckdb, q, sql).with_context(|| format!("ClickBench analytical Q{q}"))?;
    }

    Ok(())
}

#[test]
fn composition() -> Result<()> {
    let folder = std::path::Path::new("tests/composition");
    let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
    let mut db = Database::new(&gpu)?;

    pollster::block_on(clickbench::load(&gpu, &mut db, folder))?;

    let mut duckdb = Worker::duckdb("clickbench", folder)?;
    let queries = include_str!("composition/queries.sql");

    assert_eq!(queries.lines().count(), 27);

    for (i, sql) in queries.lines().enumerate() {
        let q = i as u32 + 1;
        let direct =
            pollster::block_on(db.sql(sql)).with_context(|| format!("query {q}: {sql}"))?;
        let plan = db.prepare(sql)?;

        assert_eq!(direct, pollster::block_on(plan.execute())?, "{sql}");

        // preserve the decimal point for integral floating point values in the native API
        let rows = direct
            .rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|v| match v {
                        nazare::SqlValue::Float(x) => format!("{x:?}"),
                        other => other.to_string(),
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();

        duckdb
            .verify(q, sql, &rows)
            .with_context(|| format!("query {q}: {sql}"))?;
    }

    Ok(())
}

#[test]
fn nullable_batches() -> Result<()> {
    use nazare::{DataType, Table};

    let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
    let mut db = Database::new(&gpu)?;

    let fields = [
        ("g", DataType::U32),
        ("id", DataType::U32),
        ("x", DataType::I32),
    ];

    let mut events = Table::new(fields)?;

    for data in [
        r#"{"g":1,"id":5,"x":-3}
{"g":1,"id":null,"x":2}
{"g":2,"id":null,"x":null}"#,
        r#"{"g":1,"id":5,"x":5}
{"g":1,"id":7,"x":20}
{"g":900,"id":8,"x":10}"#,
    ] {
        let batch = pollster::block_on(Table::from_jsonl(&gpu, data.as_bytes(), fields))?;
        events.push(batch.batches()[0].clone())?;
    }

    db.register_table("events", events)?;

    let cases = [
        (
            "SELECT COUNT(*) FROM events a WHERE a.id IN (SELECT b.id FROM events b WHERE EXISTS (SELECT 1 FROM events c WHERE c.id=b.id AND c.x>4))",
            "4",
        ),
        (
            "SELECT g, COUNT(DISTINCT id), COUNT(id), COUNT(*), SUM(x), SUM(id) FROM events GROUP BY g ORDER BY g",
            "1 2 3 4 24 17|2 0 0 1 NULL NULL|900 1 1 1 10 8",
        ),
        (
            "SELECT COUNT(DISTINCT id), COUNT(*), SUM(x) FROM events WHERE g=0",
            "0 0 NULL",
        ),
        (
            "SELECT g, SUM(x) FROM events GROUP BY g HAVING COUNT(*) > 1 ORDER BY 2 LIMIT 1",
            "1 24",
        ),
        (
            "SELECT g, COUNT(*) FROM events GROUP BY g HAVING SUM(x) < 20",
            "900 1",
        ),
        (
            "SELECT g+1, COUNT(*) FROM events GROUP BY g+1 ORDER BY 1",
            "2 4|3 1|901 1",
        ),
        (
            "SELECT x * 2 AS y FROM events ORDER BY y",
            "-6|4|10|20|40|NULL",
        ),
        (
            "SELECT COUNT(*) FROM events a WHERE x=2 OR EXISTS (SELECT 1 FROM events b WHERE b.id=a.id AND b.x>4)",
            "5",
        ),
        (
            "SELECT COUNT(*) FROM events a WHERE x=-3 OR NOT EXISTS (SELECT 1 FROM events b WHERE b.id=a.id AND b.x>4)",
            "3",
        ),
        (
            "WITH a AS (SELECT g, COUNT(*) AS n, SUM(x) AS t FROM events GROUP BY g) SELECT SUM(n),SUM(t) FROM a",
            "6 34",
        ),
        (
            "SELECT g,SUM(x) FROM events GROUP BY g HAVING COUNT(*)=1 ORDER BY 2 DESC LIMIT 1",
            "900 10",
        ),
        (
            "WITH a AS (SELECT id, COUNT(*) AS n, SUM(x) AS t FROM events GROUP BY id), b AS (SELECT n, SUM(t) AS s FROM a GROUP BY n) SELECT n,s FROM b ORDER BY n",
            "1 30|2 4",
        ),
        (
            "SELECT COUNT(*),SUM(t) FROM (SELECT g,id,COUNT(*) AS n,SUM(x) AS t FROM events GROUP BY g,id HAVING COUNT(*)>1) a",
            "1 2",
        ),
        (
            "SELECT SUM(y) FROM (SELECT x*2 AS y FROM events ORDER BY y DESC LIMIT 2) a",
            "60",
        ),
        (
            "SELECT COUNT(DISTINCT a.id), SUM(b.x), COUNT(*) FROM events a JOIN events b ON a.id=b.id",
            "3 34 6",
        ),
        (
            "SELECT COUNT(*) FROM events a WHERE EXISTS (SELECT 1 FROM events b WHERE b.id=a.id AND b.x>4) OR x=2",
            "5",
        ),
        (
            "SELECT COUNT(*) FROM (SELECT g FROM events GROUP BY g) a",
            "3",
        ),
        (
            "SELECT SUM(n) FROM (SELECT g, COUNT(*) AS n FROM events GROUP BY g ORDER BY n DESC, g LIMIT 2) a",
            "5",
        ),
        (
            "SELECT SUM(t),COUNT(*) FROM (SELECT g, SUM(x) AS t FROM events GROUP BY g ORDER BY t NULLS FIRST LIMIT 2) a",
            "10 2",
        ),
        (
            "SELECT SUM(g) FROM (SELECT g, SUM(x) AS t FROM events GROUP BY g HAVING SUM(x)<22 ORDER BY t DESC LIMIT 2) a",
            "900",
        ),
        (
            "SELECT SUM(t) FROM (SELECT g, SUM(x) AS t FROM events GROUP BY g ORDER BY t DESC LIMIT 0) a",
            "NULL",
        ),
    ];

    for (sql, expected) in cases {
        let plan = db.prepare(sql).with_context(|| sql)?;
        let result = pollster::block_on(plan.execute()).with_context(|| sql)?;

        let rows = result
            .rows
            .iter()
            .map(|r| {
                r.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect::<Vec<_>>()
            .join("|");

        assert_eq!(rows, expected, "{sql}");
    }

    Ok(())
}

#[test]
fn recursive_plans() -> Result<()> {
    use nazare::{
        AggregateAlgorithm, JoinAlgorithm, JoinKind, PhysicalOperator, SortKey, col, lit, sum,
    };

    let folder = std::path::Path::new("tests/composition");
    let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
    let mut db = Database::new(&gpu)?;

    pollster::block_on(clickbench::load(&gpu, &mut db, folder))?;

    let mut duckdb = Worker::duckdb("clickbench", folder)?;

    let statements = [
        "SELECT c.home, SUM(t.total) AS s FROM (SELECT CounterID, SUM(ResolutionWidth) AS total FROM hits GROUP BY CounterID HAVING SUM(ResolutionWidth)>20) t JOIN cohort c ON t.CounterID=c.cid GROUP BY c.home ORDER BY c.home",
        "SELECT a.k, SUM(a.w), SUM(b.n) FROM (SELECT CounterID AS k, SUM(ResolutionWidth) AS w FROM hits GROUP BY CounterID) a JOIN (SELECT CounterID AS k, COUNT(*) AS n FROM hits GROUP BY CounterID) b ON a.k=b.k GROUP BY a.k ORDER BY a.k",
        "SELECT SUM(z) FROM (SELECT SUM(ResolutionWidth) AS z FROM hits) x",
        "WITH m AS (SELECT CounterID, ResolutionWidth*2 AS w FROM hits WHERE IsMobile=1) SELECT CounterID, SUM(w) FROM m GROUP BY CounterID ORDER BY CounterID",
        "WITH x AS (SELECT RegionID, COUNT(DISTINCT CounterID) AS n, SUM(ResolutionWidth) AS w FROM hits GROUP BY RegionID) SELECT SUM(n),SUM(w) FROM x",
        "WITH x AS (SELECT RegionID, COUNT(DISTINCT CounterID) AS n, SUM(ResolutionWidth) AS w FROM hits WHERE RegionID=0 GROUP BY RegionID) SELECT COUNT(*),SUM(w) FROM x",
        "SELECT COUNT(*), COUNT(*) FROM hits",
        "SELECT SUM(x) FROM (SELECT (SUM(ResolutionWidth)) AS x FROM hits) sums",
        "SELECT COUNT(x) FROM (SELECT SUM(ResolutionWidth) + COUNT(*) AS x FROM hits) sums",
        "SELECT COUNT(*), COUNT(z), SUM(n) FROM (SELECT SUM(ResolutionWidth) AS z, COUNT(*) AS n FROM hits WHERE CounterID=900)",
        "WITH empty AS (SELECT CounterID FROM hits WHERE CounterID=900), stats AS (SELECT SUM(CounterID) AS z, COUNT(*) AS n FROM empty) SELECT COUNT(*),COUNT(z),SUM(n) FROM stats",
        "SELECT COUNT(*) FROM (SELECT RegionID FROM hits GROUP BY RegionID)",
        "SELECT SUM(n) FROM (SELECT COUNT(*) AS n FROM hits GROUP BY RegionID ORDER BY n DESC LIMIT 1)",
        "SELECT RegionID + 1 AS zone, SUM(ResolutionWidth) AS total FROM hits GROUP BY zone ORDER BY zone",
        "SELECT COUNT(*) FROM hits WHERE CounterID IN (SELECT cid FROM cohort ORDER BY cid LIMIT 2)",
        "SELECT COUNT(*) FROM hits WHERE CounterID IN (SELECT CounterID FROM hits GROUP BY CounterID HAVING SUM(ResolutionWidth)>100 ORDER BY CounterID LIMIT 1)",
        "SELECT SUM(a.ResolutionWidth) FROM hits a JOIN hits b ON a.CounterID=b.CounterID",
        "SELECT SUM(total) FROM (SELECT a.RegionID, SUM(a.ResolutionWidth) AS total, SUM(b.ResolutionWidth) AS more FROM hits a JOIN hits b ON a.CounterID=b.CounterID GROUP BY a.RegionID) x",
        "SELECT SUM(w) FROM (SELECT CounterID, SUM(ResolutionWidth) AS w FROM hits GROUP BY CounterID HAVING SUM(ResolutionWidth)>20 ORDER BY w DESC, CounterID LIMIT 2) x",
        "SELECT SUM(w) FROM (SELECT CounterID, ResolutionWidth AS w FROM hits ORDER BY w DESC, CounterID LIMIT 3) x",
    ];

    for (i, sql) in statements.iter().enumerate() {
        let query = db.prepare(sql).with_context(|| *sql)?;
        query.physical_plan().validate(db.catalog())?;

        let description = query.explain();
        assert!(description.contains("result <-"));

        let rows = pollster::block_on(query.execute()).with_context(|| *sql)?;
        assert_eq!(pollster::block_on(query.execute())?, rows, "{sql}");
        duckdb
            .verify(i as u32 + 1, sql, &rows.rows)
            .with_context(|| *sql)?;

        assert_eq!(pollster::block_on(db.sql(sql))?, rows);
    }

    let catalog = db.catalog();
    let count_rows = |plan: nazare::PhysicalNode| {
        plan.aggregate(AggregateAlgorithm::Reduce, [], [("n", nazare::count())])
    };

    let outer = catalog
        .scan("hits")?
        .join(
            catalog.scan("cohort")?,
            JoinKind::Left,
            JoinAlgorithm::Hash,
            [(col("CounterID"), col("cid"))],
        )?
        .filter(col("cid").is_null())?;

    let unmatched = pollster::block_on(db.execute_plan(count_rows(outer)?))?;
    assert_eq!(unmatched.rows[0][0].to_string(), "3");

    for strategy in [JoinAlgorithm::Hash, JoinAlgorithm::DirectAddress] {
        let right = catalog
            .scan("cohort")?
            .project([("key", col("cid"))])?
            .sort([SortKey {
                index: 0,
                descending: false,
                nulls_first: false,
            }])?
            .limit(2);

        let member = catalog.scan("hits")?.join(
            right,
            JoinKind::Semi,
            strategy,
            [(col("CounterID"), col("key"))],
        )?;

        let matched = pollster::block_on(db.execute_plan(count_rows(member)?))?;
        assert_eq!(matched.rows[0][0].to_string(), "4");
    }

    let grouped = catalog.scan("hits")?.aggregate(
        AggregateAlgorithm::Hash,
        [("id", col("CounterID"))],
        [("total", sum(col("ResolutionWidth")))],
    )?;

    let filtered = grouped.filter(col("total").gt(lit(20i64)))?;

    let joined = filtered.join(
        catalog.scan("cohort")?,
        JoinKind::Inner,
        JoinAlgorithm::Hash,
        [(col("id"), col("cid"))],
    )?;

    let plan = joined
        .aggregate(
            AggregateAlgorithm::Dense,
            [("home", col("home"))],
            [("s", sum(col("total")))],
        )?
        .sort([SortKey {
            index: 0,
            descending: false,
            nulls_first: false,
        }])?;

    assert!(matches!(plan.operator(), PhysicalOperator::Sort { .. }));

    let expected = pollster::block_on(db.sql(statements[0]))?;

    assert_eq!(
        pollster::block_on(db.execute_plan(plan))?.rows,
        expected.rows
    );

    Ok(())
}
