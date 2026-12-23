use std::{
    env, fs,
    hint::black_box,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use criterion::{Criterion, Throughput};
use nazare::{ScalarRef, execution::prepare, gpu::GpuContext};
use serde_json::{Value, json};

#[path = "harness/tpch.rs"]
mod tpch;
#[path = "harness/worker.rs"]
mod worker;

const QUERIES: &[(u32, &str, &str)] = &[
    (1, include_str!("queries/tpch/q1.sql"), "lineitem"),
    (2, include_str!("queries/tpch/q2.sql"), "partsupp"),
    (3, include_str!("queries/tpch/q3.sql"), "lineitem"),
    (4, include_str!("queries/tpch/q4.sql"), "lineitem"),
    (5, include_str!("queries/tpch/q5.sql"), "lineitem"),
    (6, include_str!("queries/tpch/q6.sql"), "lineitem"),
    (7, include_str!("queries/tpch/q7.sql"), "lineitem"),
    (8, include_str!("queries/tpch/q8.sql"), "lineitem"),
    (9, include_str!("queries/tpch/q9.sql"), "lineitem"),
    (10, include_str!("queries/tpch/q10.sql"), "lineitem"),
    (11, include_str!("queries/tpch/q11.sql"), "partsupp"),
    (12, include_str!("queries/tpch/q12.sql"), "lineitem"),
    (13, include_str!("queries/tpch/q13.sql"), "orders"),
    (14, include_str!("queries/tpch/q14.sql"), "lineitem"),
    (15, include_str!("queries/tpch/q15.sql"), "lineitem"),
    (16, include_str!("queries/tpch/q16.sql"), "partsupp"),
    (17, include_str!("queries/tpch/q17.sql"), "lineitem"),
    (18, include_str!("queries/tpch/q18.sql"), "lineitem"),
    (19, include_str!("queries/tpch/q19.sql"), "lineitem"),
    (20, include_str!("queries/tpch/q20.sql"), "lineitem"),
    (21, include_str!("queries/tpch/q21.sql"), "lineitem"),
    (22, include_str!("queries/tpch/q22.sql"), "customer"),
];

fn main() -> Result<()> {
    // The coordinator owns process lifetimes. Children see only Criterion arguments.
    let Some(output) = env::var_os("NAZARE_TPCH_OUTPUT") else {
        let status = Command::new("python3")
            .arg("benches/tpch_runner.py")
            .arg(env::current_exe()?)
            .arg(
                QUERIES
                    .iter()
                    .map(|q| q.0.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            )
            .args(env::args_os().skip(1))
            .status()?;
        std::process::exit(status.code().unwrap_or(1));
    };
    let output = Path::new(&output);
    let sf: u32 = env::var("NAZARE_TPCH_SF")?.parse()?;
    let number: u32 = env::var("NAZARE_TPCH_QUERY")?.parse()?;
    let &(_, sql, input) = QUERIES
        .iter()
        .find(|q| q.0 == number)
        .context("unknown query")?;
    let name = format!("tpch/sf{sf}/q{number}");
    let engine = env::var("NAZARE_TPCH_ENGINE")?;
    let report = match engine.as_str() {
        "nazare" => run_nazare(&name, sf, number, sql, input)?,
        "duckdb" => run_duckdb(&name, sf, number, sql, input)?,
        _ => anyhow::bail!("unknown engine {engine}"),
    };
    fs::write(
        output.join(format!("{engine}.json")),
        serde_json::to_vec(&report)?,
    )?;
    Ok(())
}

fn run_nazare(name: &str, sf: u32, number: u32, sql: &str, input: &str) -> Result<Value> {
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let start = Instant::now();
    let catalog = tpch::load(&gpu, f64::from(sf))?;
    // Charge deferred staging copies to load, before preparing any SQL.
    let wait_start = Instant::now();
    gpu.wait_for_uploads()?;
    let upload_wait = wait_start.elapsed();
    let load = start.elapsed();

    let start = Instant::now();
    let mut query = prepare(&gpu, &catalog, sql)?;
    let result = query.execute()?;
    let first = start.elapsed();
    if number == 6 && sf == 1 {
        assert_eq!(result.len(), 1);
        assert_eq!(result.columns().len(), 1);
        assert_eq!(
            result.columns()[0].get(0),
            Some(ScalarRef::I64 {
                units: 1_231_410_782_283,
                scale: 4
            })
        );
    }
    let format_rows = |rows: &nazare::execution::QueryResult| {
        rows.iter()
            .map(|row| row.iter().map(|v| v.to_string()).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    let rows = format_rows(&result);
    drop(result);
    let count = catalog
        .table_by_name(input)
        .context("missing input")?
        .row_count() as u64;
    let samples = measure(name, "nazare", count, load, first, |iterations| {
        let mut elapsed = Duration::ZERO;
        for _ in 0..iterations {
            let start = Instant::now();
            let result = query.execute();
            elapsed += start.elapsed();
            black_box(result?);
        }
        Ok(elapsed)
    })?;
    let warm_rows = format_rows(&query.execute()?);
    Ok(json!({
        "load_ns": load.as_nanos(),
        "upload_wait_ns": upload_wait.as_nanos(),
        "first_ns": first.as_nanos(),
        "samples_ns": samples,
        "rows": rows,
        "warm_rows": warm_rows,
        "input_rows": count,
    }))
}

fn run_duckdb(name: &str, sf: u32, number: u32, sql: &str, input: &str) -> Result<Value> {
    let mut worker = worker::Worker::duckdb("tpch", sf.to_string())?;
    let config: [String; 3] = serde_json::from_str(&worker.request("config")?)?;
    eprintln!("{}", config[2]);
    let request = serde_json::to_string(&(number, sql, input))?;
    let mut report: Value = serde_json::from_str(&worker.request(&request)?)?;
    let count = report["input_rows"].as_u64().context("missing row count")?;
    let load = report["load_ns"].as_u64().context("missing load time")?;
    let first = report["first_ns"].as_u64().context("missing first time")?;
    let samples = measure(
        name,
        "duckdb",
        count,
        Duration::from_nanos(load),
        Duration::from_nanos(first),
        |n| Ok(worker.sample(n)),
    )?;
    report["warm_rows"] = serde_json::from_str(&worker.request("rows")?)?;
    report["samples_ns"] = json!(samples);
    report["config"] = json!(config);
    Ok(report)
}

fn measure(
    name: &str,
    engine: &str,
    count: u64,
    load: Duration,
    first: Duration,
    mut sample: impl FnMut(u64) -> Result<Duration>,
) -> Result<Vec<u128>> {
    eprintln!("{name}/{engine} load {load:?}, prepare + first result {first:?}");
    // Fixed-count comparisons need individual executions for tail percentiles.
    let samples: usize = env::var("NAZARE_TPCH_SAMPLES")?.parse()?;
    if samples > 0 {
        sample(env::var("NAZARE_TPCH_WARMUP")?.parse()?)?;
        return (0..samples).map(|_| Ok(sample(1)?.as_nanos())).collect();
    }
    let mut criterion = Criterion::default().configure_from_args();
    let mut group = criterion.benchmark_group(name);
    group.throughput(Throughput::Elements(count));
    group.bench_function(engine, |b| b.iter_custom(|n| sample(n).unwrap()));
    group.finish();
    criterion.final_summary();
    Ok(Vec::new())
}
