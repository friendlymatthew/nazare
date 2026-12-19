use std::{
    env,
    hint::black_box,
    num::NonZeroU32,
    process::{self, Command},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use criterion::{Criterion, Throughput};
use nazare::{ScalarValue, execution::prepare, gpu::GpuContext};

#[path = "harness/tpch.rs"]
mod tpch;
#[path = "harness/worker.rs"]
mod worker;

// Query number, SQL, and the input table used for throughput.
const QUERIES: &[(u32, &str, &str)] = &[
    (1, include_str!("queries/tpch/q1.sql"), "lineitem"),
    (3, include_str!("queries/tpch/q3.sql"), "lineitem"),
    (5, include_str!("queries/tpch/q5.sql"), "lineitem"),
    (6, include_str!("queries/tpch/q6.sql"), "lineitem"),
];

fn main() -> Result<()> {
    let (sf, with_duckdb, selected) = options()?;
    let queries: Vec<_> = QUERIES
        .iter()
        .copied()
        .filter(|&(q, _, _)| selected.is_none_or(|n| q == n))
        .collect();
    anyhow::ensure!(
        !queries.is_empty(),
        "query is not enabled in this benchmark"
    );
    let mut criterion = Criterion::default().configure_from_args();
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let catalog = tpch::load(&gpu, f64::from(sf), queries.iter().map(|&(_, sql, _)| sql))?;
    let mut duckdb = if with_duckdb {
        let mut worker = worker::Worker::duckdb("tpch", sf.to_string())?;
        let [_, _, config]: [String; 3] = serde_json::from_str(&worker.request("config")?)?;

        eprintln!("{config}");

        Some(worker)
    } else {
        None
    };

    for (number, sql, input) in queries {
        let mut query =
            prepare(&gpu, &catalog, sql).with_context(|| format!("preparing Q{number}"))?;
        let result = query
            .execute()
            .with_context(|| format!("executing Q{number}"))?;
        if number == 6 && sf == 1 {
            let revenue = ScalarValue::I64 {
                units: 1_231_410_782_283,
                scale: 4,
            };

            assert_eq!(result.rows, [[revenue]]);
        }

        if let Some(worker) = &mut duckdb {
            worker
                .verify(number, sql, &result.rows)
                .with_context(|| format!("verifying Q{number}"))?;
        }
        drop(result);

        let rows = catalog
            .table_by_name(input)
            .with_context(|| format!("missing table {input} for Q{number}"))?
            .row_count();
        let mut group = criterion.benchmark_group(format!("tpch/sf{sf}/q{number}"));

        group.throughput(Throughput::Elements(rows as u64));

        // Both timers stop at result materialization, before validation or cleanup.
        group.bench_function("nazare", |b| {
            b.iter_custom(|iterations| {
                let mut elapsed = Duration::ZERO;
                for _ in 0..iterations {
                    let start = Instant::now();
                    let result = query.execute();

                    elapsed += start.elapsed();
                    black_box(result.unwrap_or_else(|e| panic!("executing Q{number}: {e:#}")));
                }

                elapsed
            });
        });

        if let Some(worker) = &mut duckdb {
            group.bench_function("duckdb", |b| b.iter_custom(|n| worker.sample(n)));
        }

        group.finish();
    }
    criterion.final_summary();

    Ok(())
}

fn options() -> Result<(u32, bool, Option<u32>)> {
    // Criterion reads process arguments directly. Relaunch once with only its options.
    let mut command = Command::new(env::current_exe()?);
    let mut args = env::args_os().skip(1);
    let mut relaunch = false;

    while let Some(arg) = args.next() {
        if arg == "--with-duckdb" {
            command.env("NAZARE_DUCKDB", "1");
        } else if arg == "--query" {
            command.env(
                "NAZARE_TPCH_QUERY",
                args.next().context("--query requires a number")?,
            );
        } else if arg == "--sf" {
            command.env(
                "NAZARE_TPCH_SF",
                args.next().context("--sf requires a value")?,
            );
        } else {
            command.arg(arg);
            continue;
        }

        relaunch = true;
    }

    if relaunch {
        process::exit(command.status()?.code().unwrap_or(1));
    }

    let sf = env::var("NAZARE_TPCH_SF")
        .unwrap_or_else(|_| "1".into())
        .parse::<NonZeroU32>()
        .context("--sf requires a positive integer")?;

    let query = env::var("NAZARE_TPCH_QUERY")
        .ok()
        .map(|n| n.parse())
        .transpose()
        .context("--query requires a number")?;
    Ok((
        sf.get(),
        env::var("NAZARE_DUCKDB").as_deref() == Ok("1"),
        query,
    ))
}
