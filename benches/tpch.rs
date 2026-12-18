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

const Q6: &str = include_str!("queries/tpch/q6.sql");

fn main() -> Result<()> {
    let (sf, with_duckdb) = options()?;
    let mut criterion = Criterion::default().configure_from_args();
    let gpu = pollster::block_on(GpuContext::try_new())?;
    let catalog = tpch::load(&gpu, f64::from(sf))?;
    let mut query = prepare(&gpu, &catalog, Q6)?;

    let result = query.execute()?;

    if sf == 1 {
        let revenue = ScalarValue::I64 {
            units: 1_231_410_782_283,
            scale: 4,
        };

        assert_eq!(result.rows, [[revenue]]);
    }

    let mut duckdb = if with_duckdb {
        let mut worker = worker::Worker::duckdb("tpch", sf.to_string())?;
        let [_, _, config]: [String; 3] = serde_json::from_str(&worker.request("config")?)?;

        eprintln!("{config}");
        worker.verify(6, Q6, &result.rows)?;

        Some(worker)
    } else {
        None
    };

    let rows = catalog.table_by_name("lineitem").unwrap().row_count();
    let mut group = criterion.benchmark_group(format!("tpch/sf{sf}/q6"));

    group.throughput(Throughput::Elements(rows as u64));

    // Both timers stop at result materialization, before validation or cleanup.
    group.bench_function("nazare", |b| {
        b.iter_custom(|iterations| {
            let mut elapsed = Duration::ZERO;
            for _ in 0..iterations {
                let start = Instant::now();
                let result = query.execute();

                elapsed += start.elapsed();
                black_box(result.expect("executing Q6"));
            }

            elapsed
        });
    });

    if let Some(worker) = &mut duckdb {
        group.bench_function("duckdb", |b| b.iter_custom(|n| worker.sample(n)));
    }

    group.finish();
    criterion.final_summary();

    Ok(())
}

fn options() -> Result<(u32, bool)> {
    // Criterion reads process arguments directly. Relaunch once with only its options.
    let mut command = Command::new(env::current_exe()?);
    let mut args = env::args_os().skip(1);
    let mut relaunch = false;

    while let Some(arg) = args.next() {
        if arg == "--with-duckdb" {
            command.env("NAZARE_DUCKDB", "1");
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

    Ok((sf.get(), env::var("NAZARE_DUCKDB").as_deref() == Ok("1")))
}
