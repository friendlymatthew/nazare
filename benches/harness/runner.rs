use super::{Worker, chart};
use anyhow::{Context, Result, ensure};
use criterion::{BenchmarkId, Criterion};
use nazare::Database;
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

pub fn run(suite: &str, bench: fn(&mut Criterion, bool) -> Result<()>) -> Result<()> {
    // Criterion reads process arguments directly. Relaunch once with only its options.
    let mut command = Command::new(env::current_exe()?);
    let mut args = env::args_os().skip(1);
    let mut duckdb = false;
    let mut sf = None;
    let mut shuffled = false;

    while let Some(arg) = args.next() {
        if arg == "--with-duckdb" {
            duckdb = true;
        } else if suite == "tpch" && arg == "--sf" {
            let value = args.next().context("--sf requires a positive integer")?;

            sf = Some(
                value
                    .to_string_lossy()
                    .parse::<std::num::NonZeroU32>()
                    .context("--sf requires a positive integer")?,
            );
        } else if suite == "tpch" && arg == "--shuffled" {
            shuffled = true;
        } else {
            command.arg(arg);
        }
    }

    if duckdb {
        command.env("NAZARE_DUCKDB", "1");
    }

    if sf.is_some() || shuffled {
        let sf = sf.map_or(1, |n| n.get());
        let order = if shuffled { "shuffled" } else { "ordered" };
        let folder = format!("data/tpch/sf{sf}/{order}");
        let flags = if shuffled { " --shuffled" } else { "" };

        ensure!(
            Path::new(&folder).join("manifest.json").is_file(),
            "missing {folder}/manifest.json. Run uv run --with duckdb==2.0.1 python3 scripts/generate_tpch.py --sf {sf}{flags}"
        );

        command.env("NAZARE_TPCH", folder);
    }

    if duckdb || sf.is_some() || shuffled {
        let status = command.status()?;
        std::process::exit(status.code().unwrap_or(1));
    }

    let paired = cfg!(feature = "duckdb") || env::var("NAZARE_DUCKDB").as_deref() == Ok("1");
    let mut criterion = Criterion::default()
        .output_directory(&chart::home())
        .configure_from_args();

    bench(&mut criterion, paired)?;
    criterion.final_summary();

    Ok(())
}

pub fn folder(key: &str, default: &str) -> Result<PathBuf> {
    let folder = env::var_os(key)
        .map(PathBuf::from)
        .unwrap_or_else(|| default.into());

    ensure!(
        folder.is_dir(),
        "set {key} to the dataset directory (see docs/benchmarks.md)"
    );

    eprintln!("input: {}", folder.display());

    Ok(folder)
}

pub fn measure(
    c: &mut Criterion,
    suite: &str,
    paired: bool,
    folder: &Path,
    db: &Database<'_>,
    queries: &[(u32, &str)],
) -> Result<()> {
    let mut worker = paired.then(|| Worker::duckdb(suite, folder)).transpose()?;
    let config = worker
        .as_mut()
        .map(|cpu| -> Result<[String; 3]> {
            let lines: [String; 3] = serde_json::from_str(&cpu.request("config")?)?;
            eprintln!("{} on {}\n{}", lines[0], lines[1], lines[2]);
            Ok(lines)
        })
        .transpose()?;

    let start = std::time::SystemTime::now();
    let mut group = c.benchmark_group(suite);

    for &(q, sql) in queries {
        let name = format!("q{q}");
        let plan = db
            .prepare(sql)
            .with_context(|| format!("preparing {suite}/{name}"))?;

        if let Some(cpu) = &mut worker {
            let result = pollster::block_on(plan.execute())?;
            cpu.verify(q, sql, &result.rows)
                .with_context(|| format!("checking {suite}/{name}"))?;
        }

        group.bench_function(BenchmarkId::new("nazare", &name), |b| {
            b.iter_custom(|n| {
                let mut elapsed = Duration::ZERO;

                for _ in 0..n {
                    let start = Instant::now();
                    let result = pollster::block_on(plan.execute());

                    elapsed += start.elapsed();
                    std::hint::black_box(result.unwrap());
                }

                elapsed
            })
        });

        if let Some(cpu) = &mut worker {
            group.bench_function(BenchmarkId::new("duckdb", &name), |b| {
                b.iter_custom(|n| cpu.sample(n))
            });
        }
    }

    group.finish();

    if let Some(config) = config {
        chart::report(suite, queries, start, &config)?;
    }

    Ok(())
}
