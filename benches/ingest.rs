use anyhow::{Result, ensure};
use criterion::{SamplingMode, Throughput};
use std::{
    fs::File,
    io::Read,
    time::{Duration, Instant},
};

pub mod harness;

use harness::clickbench;

fn main() -> Result<()> {
    harness::run("ingest", |c, paired| {
        let folder = harness::folder("NAZARE_HITS", "data/clickbench")?;
        let paths = nazare::storage::jsonl::paths(&folder, "hits")?;

        let mut bytes = 0;

        for path in &paths {
            let mut file = File::open(path)?;
            let mut magic = [0; 2];

            file.read_exact(&mut magic)?;

            ensure!(
                magic != [0x1f, 0x8b],
                "decompress {} before benchmarking",
                path.display()
            );

            bytes += file.metadata()?.len();
        }

        ensure!(bytes > 0, "empty hits JSONL");

        let gpu = pollster::block_on(clickbench::context(wgpu::Features::SHADER_INT64))?;
        let read = || pollster::block_on(clickbench::load_hits(&gpu, &paths));
        let rows = read()?.row_count();

        ensure!(rows > 0, "no hits loaded");

        eprintln!("{rows} rows, {bytes} bytes");

        let mut group = c.benchmark_group("ingest");

        group.throughput(Throughput::Bytes(bytes));
        group.sample_size(10).sampling_mode(SamplingMode::Flat);

        group.bench_function("nazare", |b| {
            b.iter_custom(|n| {
                let mut elapsed = Duration::ZERO;

                for _ in 0..n {
                    let start = Instant::now();
                    let table = read().unwrap();

                    elapsed += start.elapsed();

                    assert_eq!(table.row_count(), rows);
                }

                elapsed
            })
        });

        if paired {
            let mut cpu = harness::Worker::duckdb("ingest", &folder)?;
            let count = cpu.request("rows")?;

            ensure!(
                count == rows.to_string(),
                "DuckDB loaded {count} rows, expected {rows}"
            );

            group.bench_function("duckdb", |b| b.iter_custom(|n| cpu.sample(n)));
        }

        Ok(())
    })
}
