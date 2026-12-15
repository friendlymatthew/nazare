# nazare

A general purpose GPU-native analytical database

This project aims to explore how parallelism of modern GPUs can be exploited for analytical query processing without introducing additional complexity for a user. `nazare` exposes a conventional SQL interface backed by a WebGPU execution engine, where relational operators are written using data-parallel algorithms like prefix scans and reductions.

Currently, `nazare` supports jsonl datasets through a custom GPU JSON parser. This project began as research into parallel JSON parsing by decomposing the problem into a series of what Raph Levien calls _invitingly parallel_ problems.

## Performance

On my Apple M5 Pro (18 CPU cores, 48 GiB of unified memory), `nazare` ran **all 22 TPC-H-derived queries faster than DuckDB** on ordered SF30 data. In the run shown below, before the physical planner changes, Criterion’s per-query time estimates summed to 987 ms for `nazare` and 2,992 ms for DuckDB, an overall speedup of **3.03×**. Individual speedups ranged from **1.58× on Q8 to 12.90× on Q15**.

The [benchmark](benches/harness/runner.rs) checked each result against DuckDB and collected 100 samples per engine per query. Both engines execute the same SQL queries against in-memory tables. DuckDB 2.0.1 was configured with 18 threads, a 30 gb memory limit, and its default optimizers and compression were explicitly enabled for in-memory storage.

![Prepared query execution times before the planner changes for Nazare and DuckDB on all 22 ordered SF30 queries](tpch-sf30.svg)

## Usage

```sh
# prepare ClickBench data once from a local hits.json.gz file
uv run --with duckdb==2.0.1 python3 scripts/generate_clickbench.py /path/to/hits.json.gz

# open the sql shell with the clickbench tables
cargo r --release

# Try the SQL shell with the included sample data
NAZARE_HITS=tests/composition cargo r --release
```

### Benchmarks

```sh
# benchmark JSONL ingest and clickbench-derived queries
cargo bench --bench ingest -- --with-duckdb
cargo bench --bench clickbench -- --with-duckdb

# generate ordered TPC-H data once, then run all 22 queries
uv run --with duckdb==2.0.1 python3 scripts/generate_tpch.py --sf 1
cargo bench --bench tpch -- --sf 1 --with-duckdb
```

For the SF30 workload shown above, just replace `--sf 1` with `--sf 30`
