"""Time DuckDB ingestion or verify and time prepared queries."""

import json
import math
import os
import platform
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from duckdb_native import database
from generate_clickbench import HITS, COHORT


def create_table(table, schema, folder):
    files = sorted(
        p
        for p in folder.glob(f"{table}*.jsonl")
        if p.stem == table or p.stem[len(table) :].isdigit()
    )
    paths = ", ".join("'" + str(p).replace("'", "''") + "'" for p in files)

    return (
        f"CREATE TABLE {table} AS SELECT * FROM read_json([{paths}], "
        f"format='newline_delimited', compression='none', columns={schema})"
    )


def ingest(db, folder):
    with db.prepared(create_table("hits", HITS, folder)) as plan:
        for request in sys.stdin:
            if request.strip() == "rows":
                plan.rows()
                count = db.sql("SELECT count(*) FROM hits")[0][0]
                db.sql("DROP TABLE hits")
                print(count, flush=True)
                continue

            elapsed = 0
            for _ in range(int(request)):
                elapsed += plan.elapsed_ns()
                db.sql("DROP TABLE hits")

            print(elapsed, flush=True)


def load_tpch(db, sf):
    db.sql("INSTALL tpch; LOAD tpch")
    db.sql(f"CALL dbgen(sf={sf})")


def temporary_bytes(db):
    # Temporary files can retain unused space. Check live spilled data instead.
    return db.sql("SELECT sum(temporary_storage_bytes) FROM duckdb_memory()")[0][0]


def preload_tpch(db):
    start = perf_counter_ns()
    before = temporary_bytes(db)
    # Touch every native column independently of the SQL being benchmarked.
    # COUNT(*) alone can be answered from metadata without reading the data.
    for table in (
        "region",
        "nation",
        "supplier",
        "customer",
        "part",
        "partsupp",
        "orders",
        "lineitem",
    ):
        db.sql(f"SELECT bit_xor(hash(COLUMNS(*))) FROM {table}")
    after = temporary_bytes(db)
    if after:
        raise RuntimeError(f"DuckDB still has {after} bytes spilled after TPC-H preload")
    return {
        "preload_ns": perf_counter_ns() - start,
        "temporary_bytes_before": before,
        "temporary_bytes_after": after,
    }


def load(db, suite, source):
    db.sql("ATTACH ':memory:' AS native (COMPRESS)")
    db.sql("USE native")

    if suite == "tpch":
        load_tpch(db, int(source))
    else:
        for table, schema in {"hits": HITS, "cohort": COHORT}.items():
            db.sql(create_table(table, schema, Path(source)))

    db.sql("CHECKPOINT native")
    if suite == "tpch":
        return preload_tpch(db)


def verify(q, rows, expected):
    # Q11 orders by value only. Check descending order and allow ties.
    if q == 11:
        for result in (rows, expected):
            if any(Decimal(a[1]) < Decimal(b[1]) for a, b in zip(result, result[1:])):
                raise ValueError("Q11 values out of order")
            result.sort(key=lambda row: int(row[0]))

    floats = {1: (6, 7, 8), 8: (1,), 14: (0,), 17: (0,)}
    decimals = {
        1: (2, 3, 4, 5),
        2: (0,),
        3: (1,),
        5: (1,),
        6: (0,),
        7: (3,),
        9: (2,),
        10: (2, 3),
        11: (1,),
        15: (4,),
        18: (4, 5),
        19: (0,),
        22: (2,),
    }

    for row, reference in zip(rows, expected, strict=True):
        for i, (actual, value) in enumerate(zip(row, reference, strict=True)):
            if actual == ("NULL" if value is None else value):
                continue

            if i in floats.get(q, ()):
                if math.isclose(
                    float(actual), float(value), rel_tol=1e-12 if q == 17 else 2e-15
                ):
                    continue
            elif i in decimals.get(q, ()) and Decimal(actual) == Decimal(value):
                continue
            raise ValueError(f"Q{q} column {i}: {actual!r} != {value!r}")


def host_summary():
    if sys.platform == "darwin":
        try:
            info = subprocess.check_output(
                [
                    "/usr/sbin/sysctl",
                    "-n",
                    "machdep.cpu.brand_string",
                    "hw.physicalcpu",
                    "hw.logicalcpu",
                    "hw.memsize",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            model, cores, logical, ram = info.splitlines()
            cpus = f"{cores} cores"
            if logical != cores:
                cpus += f", {logical} logical CPUs"
            return f"{model} ({cpus}, {int(ram) / 2**30:g} GiB RAM)"
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass

    host = platform.processor() or platform.machine()
    logical = os.cpu_count()
    return f"{host} ({logical} logical CPUs)" if logical else host


def configuration(db, suite, source):
    version, threads, memory, disabled = db.sql(
        "SELECT version(), current_setting('threads'), current_setting('memory_limit'), "
        "current_setting('disabled_optimizers')",
        text=True,
    )[0]
    optimizer = "Default optimizers" if not disabled else "Custom optimizers"

    if suite == "tpch":
        workload = f"TPC-H SF{source} (native dbgen schema)"
    else:
        rows = db.sql("SELECT count(*) FROM hits")[0][0]
        workload = f"ClickBench-derived ({rows:,} hits)"

    return [
        workload,
        host_summary(),
        f"DuckDB {version}  ·  {threads} threads  ·  {memory} memory limit  ·  "
        f"{optimizer}  ·  Compressed in-memory tables  ·  Native C API",
    ]


def main(suite, source):
    with database() as db:
        db.sql("SET threads=18; SET memory_limit='30GiB'")

        if suite == "ingest":
            return ingest(db, Path(source))

        start = perf_counter_ns()
        load(db, suite, source)
        load_ns = perf_counter_ns() - start

        request = sys.stdin.readline()
        if request.strip() == "config":
            print(json.dumps(configuration(db, suite, source)), flush=True)
            request = sys.stdin.readline()

        while request:
            q, sql, rows = json.loads(request)
            start = perf_counter_ns()
            with db.prepared(sql) as plan:
                if suite == "tpch":
                    first_ns = (perf_counter_ns() - start) + plan.elapsed_ns()
                verify(q if suite == "tpch" else None, rows, plan.rows())
                print("ok", flush=True)
                # The next query starts with a JSON array. Numbers are sample sizes.
                while (request := sys.stdin.readline()) and not request.startswith("["):
                    if suite == "tpch" and request.strip() == "timings":
                        print(json.dumps([load_ns, first_ns]), flush=True)
                        continue
                    elapsed = sum(plan.elapsed_ns() for _ in range(int(request)))
                    print(elapsed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
