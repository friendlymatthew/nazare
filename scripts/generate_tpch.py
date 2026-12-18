"""Generate the eight projected tables and dictionaries for all 22 queries."""

import argparse
import json
from pathlib import Path

import duckdb

TABLES = {
    "customer": {
        "c_custkey": "INTEGER",
        "c_mktsegment": "VARCHAR",
        "c_nationkey": "INTEGER",
        "c_name": "VARCHAR",
        "c_address": "VARCHAR",
        "c_phone": "VARCHAR",
        "c_acctbal": "DECIMAL(15,2)",
        "c_comment": "VARCHAR",
    },
    "orders": {
        "o_orderkey": "INTEGER",
        "o_custkey": "INTEGER",
        "o_orderdate": "DATE",
        "o_shippriority": "INTEGER",
        "o_orderpriority": "VARCHAR",
        "o_totalprice": "DECIMAL(15,2)",
        "o_comment": "VARCHAR",
        "o_orderstatus": "VARCHAR",
    },
    "part": {
        "p_partkey": "INTEGER",
        "p_type": "VARCHAR",
        "p_name": "VARCHAR",
        "p_brand": "VARCHAR",
        "p_container": "VARCHAR",
        "p_size": "INTEGER",
        "p_mfgr": "VARCHAR",
    },
    "nation": {
        "n_nationkey": "INTEGER",
        "n_name": "VARCHAR",
        "n_regionkey": "INTEGER",
    },
    "lineitem": {
        "l_orderkey": "INTEGER",
        "l_partkey": "INTEGER",
        "l_quantity": "DECIMAL(4,2)",
        "l_extendedprice": "DECIMAL(9,2)",
        "l_discount": "DECIMAL(4,2)",
        "l_tax": "DECIMAL(4,2)",
        "l_returnflag": "VARCHAR",
        "l_linestatus": "VARCHAR",
        "l_shipdate": "DATE",
        "l_shipmode": "VARCHAR",
        "l_commitdate": "DATE",
        "l_receiptdate": "DATE",
        "l_suppkey": "INTEGER",
        "l_shipinstruct": "VARCHAR",
    },
    "supplier": {
        "s_suppkey": "INTEGER",
        "s_nationkey": "INTEGER",
        "s_name": "VARCHAR",
        "s_phone": "VARCHAR",
        "s_address": "VARCHAR",
        "s_comment": "VARCHAR",
        "s_acctbal": "DECIMAL(15,2)",
    },
    "region": {
        "r_regionkey": "INTEGER",
        "r_name": "VARCHAR",
    },
    "partsupp": {
        "ps_partkey": "INTEGER",
        "ps_suppkey": "INTEGER",
        "ps_supplycost": "DECIMAL(9,2)",
        "ps_availqty": "INTEGER",
    },
}
LABELS = {"c_mktsegment": "segments", "p_type": "types"}


def generate(sf, shuffled, output):
    order = "shuffled" if shuffled else "ordered"
    folder = output / f"sf{sf}" / order
    if folder.exists():
        raise SystemExit(f"Already exists: {folder}")

    db = duckdb.connect()
    db.execute("INSTALL tpch; LOAD tpch")
    db.execute("CALL dbgen(sf=?)", [sf])

    folder.mkdir(parents=True)
    rows = {}
    for seed, (table, fields) in enumerate(TABLES.items(), 1):
        columns = list(fields)
        sort = f"hash(rowid, {seed})" if shuffled else columns[0]
        query = f"SELECT {', '.join(columns)} FROM {table} ORDER BY {sort}"

        path = folder / f"{table}000.jsonl"
        rows[table] = db.execute(
            f"COPY ({query}) TO ? (FORMAT JSON, ARRAY false)", [str(path)]
        ).fetchone()[0]
        print(table, rows[table])

        for name, dtype in fields.items():
            if dtype != "VARCHAR" or name in ("l_returnflag", "l_linestatus"):
                continue

            labels = folder / f"{LABELS.get(name, name)}.txt"
            db.execute(
                f"""COPY (SELECT DISTINCT {name} FROM {table} ORDER BY 1)
                           TO ? (FORMAT CSV, DELIMITER '|', QUOTE '', HEADER false)""",
                [str(labels)],
            )

    info = dict(sf=sf, order=order, rows=rows, queries=list(range(1, 23)))
    (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sf", type=int, default=1)
    parser.add_argument("--shuffled", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parents[1] / "data/tpch"
    )

    args = parser.parse_args()
    if args.sf < 1:
        parser.error("--sf must be positive")

    generate(args.sf, args.shuffled, args.output)
