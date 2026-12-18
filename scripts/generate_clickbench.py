"""Extract the ClickBench projection and its matching cohort from hits JSONL."""

import argparse
from pathlib import Path

import duckdb

HITS = dict(
    CounterID="UINTEGER",
    RegionID="UINTEGER",
    OS="UINTEGER",
    IsRefresh="UINTEGER",
    IsMobile="UINTEGER",
    JavaEnable="UINTEGER",
    ResolutionWidth="INTEGER",
    ResolutionHeight="INTEGER",
)
COHORT = dict(cid="UINTEGER", home="UINTEGER", cutoff="INTEGER")


def generate(source, limit, folder):
    folder.mkdir(parents=True, exist_ok=False)
    db = duckdb.connect()

    hits = str(folder / "hits.jsonl")
    rows = f"LIMIT {limit}" if limit else ""
    db.execute(
        f"""COPY (SELECT * FROM read_json(?, format='newline_delimited', columns={HITS}) {rows})
                   TO ? (FORMAT JSON, ARRAY false)""",
        [str(source), hits],
    )

    db.execute(
        f"""COPY (
        SELECT CounterID AS cid, min(RegionID) AS home, 800+(CounterID%800)::INTEGER AS cutoff
        FROM read_json(?, columns={HITS})
        GROUP BY CounterID
        QUALIFY hash(cid)%97=0 OR count(*) FILTER (hash(cid)%97=0) OVER ()=0
        ORDER BY cid
    ) TO ? (FORMAT JSON, ARRAY false)""",
        [hits, str(folder / "cohort.jsonl")],
    )

    print(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="hits.jsonl or hits.json.gz")
    parser.add_argument("--limit", type=int, help="keep the first N events")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/clickbench",
    )

    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    generate(args.source, args.limit, args.output)
