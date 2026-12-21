"""Serial process isolation and paired comparisons for the Rust TPC-H benchmark."""

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from math import ceil
from pathlib import Path
from statistics import median

from benchmark_results import verify


def capture(*args):
    return subprocess.check_output(args, text=True).strip()


def baseline(revision, directory):
    # Hold SQL, harness and dependency versions fixed. Give Cargo a distinct
    # package identity so neither build can reuse the other engine's artifacts.
    archive = subprocess.check_output(["git", "archive", revision, "src"])
    subprocess.run(["tar", "-x", "-C", directory], input=archive, check=True)
    (directory / "benches").symlink_to(
        Path("benches").resolve(), target_is_directory=True
    )
    shutil.copy("Cargo.lock", directory)
    manifest = (
        Path("Cargo.toml")
        .read_text()
        .replace('name = "nazare"', f'name = "nazare_baseline_{revision}"', 1)
    )
    (directory / "Cargo.toml").write_text(manifest + '\n[lib]\nname = "nazare"\n')
    messages = capture(
        "cargo",
        "build",
        "--profile",
        "bench",
        "--offline",
        "--bench",
        "tpch",
        "--manifest-path",
        directory / "Cargo.toml",
        "--target-dir",
        Path("target").resolve(),
        "--message-format=json-render-diagnostics",
    )
    for msg in map(json.loads, messages.splitlines()):
        if msg.get("executable") and msg["target"]["name"] == "tpch":
            return Path(msg["executable"])
    raise RuntimeError("missing baseline executable")


def schedule(queries, rounds, seed, compare, with_duckdb=False):
    rng = random.Random(seed)
    order = list(queries)
    # Stagger the starting engine across queries, then swap every round.
    duckdb_first = set(order[1::2])
    for r in range(rounds):
        rng.shuffle(order)
        for q in order:
            builds = ["baseline", "candidate"] if compare else ["candidate"]
            if r % 2:
                builds.reverse()
            if with_duckdb:
                first = (q in duckdb_first) != bool(r % 2)
                builds.insert(0 if first else len(builds), "duckdb")
            yield r + 1, q, builds


def launch(exe, engine, directory, q, args):
    env = dict(
        os.environ,
        CRITERION_HOME=str(directory / "criterion"),
        NAZARE_TPCH_OUTPUT=str(directory),
        NAZARE_TPCH_ENGINE=engine,
        NAZARE_TPCH_SF=str(args.sf),
        NAZARE_TPCH_QUERY=str(q),
        NAZARE_TPCH_SAMPLES=str(args.samples),
        NAZARE_TPCH_WARMUP=str(args.warmup),
    )
    subprocess.run([exe, *args.criterion], env=env, check=True)
    return json.loads((directory / f"{engine}.json").read_text())


def run_pair(executables, directory, q, builds, args):
    results = {}
    directory.mkdir(parents=True)
    for build in builds:
        engine = "duckdb" if build == "duckdb" else "nazare"
        binary = "candidate" if build == "duckdb" else build
        dest = directory / binary
        dest.mkdir(exist_ok=True)
        results[build] = launch(executables[binary], engine, dest, q, args)
    candidate = results["candidate"]
    if "baseline" in results and results["baseline"]["rows"] != candidate["rows"]:
        raise ValueError("result mismatch between builds")
    if "duckdb" in results:
        duckdb = results["duckdb"]
        if candidate["input_rows"] != duckdb["input_rows"]:
            raise ValueError(f"Q{q} input row count mismatch")
        for key in ("rows", "warm_rows"):
            try:
                verify(q, candidate[key], duckdb[key])
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
    return results


def percentile(ordered, fraction):
    return ordered[ceil(fraction * len(ordered)) - 1]


def comparison(pairs, seed):
    # Resample process pairs. Executions sharing a prepared query are correlated.
    changes = [100 * (b - a) / a for a, b in pairs]
    delta = median(changes)
    if len(pairs) < 10:
        return {"change_pct": delta, "pairs": len(pairs), "regression": None}
    rng = random.Random(seed)
    draws = sorted(median(rng.choices(changes, k=len(changes))) for _ in range(10000))
    low = percentile(draws, 0.025)
    return {
        "change_pct": delta,
        "pairs": len(pairs),
        "low_pct": low,
        "high_pct": percentile(draws, 0.975),
        "regression": delta > 3 and low > 0,
    }


def summarize(rounds, seed):
    summary = {}
    for build in rounds[0]:
        runs = [r[build] for r in rounds]
        samples = [sorted(r["samples_ns"]) for r in runs]
        summary[build] = {
            "load_ms": median(r["load_ns"] for r in runs) / 1e6,
            "first_ms": median(r["first_ns"] for r in runs) / 1e6,
            "median_ms": median(map(median, samples)) / 1e6,
            "p95_ms": median(percentile(s, 0.95) for s in samples) / 1e6,
        }
    if "baseline" in summary:
        pairs = [
            (median(r["baseline"]["samples_ns"]), median(r["candidate"]["samples_ns"]))
            for r in rounds
        ]
        summary["paired"] = comparison(pairs, seed)
    return summary


def options(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("executable", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("enabled", help=argparse.SUPPRESS)
    parser.add_argument("--sf", type=int, default=os.getenv("NAZARE_TPCH_SF", "1"))
    parser.add_argument(
        "--query", type=int, action="append", help="repeat for multiple queries"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="check first and repeated results against DuckDB without benchmarking",
    )
    parser.add_argument(
        "--with-duckdb", action="store_true", default=os.getenv("NAZARE_DUCKDB") == "1"
    )
    parser.add_argument(
        "--compare", metavar="REV", help="compare working tree against Git revision"
    )
    parser.add_argument(
        "--rounds",
        type=int,
        help="fresh processes per query; use an even count to balance engine order",
    )
    parser.add_argument("--seed", type=int, default=4788)
    parser.add_argument(
        "--samples", type=int, help="fixed executions per process instead of Criterion"
    )
    parser.add_argument("--warmup", type=int, help="fixed mode warmup executions")
    parser.add_argument("--out", type=Path, help="new output directory")
    args, args.criterion = parser.parse_known_args(argv)
    enabled = list(map(int, args.enabled.split(",")))
    if not args.query:
        selected = os.getenv("NAZARE_TPCH_QUERY")
        args.query = [int(selected)] if selected else enabled
    if len(set(args.query)) != len(args.query) or not set(args.query) <= set(enabled):
        parser.error(f"select distinct queries from {enabled}")
    if args.verify:
        if any(
            x is not None
            for x in (args.compare, args.samples, args.warmup, args.rounds)
        ) or set(args.criterion) - {"--bench"}:
            parser.error("--verify cannot be combined with benchmark options")
        args.with_duckdb = True
        # Criterion test mode exercises the prepared query once without sampling.
        args.criterion = ["--test"]
    if args.rounds is None:
        args.rounds = 12 if args.compare else 1
    if args.warmup is not None and not (args.compare or args.samples):
        parser.error("--warmup requires --samples or --compare")
    if args.warmup is None:
        args.warmup = 50
    if min(args.sf, args.rounds, args.warmup) < 1 or (
        args.samples is not None and args.samples < 1
    ):
        parser.error("scale, rounds, samples and warmup must be positive")
    if args.samples is None:
        args.samples = 200 if args.compare else 0
    if args.samples and set(args.criterion) - {"--bench"}:
        parser.error("Criterion arguments cannot be used with --compare or --samples")
    return args


def manifest_for(args, plan):
    manifest = {
        "options": vars(args),
        "schedule": plan,
        "host": platform.platform(),
        "cpu": platform.processor(),
        "cores": os.cpu_count(),
        "rust": capture("rustc", "-Vv"),
    }
    if platform.system() == "Darwin":
        manifest["hardware"] = capture(
            "sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"
        )
    if Path(".git").exists():
        manifest.update(
            head=capture("git", "rev-parse", "HEAD"),
            status=capture("git", "status", "--porcelain"),
        )
    if args.compare:
        manifest["baseline"] = capture(
            "git",
            "rev-parse",
            "--verify",
            "--end-of-options",
            args.compare + "^{commit}",
        )
    return manifest


def run_schedule(args, executables, plan, out):
    results = {q: [] for _, q, _ in plan}
    report = {}
    failures = []
    for r, q, builds in plan:
        directory = out / f"round-{r:02}" / f"q{q}"
        print(f"Round {r} Q{q} {' -> '.join(builds)}", flush=True)
        try:
            results[q].append(run_pair(executables, directory, q, builds, args))
        except (subprocess.CalledProcessError, ValueError, OSError) as error:
            failures.append(f"Round {r} Q{q} failed: {error}")
            print(failures[-1], file=sys.stderr, flush=True)
            (out / "failures.json").write_text(json.dumps(failures, indent=2))
    if args.verify:
        passed = sum(bool(runs) for runs in results.values())
        print(
            f"{passed}/{len(results)} queries matched DuckDB on first and repeated execution"
        )
    elif args.samples:
        report = {
            q: summarize(runs, args.seed)
            for q, runs in results.items()
            if len(runs) == args.rounds
        }
        (out / "summary.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return report, bool(failures)


def main(args):
    if args.out:
        out = args.out.resolve()
        out.mkdir(parents=True)
    else:
        root = Path(os.getenv("CRITERION_HOME", "target/criterion")) / "tpch"
        root.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=root)).resolve()
    print(f"Results in {out}", flush=True)
    plan = list(
        schedule(args.query, args.rounds, args.seed, args.compare, args.with_duckdb)
    )
    manifest = manifest_for(args, plan)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    executables = {"candidate": args.executable}
    if args.compare:
        with tempfile.TemporaryDirectory() as tmp:
            executables["baseline"] = baseline(manifest["baseline"], Path(tmp))
    report, failed = run_schedule(args, executables, plan, out)
    flagged = [
        q for q, stats in report.items() if stats.get("paired", {}).get("regression")
    ]
    if flagged:
        print(f"Repeating flagged queries {flagged} to confirm", flush=True)
        confirm = out / "confirmation"
        confirm.mkdir()
        repeat = list(schedule(flagged, args.rounds, args.seed, True, args.with_duckdb))
        (confirm / "schedule.json").write_text(json.dumps(repeat, indent=2))
        second, errors = run_schedule(args, executables, repeat, confirm)
        failed |= errors
        for q, stats in second.items():
            confirmed = stats["paired"]["regression"]
            print(f"Q{q} regression confirmed: {confirmed}")
            report[q]["paired"]["confirmed"] = confirmed
        (out / "summary.json").write_text(json.dumps(report, indent=2))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(options(sys.argv[1:])))
