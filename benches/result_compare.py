"""Compare a row-based revision to the current columnar working tree (release builds)."""
import argparse
import csv
import io
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"


def build(path, kind, base):
    if kind == "rows":
        archive = subprocess.check_output(
            ["git", "archive", base, "Cargo.toml", "Cargo.lock", "src"], cwd=ROOT
        )
        subprocess.run(["tar", "-xf", "-"], cwd=path, input=archive, check=True)
    else:
        shutil.copytree(ROOT / "src", path / "src")
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copyfile(ROOT / name, path / name)

    # Time only the decoder, after mapping. Leave the engine in the checkout unchanged.
    execute = path / "src/execution/execute.rs"
    code = execute.read_text()
    call = f"decode_{kind}(output, rows, |id| slices[id.0])"
    if code.count(call) != 1:
        raise RuntimeError(f"cannot locate {call} in {execute}")
    execute.write_text(code.replace(call, f"""
        let start = std::time::Instant::now();
        let result = {call};
        crate::DECODE_NS.store(start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        result
    """))
    with (path / "src/lib.rs").open("a") as lib:
        lib.write("\npub static DECODE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);\n")

    binary = f"result-{kind}"
    manifest = path / "Cargo.toml"
    # Unique package and executable names allow both builds to use the same dependency cache.
    manifest.write_text(manifest.read_text().split("[[test]]")[0].replace('name = "nazare"', f'name = "{binary}"', 1)
                        + f'\n[lib]\nname="nazare"\n[[bin]]\nname="{binary}"\npath="compare.rs"\n')
    shutil.copyfile(ROOT / "benches/result_compare.rs", path / "compare.rs")
    with manifest.open("a") as config:
        config.write(f'\n[features]\ndefault = ["{kind}"]\nrows = []\ncolumns = []\n')
    subprocess.run(["cargo", "build", "--release", "--offline", "--bin", binary,
                    "--target-dir", TARGET], cwd=path, check=True)
    return TARGET / "release" / binary


def run(args):
    TARGET.mkdir(exist_ok=True)
    binaries = {}
    for kind in ("rows", "columns"):
        if args.skip_build:
            binaries[kind] = TARGET / "release" / f"result-{kind}"
            continue
        with tempfile.TemporaryDirectory(dir=TARGET) as path:
            binaries[kind] = build(Path(path), kind, args.base)
    if args.build_only:
        return
    samples = []
    with args.output.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["round", "version", "case", "input_rows", "output_rows", "sample",
                         "execute_ns", "decode_ns", "drop_ns"])
        for r in range(args.rounds):
            for kind in (list(binaries) if r % 2 == 0 else list(reversed(binaries))):
                print(f"Round {r+1}/{args.rounds} {kind}", flush=True)
                data = subprocess.check_output([binaries[kind], str(args.samples)], text=True)
                for row in csv.reader(io.StringIO(data)):
                    writer.writerow([r, kind, *row])
                    samples.append((kind, row))
                out.flush()
    print("case,rows,old_ms,new_ms,speedup,old_decode_ms,new_decode_ms,old_drop_ms,new_drop_ms")
    for case, n, count in dict.fromkeys(tuple(row[:3]) for _, row in samples):
        def median(kind, i):
            return statistics.median(int(row[i]) for version, row in samples
                                     if version == kind and row[:3] == [case, n, count]) / 1e6
        old, new = median("rows", 4), median("columns", 4)
        values = [old, new, old/new] + [median(k, i) for i in (5, 6) for k in binaries]
        print(case, count, *(f"{v:.4f}" for v in values), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="07eb2e375a0ee422788dca2ce07fd5d98339daa1")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--output", type=Path, default=TARGET / "result_compare.csv")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    run(parser.parse_args())
