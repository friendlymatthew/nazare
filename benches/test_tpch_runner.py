import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import tpch_runner as runner


@patch.dict(os.environ, {}, clear=True)
class RunnerTests(unittest.TestCase):
    def args(self, *args):
        return runner.options(["tpch", "1,3,5,6", "--bench", *args])

    def test_query_selection_and_criterion_forwarding(self):
        args = self.args("--query", "5", "--query", "3", "--test")
        self.assertEqual(args.query, [5, 3])
        self.assertEqual(args.criterion, ["--bench", "--test"])
        with redirect_stderr(StringIO()):
            for invalid in (
                ("--query", "4"),
                ("--samples", "0"),
                ("--compare", "HEAD", "--test"),
            ):
                with self.assertRaises(SystemExit):
                    self.args(*invalid)

    def test_verify_uses_all_enabled_queries_without_sampling(self):
        args = self.args("--verify")
        self.assertEqual(args.query, [1, 3, 5, 6])
        self.assertTrue(args.with_duckdb)
        self.assertEqual(
            (args.rounds, args.samples, args.criterion), (1, 0, ["--test"])
        )
        self.assertEqual(self.args("--verify", "--query", "3").query, [3])
        with redirect_stderr(StringIO()):
            for option in (
                "--samples",
                "--warmup",
                "--compare",
                "--rounds",
                "--sample-size",
            ):
                with self.assertRaises(SystemExit):
                    self.args("--verify", option, "2")

    def test_verify_reports_bad_repeated_result_and_continues(self):
        def launch(exe, engine, directory, q, args):
            value = "NULL" if q == 6 and engine == "nazare" else "1"
            return {"rows": [["1"]], "warm_rows": [[value]], "input_rows": 42}

        output = StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "capture", return_value="host"),
            patch.object(runner, "launch", side_effect=launch) as run,
            redirect_stdout(output),
            redirect_stderr(StringIO()),
        ):
            out = Path(tmp) / "results"
            args = self.args("--verify", "--out", str(out))
            self.assertEqual(runner.main(args), 1)
            self.assertEqual(run.call_count, 8)
            self.assertIn("3/4 queries matched", output.getvalue())
            self.assertIn(
                "warm_rows: Q6 row 1 column 1", (out / "failures.json").read_text()
            )
            self.assertFalse((out / "summary.json").exists())

    def test_comparison_preserves_q11_ties_and_rejects_unsorted_results(self):
        rows = [["2", "5.0"], ["1", "5"], ["3", "4"]]
        runner.verify(11, rows, [rows[1], rows[0], rows[2]])
        self.assertEqual(rows[0][0], "2")
        with self.assertRaisesRegex(ValueError, "out of order"):
            runner.verify(11, rows[::-1], rows)

    def test_result_shape_and_nulls(self):
        runner.verify(6, [["NULL"]], [[None]])
        for actual, expected, reason in (
            ([], [["1"]], "rows"),
            ([["1", "2"]], [["1"]], "columns"),
            ([["1"]], [[None]], "column 1"),
            ([["bad"]], [["1"]], "column 1"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                runner.verify(6, actual, expected)

    def test_alternates_each_query_and_replays_seed(self):
        def plan():
            return list(runner.schedule([1, 3, 5, 6], 12, 4788, True))

        runs = plan()
        self.assertEqual(runs, plan())
        for q in [1, 3, 5, 6]:
            first = [builds[0] for _, query, builds in runs if query == q]
            self.assertEqual(first, ["baseline", "candidate"] * 6)

    def test_duckdb_alternates_per_query_and_preserves_build_order(self):
        for compare in (False, True):
            runs = list(runner.schedule([1, 3, 5], 4, 4788, compare, True))
            for q in (1, 3, 5):
                orders = [order for _, query, order in runs if query == q]
                self.assertEqual(orders[1], orders[0][::-1])
                self.assertEqual(orders[:2], orders[2:])
                self.assertEqual(sum(o[0] == "duckdb" for o in orders), 2)
                if compare:
                    self.assertLess(
                        orders[0].index("baseline"), orders[0].index("candidate")
                    )
            self.assertEqual({o[0] == "duckdb" for _, _, o in runs[:3]}, {False, True})

    def test_duckdb_first_verifies_both_results_and_input_count(self):
        args = self.args("--with-duckdb")
        cpu = {"rows": [["2.00"]], "warm_rows": [["2.00"]], "input_rows": 42}
        gpu = {"rows": [["2"]], "warm_rows": [["2"]], "input_rows": 42}
        with tempfile.TemporaryDirectory() as tmp:
            for key in (None, "rows", "warm_rows", "input_rows"):
                result = dict(gpu)
                if key:
                    result[key] = 41 if key == "input_rows" else [["3"]]
                with patch.object(
                    runner, "launch", side_effect=[cpu, result]
                ) as launch:
                    params = (
                        {"candidate": "exe"},
                        Path(tmp) / str(key),
                        6,
                        ["duckdb", "candidate"],
                        args,
                    )
                    if key:
                        with self.assertRaises(ValueError):
                            runner.run_pair(*params)
                    else:
                        runner.run_pair(*params)
                    self.assertEqual(
                        [c.args[1] for c in launch.call_args_list], ["duckdb", "nazare"]
                    )

    def test_comparison_uses_pairs_and_requires_enough_rounds(self):
        pairs = [(100, 104), (1000, 1040)] * 5
        self.assertIsNone(runner.comparison(pairs[:-1], 1)["regression"])
        self.assertTrue(runner.comparison(pairs, 1)["regression"])
        self.assertFalse(runner.comparison([(100, 103)] * 10, 1)["regression"])
        self.assertFalse(
            runner.comparison([(100, 110)] * 6 + [(100, 90)] * 4, 1)["regression"]
        )

    def test_processes_and_directories_are_isolated(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner.subprocess, "run") as run,
        ):
            for q in [3, 5]:
                directory = Path(tmp) / str(q)
                directory.mkdir()
                (directory / "nazare.json").write_text('{"rows":[]}')
                (directory / "duckdb.json").write_text("{}")
                runner.launch("exe", "nazare", directory, q, self.args())
                runner.launch("exe", "duckdb", directory, q, self.args())
            envs = [call.kwargs["env"] for call in run.call_args_list]
            self.assertEqual(
                [e["NAZARE_TPCH_ENGINE"] for e in envs], ["nazare", "duckdb"] * 2
            )
            self.assertNotEqual(envs[0]["CRITERION_HOME"], envs[2]["CRITERION_HOME"])

    def test_failure_preserves_other_results(self):
        sample = {
            "load_ns": 100,
            "first_ns": 10,
            "samples_ns": [1000000, 3000000, 2000000],
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "capture", return_value="host"),
            patch.object(
                runner,
                "run_pair",
                side_effect=[ValueError("mismatch"), {"candidate": sample}],
            ),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            out = Path(tmp) / "results"
            args = self.args(
                "--query", "3", "--query", "5", "--out", str(out), "--samples", "3"
            )
            self.assertEqual(runner.main(args), 1)
            self.assertIn("mismatch", (out / "failures.json").read_text())
            report = json.loads((out / "summary.json").read_text())
            self.assertEqual(len(report), 1)
            stats = next(iter(report.values()))["candidate"]
            self.assertEqual((stats["median_ms"], stats["p95_ms"]), (2, 3))

    def test_only_flagged_queries_are_repeated_once(self):
        def pair(executables, directory, q, builds, args):
            sample = {"load_ns": 100, "first_ns": 10, "samples_ns": [100]}
            return {
                "baseline": sample,
                "candidate": {**sample, "samples_ns": [105 if q == 5 else 100]},
            }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "capture", return_value="host"),
            patch.object(runner, "baseline", return_value="baseline"),
            patch.object(runner, "run_pair", side_effect=pair) as run,
            redirect_stdout(StringIO()),
        ):
            out = Path(tmp) / "results"
            args = self.args(
                "--query",
                "3",
                "--query",
                "5",
                "--compare",
                "HEAD",
                "--out",
                str(out),
                "--rounds",
                "10",
            )
            self.assertEqual(runner.main(args), 0)
            self.assertEqual(run.call_count, 30)
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["5"]["paired"]["confirmed"])
            self.assertNotIn("confirmed", summary["3"]["paired"])
