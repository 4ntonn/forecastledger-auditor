"""End-to-end CLI behaviour: exit codes, formats, no tracebacks, fuzz."""

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = "id,probability,outcome,forecast_at,resolved_at\n"
GOOD = "a,0.6,1,2026-01-01T00:00:00Z,2026-01-02T00:00:00Z\n"


def run_cli(*args, stdin=None):
    return subprocess.run(
        [sys.executable, "-m", "forecastledger", *args],
        cwd=ROOT, capture_output=True, text=True, input=stdin, timeout=60)


class CliCase(unittest.TestCase):
    def write(self, name, content, mode="w"):
        tmp = tempfile.NamedTemporaryFile(
            "wb" if "b" in mode else "w", suffix=name, delete=False)
        tmp.write(content)
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name


class TestExitCodes(CliCase):
    def test_clean_example_exits_zero(self):
        proc = run_cli("audit", "examples/clean.csv")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("clean ledger", proc.stdout)

    def test_dirty_example_exits_one_with_all_findings(self):
        proc = run_cli("audit", "examples/dirty.csv")
        self.assertEqual(proc.returncode, 1)
        for code in ["leakage", "duplicate", "conflict",
                     "invalid_probability", "invalid_timestamp",
                     "missing_resolved_at"]:
            self.assertIn(code, proc.stdout)

    def test_missing_file_exits_two_without_traceback(self):
        proc = run_cli("audit", "does-not-exist.csv")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no such file", proc.stderr)
        self.assertNotIn("Traceback", proc.stderr)

    def test_directory_and_binary_input(self):
        self.assertEqual(run_cli("audit", "examples").returncode, 2)
        path = self.write(".csv", b"\xff\xfe\x00\x01binary", "wb")
        proc = run_cli("audit", path)
        self.assertEqual(proc.returncode, 2)
        self.assertNotIn("Traceback", proc.stderr)

    def test_bad_options_exit_two(self):
        for args in [("--epsilon", "0"), ("--epsilon", "0.5"),
                     ("--buckets", "1"), ("--buckets", "21"),
                     ("--max-rows", "0")]:
            proc = run_cli("audit", "examples/clean.csv", *args)
            self.assertEqual(proc.returncode, 2, args)
            self.assertNotIn("Traceback", proc.stderr)

    def test_out_must_not_overwrite_input(self):
        path = self.write(".csv", HEADER + GOOD)
        proc = run_cli("audit", path, "--out", path)
        self.assertEqual(proc.returncode, 2)

    def test_stdin(self):
        proc = run_cli("audit", "-", "--input-format", "csv",
                       stdin=HEADER + GOOD)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TestFormats(CliCase):
    def test_json_report_is_machine_readable_and_complete(self):
        proc = run_cli("audit", "examples/dirty.csv", "--format", "json")
        self.assertEqual(proc.returncode, 1)
        report = json.loads(proc.stdout)
        self.assertEqual(report["counts"]["clean_resolved"], 2)
        self.assertEqual(report["counts"]["raw_resolved"], 7)
        self.assertAlmostEqual(report["clean"]["brier"], 0.16)
        self.assertTrue(report["issues"])

    def test_markdown_report(self):
        proc = run_cli("audit", "examples/clean.csv", "--format", "markdown")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("| Clean | 6 |", proc.stdout)

    def test_out_file(self):
        out = self.write(".json", "")
        proc = run_cli("audit", "examples/clean.json",
                       "--format", "json", "--out", out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(Path(out).read_text())["counts"]
                         ["clean_resolved"], 2)

    def test_report_is_deterministic(self):
        first = run_cli("audit", "examples/dirty.csv", "--format", "json")
        second = run_cli("audit", "examples/dirty.csv", "--format", "json")
        self.assertEqual(first.stdout, second.stdout)


class TestFuzz(CliCase):
    """Seeded fuzz: arbitrary bytes/rows must never crash with a traceback."""

    def test_random_bytes(self):
        rng = random.Random(20261219)
        for trial in range(30):
            blob = bytes(rng.randrange(256) for _ in range(rng.randrange(0, 400)))
            path = self.write(".csv" if trial % 2 else ".json", blob, "wb")
            proc = run_cli("audit", path)
            self.assertIn(proc.returncode, (0, 1, 2), proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

    def test_random_rows(self):
        rng = random.Random(1234)
        alphabet = "abc0123.,%TZ:+-truefals\n"
        for _ in range(30):
            rows = ["".join(rng.choice(alphabet)
                            for _ in range(rng.randrange(0, 60)))
                    for _ in range(rng.randrange(0, 12))]
            path = self.write(".csv", HEADER + "\n".join(rows))
            proc = run_cli("audit", path)
            self.assertIn(proc.returncode, (0, 1, 2), proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()
