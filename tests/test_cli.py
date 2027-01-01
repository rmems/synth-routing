"""Tests for the synth_routing command line interface."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from synth_routing import cli

ROOT = Path(__file__).resolve().parent.parent
MINIATURE = ROOT / "fixtures" / "miniature_records.jsonl"


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class CliTest(unittest.TestCase):
    def test_evaluate_emits_a_report(self):
        code, stdout, _ = run_cli(
            ["evaluate", str(MINIATURE), "--seeds", "2"]
        )
        self.assertEqual(code, 0)
        report = json.loads(stdout)
        self.assertEqual(
            report["schema"], "synth-routing/held-out-context-families/1.0.0"
        )
        self.assertEqual(report["split"]["seeds"], [0, 1])
        self.assertTrue(
            report["split"]["leak_check"]["deliberately_leaked_examples_rejected"]
        )
        self.assertEqual(report["real_model_transfer"]["status"], "unmeasured")

    def test_evaluate_writes_output_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            code, stdout, _ = run_cli(
                [
                    "evaluate",
                    str(MINIATURE),
                    "--seeds",
                    "1",
                    "--output",
                    str(output),
                ]
            )
            self.assertEqual(code, 0)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")), json.loads(stdout)
            )

    def test_leak_check_confirms_rejection(self):
        code, stdout, _ = run_cli(["leak-check", str(MINIATURE)])
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertTrue(
            payload["leak_check"]["deliberately_leaked_examples_rejected"]
        )

    def test_missing_dataset_reports_an_error(self):
        code, _, stderr = run_cli(["evaluate", "/tmp/definitely-missing.jsonl"])
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(stderr))

    def test_zero_seeds_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            run_cli(["evaluate", str(MINIATURE), "--seeds", "0"])
        self.assertEqual(caught.exception.code, 2)

    def test_nan_min_lift_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            run_cli(["evaluate", str(MINIATURE), "--min-lift", "nan"])
        self.assertEqual(caught.exception.code, 2)

    def test_output_must_not_overwrite_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "records.jsonl"
            original = MINIATURE.read_text(encoding="utf-8")
            source.write_text(original, encoding="utf-8")
            code, _, stderr = run_cli(
                ["evaluate", str(source), "--seeds", "1", "--output", str(source)]
            )
            self.assertEqual(code, 2)
            self.assertIn("refusing", json.loads(stderr)["error"])
            self.assertEqual(source.read_text(encoding="utf-8"), original)

    def test_output_symlink_to_input_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "records.jsonl"
            original = MINIATURE.read_text(encoding="utf-8")
            source.write_text(original, encoding="utf-8")
            link = Path(directory) / "report.json"
            link.symlink_to(source)
            code, _, stderr = run_cli(
                ["evaluate", str(source), "--seeds", "1", "--output", str(link)]
            )
            self.assertEqual(code, 2)
            self.assertIn("refusing", json.loads(stderr)["error"])
            self.assertEqual(source.read_text(encoding="utf-8"), original)

    def test_output_hardlink_to_input_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "records.jsonl"
            original = MINIATURE.read_text(encoding="utf-8")
            source.write_text(original, encoding="utf-8")
            link = Path(directory) / "report.json"
            link.hardlink_to(source)
            code, _, stderr = run_cli(
                ["evaluate", str(source), "--seeds", "1", "--output", str(link)]
            )
            self.assertEqual(code, 2)
            self.assertIn("refusing", json.loads(stderr)["error"])
            self.assertEqual(source.read_text(encoding="utf-8"), original)
