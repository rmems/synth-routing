"""Tests for the held-out context-family experiment."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from synth_routing.errors import EvaluationError
from synth_routing.experiment import run_experiment
from synth_routing.records import load_records
from tests.helpers import make_dataset

ROOT = Path(__file__).resolve().parent.parent
MINIATURE = ROOT / "fixtures" / "miniature_records.jsonl"


class MiniatureExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loaded = load_records(MINIATURE)
        cls.report = run_experiment(
            cls.loaded.records,
            seeds=(0, 1, 2),
            skipped=cls.loaded.skipped,
            read_count=cls.loaded.read,
            dataset_path=cls.loaded.path,
        )

    def test_split_is_frozen_by_context_family(self):
        split = self.report["split"]
        self.assertEqual(split["key"], "context_family")
        self.assertTrue(split["frozen_before_fitting"])
        canonical = split["canonical"]
        self.assertEqual(canonical["test_records"], 10)
        self.assertEqual(canonical["train_records"], 10)
        self.assertEqual(canonical["test_families"], ["mini-list", "mini-prompt"])
        self.assertEqual(len(canonical["digest"]), 64)

    def test_deliberate_leak_is_rejected(self):
        check = self.report["split"]["leak_check"]
        self.assertTrue(check["deliberately_leaked_examples_rejected"])
        self.assertTrue(
            any("straddle" in problem for problem in check["problems"])
        )

    def test_every_seed_reports_models_and_sources(self):
        per_seed = self.report["results"]["per_seed"]
        self.assertEqual([entry["seed"] for entry in per_seed], [0, 1, 2])
        for entry in per_seed:
            self.assertEqual(entry["test_records"], 10)
            self.assertEqual(
                sorted(entry["models"]),
                ["logistic_regression", "majority_class", "mlp"],
            )
            expected_sources = sorted(
                family.split("-", 1)[1] for family in entry["test_families"]
            )
            self.assertEqual(sorted(entry["per_source"]), expected_sources)
            for model in entry["models"].values():
                self.assertIn("top1_accuracy", model)
                self.assertIn("topk_overlap_mean", model)
                self.assertEqual(model["topk_overlap_records"], 10)

    def test_aggregate_and_per_source_uncertainty(self):
        aggregate = self.report["results"]["aggregate"]
        for name in ("majority_class", "logistic_regression", "mlp"):
            summary = aggregate[name]["top1_accuracy"]
            self.assertEqual(summary["n"], 3)
            self.assertIsNotNone(summary["mean"])
            self.assertIsNotNone(summary["std"])
            self.assertEqual(len(summary["ci95"]), 2)
        self.assertEqual(aggregate["logistic_regression"]["cleared_reference_gate_seeds"], 0)
        by_source = self.report["results"]["by_source"]
        self.assertEqual(sorted(by_source), ["list", "notes", "prompt", "query"])
        for entry in by_source.values():
            self.assertIn("test_records", entry)
            self.assertIn("majority_class", entry["models"])

    def test_real_model_transfer_is_unmeasured(self):
        transfer = self.report["real_model_transfer"]
        self.assertEqual(transfer["status"], "unmeasured")
        self.assertEqual(transfer["teacher_grounded_records"], 0)
        self.assertIn("teacher trace", transfer["reason"])
        self.assertTrue(self.report["dataset"]["provenance"]["reference_only"])

    def test_report_is_identical_across_runs(self):
        again = run_experiment(
            self.loaded.records,
            seeds=(0, 1, 2),
            skipped=self.loaded.skipped,
            read_count=self.loaded.read,
            dataset_path=self.loaded.path,
        )
        self.assertEqual(
            json.dumps(self.report, sort_keys=True),
            json.dumps(again, sort_keys=True),
        )

    def test_explicit_holdout_families_freeze_one_split(self):
        report = run_experiment(
            self.loaded.records,
            seeds=(0, 1, 2),
            holdout_families=["mini-notes"],
        )
        self.assertEqual(report["split"]["seeds"], [0])
        self.assertEqual(len(report["results"]["per_seed"]), 1)
        self.assertEqual(
            report["split"]["canonical"]["test_families"], ["mini-notes"]
        )
        self.assertEqual(report["split"]["canonical"]["test_records"], 5)

    def test_comparison_flags_whether_learned_beats_majority(self):
        comparison = self.report["comparison"]
        self.assertEqual(comparison["reference_baseline"], "majority_class")
        self.assertEqual(
            comparison["learned_models"], ["logistic_regression", "mlp"]
        )
        self.assertIn(comparison["best_learned"], ("logistic_regression", "mlp"))
        self.assertEqual(
            comparison["gate_cleared_by_best_learned_any_seed"],
            any(
                entry["models"][comparison["best_learned"]]["cleared_reference_gate"]
                for entry in self.report["results"]["per_seed"]
            ),
        )


class ExperimentErrorTest(unittest.TestCase):
    def test_single_family_dataset_is_refused(self):
        records = make_dataset(family_count=1, per_family=8)
        with self.assertRaises(EvaluationError):
            run_experiment(records, seeds=(0,))

    def test_empty_seed_list_is_refused(self):
        records = make_dataset(family_count=4, per_family=4)
        with self.assertRaises(EvaluationError):
            run_experiment(records, seeds=())
