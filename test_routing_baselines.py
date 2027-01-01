import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import routing_baselines as baselines
import synth_routing as routing


def record(uid, context, label, domain="prose"):
    full = routing.featurize(context)
    return {
        "family": baselines.FAMILY,
        "id": uid,
        "oracle": {
            "authority": "reference_only",
            "name": "reference_moe_router",
            "type": "reference_model_router",
            "seed": 7,
            "configuration": {
                "feature_dim": 48,
                "gate": "linear + softmax, gaussian weights from random.Random(seed)",
                "num_experts": 8,
                "num_layers": 4,
                "top_k": 2,
            },
            "implementation": "pipelines/moe_router.py:ReferenceMoERouter",
            "fingerprint": {"is_llm_teacher": False},
        },
        "result": {
            "is_llm_teacher": False,
            "teacher_grounded": False,
            "status": "measured",
            "top1_expert": label,
        },
        "scenario": {
            "context": context,
            "domain": domain,
            "compact_input": {
                "feature_dim": 48,
                "compact_dim": 16,
                "features": routing.compact_view(full),
            },
        },
    }


def mini_records():
    train_contexts, test_contexts = [], []
    index = 0
    while len(train_contexts) < 8 or len(test_contexts) < 4:
        context = f"mini context {index}"
        compact = tuple(routing.compact_view(routing.featurize(context)))
        if routing.split_name(compact) == "test":
            if len(test_contexts) < 4:
                test_contexts.append(context)
        else:
            if len(train_contexts) < 8:
                train_contexts.append(context)
        index += 1
    rows = [
        record(
            f"tr-{position}",
            context,
            (1, 2, 3)[position % 3],
            "prose" if position % 2 else "code_python",
        )
        for position, context in enumerate(train_contexts)
    ]
    rows.append(record("tr-dup", train_contexts[0], 2, "prose"))
    rows.extend(
        record(
            f"te-{position}",
            context,
            (1, 2, 3, 2)[position],
            "math" if position % 2 else "prose",
        )
        for position, context in enumerate(test_contexts)
    )
    return rows


def write_fixture(root, records, baseline):
    data = ("\n".join(json.dumps(row) for row in records) + "\n").encode()
    batch = root / routing.FIXTURE / routing.BATCH
    batch.parent.mkdir(parents=True, exist_ok=True)
    batch.write_bytes(data)
    manifest = {
        "files": {
            routing.BATCH: {
                "records": len(records),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        },
        "baseline": baseline,
    }
    payload = json.dumps(manifest).encode()
    (root / routing.FIXTURE / "MANIFEST.json").write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def placeholder_baseline(records):
    train, test = routing.partition(records)
    return {"train": len(train), "test": len(test)}


def pinned_baseline():
    """Fixed miniature results; a model regression must not redefine them."""
    return {
        "samples": 13,
        "train": 9,
        "test": 4,
        "classes": [1, 2, 3],
        "feature_dim": 20,
        "holdout_pct": 30,
        "target": "top1_expert",
        "min_lift": 0.05,
        "min_test_records": 20,
        "lift_over_majority": 0.0,
        "test_accuracy_stderr": 0.176777,
        "stderr_method": "agresti_coull",
        "required_lift": 0.353553,
        "verdict": "not_learnable_from_compact_inputs",
        "best": {"model": "mlp", "accuracy": 0.5},
        "scaler": {"fitted_on": "train", "dim": 20},
        "baselines": {
            "majority_class": {
                "model": "majority_class",
                "accuracy": 0.5,
                "predicts": 2,
                "train_support": 4,
            },
            "logistic_regression": {
                "model": "logistic_regression",
                "accuracy": 0.5,
                "train_accuracy": 0.888889,
                "iterations": 120,
                "learning_rate": 0.5,
                "l2": 0.0001,
            },
            "mlp": {
                "model": "mlp",
                "accuracy": 0.5,
                "train_accuracy": 0.888889,
                "hidden": 12,
                "iterations": 120,
                "learning_rate": 0.3,
                "seed": 17,
            },
        },
        "escalation": {
            "escalate_to_snn": False,
            "verdict": "not_learnable_from_compact_inputs",
            "must_beat": 0.5,
            "reason": (
                "the holdout is 4 records, below the 20 needed for a baseline "
                "number to mean anything — the target is not learnable from "
                "these compact inputs, so an SNN student is not justified"
            ),
        },
    }


class ScalingTests(unittest.TestCase):
    def test_scaling_fits_training_rows_only(self):
        train = [
            baselines.Sample("a", (1.0, 2.0), 1, "prose"),
            baselines.Sample("b", (3.0, 4.0), 2, "prose"),
        ]
        scaled_train, scaled_test, scaler = baselines.standardize(
            train, [baselines.Sample("c", (100.0, -50.0), 1, "prose")]
        )
        self.assertEqual(scaler["mean"], [2.0, 3.0])
        self.assertEqual(scaler["scale"], [1.0, 1.0])
        self.assertEqual(scaled_train[0].features, (-1.0, -1.0))
        self.assertEqual(scaled_test[0].features, (98.0, -53.0))
        other_scaled_train, _, other_scaler = baselines.standardize(
            train, [baselines.Sample("d", (1e6, 1e6), 2, "prose")]
        )
        self.assertEqual(scaler, other_scaler)
        self.assertEqual(scaled_train, other_scaled_train)
        for column in range(2):
            self.assertAlmostEqual(
                sum(row.features[column] for row in scaled_train) / len(scaled_train),
                0.0,
            )


class GateTests(unittest.TestCase):
    def test_significance_floor_matches_pinned_manifest(self):
        stderr, required = baselines._significance_floor(17 / 32, 32, 0.05)
        self.assertEqual(round(stderr, 6), 0.083205)
        self.assertEqual(required, 0.166409)
        _, required_full = baselines._significance_floor(18 / 32, 32, 0.05)
        self.assertEqual(required_full, 0.165635)
        self.assertEqual(
            baselines._verdict(-0.03125, required, 32, 17 / 32, 16 / 32),
            baselines.VERDICT_NOT_LEARNABLE,
        )
        self.assertEqual(
            baselines._verdict(0.0, required_full, 32, 18 / 32, 17 / 32),
            baselines.VERDICT_NOT_LEARNABLE,
        )
        self.assertEqual(
            baselines._verdict(
                0.0,
                required_full,
                32,
                18 / 32,
                17 / 32,
                not_learnable_verdict=baselines.VERDICT_NOT_LEARNABLE_FULL,
            ),
            baselines.VERDICT_NOT_LEARNABLE_FULL,
        )


class ViewTests(unittest.TestCase):
    def test_empty_train_split_is_rejected_before_scaling(self):
        test = [baselines.Sample(f"s{index}", (0.0,), 1, "prose") for index in range(8)]
        with self.assertRaisesRegex(ValueError, "degenerate split"):
            baselines._evaluate_view([], test, "compact inputs")


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.records = mini_records()
        self.baseline = placeholder_baseline(self.records)
        digest = write_fixture(self.root, self.records, self.baseline)
        self.patch = patch.object(routing, "MANIFEST_SHA256", digest)
        self.patch.start()
        self.report = baselines.compare_baselines(self.root)

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_report_identifies_reference_gate_and_split(self):
        report = self.report
        self.assertEqual(report["authority"], "reference_only")
        self.assertFalse(report["is_llm_teacher"])
        self.assertEqual(report["reference_gate"]["oracle"], "reference_moe_router")
        self.assertFalse(report["reference_gate"]["is_llm_teacher"])
        self.assertEqual(report["reference_gate"]["authority"], "reference_only")
        split = report["split"]
        self.assertEqual(split["train"], 9)
        self.assertEqual(split["test"], 4)
        self.assertEqual(split["overlapping_ids"], 0)
        self.assertEqual(split["overlapping_compact_inputs"], 0)
        self.assertEqual(report["records"], 13)
        self.assertEqual(report["distinct_contexts"], 12)
        self.assertEqual(report["distinct_compact_inputs"], 12)
        self.assertEqual(split["train_distinct_contexts"], 8)
        self.assertEqual(split["test_distinct_contexts"], 4)
        self.assertEqual(sum(d["train"] for d in split["per_domain"].values()), 9)
        self.assertEqual(sum(d["test"] for d in split["per_domain"].values()), 4)
        self.assertEqual(sum(d["records"] for d in split["per_domain"].values()), 13)

    def test_views_share_records_and_publish_confusion_matrices(self):
        report = self.report
        compact = report["views"]["compact"]
        full = report["views"]["full"]
        self.assertEqual(compact["feature_dim"], 20)
        self.assertEqual(full["feature_dim"], 48)
        self.assertEqual(compact["test"], full["test"])
        self.assertEqual(compact["test"], len(report["split"]["held_out_ids"]))
        self.assertTrue(report["comparison"]["same_held_out_records"])
        self.assertEqual(report["comparison"]["held_out"], 4)
        self.assertEqual(compact["scaler"]["fitted_on"], "train")
        self.assertEqual(compact["scaler"]["dim"], 20)
        self.assertEqual(full["scaler"]["fitted_on"], "train")
        self.assertEqual(full["scaler"]["dim"], 48)
        self.assertEqual(compact["verdict"], baselines.VERDICT_NOT_LEARNABLE)
        self.assertEqual(full["verdict"], baselines.VERDICT_NOT_LEARNABLE_FULL)
        for view in (compact, full):
            self.assertEqual(view["gate"]["verdict"], view["verdict"])
            self.assertFalse(view["gate"]["escalate_to_snn"])
            for name, model in view["models"].items():
                matrix = view["confusion_matrix"][name]
                self.assertEqual(matrix["labels"], [1, 2, 3])
                rows = matrix["matrix"]
                self.assertEqual(sum(sum(row) for row in rows), view["test"])
                diagonal = sum(rows[index][index] for index in range(len(rows)))
                self.assertEqual(diagonal, model["correct"])
            majority_accuracy = view["models"]["majority_class"]["accuracy"]
            for name in ("logistic_regression", "mlp"):
                beats = view["models"][name]["accuracy"] > majority_accuracy
                self.assertEqual(view["beats_majority"][name], beats)
                listed = [item["model"] for item in view["failure_to_beat_majority"]]
                self.assertEqual(name in listed, not beats)
        failures = report["comparison"]["failures_to_beat_majority"]
        expected_failures = [
            (view_name, item["model"])
            for view_name in ("compact", "full")
            for item in report["views"][view_name]["failure_to_beat_majority"]
        ]
        self.assertEqual(
            [(item["view"], item["model"]) for item in failures],
            expected_failures,
        )

    def test_report_is_deterministic(self):
        first = json.dumps(self.report, sort_keys=True)
        second = json.dumps(baselines.compare_baselines(self.root), sort_keys=True)
        self.assertEqual(first, second)

    def test_pinned_miniature_results_and_discrepancies(self):
        expected = pinned_baseline()
        digest = write_fixture(self.root, self.records, expected)
        with patch.object(routing, "MANIFEST_SHA256", digest):
            report = baselines.compare_baselines(self.root)
        self.assertTrue(report["reference_baseline"]["reproduced"])
        self.assertEqual(report["reference_baseline"]["discrepancies"], [])
        self.assertEqual(
            report["reference_baseline"]["actual_correct"],
            {"majority_class": 2, "logistic_regression": 2, "mlp": 2},
        )
        summaries = {
            view_name: {
                name: (
                    model["correct"],
                    model["accuracy"],
                    model.get("train_accuracy"),
                )
                for name, model in report["views"][view_name]["models"].items()
            }
            for view_name in ("compact", "full")
        }
        self.assertEqual(
            summaries["compact"],
            {
                "majority_class": (2, 0.5, None),
                "logistic_regression": (2, 0.5, 0.888889),
                "mlp": (2, 0.5, 0.888889),
            },
        )
        self.assertEqual(
            summaries["full"],
            {
                "majority_class": (2, 0.5, None),
                "logistic_regression": (1, 0.25, 0.888889),
                "mlp": (1, 0.25, 0.888889),
            },
        )
        tampered = json.loads(json.dumps(expected))
        tampered["baselines"]["mlp"]["accuracy"] = 0.99
        digest = write_fixture(self.root, self.records, tampered)
        with patch.object(routing, "MANIFEST_SHA256", digest):
            report = baselines.compare_baselines(self.root)
        self.assertFalse(report["reference_baseline"]["reproduced"])
        scopes = {
            (item["scope"], item["field"])
            for item in report["reference_baseline"]["discrepancies"]
        }
        self.assertIn(("baselines.mlp", "accuracy"), scopes)
        self.assertIn(("baselines.mlp", "correct"), scopes)

    def test_invalid_record_is_rejected(self):
        broken = mini_records()
        broken[0]["scenario"]["domain"] = ""
        digest = write_fixture(self.root, broken, self.baseline)
        with (
            patch.object(routing, "MANIFEST_SHA256", digest),
            self.assertRaisesRegex(ValueError, "domain"),
        ):
            baselines.compare_baselines(self.root)


class CommandLineTests(unittest.TestCase):
    def test_repeat_calls_twice_and_prints_once(self):
        report = {"reference_baseline": {"reproduced": True}}
        stdout = StringIO()
        with (
            patch("sys.argv", ["routing_baselines", "factory", "--repeat"]),
            patch.object(
                baselines, "compare_baselines", return_value=report
            ) as compare,
            redirect_stdout(stdout),
        ):
            self.assertEqual(baselines.main(), 0)
        self.assertEqual(compare.call_count, 2)
        self.assertEqual(stdout.getvalue(), json.dumps(report, sort_keys=True) + "\n")

    def test_repeat_rejects_changed_second_report(self):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["routing_baselines", "factory", "--repeat"]),
            patch.object(
                baselines,
                "compare_baselines",
                side_effect=[
                    {"reference_baseline": {"reproduced": True}},
                    {"reference_baseline": {"reproduced": True}, "other": 1},
                ],
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            baselines.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("reports differ", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_discrepancy_exits_nonzero(self):
        stdout = StringIO()
        with (
            patch("sys.argv", ["routing_baselines", "factory"]),
            patch.object(
                baselines,
                "compare_baselines",
                return_value={"reference_baseline": {"reproduced": False}},
            ),
            redirect_stdout(stdout),
        ):
            self.assertEqual(baselines.main(), 1)
        self.assertEqual(
            stdout.getvalue(),
            json.dumps({"reference_baseline": {"reproduced": False}}, sort_keys=True)
            + "\n",
        )


if __name__ == "__main__":
    unittest.main()
