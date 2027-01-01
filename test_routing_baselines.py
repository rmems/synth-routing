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


def failing_baseline(report):
    compact = report["views"]["compact"]
    return {
        "samples": compact["samples"],
        "train": compact["train"],
        "test": compact["test"],
        "classes": compact["classes"],
        "feature_dim": compact["feature_dim"],
        "holdout_pct": compact["holdout_pct"],
        "target": compact["target"],
        "min_lift": compact["min_lift"],
        "min_test_records": compact["min_test_records"],
        "lift_over_majority": compact["lift_over_majority"],
        "test_accuracy_stderr": compact["test_accuracy_stderr"],
        "stderr_method": compact["stderr_method"],
        "required_lift": compact["required_lift"],
        "verdict": compact["verdict"],
        "best": compact["best"],
        "scaler": {
            "fitted_on": compact["scaler"]["fitted_on"],
            "dim": compact["scaler"]["dim"],
        },
        "baselines": {name: dict(model) for name, model in compact["models"].items()},
        "escalation": dict(compact["gate"]),
    }


class ScalingTests(unittest.TestCase):
    def test_scaling_fits_training_rows_only(self):
        train = [
            baselines.Sample("a", (1.0, 2.0), 1, "prose"),
            baselines.Sample("b", (3.0, 4.0), 2, "prose"),
        ]
        scaled_train, _, scaler = baselines.standardize(
            train, [baselines.Sample("c", (100.0, -50.0), 1, "prose")]
        )
        self.assertEqual(scaler["mean"], [2.0, 3.0])
        self.assertEqual(scaler["scale"], [1.0, 1.0])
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
        self.assertEqual(
            compact["test"], full["test"], len(report["split"]["held_out_ids"])
        )
        self.assertTrue(report["comparison"]["same_held_out_records"])
        self.assertEqual(report["comparison"]["held_out"], 4)
        self.assertEqual(compact["scaler"]["fitted_on"], "train")
        self.assertEqual(compact["scaler"]["dim"], 20)
        self.assertEqual(full["scaler"]["fitted_on"], "train")
        self.assertEqual(full["scaler"]["dim"], 48)
        for view in (compact, full):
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

    def test_manifest_discrepancy_is_isolated(self):
        expected = failing_baseline(self.report)
        digest = write_fixture(self.root, self.records, expected)
        with patch.object(routing, "MANIFEST_SHA256", digest):
            report = baselines.compare_baselines(self.root)
        self.assertTrue(report["reference_baseline"]["reproduced"])
        self.assertEqual(report["reference_baseline"]["discrepancies"], [])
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
