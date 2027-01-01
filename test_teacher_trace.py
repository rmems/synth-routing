import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import teacher_trace as teacher

FIXTURE = (
    Path(__file__).resolve().parent / "fixtures" / "synthetic_mini_trace.json"
)


def recording():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def first_entry(doc):
    return doc["observations"][sorted(doc["observations"])[0]]


def write(directory, doc):
    path = Path(directory) / "trace.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class FixtureTests(unittest.TestCase):
    def test_synthetic_fixture_report(self):
        report = teacher.replay_file(FIXTURE, repeat=True)
        self.assertEqual(report["authority"], "synthetic")
        self.assertEqual(report["route_status"], "valid")
        self.assertIs(report["is_llm_teacher"], False)
        self.assertIs(report["synthetic"], True)
        self.assertEqual(report["model_evidence"]["status"], "unavailable")
        self.assertEqual(report["contexts"], 3)
        self.assertEqual(len(report["trace_sha256"]), 64)

    def test_identity_binds_every_declared_field(self):
        report = teacher.replay_file(FIXTURE)
        identity = report["identity"]
        self.assertEqual(identity["model"], "synthetic/mini-moe")
        self.assertEqual(
            identity["revision_or_checkpoint"],
            "0123456789abcdef0123456789abcdef01234567",
        )
        self.assertEqual(
            identity["configuration_sha256"],
            "0d0033143f6f9360dcd9f8b521ab38de686ec6007ca7a9ad70b6e455ddaa8ece",
        )
        self.assertEqual(identity["tokenizer"], "synthetic-byte-tokenizer-v1")
        self.assertEqual(identity["runtime"], "synth-routing-offline/0.1")
        self.assertEqual(identity["num_layers"], 3)
        self.assertEqual(identity["num_local_experts"], 4)
        self.assertEqual(identity["num_experts_per_tok"], 2)

    def test_contexts_are_bound_by_digest_not_exposed(self):
        report = teacher.replay_file(FIXTURE)
        doc = recording()
        contexts = sorted(
            entry["context"] for entry in doc["observations"].values()
        )
        self.assertEqual(
            report["context_digests"], sorted(teacher.key_for(c) for c in contexts)
        )
        self.assertNotIn("synthetic mini context", json.dumps(report))

    def test_per_layer_alignment(self):
        report = teacher.replay_file(FIXTURE)
        self.assertEqual([layer["layer"] for layer in report["layers"]], [0, 1, 2])
        for layer in report["layers"]:
            self.assertEqual(layer["alignment"], "aligned")
            self.assertEqual(layer["contexts"], 3)
            self.assertEqual(layer["logits_contexts"], 3)
            self.assertEqual(layer["aligned_contexts"], 3)
            self.assertEqual(layer["top_k"], 2)
            self.assertEqual(layer["expert_count"], 4)

    def test_replay_returns_recorded_routes(self):
        trace = teacher.import_trace(FIXTURE)
        routes = teacher.replay(trace, ["synthetic mini context beta"])
        self.assertEqual(len(routes), 1)
        self.assertEqual(routes[0]["top1_expert"], 0)
        self.assertEqual(routes[0]["expert_agreement"], 0.666667)
        self.assertEqual(
            [layer["top_k_experts"] for layer in routes[0]["layers"]],
            [[0, 2], [3, 2], [0, 1]],
        )
        with self.assertRaisesRegex(teacher.TraceError, "no recorded routing"):
            teacher.replay(trace, ["unknown context"])

    def test_recording_without_context_text_still_replays(self):
        doc = recording()
        for entry in doc["observations"].values():
            del entry["context"]
        with tempfile.TemporaryDirectory() as tmp:
            trace = teacher.import_trace(write(tmp, doc))
        routes = teacher.replay(trace, ["synthetic mini context gamma"])
        self.assertEqual(routes[0]["top1_expert"], 2)

    def test_validated_trace_can_be_reported_directly(self):
        trace = teacher.validate_trace(recording())
        report = teacher.build_report(trace)
        self.assertEqual(len(report["trace_sha256"]), 64)
        self.assertEqual(report["route_status"], "valid")

    def test_trace_digest_changes_with_input(self):
        doc = recording()
        doc["recorded_at"] = "2026-12-31T00:00:01Z"
        original = teacher.replay_file(FIXTURE)["trace_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            changed = teacher.replay_file(write(tmp, doc))["trace_sha256"]
        self.assertNotEqual(original, changed)


class IdentityTests(unittest.TestCase):
    def test_missing_teacher_fields(self):
        for field in teacher.REQUIRED_TEACHER_FIELDS:
            doc = recording()
            del doc["teacher"][field]
            with self.subTest(field=field), self.assertRaisesRegex(
                teacher.TraceError, "missing teacher fields"
            ):
                teacher.validate_trace(doc)

    def test_missing_claim(self):
        doc = recording()
        del doc["teacher"]["is_llm_teacher"]
        with self.assertRaisesRegex(teacher.TraceError, "is_llm_teacher"):
            teacher.validate_trace(doc)

    def test_missing_trace_fields(self):
        for field in ("run_id", "recorded_at"):
            doc = recording()
            del doc[field]
            with self.subTest(field=field), self.assertRaisesRegex(
                teacher.TraceError, "missing trace field"
            ):
                teacher.validate_trace(doc)

    def test_missing_authority_on_synthetic_trace(self):
        doc = recording()
        del doc["authority"]
        with self.assertRaisesRegex(teacher.TraceError, "authority is missing"):
            teacher.validate_trace(doc)

    def test_mutable_revision_is_rejected(self):
        for revision in ("main", "v1.0", "a" * 39, "A" * 40):
            doc = recording()
            doc["teacher"]["revision_or_checkpoint"] = revision
            with self.subTest(revision=revision), self.assertRaisesRegex(
                teacher.TraceError, "mutable revision"
            ):
                teacher.validate_trace(doc)

    def test_bad_configuration_digest(self):
        doc = recording()
        doc["teacher"]["configuration_sha256"] = "not-a-digest"
        with self.assertRaisesRegex(teacher.TraceError, "64-hex"):
            teacher.validate_trace(doc)

    def test_blank_tokenizer_and_runtime(self):
        for field in ("tokenizer", "runtime"):
            doc = recording()
            doc["teacher"][field] = " "
            with self.subTest(field=field), self.assertRaisesRegex(
                teacher.TraceError, f"{field} must be a non-empty string"
            ):
                teacher.validate_trace(doc)

    def test_invalid_counts(self):
        cases = (
            ("num_local_experts", 0, "positive integer"),
            ("num_local_experts", True, "positive integer"),
            ("num_experts_per_tok", 1, "at least 2"),
            ("num_experts_per_tok", 5, "cannot exceed"),
            ("num_layers", 0, "positive integer"),
        )
        for field, value, message in cases:
            doc = recording()
            doc["teacher"][field] = value
            with self.subTest(field=field, value=value), self.assertRaisesRegex(
                teacher.TraceError, message
            ):
                teacher.validate_trace(doc)

    def test_teacher_and_synthetic_claims_must_agree(self):
        doc = recording()
        doc["authority"] = "teacher"
        with self.assertRaisesRegex(
            teacher.TraceError, "must declare is_llm_teacher: true"
        ):
            teacher.validate_trace(doc)
        doc = recording()
        doc["teacher"]["is_llm_teacher"] = True
        with self.assertRaisesRegex(
            teacher.TraceError, "must declare is_llm_teacher: false"
        ):
            teacher.validate_trace(doc)

    def test_teacher_trace_reports_teacher_authority(self):
        doc = recording()
        doc["authority"] = "teacher"
        doc["teacher"]["is_llm_teacher"] = True
        with tempfile.TemporaryDirectory() as tmp:
            report = teacher.replay_file(write(tmp, doc))
        self.assertEqual(report["authority"], "teacher")
        self.assertIs(report["synthetic"], False)
        self.assertEqual(report["model_evidence"]["status"], "unavailable")

    def test_reference_trace_mislabeled_as_teacher_output(self):
        for model in ("reference_moe_router", " reference_moe_router "):
            doc = recording()
            doc["authority"] = "teacher"
            doc["teacher"]["is_llm_teacher"] = True
            doc["teacher"]["model"] = model
            with self.subTest(model=model), self.assertRaisesRegex(
                teacher.TraceError, "non-teacher stand-in"
            ):
                teacher.validate_trace(doc)

        doc = recording()
        doc["authority"] = "reference_only"
        doc["teacher"]["is_llm_teacher"] = True
        with self.assertRaisesRegex(teacher.TraceError, "reference-only"):
            teacher.validate_trace(doc)

        doc = recording()
        doc["authority"] = "authoritative"
        with self.assertRaisesRegex(teacher.TraceError, "cannot be imported"):
            teacher.validate_trace(doc)

    def test_reference_replay_report_is_not_a_teacher_trace(self):
        report = {
            "authority": "reference_only",
            "is_llm_teacher": False,
            "factory_revision": "a" * 40,
        }
        with self.assertRaisesRegex(teacher.TraceError, "reference-only"):
            teacher.validate_trace(report)

        row = {
            "id": "row-1",
            "oracle": {"authority": "reference_only"},
            "result": {"is_llm_teacher": False, "teacher_grounded": False},
        }
        with self.assertRaisesRegex(teacher.TraceError, "reference-only"):
            teacher.validate_trace(row)


class RouteTests(unittest.TestCase):
    def assert_rejected(self, doc, message):
        with self.assertRaisesRegex(teacher.TraceError, message):
            teacher.validate_trace(doc)

    def test_repeated_experts(self):
        doc = recording()
        first_entry(doc)["layers"][0]["top_k_experts"] = [1, 1]
        self.assert_rejected(doc, "must not repeat an expert")

    def test_reordered_layers(self):
        doc = recording()
        layers = first_entry(doc)["layers"]
        layers[0], layers[1] = layers[1], layers[0]
        self.assert_rejected(doc, "contiguously from 0 in model order")

    def test_duplicate_and_skipped_layer_indices(self):
        doc = recording()
        first_entry(doc)["layers"][1]["layer"] = 0
        self.assert_rejected(doc, "where 1 was expected")
        doc = recording()
        first_entry(doc)["layers"][1]["layer"] = 2
        self.assert_rejected(doc, "where 1 was expected")

    def test_dropped_layer_suffix(self):
        doc = recording()
        first_entry(doc)["layers"].pop()
        self.assert_rejected(doc, "dropped suffix")

    def test_top_k_width_and_range(self):
        doc = recording()
        first_entry(doc)["layers"][0]["top_k_experts"] = [1, 2, 0]
        self.assert_rejected(doc, "lists 3 experts but num_experts_per_tok is 2")
        doc = recording()
        first_entry(doc)["layers"][0]["top_k_experts"] = [1, 4]
        self.assert_rejected(doc, r"must lie in \[0, 4\)")
        doc = recording()
        first_entry(doc)["layers"][0]["top_k_experts"] = [1, True]
        self.assert_rejected(doc, "must be integers")

    def test_experts_must_match_logit_order(self):
        doc = recording()
        first_entry(doc)["layers"][0]["top_k_experts"] = [2, 1]
        self.assert_rejected(doc, "top logit values in order")

    def test_logit_width_margin_and_entropy(self):
        doc = recording()
        first_entry(doc)["layers"][0]["router_logits"] = [0.1, 2.4, 0.7]
        self.assert_rejected(doc, "lists 3 values but num_local_experts is 4")
        doc = recording()
        first_entry(doc)["layers"][0]["top1_top2_margin"] += 0.01
        self.assert_rejected(doc, "top1_top2_margin")
        doc = recording()
        first_entry(doc)["layers"][0]["routing_entropy"] += 0.01
        self.assert_rejected(doc, "routing_entropy")
        doc = recording()
        del first_entry(doc)["layers"][0]["top1_top2_margin"]
        self.assert_rejected(doc, "missing top1_top2_margin")

    def test_metric_bounds_hold_without_logits(self):
        doc = recording()
        for entry in doc["observations"].values():
            for layer in entry["layers"]:
                del layer["router_logits"]
        first_entry(doc)["layers"][0]["top1_top2_margin"] = -10
        self.assert_rejected(doc, "nonnegative")
        doc = recording()
        for entry in doc["observations"].values():
            for layer in entry["layers"]:
                del layer["router_logits"]
        first_entry(doc)["layers"][0]["routing_entropy"] = -1
        self.assert_rejected(doc, "routing_entropy must lie")
        doc = recording()
        for entry in doc["observations"].values():
            for layer in entry["layers"]:
                del layer["router_logits"]
        first_entry(doc)["layers"][0]["routing_entropy"] = 2.0
        self.assert_rejected(doc, "routing_entropy must lie")

    def test_context_digest_must_match_text(self):
        doc = recording()
        first_entry(doc)["context"] = "different context"
        self.assert_rejected(doc, "context digest mismatch")

    def test_invalid_context_digest_key(self):
        doc = recording()
        key = sorted(doc["observations"])[0]
        doc["observations"]["not-a-digest"] = doc["observations"].pop(key)
        self.assert_rejected(doc, "invalid context digest")
        doc = recording()
        key = sorted(doc["observations"])[0]
        doc["observations"][key + "\n"] = doc["observations"].pop(key)
        self.assert_rejected(doc, "invalid context digest")

    def test_summary_must_match_layers(self):
        doc = recording()
        first_entry(doc)["top1_expert"] = 3
        self.assert_rejected(doc, "top1_expert is 3")
        doc = recording()
        first_entry(doc)["expert_agreement"] = 0.5
        self.assert_rejected(doc, "expert_agreement")

    def test_missing_observations(self):
        doc = recording()
        doc["observations"] = {}
        self.assert_rejected(doc, "no routing observations")

    def test_layers_without_logits_report_unavailable_alignment(self):
        doc = recording()
        for entry in doc["observations"].values():
            for layer in entry["layers"]:
                del layer["router_logits"]
        with tempfile.TemporaryDirectory() as tmp:
            report = teacher.replay_file(write(tmp, doc))
        for layer in report["layers"]:
            self.assertEqual(layer["alignment"], "unverified")
            self.assertEqual(layer["logits_contexts"], 0)
            self.assertEqual(layer["aligned_contexts"], 0)
        self.assertEqual(report["route_status"], "valid")
        self.assertEqual(report["model_evidence"]["status"], "unavailable")

    def test_partially_logged_layers_report_partial_alignment(self):
        doc = recording()
        key = sorted(doc["observations"])[-1]
        for layer in doc["observations"][key]["layers"]:
            del layer["router_logits"]
        with tempfile.TemporaryDirectory() as tmp:
            report = teacher.replay_file(write(tmp, doc))
        for layer in report["layers"]:
            self.assertEqual(layer["alignment"], "partial")
            self.assertEqual(layer["contexts"], 3)
            self.assertEqual(layer["aligned_contexts"], 2)


class CliTests(unittest.TestCase):
    def test_cli_repeat_prints_one_report(self):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["teacher_trace", str(FIXTURE), "--repeat"]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            teacher.main()
        expected = (
            json.dumps(
                teacher.build_report(teacher.import_trace(FIXTURE)), sort_keys=True
            )
            + "\n"
        )
        self.assertEqual(stdout.getvalue(), expected)
        self.assertEqual(stderr.getvalue(), "")

    def test_cli_rejects_invalid_trace(self):
        doc = recording()
        del doc["teacher"]["runtime"]
        with tempfile.TemporaryDirectory() as tmp:
            path = write(tmp, doc)
            stdout, stderr = StringIO(), StringIO()
            with (
                patch("sys.argv", ["teacher_trace", str(path)]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as error,
            ):
                teacher.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("missing teacher fields", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_cli_rejects_malformed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text("not json", encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with (
                patch("sys.argv", ["teacher_trace", str(path)]),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as error,
            ):
                teacher.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("not valid JSON", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_cli_repeat_rejects_divergent_reports(self):
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["teacher_trace", "trace.json", "--repeat"]),
            patch.object(teacher, "import_trace", return_value={}),
            patch.object(
                teacher, "build_report", side_effect=[{"a": 1}, {"b": 2}]
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            teacher.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("reports differ", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
