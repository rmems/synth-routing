import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

import synth_routing as routing


def example(uid="one"):
    unit = 0.577350269
    features = (
        [0.0, unit, 0.0, 0.0, unit] + [0.0] * 11 + [-0.018042196, unit, 0.0, -unit]
    )
    return {
        "id": uid,
        "oracle": {"authority": "reference_only"},
        "result": {"is_llm_teacher": False, "teacher_grounded": False},
        "scenario": {
            "context": "A",
            "compact_input": {
                "feature_dim": 48,
                "compact_dim": 16,
                "features": features,
            },
        },
    }


class ReplayTests(unittest.TestCase):
    def test_original_trigrams_and_split(self):
        other = example("three")
        other["scenario"]["context"] = "B"
        values = routing.compact_view(routing.featurize("B"))
        other["scenario"]["compact_input"]["features"] = values
        train, test = routing.partition([example(), example("two"), other])
        self.assertEqual(train, {"three": tuple(values)})
        self.assertEqual(set(test), {"one", "two"})
        self.assertEqual(test["one"], test["two"])

    def test_context_requires_string(self):
        row = example()
        scenario = row["scenario"]
        scenario["context"] = "123"
        scenario["compact_input"]["features"] = routing.compact_view(
            routing.featurize("123")
        )
        routing.partition([row])
        scenario["context"] = 123
        with self.assertRaisesRegex(ValueError, "one: expected a string context"):
            routing.partition([row])

    def test_changed_feature(self):
        for index in (1, 17):
            row = example()
            row["scenario"]["compact_input"]["features"][index] += 1e-9
            with self.assertRaisesRegex(ValueError, "feature mismatch"):
                routing.partition([row])

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            routing.partition([example(), example()])

    def test_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlapping compact"):
            routing.check_disjoint({"one": (0.0,)}, {"two": (-0.0,)})
        with self.assertRaisesRegex(ValueError, "overlapping IDs"):
            routing.check_disjoint({"one": (0.0,)}, {"one": (1.0,)})

    def test_teacher(self):
        row = example()
        row["result"]["teacher_grounded"] = True
        with self.assertRaisesRegex(ValueError, "reference_only"):
            routing.partition([row])

    def test_repeat_rejects_changed_second_report(self):
        stdout, stderr = StringIO(), StringIO()
        reports = [{"test_ids": ["one"]}, {"test_ids": ["two"]}]
        with (
            patch("sys.argv", ["synth_routing", "factory", "--repeat"]),
            patch.object(routing, "replay", side_effect=reports),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            routing.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("reports differ", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_manifest_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / routing.FIXTURE
            batch = root / routing.BATCH
            batch.parent.mkdir(parents=True)
            data = json.dumps(example()).encode()
            batch.write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            # Change the total alone, then swap the split with the total intact.
            for records, train, test in [(2, 0, 1), (1, 1, 0)]:
                manifest = {
                    "files": {routing.BATCH: {"sha256": digest, "records": records}},
                    "baseline": {"train": train, "test": test},
                }
                payload = json.dumps(manifest).encode()
                (root / "MANIFEST.json").write_bytes(payload)
                with (
                    self.subTest(records=records, train=train, test=test),
                    patch.object(
                        routing, "MANIFEST_SHA256", hashlib.sha256(payload).hexdigest()
                    ),
                    self.assertRaisesRegex(ValueError, "split counts disagree"),
                ):
                    routing.replay(Path(tmp))

    def test_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            factory = Path(tmp)
            batch = factory / routing.FIXTURE / routing.BATCH
            batch.parent.mkdir(parents=True)
            data = json.dumps(example()).encode() + b"\n"
            batch.write_bytes(data.replace(b"\n", b"\r\n"))
            manifest = factory / routing.FIXTURE / "MANIFEST.json"
            payload = json.dumps(
                {
                    "files": {
                        routing.BATCH: {
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "records": 1,
                        }
                    },
                    "baseline": {"train": 0, "test": 1},
                }
            ).encode()
            manifest.write_bytes(payload)
            with patch.object(
                routing, "MANIFEST_SHA256", hashlib.sha256(payload).hexdigest()
            ):
                report = routing.replay(factory)
                self.assertEqual(report["authority"], "reference_only")
                self.assertEqual(report["test_ids"], ["one"])
                stdout = StringIO()
                with (
                    patch("sys.argv", ["synth_routing", str(factory), "--repeat"]),
                    patch.object(routing, "replay", wraps=routing.replay) as replay,
                    redirect_stdout(stdout),
                ):
                    routing.main()
                self.assertEqual(replay.call_args_list, [call(factory), call(factory)])
                expected = json.dumps(report, sort_keys=True) + "\n"
                self.assertEqual(stdout.getvalue(), expected)
                batch.write_bytes(data + b" ")
                with self.assertRaisesRegex(ValueError, "jsonl: SHA-256"):
                    routing.replay(factory)
                manifest.write_bytes(payload + b" ")
                with self.assertRaisesRegex(ValueError, "MANIFEST.json: SHA-256"):
                    routing.replay(factory)
