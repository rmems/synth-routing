"""Tests for record loading and validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from synth_routing.errors import EvaluationError
from synth_routing.records import load_records

ROOT = Path(__file__).resolve().parent.parent
MINIATURE = ROOT / "fixtures" / "miniature_records.jsonl"


def miniature_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in MINIATURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class LoadRecordsTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)

    def write_rows(self, rows: list[dict]) -> Path:
        path = Path(self._dir.name) / "records.jsonl"
        path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_miniature_fixture_loads(self):
        loaded = load_records(MINIATURE)
        self.assertEqual(len(loaded.records), 20)
        self.assertEqual(loaded.read, 20)
        self.assertEqual(loaded.skipped, ())
        self.assertEqual(
            sorted({record.family for record in loaded.records}),
            ["mini-list", "mini-notes", "mini-prompt", "mini-query"],
        )
        self.assertEqual(
            sorted({record.source for record in loaded.records}),
            ["list", "notes", "prompt", "query"],
        )
        first = loaded.records[0]
        self.assertEqual(len(first.features), 12)
        self.assertEqual(first.top_k, 2)
        self.assertEqual(len(first.layer_top_k), 2)
        self.assertEqual(len(first.layer_top_k[0]), 2)
        self.assertFalse(first.teacher_grounded)
        self.assertEqual(first.oracle_authority, "reference_only")

    def test_abstained_result_is_skipped_not_labelled(self):
        rows = miniature_rows()
        rows[0]["result"]["status"] = "abstained"
        loaded = load_records(self.write_rows(rows))
        self.assertEqual(len(loaded.records), 19)
        self.assertEqual(len(loaded.skipped), 1)
        self.assertIn("not 'measured'", loaded.skipped[0]["reason"])

    def test_duplicate_record_id_is_refused(self):
        rows = miniature_rows()
        rows[1]["id"] = rows[0]["id"]
        with self.assertRaises(EvaluationError):
            load_records(self.write_rows(rows))

    def test_inconsistent_feature_width_is_refused(self):
        rows = miniature_rows()
        rows[0]["scenario"]["compact_input"]["features"] = [0.1] * 5
        with self.assertRaises(EvaluationError):
            load_records(self.write_rows(rows))

    def test_reference_template_assigns_family(self):
        from synth_routing.families import REFERENCE_TEMPLATES

        rows = miniature_rows()[:1]
        context = REFERENCE_TEMPLATES[4].template.format(
            noun="thermal", adj="bounded", digit=3
        )
        rows[0]["scenario"]["context"] = context
        rows[0]["scenario"]["context_sha256"] = "1" * 64
        del rows[0]["scenario"]["context_family"]
        loaded = load_records(self.write_rows(rows))
        self.assertEqual(loaded.records[0].family, "template-04")
        self.assertEqual(loaded.records[0].family_template_index, 4)

    def test_missing_file_is_refused(self):
        with self.assertRaises(EvaluationError):
            load_records(Path(self._dir.name) / "missing.jsonl")
