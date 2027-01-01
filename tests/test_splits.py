"""Tests for family-frozen splits and leak validation."""

from __future__ import annotations

import unittest
from dataclasses import replace

from synth_routing.errors import EvaluationError, SplitLeakError
from synth_routing.splits import (
    freeze_family_split,
    leak_self_check,
    split_problems,
    validate_split,
    with_deliberate_leak,
)
from tests.helpers import make_dataset, make_record


class FamilySplitTest(unittest.TestCase):
    def setUp(self):
        self.records = make_dataset()

    def test_every_family_stays_on_one_side(self):
        for seed in range(15):
            split = freeze_family_split(self.records, seed=seed, holdout_fraction=0.3)
            self.assertEqual(split_problems(split, self.records), [])
            train_families = {
                record.family
                for record in self.records
                if record.record_id in set(split.train_ids)
            }
            test_families = {
                record.family
                for record in self.records
                if record.record_id in set(split.test_ids)
            }
            self.assertTrue(split.train_ids)
            self.assertTrue(split.test_ids)
            self.assertFalse(train_families & test_families)

    def test_split_is_deterministic(self):
        first = freeze_family_split(self.records, seed=3)
        second = freeze_family_split(self.records, seed=3)
        self.assertEqual(first, second)
        self.assertEqual(first.digest, second.digest)

    def test_seed_changes_which_families_are_held_out(self):
        outcomes = {
            freeze_family_split(self.records, seed=seed).test_families
            for seed in range(10)
        }
        self.assertGreater(len(outcomes), 1)

    def test_explicit_holdout_families(self):
        split = freeze_family_split(
            self.records,
            seed=0,
            holdout_families=["family-00", "family-01"],
        )
        self.assertEqual(split.test_families, ("family-00", "family-01"))
        self.assertEqual(split_problems(split, self.records), [])

    def test_unknown_holdout_family_is_refused(self):
        with self.assertRaises(EvaluationError):
            freeze_family_split(self.records, holdout_families=["nope"])

    def test_single_family_cannot_be_split(self):
        with self.assertRaises(EvaluationError):
            freeze_family_split([make_record("a", "only"), make_record("b", "only")])

    def test_clean_split_validates(self):
        split = freeze_family_split(self.records, seed=0)
        validate_split(split, self.records)

    def test_deliberately_leaked_examples_fail_validation(self):
        split = freeze_family_split(self.records, seed=0)
        check = leak_self_check(split, self.records)
        self.assertTrue(check["deliberately_leaked_examples_rejected"])
        self.assertTrue(
            any("straddle" in problem for problem in check["problems"]),
            msg=check["problems"],
        )
        leaked_split, leaked_records, donor = with_deliberate_leak(split, self.records)
        self.assertEqual(check["leaked_family"], donor.family)
        with self.assertRaises(SplitLeakError):
            validate_split(leaked_split, leaked_records)

    def test_tampered_split_is_refused(self):
        split = freeze_family_split(self.records, seed=0)
        tampered = replace(split, test_ids=split.test_ids[:-1])
        problems = split_problems(tampered, self.records)
        self.assertIn("split digest does not match its contents", problems)
