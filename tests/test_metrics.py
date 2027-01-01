"""Tests for top-1 accuracy, top-k overlap and aggregation."""

from __future__ import annotations

import unittest

from synth_routing.metrics import ranked_labels, score_records, summarize, top1_label
from tests.helpers import make_record


class FixedModel:
    def __init__(self, labels, probabilities):
        self.labels = tuple(labels)
        self._probabilities = tuple(probabilities)

    def predict_proba(self, features):
        return self._probabilities


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.model = FixedModel((0, 1, 2, 3), (0.1, 0.6, 0.2, 0.1))
        self.records = [
            make_record(
                "a",
                "family",
                label=1,
                layer_top_k=((1, 2), (2, 1)),
                top_k=2,
            ),
            make_record(
                "b",
                "family",
                label=0,
                layer_top_k=((0, 3),),
                top_k=2,
            ),
        ]
        self.features = {"a": (0.0,), "b": (0.0,)}

    def test_ranking_orders_by_probability_and_tie_by_label(self):
        self.assertEqual(ranked_labels(self.model, (0.0,)), (1, 2, 0, 3))
        self.assertEqual(top1_label(self.model, (0.0,)), 1)
        tied = FixedModel((0, 1, 2), (0.4, 0.4, 0.2))
        self.assertEqual(ranked_labels(tied, (0.0,)), (0, 1, 2))

    def test_top1_accuracy_and_topk_overlap(self):
        score = score_records(self.model, self.records, self.features)
        self.assertEqual(score["top1_correct"], 1)
        self.assertEqual(score["top1_total"], 2)
        self.assertEqual(score["top1_accuracy"], 0.5)
        self.assertEqual(score["topk_overlap_records"], 2)
        self.assertEqual(score["topk_overlap_sum"], 1.0)
        self.assertEqual(score["topk_overlap_mean"], 0.5)

    def test_records_without_routing_layers_have_no_overlap(self):
        bare = make_record("z", "family", label=1, layer_top_k=(), top_k=2)
        score = score_records(self.model, [bare], {"z": (0.0,)})
        self.assertEqual(score["topk_overlap_records"], 0)
        self.assertIsNone(score["topk_overlap_mean"])
        self.assertEqual(score["top1_accuracy"], 1.0)


class SummarizeTest(unittest.TestCase):
    def test_mean_std_and_interval(self):
        summary = summarize([0.2, 0.4, 0.6])
        self.assertEqual(summary["n"], 3)
        self.assertEqual(summary["mean"], 0.4)
        self.assertEqual(summary["std"], 0.2)
        expected_low = round(0.4 - 1.96 * 0.2 / (3 ** 0.5), 6)
        expected_high = round(0.4 + 1.96 * 0.2 / (3 ** 0.5), 6)
        self.assertEqual(summary["ci95"], [expected_low, expected_high])

    def test_single_value_and_empty(self):
        single = summarize([0.5])
        self.assertEqual(single["mean"], 0.5)
        self.assertEqual(single["std"], 0.0)
        self.assertEqual(single["ci95"], [0.5, 0.5])
        empty = summarize([])
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["mean"])
