"""Tests for the fixed-hyperparameter baseline models."""

from __future__ import annotations

import unittest

from synth_routing.models import (
    LogisticConfig,
    MlpConfig,
    Sample,
    fit_logistic,
    fit_majority,
    fit_mlp,
    standardize,
)


def toy_samples() -> list[Sample]:
    return [
        Sample("a", (0.9, 0.1), 1),
        Sample("b", (0.8, -0.2), 1),
        Sample("c", (-0.9, 0.1), 0),
        Sample("d", (-0.8, -0.2), 0),
    ]


class MajorityTest(unittest.TestCase):
    def test_predicts_most_frequent_label(self):
        model = fit_majority(
            [Sample("a", (0.0,), 1), Sample("b", (1.0,), 1), Sample("c", (2.0,), 2)]
        )
        self.assertEqual(model.labels, (1, 2))
        self.assertEqual(model.predict_proba((0.0,))[0], 2 / 3)
        self.assertEqual(model.labels[0], 1)

    def test_tie_prefers_lower_label(self):
        model = fit_majority([Sample("a", (0.0,), 2), Sample("b", (1.0,), 1)])
        self.assertEqual(model.labels, (1, 2))
        self.assertEqual(model.predict_proba((0.0,)), (0.5, 0.5))


class LogisticTest(unittest.TestCase):
    def test_learns_a_separable_toy_dataset(self):
        train = toy_samples()
        model = fit_logistic(train)
        self.assertEqual(model.labels, (0, 1))
        for sample in train:
            predicted = model.labels[
                max(
                    range(len(model.labels)),
                    key=lambda i: (model.predict_proba(sample.features)[i], -i),
                )
            ]
            self.assertEqual(predicted, sample.label)

    def test_is_deterministic(self):
        train = toy_samples()
        first = fit_logistic(train)
        second = fit_logistic(train)
        self.assertEqual(first.predict_proba((0.5, 0.5)), second.predict_proba((0.5, 0.5)))


class MlpTest(unittest.TestCase):
    def test_is_deterministic_given_seed(self):
        train = toy_samples()
        first = fit_mlp(train)
        second = fit_mlp(train)
        self.assertEqual(first.predict_proba((0.5, 0.5)), second.predict_proba((0.5, 0.5)))

    def test_different_seed_changes_initialisation(self):
        train = toy_samples()
        default = fit_mlp(train)
        other = fit_mlp(train, MlpConfig(seed=99))
        self.assertNotEqual(
            default.predict_proba((0.5, 0.5)),
            other.predict_proba((0.5, 0.5)),
        )

    def test_config_is_respected(self):
        config = MlpConfig(hidden=3, iterations=2, seed=5)
        model = fit_mlp(toy_samples(), config)
        self.assertEqual(len(model.w1), 3)
        self.assertEqual(len(model.w2), 2)


class StandardizeTest(unittest.TestCase):
    def test_fits_scaling_on_training_rows_only(self):
        train = [Sample("a", (1.0, 2.0), 0), Sample("b", (3.0, 4.0), 1)]
        test = [Sample("c", (100.0, 200.0), 0)]
        scaled_train, scaled_test, scaler = standardize(train, test)
        self.assertEqual(scaler["fitted_on"], "train")
        self.assertEqual(scaler["mean"], [2.0, 3.0])
        self.assertEqual(scaled_train[0].features, (-1.0, -1.0))
        self.assertEqual(scaled_test[0].features[0], (100.0 - 2.0) / scaler["scale"][0])

    def test_changing_test_rows_does_not_move_the_scaler(self):
        train = [Sample("a", (1.0, 2.0), 0), Sample("b", (3.0, 4.0), 1)]
        _, _, first = standardize(train, [Sample("c", (0.0, 0.0), 0)])
        _, _, second = standardize(train, [Sample("c", (10.0, 10.0), 0)])
        self.assertEqual(first["mean"], second["mean"])
        self.assertEqual(first["scale"], second["scale"])
