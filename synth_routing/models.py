"""Fixed-hyperparameter baselines for expert prediction.

These follow the reference baselines in rmems/synthetic-factory
(pipelines/router_baseline.py at 94f7a20a1a437fe615a89a53b3aed39b3e8902cc): a
majority-class reference baseline plus two learned predictors - multinomial
logistic regression and a one-hidden-layer tanh MLP. Everything is standard
library and deterministic. Hyperparameters stay at the reference defaults and
are never tuned on the held-out side.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

from .errors import EvaluationError


@dataclass(frozen=True)
class Sample:
    record_id: str
    features: tuple[float, ...]
    label: int


@dataclass(frozen=True)
class LogisticConfig:
    iterations: int = 120
    learning_rate: float = 0.5
    l2: float = 1e-4


@dataclass(frozen=True)
class MlpConfig:
    hidden: int = 12
    iterations: int = 120
    learning_rate: float = 0.3
    seed: int = 17


def _softmax(scores: Sequence[float]) -> list[float]:
    peak = max(scores)
    exponentials = [math.exp(value - peak) for value in scores]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _argmax_index(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda index: (values[index], -index))


def _train_labels(train: Sequence[Sample]) -> tuple[int, ...]:
    labels = tuple(sorted({sample.label for sample in train}))
    if len(labels) < 2:
        raise EvaluationError(
            "training split has fewer than two expert labels; nothing to learn"
        )
    return labels


def to_samples(records) -> list[Sample]:
    return [
        Sample(record_id=record.record_id, features=record.features, label=record.label)
        for record in records
    ]


def standardize(
    train: list[Sample], test: list[Sample]
) -> tuple[list[Sample], list[Sample], dict[str, object]]:
    """Zero-mean unit-variance scaling fitted on the training split only."""

    if not train:
        raise EvaluationError("cannot standardize an empty training split")
    width = len(train[0].features)
    means = [sum(sample.features[i] for sample in train) / len(train) for i in range(width)]
    scales: list[float] = []
    for i in range(width):
        total = sum((sample.features[i] - means[i]) ** 2 for sample in train)
        scales.append(math.sqrt(total / len(train)) or 1.0)

    def apply(rows: list[Sample]) -> list[Sample]:
        return [
            Sample(
                record_id=sample.record_id,
                features=tuple(
                    (value - mean) / scale
                    for value, mean, scale in zip(sample.features, means, scales)
                ),
                label=sample.label,
            )
            for sample in rows
        ]

    return (
        apply(train),
        apply(test),
        {"fitted_on": "train", "dim": width, "mean": means, "scale": scales},
    )


class MajorityModel:
    """Reference baseline: predict the most frequent training expert."""

    name = "majority_class"

    def __init__(self, labels: tuple[int, ...], probabilities: tuple[float, ...]) -> None:
        self.labels = labels
        self.probabilities = probabilities

    def predict_proba(self, features: Sequence[float]) -> tuple[float, ...]:
        return self.probabilities


class LogisticModel:
    """Multinomial logistic regression by deterministic full-batch descent."""

    name = "logistic_regression"

    def __init__(
        self,
        labels: tuple[int, ...],
        weights: list[list[float]],
        bias: list[float],
    ) -> None:
        self.labels = labels
        self.weights = weights
        self.bias = bias

    def predict_proba(self, features: Sequence[float]) -> tuple[float, ...]:
        scores = [
            sum(weight * value for weight, value in zip(row, features)) + offset
            for row, offset in zip(self.weights, self.bias)
        ]
        return tuple(_softmax(scores))


class MlpModel:
    """One tanh hidden layer and a softmax output."""

    name = "mlp"

    def __init__(
        self,
        labels: tuple[int, ...],
        w1: list[list[float]],
        b1: list[float],
        w2: list[list[float]],
        b2: list[float],
    ) -> None:
        self.labels = labels
        self.w1 = w1
        self.b1 = b1
        self.w2 = w2
        self.b2 = b2

    def predict_proba(self, features: Sequence[float]) -> tuple[float, ...]:
        hidden = [
            math.tanh(sum(weight * value for weight, value in zip(row, features)) + offset)
            for row, offset in zip(self.w1, self.b1)
        ]
        logits = [
            sum(weight * value for weight, value in zip(row, hidden)) + offset
            for row, offset in zip(self.w2, self.b2)
        ]
        return tuple(_softmax(logits))


def fit_majority(train: Sequence[Sample]) -> MajorityModel:
    counts: dict[int, int] = {}
    for sample in train:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    if not counts:
        raise EvaluationError("cannot fit a majority baseline on an empty split")
    labels = tuple(sorted(counts))
    total = sum(counts.values())
    probabilities = tuple(counts[label] / total for label in labels)
    return MajorityModel(labels, probabilities)


def fit_logistic(
    train: Sequence[Sample], config: LogisticConfig = LogisticConfig()
) -> LogisticModel:
    labels = _train_labels(train)
    index_of = {label: index for index, label in enumerate(labels)}
    width = len(train[0].features)
    classes = len(labels)
    weights = [[0.0] * width for _ in range(classes)]
    bias = [0.0] * classes
    scale = 1.0 / len(train)
    for _ in range(config.iterations):
        grad_w = [[0.0] * width for _ in range(classes)]
        grad_b = [0.0] * classes
        for sample in train:
            scores = [
                sum(weight * value for weight, value in zip(row, sample.features)) + offset
                for row, offset in zip(weights, bias)
            ]
            errors = _softmax(scores)
            errors[index_of[sample.label]] -= 1.0
            for class_index, error in enumerate(errors):
                if not error:
                    continue
                row = grad_w[class_index]
                for i, value in enumerate(sample.features):
                    row[i] += error * value
                grad_b[class_index] += error
        for row, grad_row in zip(weights, grad_w):
            for i in range(width):
                row[i] -= config.learning_rate * (
                    grad_row[i] * scale + config.l2 * row[i]
                )
        for class_index in range(classes):
            bias[class_index] -= config.learning_rate * grad_b[class_index] * scale
    return LogisticModel(labels, weights, bias)


def fit_mlp(
    train: Sequence[Sample], config: MlpConfig = MlpConfig()
) -> MlpModel:
    labels = _train_labels(train)
    index_of = {label: index for index, label in enumerate(labels)}
    width = len(train[0].features)
    hidden = config.hidden
    classes = len(labels)
    rng = random.Random(config.seed)
    limit = math.sqrt(6.0 / (width + hidden))
    w1 = [[rng.uniform(-limit, limit) for _ in range(width)] for _ in range(hidden)]
    b1 = [0.0] * hidden
    limit2 = math.sqrt(6.0 / (hidden + classes))
    w2 = [[rng.uniform(-limit2, limit2) for _ in range(hidden)] for _ in range(classes)]
    b2 = [0.0] * classes
    step = config.learning_rate / len(train)
    for _ in range(config.iterations):
        gw1 = [[0.0] * width for _ in range(hidden)]
        gb1 = [0.0] * hidden
        gw2 = [[0.0] * hidden for _ in range(classes)]
        gb2 = [0.0] * classes
        for sample in train:
            activated = [
                math.tanh(
                    sum(weight * value for weight, value in zip(row, sample.features))
                    + offset
                )
                for row, offset in zip(w1, b1)
            ]
            logits = [
                sum(weight * value for weight, value in zip(row, activated)) + offset
                for row, offset in zip(w2, b2)
            ]
            delta_out = _softmax(logits)
            delta_out[index_of[sample.label]] -= 1.0
            for class_index, error in enumerate(delta_out):
                if not error:
                    continue
                row = gw2[class_index]
                for h in range(hidden):
                    row[h] += error * activated[h]
                gb2[class_index] += error
            hidden_errors: list[float] = []
            for h in range(hidden):
                upstream = sum(
                    delta_out[class_index] * w2[class_index][h]
                    for class_index in range(classes)
                )
                hidden_errors.append(upstream * (1.0 - activated[h] * activated[h]))
            for h, error in enumerate(hidden_errors):
                if not error:
                    continue
                row = gw1[h]
                for i, value in enumerate(sample.features):
                    row[i] += error * value
                gb1[h] += error
        for row, grad_row in zip(w2, gw2):
            for h in range(hidden):
                row[h] -= step * grad_row[h]
        for class_index in range(classes):
            b2[class_index] -= step * gb2[class_index]
        for row, grad_row in zip(w1, gw1):
            for i in range(width):
                row[i] -= step * grad_row[i]
        for h in range(hidden):
            b1[h] -= step * gb1[h]
    return MlpModel(labels, w1, b1, w2, b2)
