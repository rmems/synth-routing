"""Compare conventional baselines on the pinned reference routing fixture.

The reference implementation lives in Synthetic Factory (see
`REFERENCE_IMPLEMENTATION`). This module replays its majority-class,
multinomial logistic regression and one-hidden-layer MLP baselines on the
pinned 80-row fixture, on the same 48/32 split, and compares the 20-value
compact inputs with the 48 source features.

Every report is offline, stdlib only, deterministic and `reference_only`.
The labels come from the deterministic reference MoE router, not an LLM
teacher.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import synth_routing as routing

REFERENCE_IMPLEMENTATION = (
    "https://github.com/rmems/synthetic-factory/blob/"
    f"{routing.REVISION}/pipelines/router_baseline.py"
)
FAMILY = "moe-router-distillation-trajectories"
ORACLE_NAME = "reference_moe_router"
TARGET = "top1_expert"
FEATURE_DIM = 48
COMPACT_VALUES = 20
HOLDOUT_PCT = 30
MIN_LIFT = 0.05
MIN_TEST_RECORDS = 20
NONLINEAR_MARGIN = 0.03
STDERR_METHOD = "agresti_coull"

VERDICT_NOT_LEARNABLE = "not_learnable_from_compact_inputs"
VERDICT_NOT_LEARNABLE_FULL = "not_learnable_from_full_inputs"
VERDICT_LINEAR = "learnable_linear"
VERDICT_NONLINEAR = "learnable_nonlinear"


@dataclass(frozen=True)
class Record:
    """One verified fixture record with both full and compact inputs."""

    record_id: str
    context: str
    domain: str
    full_features: tuple[float, ...]
    compact_features: tuple[float, ...]
    label: int


@dataclass(frozen=True)
class Sample:
    """One model example: a feature vector and the router's own choice."""

    record_id: str
    features: tuple[float, ...]
    label: int
    domain: str


@dataclass(frozen=True)
class LogisticHyper:
    """Full-batch descent knobs for the logistic baseline."""

    iterations: int = 120
    learning_rate: float = 0.5
    l2: float = 1e-4


@dataclass(frozen=True)
class MlpHyper:
    """Hidden width, descent knobs and seed for the MLP baseline."""

    hidden: int = 12
    iterations: int = 120
    learning_rate: float = 0.3
    seed: int = 17


def _load_fixture(
    factory: Path,
) -> tuple[
    list[Record],
    list[Record],
    list[Record],
    dict[str, Any],
    dict[str, Any],
    list[dict[str, Any]],
]:
    """Verify the pinned manifest and batch and return records plus splits."""
    root = factory / routing.FIXTURE
    manifest = json.loads(
        routing.verified_bytes(root / "MANIFEST.json", routing.MANIFEST_SHA256)
    )
    batch = manifest["files"][routing.BATCH]
    data = routing.verified_bytes(root / routing.BATCH, batch["sha256"])
    raw = [json.loads(line) for line in data.splitlines()]
    if len(raw) != batch["records"]:
        raise ValueError(f"expected {batch['records']} records, found {len(raw)}")
    train_map, test_map = routing.partition(raw)
    records = [_build_record(row) for row in raw]
    ids = {record.record_id for record in records}
    if ids != set(train_map) | set(test_map):
        raise ValueError("split does not cover every record exactly once")
    train = [record for record in records if record.record_id in train_map]
    test = [record for record in records if record.record_id in test_map]
    baseline = manifest["baseline"]
    if (len(train), len(test)) != (baseline.get("train"), baseline.get("test")):
        raise ValueError("split counts disagree with pinned manifest")
    return records, train, test, manifest, batch, raw


def _build_record(row: dict[str, Any]) -> Record:
    if not isinstance(row, dict) or row.get("family") != FAMILY:
        raise ValueError("record is not a router-distillation record")
    record_id = row.get("id")
    scenario = row.get("scenario")
    result = row.get("result")
    if not isinstance(scenario, dict) or not isinstance(result, dict):
        raise TypeError(f"{record_id}: missing scenario or result")
    domain = scenario.get("domain")
    context = scenario.get("context")
    if not isinstance(domain, str) or not domain:
        raise ValueError(f"{record_id}: missing scenario.domain")
    if not isinstance(context, str):
        raise TypeError(f"{record_id}: missing scenario.context")
    if result.get("status") != "measured":
        raise ValueError(f"{record_id}: result.status must be 'measured'")
    label = result.get("top1_expert")
    if not isinstance(label, int) or isinstance(label, bool):
        raise TypeError(f"{record_id}: top1_expert must be an integer")
    compact = tuple(float(value) for value in scenario["compact_input"]["features"])
    if len(compact) != COMPACT_VALUES:
        raise ValueError(f"{record_id}: expected {COMPACT_VALUES} compact values")
    full = tuple(routing.featurize(context))
    if len(full) != FEATURE_DIM:
        raise ValueError(f"{record_id}: expected {FEATURE_DIM} source features")
    return Record(
        record_id=record_id,
        context=context,
        domain=domain,
        full_features=full,
        compact_features=compact,
        label=label,
    )


def _reference_gate(raw: list[dict[str, Any]]) -> dict[str, Any]:
    oracles = [row["oracle"] for row in raw]
    names = {oracle.get("name") for oracle in oracles}
    if names != {ORACLE_NAME}:
        raise ValueError(f"expected only {ORACLE_NAME} records, got {sorted(names)}")
    first = oracles[0]
    identity = (
        first.get("authority"),
        first.get("type"),
        first.get("seed"),
        first.get("configuration"),
    )
    for oracle in oracles:
        if (
            oracle.get("authority"),
            oracle.get("type"),
            oracle.get("seed"),
            oracle.get("configuration"),
        ) != identity:
            raise ValueError("records disagree about the reference gate identity")
    fingerprint = first.get("fingerprint", {})
    return {
        "oracle": first.get("name"),
        "type": first.get("type"),
        "authority": first.get("authority"),
        "is_llm_teacher": bool(fingerprint.get("is_llm_teacher")),
        "implementation": first.get("implementation"),
        "seed": first.get("seed"),
        "configuration": first.get("configuration"),
        "label": TARGET,
        "note": (
            "deterministic stand-in router; labels are reference_only and "
            "provide no LLM-teacher evidence"
        ),
    }


def standardize(
    train: list[Sample], test: list[Sample]
) -> tuple[list[Sample], list[Sample], dict[str, list[float]]]:
    """Zero-mean unit-variance scaling fitted on the training split only."""
    if not train:
        raise ValueError("cannot standardize an empty training split")
    width = len(train[0].features)
    means = [
        sum(sample.features[i] for sample in train) / len(train) for i in range(width)
    ]
    scales = []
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
                domain=sample.domain,
            )
            for sample in rows
        ]

    return apply(train), apply(test), {"mean": means, "scale": scales}


def _accuracy(predictions: list[int], truth: list[int]) -> float:
    if not truth:
        return 0.0
    hits = sum(1 for actual, expected in zip(predictions, truth) if actual == expected)
    return hits / len(truth)


def majority_baseline(
    train: list[Sample], test: list[Sample]
) -> tuple[dict[str, Any], list[int]]:
    """Predict the most frequent training label for everything."""
    counts: dict[int, int] = {}
    for sample in train:
        counts[sample.label] = counts.get(sample.label, 0) + 1
    if not counts:
        raise ValueError("cannot fit a majority baseline on an empty split")
    predicted = min(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    predictions = [predicted] * len(test)
    truth = [sample.label for sample in test]
    report = {
        "model": "majority_class",
        "accuracy": round(_accuracy(predictions, truth), 6),
        "predicts": predicted,
        "train_support": counts[predicted],
        "correct": sum(1 for sample in test if sample.label == predicted),
        "test": len(test),
    }
    return report, predictions


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exponentials = [math.exp(value - peak) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _linear_scores(
    weights: list[list[float]], bias: list[float], features: tuple[float, ...]
) -> list[float]:
    return [
        sum(weight * value for weight, value in zip(row, features)) + offset
        for row, offset in zip(weights, bias)
    ]


def _argmax_label(scores: list[float], labels: list[int]) -> int:
    return labels[max(range(len(labels)), key=lambda idx: (scores[idx], -idx))]


def _accumulate_outer(
    errors: list[float],
    inputs: tuple[float, ...] | list[float],
    grad_rows: list[list[float]],
    grad_bias: list[float],
) -> None:
    for c, error in enumerate(errors):
        if not error:
            continue
        row = grad_rows[c]
        for i, value in enumerate(inputs):
            row[i] += error * value
        grad_bias[c] += error


def _prediction_errors(scores: list[float], target_index: int) -> list[float]:
    errors = _softmax(scores)
    errors[target_index] -= 1.0
    return errors


def _model_report(
    name: str,
    predictions: list[int],
    train_predictions: list[int],
    train: list[Sample],
    test: list[Sample],
    **hyper: Any,
) -> dict[str, Any]:
    return {
        "model": name,
        "accuracy": round(_accuracy(predictions, [s.label for s in test]), 6),
        "train_accuracy": round(
            _accuracy(train_predictions, [s.label for s in train]), 6
        ),
        "correct": sum(
            1 for actual, sample in zip(predictions, test) if actual == sample.label
        ),
        "test": len(test),
        **hyper,
    }


def _train_logistic(
    train: list[Sample],
    index_of: dict[int, int],
    hyper: LogisticHyper,
) -> tuple[list[list[float]], list[float]]:
    classes = len(index_of)
    width = len(train[0].features)
    weights = [[0.0] * width for _ in range(classes)]
    bias = [0.0] * classes
    scale = 1.0 / len(train)
    for _ in range(hyper.iterations):
        grad_w = [[0.0] * width for _ in range(classes)]
        grad_b = [0.0] * classes
        for sample in train:
            scores = _linear_scores(weights, bias, sample.features)
            errors = _prediction_errors(scores, index_of[sample.label])
            _accumulate_outer(errors, sample.features, grad_w, grad_b)
        for row, grad_row in zip(weights, grad_w):
            for i, gradient in enumerate(grad_row):
                row[i] -= hyper.learning_rate * (gradient * scale + hyper.l2 * row[i])
        for c, gradient in enumerate(grad_b):
            bias[c] -= hyper.learning_rate * gradient * scale
    return weights, bias


def logistic_baseline(
    train: list[Sample],
    test: list[Sample],
    labels: list[int],
    hyper: LogisticHyper = LogisticHyper(),
) -> tuple[dict[str, Any], list[int]]:
    """Multinomial logistic regression by deterministic full-batch descent."""
    index_of = {label: index for index, label in enumerate(labels)}
    weights, bias = _train_logistic(train, index_of, hyper)

    def predict(example: Sample) -> int:
        return _argmax_label(_linear_scores(weights, bias, example.features), labels)

    predictions = [predict(sample) for sample in test]
    train_predictions = [predict(sample) for sample in train]
    report = _model_report(
        "logistic_regression",
        predictions,
        train_predictions,
        train,
        test,
        **asdict(hyper),
    )
    return report, predictions


class _Mlp:
    """One tanh hidden layer plus softmax output, seeded as in Factory."""

    def __init__(self, width: int, hidden: int, classes: int, seed: int) -> None:
        rng = random.Random(seed)  # deterministic initialisation
        limit = math.sqrt(6.0 / (width + hidden))
        self.w1 = [
            [rng.uniform(-limit, limit) for _ in range(width)] for _ in range(hidden)
        ]
        self.b1 = [0.0] * hidden
        limit2 = math.sqrt(6.0 / (hidden + classes))
        self.w2 = [
            [rng.uniform(-limit2, limit2) for _ in range(hidden)]
            for _ in range(classes)
        ]
        self.b2 = [0.0] * classes
        self.width = width
        self.hidden = hidden
        self.classes = classes

    def forward(self, features: tuple[float, ...]) -> tuple[list[float], list[float]]:
        hidden_pre = _linear_scores(self.w1, self.b1, features)
        activated = [math.tanh(value) for value in hidden_pre]
        logits = [
            sum(weight * value for weight, value in zip(row, activated)) + offset
            for row, offset in zip(self.w2, self.b2)
        ]
        return activated, logits

    def _hidden_errors(
        self, delta_out: list[float], activated: list[float]
    ) -> list[float]:
        errors: list[float] = []
        for h in range(self.hidden):
            upstream = sum(delta_out[c] * self.w2[c][h] for c in range(self.classes))
            errors.append(upstream * (1.0 - activated[h] * activated[h]))
        return errors

    def train_epoch(
        self, train: list[Sample], index_of: dict[int, int], step: float
    ) -> None:
        gw1 = [[0.0] * self.width for _ in range(self.hidden)]
        gb1 = [0.0] * self.hidden
        gw2 = [[0.0] * self.hidden for _ in range(self.classes)]
        gb2 = [0.0] * self.classes
        for sample in train:
            activated, logits = self.forward(sample.features)
            delta_out = _prediction_errors(logits, index_of[sample.label])
            _accumulate_outer(delta_out, activated, gw2, gb2)
            _accumulate_outer(
                self._hidden_errors(delta_out, activated),
                sample.features,
                gw1,
                gb1,
            )
        self._descend((self.w2, self.b2), (gw2, gb2), step)
        self._descend((self.w1, self.b1), (gw1, gb1), step)

    @staticmethod
    def _descend(
        params: tuple[list[list[float]], list[float]],
        grads: tuple[list[list[float]], list[float]],
        step: float,
    ) -> None:
        weights, bias = params
        grad_rows, grad_bias = grads
        for row, grad_row in zip(weights, grad_rows):
            for i, gradient in enumerate(grad_row):
                row[i] -= step * gradient
        for c, gradient in enumerate(grad_bias):
            bias[c] -= step * gradient


def mlp_baseline(
    train: list[Sample],
    test: list[Sample],
    labels: list[int],
    hyper: MlpHyper = MlpHyper(),
) -> tuple[dict[str, Any], list[int]]:
    """One tanh hidden layer, softmax output, deterministic full-batch descent."""
    index_of = {label: index for index, label in enumerate(labels)}
    model = _Mlp(len(train[0].features), hyper.hidden, len(labels), hyper.seed)
    step = hyper.learning_rate / len(train)
    for _ in range(hyper.iterations):
        model.train_epoch(train, index_of, step)

    def predict(example: Sample) -> int:
        _, scores = model.forward(example.features)
        return _argmax_label(scores, labels)

    predictions = [predict(sample) for sample in test]
    train_predictions = [predict(sample) for sample in train]
    report = _model_report(
        "mlp", predictions, train_predictions, train, test, **asdict(hyper)
    )
    return report, predictions


def _significance_floor(
    accuracy: float, test_count: int, min_lift: float
) -> tuple[float, float]:
    """(stderr, required_lift) using the Agresti-Coull-adjusted proportion."""
    adjusted = (accuracy * test_count + 2.0) / (test_count + 4.0)
    stderr = math.sqrt(adjusted * (1.0 - adjusted) / (test_count + 4.0))
    return stderr, round(max(min_lift, 2.0 * stderr), 6)


def _verdict(
    lift: float,
    required_lift: float,
    test_count: int,
    mlp_accuracy: float,
    logistic_accuracy: float,
    not_learnable_verdict: str = VERDICT_NOT_LEARNABLE,
) -> str:
    if test_count < MIN_TEST_RECORDS:
        return not_learnable_verdict
    if lift < required_lift:
        return not_learnable_verdict
    if mlp_accuracy > logistic_accuracy + NONLINEAR_MARGIN:
        return VERDICT_NONLINEAR
    return VERDICT_LINEAR


def _gate_reason(verdict: str, report: dict[str, Any], inputs: str) -> str:
    if verdict in (VERDICT_NOT_LEARNABLE, VERDICT_NOT_LEARNABLE_FULL):
        test_count = report["test"]
        if test_count < MIN_TEST_RECORDS:
            detail = (
                f"the holdout is {test_count} records, below the "
                f"{MIN_TEST_RECORDS} needed for a baseline number to mean anything"
            )
        else:
            detail = (
                "no conventional baseline beat the majority class by "
                f"{report['required_lift']} (max of min_lift and two "
                "Agresti-Coull standard errors of the test accuracy)"
            )
        return (
            detail + f" — the target is not learnable from these {inputs}, so an "
            "SNN student is not justified"
        )
    if verdict == VERDICT_LINEAR:
        return (
            "a linear model already predicts the router; an SNN student is "
            "only justified if it beats the best conventional baseline"
        )
    if verdict == VERDICT_NONLINEAR:
        return (
            "the MLP is meaningfully ahead of the linear model, so there is "
            "non-linear structure a richer student could exploit"
        )
    return "unknown verdict; refusing to escalate"


def _confusion_matrix(
    predictions: list[int], truth: list[int], categories: list[int]
) -> dict[str, Any]:
    index = {label: i for i, label in enumerate(categories)}
    matrix = [[0] * len(categories) for _ in categories]
    for actual, predicted in zip(truth, predictions):
        matrix[index[actual]][index[predicted]] += 1
    return {
        "labels": categories,
        "rows": "true_label",
        "columns": "predicted_label",
        "matrix": matrix,
    }


def _evaluate_view(
    train: list[Sample],
    test: list[Sample],
    inputs: str,
    not_learnable_verdict: str = VERDICT_NOT_LEARNABLE,
) -> dict[str, Any]:
    """Run the three baselines on one feature view and return its report."""
    if not train or not test:
        raise ValueError("degenerate split; cannot evaluate a baseline")
    if len(train) + len(test) < 8:
        raise ValueError("need at least 8 samples to evaluate a baseline")
    labels = sorted({sample.label for sample in train})
    if len(labels) < 2:
        raise ValueError("router labels are constant; nothing to distil")
    scaled_train, scaled_test, scaler = standardize(train, test)
    majority_report, majority_predictions = majority_baseline(train, test)
    logistic_report, logistic_predictions = logistic_baseline(
        scaled_train, scaled_test, labels, LogisticHyper()
    )
    mlp_report, mlp_predictions = mlp_baseline(
        scaled_train, scaled_test, labels, MlpHyper()
    )
    models = {
        "majority_class": majority_report,
        "logistic_regression": logistic_report,
        "mlp": mlp_report,
    }
    predictions = {
        "majority_class": majority_predictions,
        "logistic_regression": logistic_predictions,
        "mlp": mlp_predictions,
    }
    truth = [sample.label for sample in test]
    categories = sorted(set(truth) | set(labels))
    matrices = {
        name: _confusion_matrix(values, truth, categories)
        for name, values in predictions.items()
    }
    trained = [logistic_report, mlp_report]
    best = max(trained, key=lambda item: (item["accuracy"], item["model"]))
    majority_accuracy = majority_report["accuracy"]
    lift = round(best["accuracy"] - majority_accuracy, 6)
    stderr, required_lift = _significance_floor(best["accuracy"], len(test), MIN_LIFT)
    verdict = _verdict(
        lift,
        required_lift,
        len(test),
        mlp_report["accuracy"],
        logistic_report["accuracy"],
        not_learnable_verdict=not_learnable_verdict,
    )
    report = {
        "inputs": inputs,
        "feature_dim": len(train[0].features),
        "target": TARGET,
        "samples": len(train) + len(test),
        "train": len(train),
        "test": len(test),
        "holdout_pct": HOLDOUT_PCT,
        "classes": labels,
        "scaler": {
            "fitted_on": "train",
            "dim": len(scaler["mean"]),
            "mean": scaler["mean"],
            "scale": scaler["scale"],
        },
        "models": models,
        "best": {"model": best["model"], "accuracy": best["accuracy"]},
        "lift_over_majority": lift,
        "min_lift": MIN_LIFT,
        "min_test_records": MIN_TEST_RECORDS,
        "nonlinear_margin": NONLINEAR_MARGIN,
        "test_accuracy_stderr": round(stderr, 6),
        "stderr_method": STDERR_METHOD,
        "required_lift": required_lift,
        "verdict": verdict,
        "confusion_matrix": matrices,
        "beats_majority": {},
        "failure_to_beat_majority": [],
    }
    must_beat = max(
        [report["best"]["accuracy"]] + [model["accuracy"] for model in models.values()]
    )
    escalate = verdict not in (VERDICT_NOT_LEARNABLE, VERDICT_NOT_LEARNABLE_FULL)
    report["beats_majority"] = {
        name: models[name]["accuracy"] > majority_accuracy
        for name in ("logistic_regression", "mlp")
    }
    report["failure_to_beat_majority"] = [
        {
            "model": name,
            "correct": models[name]["correct"],
            "test": len(test),
            "accuracy": models[name]["accuracy"],
            "majority_accuracy": majority_accuracy,
            "lift_over_majority": round(
                models[name]["accuracy"] - majority_accuracy, 6
            ),
        }
        for name in ("logistic_regression", "mlp")
        if models[name]["accuracy"] <= majority_accuracy
    ]
    report["gate"] = {
        "escalate_to_snn": escalate,
        "verdict": verdict,
        "must_beat": must_beat,
        "reason": _gate_reason(verdict, report, inputs),
    }
    return report


def _manifest_discrepancies(
    compact: dict[str, Any], manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    """Compare the compact reproduction with the pinned manifest baseline."""
    expected = manifest.get("baseline", {})
    discrepancies: list[dict[str, Any]] = []

    def check(scope: str, field: str, expected_value: Any, actual: Any) -> None:
        if expected_value != actual:
            discrepancies.append(
                {
                    "scope": scope,
                    "field": field,
                    "expected": expected_value,
                    "actual": actual,
                }
            )

    for key in (
        "samples",
        "train",
        "test",
        "classes",
        "feature_dim",
        "holdout_pct",
        "target",
        "min_lift",
        "min_test_records",
        "lift_over_majority",
        "test_accuracy_stderr",
        "stderr_method",
        "required_lift",
        "verdict",
        "best",
    ):
        if key in expected:
            check("baseline", key, expected[key], compact.get(key))
    for key in ("fitted_on", "dim"):
        if key in expected.get("scaler", {}):
            check(
                "baseline.scaler",
                key,
                expected["scaler"][key],
                compact["scaler"].get(key),
            )
    test_count = expected.get("test", compact["test"])
    for name, model_expected in expected.get("baselines", {}).items():
        actual = compact["models"].get(name)
        if actual is None:
            discrepancies.append(
                {
                    "scope": f"baselines.{name}",
                    "field": "model",
                    "expected": name,
                    "actual": None,
                }
            )
            continue
        if "accuracy" in model_expected:
            check(
                f"baselines.{name}",
                "correct",
                round(model_expected["accuracy"] * test_count),
                actual.get("correct"),
            )
        for field, expected_value in model_expected.items():
            check(f"baselines.{name}", field, expected_value, actual.get(field))
    for key, expected_value in expected.get("escalation", {}).items():
        check("escalation", key, expected_value, compact["gate"].get(key))
    return discrepancies


def _expected_correct(manifest: dict[str, Any]) -> dict[str, int]:
    baseline = manifest.get("baseline", {})
    test_count = baseline.get("test", 0)
    return {
        name: round(model["accuracy"] * test_count)
        for name, model in baseline.get("baselines", {}).items()
        if "accuracy" in model
    }


def compare_baselines(factory: Path) -> dict[str, Any]:
    """Reproduce the reference baselines and compare full vs compact inputs."""
    records, train_records, test_records, manifest, batch, raw = _load_fixture(factory)
    compact_train = [
        Sample(
            record.record_id,
            record.compact_features,
            record.label,
            record.domain,
        )
        for record in train_records
    ]
    compact_test = [
        Sample(
            record.record_id,
            record.compact_features,
            record.label,
            record.domain,
        )
        for record in test_records
    ]
    full_train = [
        Sample(
            record.record_id,
            record.full_features,
            record.label,
            record.domain,
        )
        for record in train_records
    ]
    full_test = [
        Sample(
            record.record_id,
            record.full_features,
            record.label,
            record.domain,
        )
        for record in test_records
    ]
    compact = _evaluate_view(
        compact_train, compact_test, "compact inputs", VERDICT_NOT_LEARNABLE
    )
    full = _evaluate_view(
        full_train, full_test, "full inputs", VERDICT_NOT_LEARNABLE_FULL
    )
    discrepancies = _manifest_discrepancies(compact, manifest)
    actual_correct = {
        name: compact["models"][name]["correct"]
        for name in ("majority_class", "logistic_regression", "mlp")
    }
    reference_baseline = {
        "implementation": REFERENCE_IMPLEMENTATION,
        "commit": routing.REVISION,
        "reference_view": "compact",
        "expected_test": manifest.get("baseline", {}).get("test"),
        "expected_correct": _expected_correct(manifest),
        "actual_correct": actual_correct,
        "reproduced": not discrepancies,
        "discrepancies": discrepancies,
    }
    domains = sorted({record.domain for record in records})
    per_domain = {
        domain: {
            "records": sum(1 for record in records if record.domain == domain),
            "train": sum(1 for record in train_records if record.domain == domain),
            "test": sum(1 for record in test_records if record.domain == domain),
        }
        for domain in domains
    }
    train_ids = {record.record_id for record in train_records}
    test_ids = {record.record_id for record in test_records}
    train_inputs = {record.compact_features for record in train_records}
    test_inputs = {record.compact_features for record in test_records}
    split = {
        "holdout_pct": HOLDOUT_PCT,
        "train": len(train_records),
        "test": len(test_records),
        "train_distinct_contexts": len({record.context for record in train_records}),
        "test_distinct_contexts": len({record.context for record in test_records}),
        "per_domain": per_domain,
        "overlapping_ids": len(train_ids & test_ids),
        "overlapping_compact_inputs": len(train_inputs & test_inputs),
        "held_out_ids": sorted(test_ids),
    }
    failures = [
        {"view": view_name, **failure}
        for view_name, view in (("compact", compact), ("full", full))
        for failure in view["failure_to_beat_majority"]
    ]
    comparison = {
        "same_held_out_records": (compact["test"] == full["test"] == len(test_records)),
        "held_out": len(test_records),
        "held_out_ids": sorted(test_ids),
        "compact_vs_full": {
            name: {
                "compact": compact["models"][name]["accuracy"],
                "full": full["models"][name]["accuracy"],
                "delta_full_minus_compact": round(
                    full["models"][name]["accuracy"]
                    - compact["models"][name]["accuracy"],
                    6,
                ),
                "compact_correct": compact["models"][name]["correct"],
                "full_correct": full["models"][name]["correct"],
            }
            for name in ("majority_class", "logistic_regression", "mlp")
        },
        "compact_beats_majority": any(compact["beats_majority"].values()),
        "full_beats_majority": any(full["beats_majority"].values()),
        "failures_to_beat_majority": failures,
    }
    return {
        "authority": routing.AUTHORITY,
        "is_llm_teacher": False,
        "factory_revision": routing.REVISION,
        "input_sha256": batch["sha256"],
        "records": len(records),
        "distinct_contexts": len({record.context for record in records}),
        "distinct_compact_inputs": len({record.compact_features for record in records}),
        "split": split,
        "reference_gate": _reference_gate(raw),
        "reference_baseline": reference_baseline,
        "views": {"compact": compact, "full": full},
        "comparison": comparison,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("factory", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="require identical reports across two reads",
    )
    args = parser.parse_args(argv)
    try:
        report = json.dumps(compare_baselines(args.factory), sort_keys=True)
        if args.repeat and report != json.dumps(
            compare_baselines(args.factory), sort_keys=True
        ):
            raise ValueError("reports differ")
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(report)
    return 0 if json.loads(report)["reference_baseline"]["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
