"""Scores for one held-out split: top-1 accuracy and top-k overlap.

Top-1 is the model's most probable expert against the record's labelled
top-1 expert (the oracle's modal top-1 across layers). Top-k overlap is, for
each recorded layer, the fraction of the model's top-k experts that the layer's
recorded top-k experts also contain, averaged over the record's layers. Records
with no recorded routing layers contribute no overlap denominator.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .models import MlpModel, LogisticModel, MajorityModel
from .records import Record

Model = MajorityModel | LogisticModel | MlpModel


def ranked_labels(model: Model, features: Sequence[float]) -> tuple[int, ...]:
    """The model's labels ordered from most to least probable."""

    probabilities = model.predict_proba(features)
    order = sorted(
        range(len(model.labels)),
        key=lambda index: (-probabilities[index], index),
    )
    return tuple(model.labels[index] for index in order)


def top1_label(model: Model, features: Sequence[float]) -> int:
    return ranked_labels(model, features)[0]


def _record_topk_overlap(
    ranked: tuple[int, ...], record: Record
) -> float | None:
    k = record.top_k
    if k < 1 or not record.layer_top_k:
        return None
    predicted = set(ranked[:k])
    overlaps = [
        len(predicted & set(layer)) / k
        for layer in record.layer_top_k
    ]
    return sum(overlaps) / len(overlaps)


def score_records(
    model: Model,
    records: Sequence[Record],
    features_by_id: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Top-1 and top-k overlap of one fitted model over a set of records."""

    correct = 0
    overlap_sum = 0.0
    overlap_records = 0
    for record in records:
        ranked = ranked_labels(model, features_by_id[record.record_id])
        if ranked and ranked[0] == record.label:
            correct += 1
        overlap = _record_topk_overlap(ranked, record)
        if overlap is not None:
            overlap_sum += overlap
            overlap_records += 1
    total = len(records)
    return {
        "top1_correct": correct,
        "top1_total": total,
        "top1_accuracy": round(correct / total, 6) if total else 0.0,
        "topk_overlap_sum": round(overlap_sum, 6),
        "topk_overlap_records": overlap_records,
        "topk_overlap_mean": (
            round(overlap_sum / overlap_records, 6) if overlap_records else None
        ),
    }


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Mean, sample standard deviation and a normal-approximation 95% interval."""

    numbers = [float(value) for value in values]
    n = len(numbers)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "max": None,
            "ci95": None,
        }
    mean = sum(numbers) / n
    if n > 1:
        variance = sum((value - mean) ** 2 for value in numbers) / (n - 1)
        std = variance ** 0.5
    else:
        std = 0.0
    stderr = std / (n ** 0.5) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": round(min(numbers), 6),
        "max": round(max(numbers), 6),
        "ci95": [round(mean - 1.96 * stderr, 6), round(mean + 1.96 * stderr, 6)],
    }
