"""Held-out context-family experiment.

Compares fixed learned routing predictors against the majority-class reference
baseline on a split frozen by context family, reporting top-1 accuracy, top-k
overlap, sample counts and uncertainty across split seeds, separately by source
(the record's context domain). Real-model transfer stays explicitly unmeasured
until an independently sourced teacher trace is available.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Sequence

from .errors import EvaluationError, SplitLeakError
from .families import REFERENCE_COMMIT, REFERENCE_TEMPLATES
from .metrics import score_records, summarize
from .models import (
    LogisticConfig,
    MlpConfig,
    fit_logistic,
    fit_majority,
    fit_mlp,
    standardize,
    to_samples,
)
from .records import Record
from .splits import (
    FamilySplit,
    freeze_family_split,
    leak_self_check,
    split_problems,
)

MODEL_ORDER = ("majority_class", "logistic_regression", "mlp")
REFERENCE_BASELINE = "majority_class"
LEARNED_MODELS = ("logistic_regression", "mlp")
DEFAULT_SEEDS = tuple(range(10))
MIN_LIFT = 0.05
MIN_TEST_RECORDS = 20
SCHEMA = "synth-routing/held-out-context-families/1.0.0"


def _agresti_coull_stderr(accuracy: float, count: int) -> float:
    """Agresti-Coull adjusted standard error of a proportion, as in the reference gate."""

    adjusted = (accuracy * count + 2.0) / (count + 4.0)
    return math.sqrt(adjusted * (1.0 - adjusted) / (count + 4.0))


def _dataset_summary(
    records: Sequence[Record],
    skipped: Sequence[dict[str, Any]],
    read: int,
    path: str | None,
) -> dict[str, Any]:
    sources: dict[str, int] = defaultdict(int)
    families: dict[str, dict[str, Any]] = {}
    authorities: set[str] = set()
    any_llm_teacher = False
    any_teacher_grounded = False
    for record in records:
        sources[record.source] += 1
        entry = families.setdefault(
            record.family,
            {
                "id": record.family,
                "label": record.family_label,
                "sources": set(),
                "records": 0,
                "reference_template_index": record.family_template_index,
            },
        )
        entry["sources"].add(record.source)
        entry["records"] += 1
        authorities.add(record.oracle_authority or "unspecified")
        any_llm_teacher = any_llm_teacher or record.is_llm_teacher
        any_teacher_grounded = any_teacher_grounded or record.teacher_grounded
    family_list = [
        {
            "id": entry["id"],
            "label": entry["label"],
            "sources": sorted(entry["sources"]),
            "records": entry["records"],
            "reference_template_index": entry["reference_template_index"],
        }
        for entry in (families[family] for family in sorted(families))
    ]
    return {
        "path": path,
        "records_read": read,
        "records_used": len(records),
        "records_skipped": list(skipped),
        "feature_dim": len(records[0].features) if records else 0,
        "sources": {source: sources[source] for source in sorted(sources)},
        "families": family_list,
        "provenance": {
            "oracle_authorities": sorted(authorities),
            "any_llm_teacher": any_llm_teacher,
            "any_teacher_grounded": any_teacher_grounded,
            "reference_only": not any_teacher_grounded,
        },
    }


def is_teacher_evidence(record: Record) -> bool:
    """Whether a record carries authoritative teacher evidence.

    A record counts only when the genuine-boolean flags agree on a teacher
    route and the oracle holds authoritative (not reference_only) authority.
    Binding the trace to a pinned revision, tokenizer and routing shape stays
    the trace importer's job before such records reach this experiment.
    """

    return (
        record.teacher_grounded
        and record.is_llm_teacher
        and record.oracle_authority == "authoritative"
    )


def real_model_transfer_status(
    scored_records: Sequence[Record],
    corpus_records: Sequence[Record] | None = None,
) -> dict[str, Any]:
    """Transfer to a real teacher's routes stays unmeasured without held-out teacher evidence.

    The status is decided by the records that were actually scored (the held-out
    sides), not by flags elsewhere in the corpus: a teacher-grounded family that
    only ever lands in training does not measure real-model transfer.
    """

    corpus = list(corpus_records) if corpus_records is not None else list(scored_records)
    scored = list(scored_records)
    held_out_teacher = sum(1 for record in scored if is_teacher_evidence(record))
    corpus_teacher = sum(1 for record in corpus if is_teacher_evidence(record))
    corpus_llm_teacher = sum(1 for record in corpus if record.is_llm_teacher)
    counts = {
        "held_out_teacher_grounded_records": held_out_teacher,
        "held_out_records_scored": len(scored),
        "corpus_teacher_grounded_records": corpus_teacher,
        "corpus_is_llm_teacher_records": corpus_llm_teacher,
    }
    if held_out_teacher == 0:
        return {
            "status": "unmeasured",
            **counts,
            "reason": (
                "no independently sourced teacher trace is held out: "
                f"{held_out_teacher} of {len(scored)} scored records are "
                f"teacher-grounded ({corpus_teacher} of {len(corpus)} corpus records "
                "carry authoritative teacher evidence), so prediction on a real "
                "model's expert routes is not measured"
            ),
            "requires": (
                "an independently sourced recorded teacher trace with a pinned model "
                "revision, tokenizer, runtime, context digest, layer order, expert "
                "count and top-k, held out from fitting"
            ),
        }
    return {
        "status": "measured_on_teacher_trace",
        **counts,
    }


def _validate_gate_inputs(
    min_lift: float, min_test_records: int, holdout_fraction: float
) -> None:
    """Refuse gate inputs that would fake the decision or emit invalid JSON."""

    if (
        isinstance(min_lift, bool)
        or not isinstance(min_lift, (int, float))
        or not math.isfinite(min_lift)
        or min_lift < 0.0
    ):
        raise EvaluationError(
            f"min_lift must be a finite non-negative number, got {min_lift!r}"
        )
    if (
        isinstance(min_test_records, bool)
        or not isinstance(min_test_records, int)
        or min_test_records < 1
    ):
        raise EvaluationError(
            f"min_test_records must be a positive integer, got {min_test_records!r}"
        )
    if (
        isinstance(holdout_fraction, bool)
        or not isinstance(holdout_fraction, (int, float))
        or not math.isfinite(holdout_fraction)
        or not 0.0 < holdout_fraction < 1.0
    ):
        raise EvaluationError(
            "holdout_fraction must be a finite number between 0 and 1, "
            f"got {holdout_fraction!r}"
        )


def _evaluate_split(
    split: FamilySplit,
    records: Sequence[Record],
    *,
    logistic_config: LogisticConfig,
    mlp_config: MlpConfig,
    min_lift: float,
    min_test_records: int,
) -> dict[str, Any]:
    by_id = {record.record_id: record for record in records}
    train = [by_id[record_id] for record_id in split.train_ids]
    test = [by_id[record_id] for record_id in split.test_ids]
    if not train or not test:
        raise EvaluationError(
            f"degenerate split for seed {split.seed}: {len(train)} train / "
            f"{len(test)} test"
        )
    train_samples = to_samples(train)
    test_samples = to_samples(test)
    scaled_train, scaled_test, scaler = standardize(train_samples, test_samples)
    if [sample.record_id for sample in scaled_test] != [
        record.record_id for record in test
    ]:
        raise EvaluationError(
            "standardize must preserve held-out record ids and order"
        )
    features_by_id = {
        sample.record_id: sample.features for sample in scaled_test
    }
    models = {
        "majority_class": fit_majority(train_samples),
        "logistic_regression": fit_logistic(scaled_train, logistic_config),
        "mlp": fit_mlp(scaled_train, mlp_config),
    }
    raw_scores = {
        name: score_records(model, test, features_by_id)
        for name, model in models.items()
    }
    majority_accuracy = raw_scores[REFERENCE_BASELINE]["top1_accuracy"]
    model_report: dict[str, Any] = {}
    for name in MODEL_ORDER:
        entry = dict(raw_scores[name])
        if name in LEARNED_MODELS:
            accuracy = entry["top1_accuracy"]
            lift = round(accuracy - majority_accuracy, 6)
            stderr = _agresti_coull_stderr(accuracy, len(test))
            required_lift = round(max(min_lift, 2.0 * stderr), 6)
            entry["lift_over_majority"] = lift
            entry["required_lift"] = required_lift
            entry["cleared_reference_gate"] = bool(
                len(test) >= min_test_records and lift >= required_lift
            )
        model_report[name] = entry
    per_source: dict[str, Any] = {}
    for source in sorted({record.source for record in test}):
        subset = [record for record in test if record.source == source]
        per_source[source] = {
            "records": len(subset),
            "models": {
                name: score_records(model, subset, features_by_id)
                for name, model in models.items()
            },
        }
    return {
        "seed": split.seed,
        "split_digest": split.digest,
        "train_records": len(train),
        "test_records": len(test),
        "train_families": list(split.train_families),
        "test_families": list(split.test_families),
        "scaler": {"fitted_on": "train", "dim": scaler["dim"]},
        "teacher_grounded_test_records": sum(
            1 for record in test if is_teacher_evidence(record)
        ),
        "models": model_report,
        "per_source": per_source,
    }


def _aggregate(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for name in MODEL_ORDER:
        top1 = [result["models"][name]["top1_accuracy"] for result in seed_results]
        overlap = [
            result["models"][name]["topk_overlap_mean"]
            for result in seed_results
            if result["models"][name]["topk_overlap_mean"] is not None
        ]
        entry: dict[str, Any] = {
            "top1_accuracy": summarize(top1),
            "topk_overlap": summarize(overlap),
        }
        if name in LEARNED_MODELS:
            lifts = [
                result["models"][name]["lift_over_majority"] for result in seed_results
            ]
            entry["lift_over_majority"] = summarize(lifts)
            entry["cleared_reference_gate_seeds"] = sum(
                1
                for result in seed_results
                if result["models"][name]["cleared_reference_gate"]
            )
        aggregate[name] = entry
    return aggregate


def _aggregate_by_source(seed_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    sources = sorted(
        {
            source
            for result in seed_results
            for source in result["per_source"]
        }
    )
    by_source: dict[str, Any] = {}
    for source in sources:
        entries = [
            result["per_source"][source]
            for result in seed_results
            if source in result["per_source"]
        ]
        counts = [entry["records"] for entry in entries]
        models_report: dict[str, Any] = {}
        for name in MODEL_ORDER:
            top1 = [entry["models"][name]["top1_accuracy"] for entry in entries]
            overlap = [
                entry["models"][name]["topk_overlap_mean"]
                for entry in entries
                if entry["models"][name]["topk_overlap_mean"] is not None
            ]
            models_report[name] = {
                "top1_accuracy": summarize(top1),
                "topk_overlap": summarize(overlap),
            }
        by_source[source] = {
            "test_records": summarize(counts),
            "models": models_report,
        }
    return by_source


def _comparison(
    aggregate: dict[str, Any], seed_results: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    means = {
        name: aggregate[name]["top1_accuracy"]["mean"] for name in MODEL_ORDER
    }
    majority_mean = means[REFERENCE_BASELINE]
    best_learned = max(
        LEARNED_MODELS,
        key=lambda name: (means[name] if means[name] is not None else -1.0, name),
    )
    best_mean = means[best_learned]
    return {
        "reference_baseline": REFERENCE_BASELINE,
        "learned_models": list(LEARNED_MODELS),
        "mean_top1_accuracy": means,
        "best_learned": best_learned,
        "best_learned_beats_majority_on_mean": bool(
            best_mean is not None and majority_mean is not None and best_mean > majority_mean
        ),
        "gate_cleared_by_best_learned_any_seed": any(
            result["models"][best_learned]["cleared_reference_gate"]
            for result in seed_results
        ),
    }


def run_experiment(
    records: Sequence[Record],
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    holdout_fraction: float = 0.3,
    holdout_families: Sequence[str] | None = None,
    min_lift: float = MIN_LIFT,
    min_test_records: int = MIN_TEST_RECORDS,
    logistic_config: LogisticConfig = LogisticConfig(),
    mlp_config: MlpConfig = MlpConfig(),
    skipped: Sequence[dict[str, Any]] = (),
    read_count: int | None = None,
    dataset_path: str | None = None,
) -> dict[str, Any]:
    """Run the held-out context-family evaluation and return its report."""

    records = list(records)
    if not records:
        raise EvaluationError("no records to evaluate")
    _validate_gate_inputs(min_lift, min_test_records, holdout_fraction)
    seed_list = tuple(int(seed) for seed in seeds)
    if not seed_list:
        raise EvaluationError("at least one split seed is required")
    if holdout_families is not None:
        seed_list = (seed_list[0],)

    canonical_split = freeze_family_split(
        records,
        seed=seed_list[0],
        holdout_fraction=holdout_fraction,
        holdout_families=holdout_families,
    )
    canonical_problems = split_problems(canonical_split, records)
    if canonical_problems:
        raise SplitLeakError(canonical_problems)
    leak_check = leak_self_check(canonical_split, records)
    if not leak_check["deliberately_leaked_examples_rejected"]:
        raise EvaluationError(
            "leak self-check failed: deliberately leaked examples passed validation"
        )

    seed_results: list[dict[str, Any]] = []
    scored_ids: set[str] = set()
    for seed in seed_list:
        split = freeze_family_split(
            records,
            seed=seed,
            holdout_fraction=holdout_fraction,
            holdout_families=holdout_families,
        )
        problems = split_problems(split, records)
        if problems:
            raise SplitLeakError(problems)
        scored_ids.update(split.test_ids)
        seed_results.append(
            _evaluate_split(
                split,
                records,
                logistic_config=logistic_config,
                mlp_config=mlp_config,
                min_lift=min_lift,
                min_test_records=min_test_records,
            )
        )

    aggregate = _aggregate(seed_results)
    scored_records = [
        record for record in records if record.record_id in scored_ids
    ]
    return {
        "schema": SCHEMA,
        "dataset": _dataset_summary(
            records,
            skipped,
            read_count if read_count is not None else len(records),
            dataset_path,
        ),
        "reference": {
            "context_templates": {
                "source": f"rmems/synthetic-factory@{REFERENCE_COMMIT}",
                "templates": len(REFERENCE_TEMPLATES),
            },
            "model_hyperparameters": {
                "logistic_regression": {
                    "iterations": logistic_config.iterations,
                    "learning_rate": logistic_config.learning_rate,
                    "l2": logistic_config.l2,
                },
                "mlp": {
                    "hidden": mlp_config.hidden,
                    "iterations": mlp_config.iterations,
                    "learning_rate": mlp_config.learning_rate,
                    "seed": mlp_config.seed,
                },
                "note": (
                    "fixed to the reference baseline defaults; not tuned on the "
                    "held-out side"
                ),
            },
        },
        "split": {
            "key": "context_family",
            "holdout_fraction": holdout_fraction,
            "explicit_holdout_families": (
                list(holdout_families) if holdout_families is not None else None
            ),
            "seeds": list(seed_list),
            "frozen_before_fitting": True,
            "canonical": {
                "seed": canonical_split.seed,
                "digest": canonical_split.digest,
                "train_records": len(canonical_split.train_ids),
                "test_records": len(canonical_split.test_ids),
                "family_side": {
                    family: canonical_split.family_side[family]
                    for family in sorted(canonical_split.family_side)
                },
                "train_families": list(canonical_split.train_families),
                "test_families": list(canonical_split.test_families),
            },
            "leak_check": leak_check,
        },
        "reference_gate": {
            "baseline": REFERENCE_BASELINE,
            "min_lift": min_lift,
            "min_test_records": min_test_records,
            "required_lift": (
                "max(min_lift, two Agresti-Coull standard errors of the model's "
                "test accuracy)"
            ),
        },
        "results": {
            "per_seed": seed_results,
            "aggregate": aggregate,
            "by_source": _aggregate_by_source(seed_results),
        },
        "comparison": _comparison(aggregate, seed_results),
        "real_model_transfer": real_model_transfer_status(scored_records, records),
    }
