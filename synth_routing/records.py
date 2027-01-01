"""Loading and validating routing records for the context-family evaluation.

Records follow the oracle-grounded distillation shape used by
rmems/synthetic-factory: the scenario owns the context and compact input, and
the result owns the routing label. A record is usable only when its result was
measured and carries a top-1 expert the oracle stood behind; an abstained
result never becomes a label.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import EvaluationError
from .families import assign_family


@dataclass(frozen=True)
class Record:
    record_id: str
    features: tuple[float, ...]
    context: str
    context_sha256: str
    source: str
    label: int
    layer_top_k: tuple[tuple[int, ...], ...]
    top_k: int
    family: str
    family_label: str
    family_template_index: int | None
    oracle_authority: str | None
    is_llm_teacher: bool
    teacher_grounded: bool


@dataclass(frozen=True)
class LoadResult:
    records: tuple[Record, ...]
    skipped: tuple[dict[str, Any], ...]
    read: int
    path: str


def _is_genuine_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _row_id(row: Any) -> str | None:
    if isinstance(row, dict):
        value = row.get("id")
        if isinstance(value, str) and value:
            return value
    return None


def _compact_features(
    scenario: dict[str, Any],
) -> tuple[tuple[float, ...] | None, str | None]:
    compact = scenario.get("compact_input")
    if not isinstance(compact, dict):
        return None, "scenario.compact_input is missing"
    features = compact.get("features")
    if not isinstance(features, list) or not features:
        return None, "scenario.compact_input.features is missing or empty"
    if not all(_is_number(value) for value in features):
        return None, "compact input contains a non-finite or non-numeric feature"
    return tuple(float(value) for value in features), None


def _routing_layers(result: dict[str, Any]) -> tuple[tuple[int, ...], ...]:
    routing = result.get("routing")
    if not isinstance(routing, dict):
        return ()
    layers = routing.get("layers")
    if not isinstance(layers, list):
        return ()
    recorded: list[tuple[int, ...]] = []
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        experts = layer.get("top_k_experts")
        if not isinstance(experts, list) or not experts:
            continue
        if not all(_is_genuine_int(value) for value in experts):
            continue
        recorded.append(tuple(experts))
    return tuple(recorded)


def _declared_top_k(
    row: dict[str, Any], layer_top_k: tuple[tuple[int, ...], ...]
) -> int:
    oracle = row.get("oracle")
    if isinstance(oracle, dict):
        configuration = oracle.get("configuration")
        if isinstance(configuration, dict):
            top_k = configuration.get("top_k")
            if _is_genuine_int(top_k) and top_k >= 1:
                return top_k
        fingerprint = oracle.get("fingerprint")
        if isinstance(fingerprint, dict):
            top_k = fingerprint.get("num_experts_per_tok")
            if _is_genuine_int(top_k) and top_k >= 1:
                return top_k
    if layer_top_k:
        return len(layer_top_k[0])
    return 0


def _record_from_row(
    row: Any,
) -> tuple[Record | None, str | None]:
    if not isinstance(row, dict):
        return None, "row is not an object"
    record_id = _row_id(row)
    if record_id is None:
        return None, "record id is missing"
    scenario = row.get("scenario")
    result = row.get("result")
    if not isinstance(scenario, dict):
        return None, "scenario is missing"
    if not isinstance(result, dict):
        return None, "result is missing"
    if result.get("status") != "measured":
        return None, f"result status is {result.get('status')!r}, not 'measured'"
    label = result.get("top1_expert")
    if not _is_genuine_int(label):
        return None, "result.top1_expert is not a genuine integer"
    features, problem = _compact_features(scenario)
    if problem is not None or features is None:
        return None, problem
    context = scenario.get("context")
    if not isinstance(context, str) or not context:
        return None, "scenario.context is missing"
    context_sha256 = scenario.get("context_sha256")
    if not isinstance(context_sha256, str) or not context_sha256:
        context_sha256 = hashlib.sha256(context.encode("utf-8")).hexdigest()
    source = scenario.get("domain")
    if not isinstance(source, str) or not source:
        source = "unknown"
    declared_family = scenario.get("context_family")
    assignment = assign_family(
        context,
        declared=declared_family if isinstance(declared_family, str) else None,
    )
    layer_top_k = _routing_layers(result)
    top_k = _declared_top_k(row, layer_top_k)
    oracle = row.get("oracle") if isinstance(row.get("oracle"), dict) else {}
    fingerprint = (
        oracle.get("fingerprint")
        if isinstance(oracle.get("fingerprint"), dict)
        else {}
    )
    authority = oracle.get("authority")
    # Teacher flags are admitted only as genuine booleans: a string such as
    # "false" is truthy and must not turn reference-only output into teacher
    # evidence.
    is_llm_teacher = (
        result.get("is_llm_teacher") is True
        or fingerprint.get("is_llm_teacher") is True
    )
    teacher_grounded = result.get("teacher_grounded") is True
    return (
        Record(
            record_id=record_id,
            features=features,
            context=context,
            context_sha256=context_sha256,
            source=source,
            label=label,
            layer_top_k=layer_top_k,
            top_k=top_k,
            family=assignment.family_id,
            family_label=assignment.label,
            family_template_index=assignment.template_index,
            oracle_authority=authority if isinstance(authority, str) else None,
            is_llm_teacher=is_llm_teacher,
            teacher_grounded=teacher_grounded,
        ),
        None,
    )


def load_records(path: str | Path) -> LoadResult:
    """Read every usable measured record from a JSONL file."""

    source_path = Path(path)
    if not source_path.is_file():
        raise EvaluationError(f"record file not found: {source_path}")
    records: list[Record] = []
    skipped: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    width: int | None = None
    read = 0
    lines = source_path.read_text(encoding="utf-8").splitlines()
    for line_number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        read += 1
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise EvaluationError(
                f"{source_path}:{line_number}: invalid JSON: {exc}"
            ) from exc
        record, reason = _record_from_row(row)
        if reason is not None or record is None:
            skipped.append(
                {
                    "line": line_number,
                    "id": _row_id(row),
                    "reason": reason or "unusable record",
                }
            )
            continue
        if record.record_id in seen_ids:
            raise EvaluationError(
                f"{source_path}:{line_number}: duplicate record id "
                f"{record.record_id!r}; a corpus cannot carry the same record twice"
            )
        if width is None:
            width = len(record.features)
        elif len(record.features) != width:
            raise EvaluationError(
                f"{source_path}:{line_number}: compact input has "
                f"{len(record.features)} features, earlier records have {width}"
            )
        seen_ids.add(record.record_id)
        records.append(record)
    if not records:
        raise EvaluationError(f"no usable measured records in {source_path}")
    return LoadResult(
        records=tuple(records),
        skipped=tuple(skipped),
        read=read,
        path=str(source_path),
    )
