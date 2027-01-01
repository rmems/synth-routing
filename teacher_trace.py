"""Import and replay recorded MoE teacher routing traces offline.

The importer reads a local recording shaped like the Synthetic Factory
recorded-teacher interface and fails closed when the trace identity or the
recorded expert routes are incomplete. It never contacts a model: the replay
report keeps live model evidence marked unavailable and preserves each trace's
authority label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

AUTHORITY_TEACHER = "teacher"
AUTHORITY_SYNTHETIC = "synthetic"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Stand-ins whose routing may never be imported as teacher output.
NON_TEACHER_ORACLE_NAMES = frozenset({"reference_moe_router"})
RECOMPUTE_TOLERANCE = 1e-4
MODEL_EVIDENCE_UNAVAILABLE = "unavailable"
ROUTE_STATUS_VALID = "valid"
REQUIRED_TEACHER_FIELDS = (
    "model",
    "revision_or_checkpoint",
    "configuration_sha256",
    "tokenizer",
    "runtime",
    "num_local_experts",
    "num_experts_per_tok",
    "num_layers",
)


class TraceError(ValueError):
    """A recorded trace that cannot be imported as expert routing."""


def key_for(context: str) -> str:
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _is_genuine_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _softmax(values: list[float]) -> list[float]:
    peak = max(values)
    exponentials = [math.exp(value - peak) for value in values]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _entropy_nats(probabilities: list[float]) -> float:
    return -sum(p * math.log(p) for p in probabilities if p > 0.0)


def _positive_int(teacher: dict[str, Any], field: str) -> int | None:
    value = teacher.get(field)
    if _is_genuine_int(value) and value > 0:
        return value
    return None


def _check_teacher_identity(recording: dict[str, Any]) -> dict[str, Any]:
    teacher = recording.get("teacher")
    if not isinstance(teacher, dict):
        raise TraceError("recording is missing teacher identity")

    missing = [
        field for field in REQUIRED_TEACHER_FIELDS if teacher.get(field) in (None, "")
    ]
    if missing:
        raise TraceError(f"recording is missing teacher fields: {sorted(missing)}")

    for field in ("model", "tokenizer", "runtime"):
        value = teacher[field]
        if not isinstance(value, str) or not value.strip():
            raise TraceError(f"teacher {field} must be a non-empty string")

    revision = teacher["revision_or_checkpoint"]
    if not isinstance(revision, str) or not COMMIT_SHA_RE.fullmatch(
        revision.strip()
    ):
        raise TraceError(
            f"recording names a mutable revision {revision!r}; a trace must "
            "pin a resolved 40-hex commit"
        )

    configuration = teacher["configuration_sha256"]
    if not isinstance(configuration, str) or not SHA256_RE.fullmatch(
        configuration.strip()
    ):
        raise TraceError(
            "teacher configuration_sha256 must be a 64-hex sha256 digest"
        )

    counts = {}
    for field in ("num_local_experts", "num_experts_per_tok", "num_layers"):
        value = _positive_int(teacher, field)
        if value is None:
            raise TraceError(f"teacher {field} must be a positive integer")
        counts[field] = value
    if counts["num_experts_per_tok"] < 2:
        raise TraceError(
            "num_experts_per_tok must be at least 2 to define a top-1/top-2 margin"
        )
    if counts["num_experts_per_tok"] > counts["num_local_experts"]:
        raise TraceError(
            "num_experts_per_tok cannot exceed num_local_experts"
        )

    if not isinstance(teacher.get("is_llm_teacher"), bool):
        raise TraceError(
            "recording must declare teacher is_llm_teacher as true or false"
        )
    is_llm_teacher = teacher["is_llm_teacher"]

    authority = recording.get("authority")
    if authority is None:
        if not is_llm_teacher:
            raise TraceError(
                "recording authority is missing; a non-teacher trace must "
                "remain labeled synthetic"
            )
        authority = AUTHORITY_TEACHER
    if authority == "reference_only":
        raise TraceError(
            "reference-only trace cannot be imported as teacher output"
        )
    if authority not in (AUTHORITY_TEACHER, AUTHORITY_SYNTHETIC):
        raise TraceError(
            f"recording authority {authority!r} cannot be imported as teacher output"
        )
    if authority == AUTHORITY_TEACHER and not is_llm_teacher:
        raise TraceError("teacher trace must declare is_llm_teacher: true")
    if authority == AUTHORITY_SYNTHETIC and is_llm_teacher:
        raise TraceError("synthetic trace must declare is_llm_teacher: false")

    model = teacher["model"].strip()
    if model in NON_TEACHER_ORACLE_NAMES:
        raise TraceError(
            f"recording names {model!r} as its teacher, which is a non-teacher "
            "stand-in; its routing may not be imported as teacher truth"
        )

    return {
        "authority": authority,
        "is_llm_teacher": is_llm_teacher,
        "model": model,
        "revision_or_checkpoint": revision.strip(),
        "configuration_sha256": configuration.strip(),
        "tokenizer": teacher["tokenizer"].strip(),
        "runtime": teacher["runtime"].strip(),
        **counts,
    }


def _check_layer_index(value: Any, expected: int, digest: str, index: int) -> None:
    if not _is_genuine_int(value):
        raise TraceError(
            f"{digest}: layers[{index}].layer must be an integer, got {value!r}"
        )
    if value != expected:
        raise TraceError(
            f"{digest}: layers[{index}].layer is {value} where {expected} was "
            "expected; routing layers must be recorded contiguously from 0 in "
            "model order"
        )


def _check_experts(
    experts: Any, identity: dict[str, Any], digest: str, index: int
) -> list[int]:
    spot = f"{digest}: layers[{index}].top_k_experts"
    if not isinstance(experts, list) or len(experts) < 2:
        raise TraceError(f"{spot} must list at least the top two")
    if not all(_is_genuine_int(value) for value in experts):
        raise TraceError(f"{spot} must be integers")
    declared_top_k = identity["num_experts_per_tok"]
    if len(experts) != declared_top_k:
        raise TraceError(
            f"{spot} lists {len(experts)} experts but num_experts_per_tok is "
            f"{declared_top_k}"
        )
    if len(set(experts)) != len(experts):
        raise TraceError(f"{spot} must not repeat an expert")
    expert_count = identity["num_local_experts"]
    if not all(0 <= value < expert_count for value in experts):
        raise TraceError(
            f"{spot} must lie in [0, {expert_count}) — the declared expert count"
        )
    return list(experts)


def _check_logits(
    logits: Any, identity: dict[str, Any], digest: str, index: int
) -> list[float] | None:
    spot = f"{digest}: layers[{index}].router_logits"
    if logits is None:
        return None
    if not isinstance(logits, list) or not all(_is_number(value) for value in logits):
        raise TraceError(f"{spot} must be an array of finite numbers")
    expert_count = identity["num_local_experts"]
    if len(logits) != expert_count:
        raise TraceError(
            f"{spot} lists {len(logits)} values but num_local_experts is "
            f"{expert_count}"
        )
    return [float(value) for value in logits]


def _experts_align_with_logits(experts: list[int], logits: list[float]) -> bool:
    recorded_values = [logits[expert] for expert in experts]
    top_values = sorted(logits, reverse=True)[: len(experts)]
    return recorded_values == top_values


def _check_layer(
    layer: Any, identity: dict[str, Any], digest: str, index: int
) -> dict[str, Any]:
    if not isinstance(layer, dict):
        raise TraceError(f"{digest}: layers[{index}] must be an object")
    _check_layer_index(layer.get("layer"), index, digest, index)
    experts = _check_experts(layer.get("top_k_experts"), identity, digest, index)
    logits = _check_logits(layer.get("router_logits"), identity, digest, index)
    for field in ("top1_top2_margin", "routing_entropy"):
        if not _is_number(layer.get(field)):
            raise TraceError(f"{digest}: layers[{index}] missing {field}")
    margin = float(layer["top1_top2_margin"])
    if margin < 0:
        raise TraceError(
            f"{digest}: layers[{index}].top1_top2_margin must be nonnegative"
        )
    entropy = float(layer["routing_entropy"])
    max_entropy = math.log(identity["num_local_experts"])
    if entropy < 0 or entropy > max_entropy + RECOMPUTE_TOLERANCE:
        raise TraceError(
            f"{digest}: layers[{index}].routing_entropy must lie in "
            f"[0, {max_entropy:.6f}]"
        )

    if logits is not None:
        if not _experts_align_with_logits(experts, logits):
            raise TraceError(
                f"{digest}: layers[{index}].top_k_experts must carry the top "
                "logit values in order"
            )
        ordered = sorted(logits, reverse=True)
        expected_margin = round(ordered[0] - ordered[1], 6)
        expected_entropy = round(_entropy_nats(_softmax(logits)), 6)
        if abs(margin - expected_margin) > RECOMPUTE_TOLERANCE:
            raise TraceError(
                f"{digest}: layers[{index}].top1_top2_margin is {layer['top1_top2_margin']} "
                f"but router_logits give {expected_margin}"
            )
        if abs(entropy - expected_entropy) > RECOMPUTE_TOLERANCE:
            raise TraceError(
                f"{digest}: layers[{index}].routing_entropy is {layer['routing_entropy']} "
                f"but router_logits give {expected_entropy}"
            )

    return {
        "layer": index,
        "top_k_experts": experts,
        "router_logits": logits,
        "top1_top2_margin": layer["top1_top2_margin"],
        "routing_entropy": layer["routing_entropy"],
    }


def _check_layers(
    layers: Any, identity: dict[str, Any], digest: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(layers, list) or not layers:
        raise TraceError(f"{digest}: recorded routing has no layers")
    declared = identity["num_layers"]
    if len(layers) != declared:
        raise TraceError(
            f"{digest}: routing trace has {len(layers)} layers but num_layers "
            f"is {declared} — a dropped suffix cannot be replayed"
        )
    checked = [
        _check_layer(layer, identity, digest, index)
        for index, layer in enumerate(layers)
    ]
    tops = [layer["top_k_experts"][0] for layer in checked]
    modal, count = Counter(tops).most_common(1)[0]
    return checked, {
        "top1_expert": modal,
        "expert_agreement": round(count / len(tops), 6),
    }


def _check_summary(
    entry: dict[str, Any], summary: dict[str, Any], digest: str
) -> None:
    if "top1_expert" in entry:
        recorded = entry["top1_expert"]
        if not _is_genuine_int(recorded) or recorded != summary["top1_expert"]:
            raise TraceError(
                f"{digest}: top1_expert is {recorded!r} but the recorded layers "
                f"route to {summary['top1_expert']!r}"
            )
    if "expert_agreement" in entry:
        recorded = entry["expert_agreement"]
        if (
            not _is_number(recorded)
            or abs(float(recorded) - summary["expert_agreement"]) > 1e-6
        ):
            raise TraceError(
                f"{digest}: expert_agreement is {recorded!r} but the recorded "
                f"layers agree {summary['expert_agreement']:.6f} of the time"
            )


def _check_observations(
    recording: dict[str, Any], identity: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    observations = recording.get("observations")
    if not isinstance(observations, dict) or not observations:
        raise TraceError("recording contains no routing observations")
    checked: dict[str, dict[str, Any]] = {}
    for digest in sorted(observations):
        entry = observations[digest]
        if not isinstance(digest, str):
            raise TraceError(f"invalid context digest: {digest!r}")
        if not SHA256_RE.fullmatch(digest):
            raise TraceError(f"invalid context digest: {digest!r}")
        if not isinstance(entry, dict):
            raise TraceError(f"{digest}: observation must be an object")
        context = entry.get("context")
        if context is not None:
            if not isinstance(context, str) or not context:
                raise TraceError(f"{digest}: context must be a non-empty string")
            if key_for(context) != digest:
                raise TraceError(f"{digest}: context digest mismatch")
        layers, summary = _check_layers(entry.get("layers"), identity, digest)
        _check_summary(entry, summary, digest)
        checked[digest] = {
            "context": context,
            "layers": layers,
            **summary,
        }
    return checked


def validate_trace(recording: Any) -> dict[str, Any]:
    """Validate a trace, bind its identity, and stamp a canonical input digest."""
    if not isinstance(recording, dict):
        raise TraceError("recording must be a JSON object")
    oracle = recording.get("oracle")
    if recording.get("authority") == "reference_only" or (
        isinstance(oracle, dict) and oracle.get("authority") == "reference_only"
    ):
        raise TraceError(
            "reference-only trace cannot be imported as teacher output"
        )
    for field in ("run_id", "recorded_at"):
        value = recording.get(field)
        if not isinstance(value, str) or not value.strip():
            raise TraceError(f"recording is missing trace field: {field}")
    identity = _check_teacher_identity(recording)
    observations = _check_observations(recording, identity)
    canonical = json.dumps(recording, sort_keys=True, separators=(",", ":"))
    trace = {
        "authority": identity["authority"],
        "is_llm_teacher": identity["is_llm_teacher"],
        "run_id": recording["run_id"].strip(),
        "recorded_at": recording["recorded_at"].strip(),
        "identity": {
            key: identity[key]
            for key in (
                "model",
                "revision_or_checkpoint",
                "configuration_sha256",
                "tokenizer",
                "runtime",
                "num_layers",
                "num_local_experts",
                "num_experts_per_tok",
            )
        },
        "observations": observations,
    }
    trace["trace_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return trace


def import_trace(path: Path | str) -> dict[str, Any]:
    """Read, verify, and bind a local trace recording."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(data).hexdigest()
    try:
        recording = json.loads(data)
    except json.JSONDecodeError as error:
        raise TraceError(f"trace is not valid JSON: {error}") from error
    trace = validate_trace(recording)
    # Bind the report to the exact LF-normalized file bytes.
    trace["trace_sha256"] = digest
    return trace


def replay(trace: dict[str, Any], contexts: list[str]) -> list[dict[str, Any]]:
    """Return the recorded routes for local contexts, matched by digest."""
    if not isinstance(trace, dict) or "observations" not in trace:
        raise TraceError("trace must come from import_trace or validate_trace")
    routes = []
    for context in contexts:
        if not isinstance(context, str):
            raise TraceError("context must be a string")
        digest = key_for(context)
        entry = trace["observations"].get(digest)
        if entry is None:
            raise TraceError(f"no recorded routing for context digest {digest}")
        routes.append(
            {
                "context_digest": digest,
                "layers": json.loads(json.dumps(entry["layers"])),
                "top1_expert": entry["top1_expert"],
                "expert_agreement": entry["expert_agreement"],
            }
        )
    return routes


def build_report(trace: dict[str, Any]) -> dict[str, Any]:
    """Summarize a validated trace with per-layer alignment."""
    observations = trace["observations"]
    digests = sorted(observations)
    identity = trace["identity"]
    layers = []
    for index in range(identity["num_layers"]):
        rows = [observations[digest]["layers"][index] for digest in digests]
        logits_rows = [row for row in rows if row["router_logits"] is not None]
        aligned = sum(
            1
            for row in logits_rows
            if _experts_align_with_logits(
                row["top_k_experts"], row["router_logits"]
            )
        )
        # "aligned" requires router logits for every context in the layer;
        # missing logits leave the layer "partial" or "unverified" even when
        # every logged context agrees with its recorded experts.
        if not logits_rows:
            alignment = "unverified"
        elif aligned == len(rows):
            alignment = "aligned"
        else:
            alignment = "partial"
        tops = [row["top_k_experts"][0] for row in rows]
        modal, count = Counter(tops).most_common(1)[0]
        layers.append(
            {
                "layer": index,
                "contexts": len(rows),
                "logits_contexts": len(logits_rows),
                "aligned_contexts": aligned,
                "alignment": alignment,
                "top_k": identity["num_experts_per_tok"],
                "expert_count": identity["num_local_experts"],
                "top1_expert": modal,
                "expert_agreement": round(count / len(tops), 6),
            }
        )
    return {
        "authority": trace["authority"],
        "is_llm_teacher": trace["is_llm_teacher"],
        "synthetic": trace["authority"] == AUTHORITY_SYNTHETIC,
        "trace_sha256": trace["trace_sha256"],
        "run_id": trace["run_id"],
        "recorded_at": trace["recorded_at"],
        "identity": dict(identity),
        "contexts": len(digests),
        "context_digests": digests,
        "layers": layers,
        "route_status": ROUTE_STATUS_VALID,
        "model_evidence": {
            "status": MODEL_EVIDENCE_UNAVAILABLE,
            "reason": "offline import replays recorded routes; no live teacher "
            "model evidence was collected",
        },
    }


def replay_file(path: Path | str, repeat: bool = False) -> dict[str, Any]:
    """Build the replay report for a trace file, optionally reading it twice."""
    report = build_report(import_trace(path))
    if repeat and report != build_report(import_trace(path)):
        raise TraceError("reports differ")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument(
        "--repeat",
        action="store_true",
        help="require identical reports across two reads",
    )
    args = parser.parse_args()
    try:
        report = json.dumps(
            replay_file(args.trace, repeat=args.repeat), sort_keys=True
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(report)


if __name__ == "__main__":
    main()
