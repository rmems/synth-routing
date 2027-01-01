#!/usr/bin/env python3
"""Build the original miniature routing fixture.

Every part of this fixture is synthetic: synthetic templates, slot values,
hashed features and a synthetic routing label. It is not derived from any
Factory record and carries no teacher identity. It exists so the context-family
evaluation can run offline without a Factory checkout.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "fixtures" / "miniature_records.jsonl"

DATASET_FAMILY = "synthetic-miniature-routing"
TEMPLATES = (
    ("notes", "mini-notes", "Memo {digit}: the {slot} was checked and marked {mark}."),
    (
        "query",
        "mini-query",
        "SELECT {slot} FROM ledger WHERE id = {digit} AND state = '{mark}';",
    ),
    ("list", "mini-list", "- {slot}: {mark} (batch {digit})"),
    (
        "prompt",
        "mini-prompt",
        "Summarise the {slot} report for reviewer {digit}; status {mark}.",
    ),
)
SLOTS = ("alpha", "beta", "gamma", "delta")
MARKS = ("ok", "redo", "held", "flagged")
VARIANTS_PER_FAMILY = 5
NUM_EXPERTS = 4
TOP_K = 2
NUM_LAYERS = 2
FEATURE_DIM = 24
COMPACT_DIM = 8
GENERATOR_SEED = 3


def featurize(text: str, dim: int = FEATURE_DIM) -> list[float]:
    buckets = [0.0] * dim
    padded = f"  {text}  "
    for index in range(len(padded) - 2):
        trigram = padded[index : index + 3]
        digest = hashlib.blake2b(trigram.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        buckets[bucket] += sign
    norm = math.sqrt(sum(value * value for value in buckets))
    if not norm:
        return [round(value, 9) for value in buckets]
    return [round(value / norm, 9) for value in buckets]


def compact_view(features: list[float], compact_dim: int = COMPACT_DIM) -> list[float]:
    head = list(features[:compact_dim])
    tail = features[compact_dim:] or [0.0]
    mean = sum(tail) / len(tail)
    energy = math.sqrt(sum(value * value for value in tail))
    return head + [
        round(mean, 9),
        round(energy, 9),
        round(max(tail), 9),
        round(min(tail), 9),
    ]


def build_records() -> list[dict]:
    records: list[dict] = []
    for template_index, (domain, family, template) in enumerate(TEMPLATES):
        for variant in range(VARIANTS_PER_FAMILY):
            slot = SLOTS[variant % len(SLOTS)]
            mark = MARKS[(variant + template_index) % len(MARKS)]
            digit = variant + 1
            context = template.format(slot=slot, mark=mark, digit=digit)
            label = SLOTS.index(slot)
            layers = [
                {
                    "layer": layer,
                    "top_k_experts": [label, (label + 1) % NUM_EXPERTS],
                }
                for layer in range(NUM_LAYERS)
            ]
            records.append(
                {
                    "family": DATASET_FAMILY,
                    "generator": {
                        "authority": "propose_only",
                        "kind": "programmatic",
                        "name": "miniature-context-generator",
                        "seed": GENERATOR_SEED,
                        "version": "1.0.0",
                    },
                    "id": f"mini-{template_index}-{variant:02d}",
                    "oracle": {
                        "authority": "reference_only",
                        "configuration": {
                            "feature_dim": FEATURE_DIM,
                            "num_experts": NUM_EXPERTS,
                            "num_layers": NUM_LAYERS,
                            "top_k": TOP_K,
                        },
                        "fingerprint": {
                            "is_llm_teacher": False,
                            "model": "synthetic_miniature_router",
                            "num_experts_per_tok": TOP_K,
                            "num_layers": NUM_LAYERS,
                            "num_local_experts": NUM_EXPERTS,
                            "revision_or_checkpoint": f"seed:{GENERATOR_SEED}",
                        },
                        "name": "synthetic_miniature_router",
                        "type": "reference_model_router",
                        "version": "1.0.0",
                    },
                    "provenance": {
                        "producer": "scripts/build_miniature_fixture.py",
                    },
                    "result": {
                        "is_llm_teacher": False,
                        "routing": {"layers": layers, "top1_expert": label},
                        "status": "measured",
                        "teacher_grounded": False,
                        "top1_expert": label,
                    },
                    "scenario": {
                        "compact_input": {
                            "compact_dim": COMPACT_DIM + 4,
                            "feature_dim": FEATURE_DIM,
                            "features": compact_view(featurize(context)),
                        },
                        "context": context,
                        "context_family": family,
                        "context_sha256": hashlib.sha256(
                            context.encode("utf-8")
                        ).hexdigest(),
                        "domain": domain,
                    },
                    "schema_version": "oracle-grounded/1.0.0",
                    "validation": {
                        "findings": [],
                        "status": "unvalidated",
                        "validator": None,
                    },
                }
            )
    return records


def main() -> int:
    records = build_records()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(record, sort_keys=True) + "\n" for record in records
    )
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"wrote {len(records)} records to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
