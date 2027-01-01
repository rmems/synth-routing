"""Shared helpers for the synth_routing tests."""

from __future__ import annotations

from synth_routing.records import Record


def make_record(
    record_id: str,
    family: str,
    *,
    source: str = "prose",
    label: int = 0,
    features=(0.5, 0.5, 0.5, 0.5),
    layer_top_k=((0, 1),),
    top_k: int = 2,
) -> Record:
    return Record(
        record_id=record_id,
        features=tuple(float(value) for value in features),
        context=f"context for {record_id}",
        context_sha256="0" * 64,
        source=source,
        label=label,
        layer_top_k=tuple(tuple(layer) for layer in layer_top_k),
        top_k=top_k,
        family=family,
        family_label=family,
        family_template_index=None,
        oracle_authority="reference_only",
        is_llm_teacher=False,
        teacher_grounded=False,
    )


def make_dataset(family_count: int = 10, per_family: int = 8, width: int = 3) -> list[Record]:
    records: list[Record] = []
    for family in range(family_count):
        for index in range(per_family):
            label = (family + index) % 4
            records.append(
                make_record(
                    f"f{family:02d}-{index:02d}",
                    f"family-{family:02d}",
                    source=f"source-{family % 3}",
                    label=label,
                    features=tuple(
                        ((family * 7 + index * 3 + i) % 5) / 5.0 for i in range(width)
                    ),
                    layer_top_k=((label, (label + 1) % 4),),
                )
            )
    return records
