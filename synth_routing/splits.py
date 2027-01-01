"""Family-frozen train/test splits and their leak validation.

The reference baseline split records by a hash of their compact input, which
let repeated prompt templates land on both sides of the split. Here the split
is frozen by context family before any scaler or model is fitted: every record
of a family stays on one side. Validation refuses a split where any family
straddles it, and the deliberate-leak self-check proves the validator catches
exactly that.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterable, Sequence

from .errors import EvaluationError, SplitLeakError
from .records import Record

TRAIN = "train"
TEST = "test"


@dataclass(frozen=True)
class FamilySplit:
    seed: int
    holdout_fraction: float
    family_side: dict[str, str]
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    digest: str

    @property
    def train_families(self) -> tuple[str, ...]:
        return tuple(
            sorted(family for family, side in self.family_side.items() if side == TRAIN)
        )

    @property
    def test_families(self) -> tuple[str, ...]:
        return tuple(
            sorted(family for family, side in self.family_side.items() if side == TEST)
        )


def _digest(
    seed: int,
    holdout_fraction: float,
    family_side: dict[str, str],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
) -> str:
    payload = {
        "seed": seed,
        "holdout_fraction": round(float(holdout_fraction), 6),
        "family_side": {family: family_side[family] for family in sorted(family_side)},
        "train_ids": list(train_ids),
        "test_ids": list(test_ids),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def freeze_family_split(
    records: Sequence[Record],
    *,
    seed: int = 0,
    holdout_fraction: float = 0.3,
    holdout_families: Iterable[str] | None = None,
) -> FamilySplit:
    """Freeze a train/test split by context family before anything is fitted."""

    if not records:
        raise EvaluationError("cannot split an empty record set")
    counts = Counter(record.family for record in records)
    families = sorted(counts)
    if len(families) < 2:
        raise EvaluationError(
            "need at least two context families to freeze a family split, "
            f"found {len(families)}"
        )
    if holdout_families is not None:
        selected = {str(family) for family in holdout_families}
        unknown = sorted(selected - set(families))
        if unknown:
            raise EvaluationError(
                f"holdout_families names unknown context families: {unknown}"
            )
        if not selected or selected == set(families):
            raise EvaluationError(
                "holdout_families must leave at least one family on each side"
            )
        test_families = selected
    else:
        if not 0.0 < holdout_fraction < 1.0:
            raise EvaluationError("holdout_fraction must be between 0 and 1")
        order = families[:]
        random.Random(seed).shuffle(order)
        target = max(1, round(holdout_fraction * len(records)))
        chosen: set[str] = set()
        total = 0
        for family in order:
            if total >= target or len(chosen) == len(families) - 1:
                break
            chosen.add(family)
            total += counts[family]
        test_families = chosen
    family_side = {
        family: (TEST if family in test_families else TRAIN) for family in families
    }
    train_ids = tuple(
        record.record_id for record in records if family_side[record.family] == TRAIN
    )
    test_ids = tuple(
        record.record_id for record in records if family_side[record.family] == TEST
    )
    digest = _digest(seed, holdout_fraction, family_side, train_ids, test_ids)
    return FamilySplit(
        seed=int(seed),
        holdout_fraction=float(holdout_fraction),
        family_side=family_side,
        train_ids=train_ids,
        test_ids=test_ids,
        digest=digest,
    )


def split_problems(
    split: FamilySplit,
    records: Sequence[Record],
    *,
    verify_digest: bool = True,
    require_complete: bool = True,
) -> list[str]:
    """Everything wrong with a split, empty when it is leak-free and complete."""

    by_id = {record.record_id: record for record in records}
    train_ids = set(split.train_ids)
    test_ids = set(split.test_ids)
    problems: list[str] = []
    if not train_ids:
        problems.append("train side is empty")
    if not test_ids:
        problems.append("test side is empty")
    overlap = sorted(train_ids & test_ids)
    if overlap:
        problems.append(
            f"{len(overlap)} record id(s) appear on both sides, e.g. {overlap[:3]}"
        )
    if require_complete:
        missing = sorted(set(by_id) - train_ids - test_ids)
        if missing:
            problems.append(
                f"{len(missing)} record(s) are on neither side, e.g. {missing[:3]}"
            )
    unknown = sorted((train_ids | test_ids) - set(by_id))
    if unknown:
        problems.append(
            f"{len(unknown)} split id(s) name no loaded record, e.g. {unknown[:3]}"
        )
    train_families = {by_id[i].family for i in train_ids if i in by_id}
    test_families = {by_id[i].family for i in test_ids if i in by_id}
    leaked = sorted(train_families & test_families)
    if leaked:
        problems.append(
            "context families straddle the split (leak): " + ", ".join(leaked)
        )
    declared = split.family_side
    for family in sorted(train_families | test_families):
        side = declared.get(family)
        if side not in (TRAIN, TEST):
            problems.append(f"context family {family!r} has no declared side")
        elif family in train_families and side != TRAIN:
            problems.append(
                f"context family {family!r} is declared {side} but has training records"
            )
        elif family in test_families and side != TEST:
            problems.append(
                f"context family {family!r} is declared {side} but has test records"
            )
    if verify_digest:
        expected = _digest(
            split.seed,
            split.holdout_fraction,
            declared,
            split.train_ids,
            split.test_ids,
        )
        if expected != split.digest:
            problems.append("split digest does not match its contents")
    return problems


def validate_split(
    split: FamilySplit,
    records: Sequence[Record],
    *,
    verify_digest: bool = True,
    require_complete: bool = True,
) -> None:
    """Raise SplitLeakError when the split is not a clean family partition."""

    problems = split_problems(
        split,
        records,
        verify_digest=verify_digest,
        require_complete=require_complete,
    )
    if problems:
        raise SplitLeakError(problems)


def with_deliberate_leak(
    split: FamilySplit, records: Sequence[Record]
) -> tuple[FamilySplit, list[Record], Record]:
    """A copy of the split that leaks one training family onto the test side.

    One training record's context is repeated on the test side under a new
    record id, so the same prompt template straddles the split. This is what
    the reference input-hash split allowed and what validation must reject.
    """

    by_id = {record.record_id: record for record in records}
    train_records = [by_id[i] for i in split.train_ids if i in by_id]
    if not train_records or not split.test_ids:
        raise EvaluationError("cannot build a deliberate leak from an empty side")
    donor = train_records[0]
    leaked_id = f"{donor.record_id}#leaked-copy"
    leaked_record = replace(donor, record_id=leaked_id)
    leaked_test_ids = (*split.test_ids, leaked_id)
    leaked_split = replace(
        split,
        test_ids=leaked_test_ids,
        digest=_digest(
            split.seed,
            split.holdout_fraction,
            split.family_side,
            split.train_ids,
            leaked_test_ids,
        ),
    )
    return leaked_split, [*records, leaked_record], donor


def leak_self_check(split: FamilySplit, records: Sequence[Record]) -> dict[str, Any]:
    """Confirm deliberately leaked examples fail split validation."""

    leaked_split, leaked_records, donor = with_deliberate_leak(split, records)
    problems = split_problems(leaked_split, leaked_records)
    return {
        "deliberately_leaked_examples_rejected": bool(problems),
        "leaked_family": donor.family,
        "leaked_record_id": leaked_split.test_ids[-1],
        "problems": problems,
    }
