"""Command line interface for the held-out context-family evaluation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .errors import EvaluationError, SplitLeakError
from .experiment import DEFAULT_SEEDS, MIN_LIFT, MIN_TEST_RECORDS, run_experiment
from .records import load_records
from .splits import freeze_family_split, leak_self_check, split_problems


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _fraction(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if not math.isfinite(number) or not 0.0 < number < 1.0:
        raise argparse.ArgumentTypeError(
            f"must be a finite number between 0 and 1, got {value!r}"
        )
    return number


def _non_negative_finite_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0.0:
        raise argparse.ArgumentTypeError(
            f"must be a finite non-negative number, got {value!r}"
        )
    return number


def _ensure_output_is_not_input(input_path: str, output_path: str) -> None:
    """Refuse an output path that refers to the input records file."""

    source = Path(input_path)
    target = Path(output_path)
    same = False
    try:
        same = target.exists() and source.exists() and target.samefile(source)
    except OSError:
        same = False
    if same or target.resolve() == source.resolve():
        raise EvaluationError(
            f"--output {output_path} refers to the input records file; refusing "
            "to overwrite the dataset"
        )


def _parse_holdout_families(value: str | None) -> list[str] | None:
    if value is None:
        return None
    families = [item.strip() for item in value.split(",") if item.strip()]
    if not families:
        raise EvaluationError("--holdout-families needs at least one family id")
    return families


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.output:
        _ensure_output_is_not_input(args.records, args.output)
    loaded = load_records(args.records)
    report = run_experiment(
        loaded.records,
        seeds=tuple(range(args.seeds)),
        holdout_fraction=args.holdout_fraction,
        holdout_families=_parse_holdout_families(args.holdout_families),
        min_lift=args.min_lift,
        min_test_records=args.min_test_records,
        skipped=loaded.skipped,
        read_count=loaded.read,
        dataset_path=loaded.path,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


def _cmd_leak_check(args: argparse.Namespace) -> int:
    loaded = load_records(args.records)
    split = freeze_family_split(
        loaded.records,
        seed=args.seed,
        holdout_fraction=args.holdout_fraction,
        holdout_families=_parse_holdout_families(args.holdout_families),
    )
    problems = split_problems(split, loaded.records)
    if problems:
        raise SplitLeakError(problems)
    check = leak_self_check(split, loaded.records)
    payload = {
        "seed": split.seed,
        "split_digest": split.digest,
        "train_records": len(split.train_ids),
        "test_records": len(split.test_ids),
        "test_families": list(split.test_families),
        "leak_check": check,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if check["deliberately_leaked_examples_rejected"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m synth_routing",
        description="Evaluate expert prediction on held-out context families.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser(
        "evaluate",
        help="evaluate majority vs learned predictors on a family-frozen split",
    )
    evaluate.add_argument("records", help="oracle-grounded router records (JSONL)")
    evaluate.add_argument(
        "--seeds",
        type=_positive_int,
        default=len(DEFAULT_SEEDS),
        metavar="N",
        help="number of family-split seeds to draw, 0..N-1 (default: %(default)s, must be >= 1)",
    )
    evaluate.add_argument(
        "--holdout-fraction",
        type=_fraction,
        default=0.3,
        help="target share of records on the held-out side (default: %(default)s)",
    )
    evaluate.add_argument(
        "--holdout-families",
        default=None,
        help="comma-separated context family ids to freeze on the test side",
    )
    evaluate.add_argument(
        "--min-lift",
        type=_non_negative_finite_float,
        default=MIN_LIFT,
        help="reference gate minimum lift over majority (default: %(default)s)",
    )
    evaluate.add_argument(
        "--min-test-records",
        type=_positive_int,
        default=MIN_TEST_RECORDS,
        help="reference gate minimum held-out records (default: %(default)s)",
    )
    evaluate.add_argument(
        "--output",
        default=None,
        help="also write the JSON report to this path",
    )
    evaluate.set_defaults(handler=_cmd_evaluate)

    leak = sub.add_parser(
        "leak-check",
        help="draw a family split and confirm deliberately leaked examples fail",
    )
    leak.add_argument("records", help="oracle-grounded router records (JSONL)")
    leak.add_argument("--seed", type=int, default=0)
    leak.add_argument("--holdout-fraction", type=_fraction, default=0.3)
    leak.add_argument("--holdout-families", default=None)
    leak.set_defaults(handler=_cmd_leak_check)

    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except EvaluationError as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 2
