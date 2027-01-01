"""Errors raised by the held-out context-family evaluation."""

from __future__ import annotations


class EvaluationError(ValueError):
    """Raised when a dataset or split cannot support the evaluation."""


class SplitLeakError(EvaluationError):
    """Raised when a split lets one context family straddle train and test."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(problems))
