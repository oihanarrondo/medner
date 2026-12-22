"""Evaluation and error analysis. All metrics are seqeval, strict span level.

Strict = a predicted mention counts only if its span AND type both match the
gold exactly (seqeval mode="strict", scheme=IOB2). Every number in the report
comes from functions in this file, so every level is measured the same way.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas

Span = tuple[int, int, str]
"""(start word index, end word index EXCLUSIVE, type). Pick one convention
and use it everywhere; inclusive/exclusive mix-ups are the classic bug here."""

ErrorKind = Literal["correct", "boundary", "type", "boundary+type", "missing", "spurious"]


def span_metrics(gold: list[list[str]], pred: list[list[str]]) -> dict:
    """Overall P/R/F1 plus seqeval's per-class report (as a dict).

    {"precision", "recall", "f1", "per_class": {label: {p, r, f1, support}}}
    """
    from seqeval.metrics import classification_report
    from seqeval.scheme import IOB2

    report = classification_report(
        y_true=gold,
        y_pred=pred,
        output_dict=True,
        mode="strict",
        scheme=IOB2
    )
    
    overall = report.pop("micro avg")
    return {"precision": overall["precision"],
    "recall": overall["recall"],
    "f1": overall["f1-score"],
    "per_class":
        {label: {"precision": metrics["precision"], "recall": metrics["recall"], "f1": metrics["f1-score"], "support": int(metrics["support"])} for label, metrics in report.items() if label not in ("micro avg", "macro avg", "weighted avg")}}




def evaluate_dev(run_dir: str | Path, gold: list[list[str]], pred: list[list[str]]) -> dict:
    """span_metrics on dev and save them to ``run_dir/dev_metrics.json``.
    May be called as often as you like."""
    from .runs import save_json
    metrics = span_metrics(gold, pred)
    save_json(metrics, Path(run_dir) / "dev_metrics.json")
    return metrics


def evaluate_test(
    run_dir: str | Path, gold: list[list[str]], pred: list[list[str]], *, force: bool = False
) -> dict:
    """span_metrics on test, saved to ``run_dir/test_metrics.json``.

    TEST-ONCE GUARD: if test_metrics.json already exists, raise instead of
    overwriting, unless ``force=True``. If you ever need force, write down
    why in the notebook (e.g. a bug in predict, not "the number was low").
    """
    # TODO
    raise NotImplementedError


def get_spans(labels: list[str]) -> list[Span]:
    """BIO sequence -> list of spans. Decide and document how an I- without a
    preceding B- is handled (seqeval strict ignores it; be consistent)."""
    # TODO (you wrote this in the lab exercise; reuse after fixing the review notes)
    raise NotImplementedError


def classify_errors(gold: list[str], pred: list[str]) -> list[tuple[ErrorKind, Span | None, Span | None]]:
    """Pair gold and predicted spans of ONE sentence and label each pair.

    boundary      overlaps a gold span, same type, different limits  (Z1 "Partial")
    type          same limits, different type
    boundary+type overlaps, both wrong
    missing       gold span with no overlapping prediction            (Z1 "Missing")
    spurious      prediction with no overlapping gold span
    Returns (kind, gold_span, pred_span) triples.
    """
    # TODO
    raise NotImplementedError


def error_table(gold: list[list[str]], pred: list[list[str]]) -> "pandas.DataFrame":
    """Counts of each ErrorKind over a whole split (for the error-typology question)."""
    # TODO
    raise NotImplementedError


def sample_errors(
    sentences: list[dict], pred: list[list[str]], n: int, seed: int
) -> list[dict]:
    """Draw ``n`` errors at random (seeded) for MANUAL analysis.

    Each item: tokens, gold span, predicted span, automatic kind, and an empty
    "manual_note" field for you to fill. Save them so the manual analysis is
    part of the submission, not just a claim in the report.
    """
    # TODO
    raise NotImplementedError


def group_confusion(gold: list[list[str]], pred: list[list[str]]) -> "pandas.DataFrame":
    """Confusion matrix between groups for spans with EXACT boundaries (Z2 G2).
    Rows gold, columns predicted; add a row/column for missing/spurious."""
    # TODO
    raise NotImplementedError


def f1_vs_frequency(per_class: dict, train_freq: dict[str, int]) -> "pandas.DataFrame":
    """Join per-class F1 with training frequency for the long-tail plot."""
    # TODO
    raise NotImplementedError


def mean_std(values: list[float]) -> tuple[float, float]:
    """Mean and sample standard deviation over seeds (brief: 3 seeds when two
    systems differ by < 1 F1)."""
    # TODO
    raise NotImplementedError
