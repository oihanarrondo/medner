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
    import os
    if not force and os.path.exists(Path(run_dir) / "test_metrics.json"):
        raise FileExistsError(
            f"test_metrics.json already exists in {run_dir}; use force=True to overwrite"
        )
    from .runs import save_json
    metrics = span_metrics(gold, pred)
    save_json(metrics, Path(run_dir) / "test_metrics.json")
    return metrics


def get_spans(labels: list[str]) -> list[Span]:
    """BIO sequence -> list of spans. Decide and document how an I- without a
    preceding B- is handled (seqeval strict ignores it; be consistent).

    An I- that does not continue an open span of the SAME type is ignored, and
    it closes the open span, exactly as seqeval strict + IOB2 does.
    """
    from .labels import split_label
    spans = []
    start, current = None, None
    for i, label in enumerate([*labels, "O"]):  # the extra "O" closes a final span
        prefix, label_type = split_label(label)
        if current is not None and prefix == "I" and label_type == current:
            continue
        if current is not None:
            spans.append((start, i, current))
            current = None
        if prefix == "B":
            start, current = i, label_type
    return spans


def classify_errors(gold: list[str], pred: list[str]) -> list[tuple[ErrorKind, Span | None, Span | None]]:
    """Pair gold and predicted spans of ONE sentence and label each pair.

    boundary      overlaps a gold span, same type, different limits  (Z1 "Partial")
    type          same limits, different type
    boundary+type overlaps, both wrong
    missing       gold span with no overlapping prediction            (Z1 "Missing")
    spurious      prediction with no overlapping gold span
    Returns (kind, gold_span, pred_span) triples, in sentence order.

    Every gold span appears in exactly ONE triple, paired with the prediction
    it overlaps most (ties: same type first, then leftmost). So a mention split
    into two predictions is one boundary error, and its other fragment is not
    listed (it is not spurious: it does overlap a gold span). Two mentions
    merged into one prediction are two errors, one per mention.
    """
    gold_spans, pred_spans = get_spans(gold), get_spans(pred)

    def best_overlap(span: Span, candidates: list[Span]) -> Span | None:
        def overlap(other: Span) -> int:
            return min(span[1], other[1]) - max(span[0], other[0])

        overlapping = [c for c in candidates if overlap(c) > 0]
        # max() keeps the first of equal candidates, i.e. the leftmost
        return max(overlapping, key=lambda c: (overlap(c), c[2] == span[2]), default=None)

    pairs = [(g, best_overlap(g, pred_spans)) for g in gold_spans]
    pairs += [(None, p) for p in pred_spans if best_overlap(p, gold_spans) is None]

    def kind(g: Span | None, p: Span | None) -> ErrorKind:
        if p is None:
            return "missing"
        if g is None:
            return "spurious"
        same_limits, same_type = g[:2] == p[:2], g[2] == p[2]
        if same_limits:
            return "correct" if same_type else "type"
        return "boundary" if same_type else "boundary+type"

    pairs.sort(key=lambda pair: min(span[:2] for span in pair if span is not None))
    return [(kind(g, p), g, p) for g, p in pairs]


def error_table(gold: list[list[str]], pred: list[list[str]]) -> "pandas.DataFrame":
    """Counts of each ErrorKind over a whole split (for the error-typology question).

    Counts unique gold mentions, so every kind except "spurious" adds up to the
    number of gold mentions. "spurious" counts predictions that overlap no gold.
    One row per kind; ``pct_errors`` is the share among errors ("correct" excluded).
    """
    from collections import Counter
    from typing import get_args
    import pandas as pd

    counts = Counter(
        kind for g, p in zip(gold, pred, strict=True) for kind, _, _ in classify_errors(g, p)
    )
    table = pd.DataFrame({"count": {kind: counts[kind] for kind in get_args(ErrorKind)}})
    errors = table["count"].drop("correct")
    table["pct_errors"] = (100 * errors / max(errors.sum(), 1)).round(1)
    return table


def sample_errors(
    sentences: list[dict], pred: list[list[str]], n: int, seed: int
) -> list[dict]:
    """Draw ``n`` errors at random (seeded) for MANUAL analysis.

    Each item: tokens, gold span, predicted span, automatic kind, and an empty
    "manual_note" field for you to fill. Save them so the manual analysis is
    part of the submission, not just a claim in the report.
    """
    import random

    def text(tokens: list[str], span: Span | None) -> str | None:
        return " ".join(tokens[span[0]:span[1]]) if span is not None else None

    errors = [
        {
            "pmid": sentence["pmid"],
            "tokens": sentence["tokens"],
            "gold_span": g,
            "pred_span": p,
            "gold_text": text(sentence["tokens"], g),
            "pred_text": text(sentence["tokens"], p),
            "kind": kind,
            "manual_note": "",
        }
        for sentence, pred_labels in zip(sentences, pred, strict=True)
        for kind, g, p in classify_errors(sentence["labels"], pred_labels)
        if kind != "correct"
    ]
    return random.Random(seed).sample(errors, min(n, len(errors)))


def recall_by_subtokens(
    predictions: dict[str, list[dict]],
    tokenizer,
    bins: tuple[float, ...] = (0, 1, 1.5, 2, 3, float("inf")),
) -> "pandas.DataFrame":
    """Exact-match recall per model, by how finely ``tokenizer`` splits the gold mention.

    ``predictions`` maps a model name to its runs.load_predictions output. All
    models must cover the same sentences and gold labels. ONE tokenizer bins
    the mentions for every model, so a row always holds the same mentions and
    its recalls are directly comparable.

    Mentions are binned by mean subtokens per word, in intervals (low, high];
    the first one also includes its lower limit. Columns: "mentions", then one
    recall per model (NaN for an empty bin).
    """
    import pandas as pd

    models = list(predictions)
    rows = []
    for versions in zip(*predictions.values(), strict=True):
        tokens, gold_labels = versions[0]["tokens"], versions[0]["gold_labels"]
        if any(v["tokens"] != tokens or v["gold_labels"] != gold_labels for v in versions):
            raise ValueError("All models must have predictions for the same sentences and gold labels")
        found = [set(get_spans(v["pred_labels"])) for v in versions]
        for span in get_spans(gold_labels):
            words = tokens[span[0]:span[1]]
            subtokens = sum(len(tokenizer.tokenize(word)) for word in words)
            rows.append([subtokens / len(words), *(span in spans for spans in found)])

    mentions = pd.DataFrame(rows, columns=["subtokens_per_word", *models])
    names = [f"({low:g}, {high:g}]" for low, high in zip(bins, bins[1:])]
    names[0] = f"<= {bins[1]:g}"
    if bins[-1] == float("inf"):
        names[-1] = f"> {bins[-2]:g}"
    mentions["bin"] = pd.cut(
        mentions["subtokens_per_word"].astype(float), list(bins), labels=names, include_lowest=True
    )
    groups = mentions.groupby("bin", observed=False)
    recall = groups[models].agg(lambda found: found.astype(float).mean())
    recall.insert(0, "mentions", groups.size())
    return recall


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
    import numpy as np
    return float(np.mean(values)), float(np.std(values, ddof=1))
