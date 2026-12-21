"""Tests for medner.evaluate. Run locally: uv run pytest

Write each test BEFORE implementing the function, and make sure it fails
first. A good test here is ASYMMETRIC: precision != recall, a span at the
very end of the sentence, two adjacent spans. Symmetric toy cases are how
the lab's swapped P/R bug went unnoticed.
"""
import pytest

from medner import evaluate


@pytest.mark.skip(reason="TODO")
def test_get_spans_entity_at_sentence_end():
    """B-MED I-MED as the LAST two tokens -> one span ending at len(labels)."""


@pytest.mark.skip(reason="TODO")
def test_get_spans_adjacent_entities():
    """B-X B-X -> two spans, not one."""


@pytest.mark.skip(reason="TODO")
def test_get_spans_orphan_inside_tag():
    """O I-X: behaviour you chose and documented in get_spans."""


@pytest.mark.skip(reason="TODO")
def test_span_metrics_precision_differs_from_recall():
    """1 correct + 1 spurious prediction, 1 gold -> P=0.5, R=1.0."""


@pytest.mark.skip(reason="TODO")
def test_classify_errors_each_kind():
    """One small case per ErrorKind: boundary, type, boundary+type, missing, spurious."""


@pytest.mark.skip(reason="TODO")
def test_evaluate_test_refuses_second_call(tmp_path):
    """Second evaluate_test on the same run_dir raises; force=True overwrites."""
