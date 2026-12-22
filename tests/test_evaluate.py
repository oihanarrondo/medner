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
    assert evaluate.get_spans(["O", "B-MED", "I-MED"]) == [(1, 3, "MED")]


@pytest.mark.skip(reason="TODO")
def test_get_spans_adjacent_entities():
    """B-X B-X -> two spans, not one."""
    assert evaluate.get_spans(["B-X", "B-X"]) == [
        (0, 1, "X"),
        (1, 2, "X"),
    ]


@pytest.mark.skip(reason="TODO")
def test_get_spans_orphan_inside_tag():
    """An I-tag without a preceding B-tag is ignored consistently."""
    assert evaluate.get_spans(["O", "I-X", "O"]) == []


def test_span_metrics_precision_differs_from_recall():
    """1 correct + 1 spurious prediction, 1 gold -> P=0.5, R=1.0."""
    gold = [["B-X", "I-X", "O", "O"]]
    pred = [["B-X", "I-X", "B-X", "O"]]

    metrics = evaluate.span_metrics(gold, pred)

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == pytest.approx(2 / 3)


@pytest.mark.skip(reason="TODO")
def test_classify_errors_each_kind():
    """Cover correct, boundary, type, boundary+type, missing, and spurious."""
    assert evaluate.classify_errors(
        ["B-X", "I-X", "O"],
        ["B-X", "I-X", "O"],
    ) == [("correct", (0, 2, "X"), (0, 2, "X"))]

    assert evaluate.classify_errors(
        ["B-X", "I-X", "O"],
        ["O", "B-X", "I-X"],
    ) == [("boundary", (0, 2, "X"), (1, 3, "X"))]

    assert evaluate.classify_errors(
        ["B-X", "I-X"],
        ["B-Y", "I-Y"],
    ) == [("type", (0, 2, "X"), (0, 2, "Y"))]

    assert evaluate.classify_errors(
        ["B-X", "I-X", "O"],
        ["O", "B-Y", "I-Y"],
    ) == [("boundary+type", (0, 2, "X"), (1, 3, "Y"))]

    assert evaluate.classify_errors(
        ["B-X", "I-X"],
        ["O", "O"],
    ) == [("missing", (0, 2, "X"), None)]

    assert evaluate.classify_errors(
        ["O", "O"],
        ["B-X", "I-X"],
    ) == [("spurious", None, (0, 2, "X"))]


@pytest.mark.skip(reason="TODO")
def test_evaluate_test_refuses_second_call(tmp_path):
    """Second evaluate_test on the same run_dir raises; force=True overwrites."""
    gold = [["B-X", "I-X", "O"]]
    pred = [["B-X", "I-X", "O"]]

    first = evaluate.evaluate_test(tmp_path, gold, pred)
    assert (tmp_path / "test_metrics.json").is_file()

    with pytest.raises(FileExistsError):
        evaluate.evaluate_test(tmp_path, gold, pred)

    forced = evaluate.evaluate_test(tmp_path, gold, pred, force=True)
    assert forced == first
