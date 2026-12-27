"""Tests for medner.evaluate. Run locally: uv run pytest

Write each test BEFORE implementing the function, and make sure it fails
first. A good test here is ASYMMETRIC: precision != recall, a span at the
very end of the sentence, two adjacent spans. Symmetric toy cases are how
the lab's swapped P/R bug went unnoticed.
"""
import pytest

from medner import evaluate


def test_get_spans_entity_at_sentence_end():
    """B-MED I-MED as the LAST two tokens -> one span ending at len(labels)."""
    assert evaluate.get_spans(["O", "B-MED", "I-MED"]) == [(1, 3, "MED")]


def test_get_spans_adjacent_entities():
    """B-X B-X -> two spans, not one."""
    assert evaluate.get_spans(["B-X", "B-X"]) == [
        (0, 1, "X"),
        (1, 2, "X"),
    ]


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


def test_get_spans_matches_seqeval_strict_iob2():
    """Random label sequences (invalid ones too) give the same spans as seqeval."""
    import random
    from seqeval.scheme import IOB2, Entities

    rng = random.Random(0)
    for _ in range(500):
        labels = rng.choices(["O", "B-X", "I-X", "B-Y", "I-Y"], k=8)
        expected = [(e.start, e.end, e.tag) for e in Entities([labels], IOB2).entities[0]]
        assert evaluate.get_spans(labels) == expected


def test_classify_errors_split_mention():
    """One gold mention predicted as two spans is ONE boundary error."""
    assert evaluate.classify_errors(
        ["B-X", "I-X", "I-X"],
        ["B-X", "I-X", "B-X"],
    ) == [("boundary", (0, 3, "X"), (0, 2, "X"))]


def test_classify_errors_merged_mentions():
    """Two gold mentions merged into one prediction are two boundary errors."""
    assert evaluate.classify_errors(
        ["B-X", "B-X", "I-X"],
        ["B-X", "I-X", "I-X"],
    ) == [
        ("boundary", (0, 1, "X"), (0, 3, "X")),
        ("boundary", (1, 3, "X"), (0, 3, "X")),
    ]


def test_error_table_counts_unique_gold_mentions():
    """Split mention + correct + missing + spurious: gold rows add up to 3 mentions."""
    gold = [["B-X", "I-X", "I-X", "O", "B-X", "B-X", "O"]]
    pred = [["B-X", "O", "B-X", "O", "B-X", "O", "B-X"]]

    counts = evaluate.error_table(gold, pred)["count"]

    assert counts["boundary"] == 1
    assert counts["spurious"] == 1
    assert counts.drop("spurious").sum() == 3


class LetterTokenizer:
    """One subtoken per letter; "" stands for a word the tokenizer drops."""

    def tokenize(self, word):
        return list(word)


def _prediction(tokens, gold, pred):
    return {"pmid": "1", "tokens": tokens, "gold_labels": gold, "pred_labels": pred}


def test_scores_by_subtokens_bins_and_exact_match():
    tokens = ["a", "bb", "c", "ddd", "x", ""]
    # gold: "a" (1 per word), "c ddd" ((1+3)/2 = 2), "" (0 subtokens)
    gold = ["B-X", "O", "B-X", "I-X", "O", "B-X"]
    predictions = {
        # finds "a"; "ddd" has wrong limits and falls in another bin than "c ddd"
        "m1": [_prediction(tokens, gold, ["B-X", "O", "O", "B-X", "O", "O"])],
        # finds everything, plus the false positive "bb"
        "m2": [_prediction(tokens, gold, ["B-X", "B-X", "B-X", "I-X", "O", "B-X"])],
    }

    table = evaluate.scores_by_subtokens(predictions, LetterTokenizer())

    assert list(table.index) == ["<= 1", "(1, 1.5]", "(1.5, 2]", "(2, 3]", "> 3"]
    assert table["count", "gold"].tolist() == [2, 0, 1, 0, 0]
    assert table["count", "m1"].tolist() == [1, 0, 0, 1, 0]
    assert table["count", "m2"].tolist() == [2, 0, 2, 0, 0]
    assert table["recall", "m1"].dropna().to_dict() == {"<= 1": 0.5, "(1.5, 2]": 0.0}
    assert table["recall", "m2"].dropna().to_dict() == {"<= 1": 1.0, "(1.5, 2]": 1.0}
    assert table["precision", "m1"].dropna().to_dict() == {"<= 1": 1.0, "(2, 3]": 0.0}
    assert table["precision", "m2"].dropna().to_dict() == {"<= 1": 1.0, "(1.5, 2]": 0.5}
    # m1's boundary error lowers TWO bins: missed gold in (1.5, 2], wrong prediction in (2, 3]
    assert table["f1", "m1"].dropna().to_dict() == pytest.approx({"<= 1": 2 / 3, "(1.5, 2]": 0.0, "(2, 3]": 0.0})
    assert table["f1", "m2"].dropna().to_dict() == pytest.approx({"<= 1": 1.0, "(1.5, 2]": 2 / 3})


def test_scores_by_subtokens_adds_up_to_span_metrics():
    """Weighting the bins by their counts gives back the overall strict P and R."""
    import random

    rng = random.Random(0)
    options = ["O", "B-X", "I-X", "B-Y", "I-Y"]
    sentences = [
        _prediction(rng.choices(["a", "bb", "ccc", "dddd"], k=8),
                    rng.choices(options, k=8), rng.choices(options, k=8))
        for _ in range(300)
    ]

    table = evaluate.scores_by_subtokens({"m": sentences}, LetterTokenizer())
    overall = evaluate.span_metrics(
        [s["gold_labels"] for s in sentences], [s["pred_labels"] for s in sentences])

    for metric, count in [("recall", "gold"), ("precision", "m")]:
        weights = table["count", count]
        assert (table[metric, "m"] * weights).sum() / weights.sum() == pytest.approx(overall[metric])
    weights = table["count", "gold"] + table["count", "m"]
    assert (table["f1", "m"] * weights).sum() / weights.sum() == pytest.approx(overall["f1"])


def test_scores_by_subtokens_without_mentions():
    predictions = {"m": [_prediction(["a"], ["O"], ["O"])]}

    table = evaluate.scores_by_subtokens(predictions, LetterTokenizer())

    assert table["count"].to_numpy().sum() == 0
    assert table[["recall", "precision", "f1"]].isna().all(axis=None)


def test_scores_by_subtokens_rejects_different_sentences():
    predictions = {
        "m1": [_prediction(["a"], ["B-X"], ["B-X"])],
        "m2": [_prediction(["b"], ["B-X"], ["B-X"])],
    }
    with pytest.raises(ValueError, match="same sentences"):
        evaluate.scores_by_subtokens(predictions, LetterTokenizer())


def test_error_table_counts_each_kind():
    gold = [["B-X", "O", "B-X", "I-X"], ["B-X", "O"]]
    pred = [["B-X", "O", "B-X", "O"], ["O", "O"]]

    table = evaluate.error_table(gold, pred)

    assert table["count"].to_dict() == {
        "correct": 1, "boundary": 1, "type": 0, "boundary+type": 0, "missing": 1, "spurious": 0,
    }
    assert table.loc["missing", "pct_errors"] == 50.0


def test_sample_errors_is_seeded_and_skips_correct():
    sentences = [
        {"pmid": str(i), "tokens": ["a", "b", "c"], "labels": ["B-X", "O", "B-X"]} for i in range(10)
    ]
    pred = [["B-X", "O", "O"]] * 10

    sample = evaluate.sample_errors(sentences, pred, n=4, seed=1)

    assert sample == evaluate.sample_errors(sentences, pred, n=4, seed=1)
    assert len(sample) == 4
    assert all(e["kind"] == "missing" and e["gold_text"] == "c" for e in sample)
    assert all(e["pred_span"] is None and e["manual_note"] == "" for e in sample)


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


def test_group_confusion_leaves_out_boundary_errors():
    #        A->A   A->B   spurious  B with wrong limits   C missing
    gold = [["B-A", "B-A", "O", "B-B", "I-B"], ["B-C"]]
    pred = [["B-A", "B-B", "B-A", "B-B", "O"], ["O"]]

    table = evaluate.group_confusion(gold, pred)

    assert list(table.index) == ["A", "B", "C", "spurious"]
    assert list(table.columns) == ["A", "B", "C", "missing"]
    assert table.to_numpy().tolist() == [
        [1, 1, 0, 0],
        [0, 0, 0, 0],   # only a boundary error: the group stays, with no counts
        [0, 0, 0, 1],
        [1, 0, 0, 0],
    ]


def test_group_confusion_agrees_with_error_table():
    import random

    rng = random.Random(0)
    options = ["O", "B-X", "I-X", "B-Y", "I-Y"]
    gold = [rng.choices(options, k=8) for _ in range(300)]
    pred = [rng.choices(options, k=8) for _ in range(300)]

    table = evaluate.group_confusion(gold, pred)
    counts = evaluate.error_table(gold, pred)["count"]

    assert table.loc["X", "X"] + table.loc["Y", "Y"] == counts["correct"]
    assert table.loc["X", "Y"] + table.loc["Y", "X"] == counts["type"]
    assert table["missing"].sum() == counts["missing"]
    assert table.loc["spurious"].sum() == counts["spurious"]


def test_group_confusion_without_mentions():
    assert evaluate.group_confusion([["O"]], [["O"]]).to_numpy().tolist() == [[0]]


def test_f1_vs_frequency_joins_and_sorts():
    per_class = {
        "RARE": {"precision": 0.5, "recall": 0.2, "f1": 0.3, "support": 4},
        "COMMON": {"precision": 0.9, "recall": 0.7, "f1": 0.8, "support": 50},
        "UNSEEN": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 2},
        "ONLY_PREDICTED": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0},
    }
    train_freq = {"RARE": 10, "ONLY_PREDICTED": 7, "COMMON": 900, "ONLY_TRAIN": 3}

    table = evaluate.f1_vs_frequency(per_class, train_freq)

    assert list(table.index) == ["COMMON", "RARE", "ONLY_PREDICTED", "ONLY_TRAIN", "UNSEEN"]
    assert table["train_freq"].tolist() == [900, 10, 7, 3, 0]
    assert table["support"].tolist() == [50, 4, 0, 0, 2]
    # UNSEEN has gold mentions, so its 0 is a real 0; the classes without any are NaN
    assert table["f1"].dropna().to_dict() == {"COMMON": 0.8, "RARE": 0.3, "UNSEEN": 0.0}


def test_f1_vs_frequency_with_real_metrics_and_counts():
    from medner import labels

    gold = [["B-X", "I-X", "B-Y"], ["B-X", "O", "O"]]
    pred = [["B-X", "I-X", "O"], ["B-X", "O", "O"]]
    train = [{"labels": ["B-Y", "B-X", "I-X"]}, {"labels": ["B-X", "O"]}]

    table = evaluate.f1_vs_frequency(
        evaluate.span_metrics(gold, pred)["per_class"], labels.train_frequency(train))

    assert table.to_dict("index") == {
        "X": {"train_freq": 2, "support": 2, "f1": 1.0},
        "Y": {"train_freq": 1, "support": 1, "f1": 0.0},
    }
