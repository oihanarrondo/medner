"""Tests for medner.encoder's pure and mockable functions."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from medner import encoder
from medner.runs import EncoderConfig


class BatchEncoding(dict):
    def __init__(self, input_ids: list[list[int]], word_ids_per_sentence: list[list[int | None]]):
        super().__init__(input_ids=input_ids)
        self._word_ids = word_ids_per_sentence

    def word_ids(self, batch_index: int = None):
        return self._word_ids[batch_index]
    
    def to(self, device):
        return self


class FakeTokenizer:
    """Small split-word tokenizer: [CLS], first subtoken, second subtoken, [SEP]."""

    def __init__(self, calls: list[dict] | None = None):
        self.calls = calls if calls is not None else []

    def __call__(
        self,
        texts,
        padding=False,
        truncation=True,
        max_length=None,
        is_split_into_words=False,
        **kwargs,
    ):
        self.calls.append({
            "padding": padding,
            "truncation": truncation,
            "max_length": max_length,
            "is_split_into_words": is_split_into_words,
        })
        input_ids = []
        word_ids = []
        for words in texts:
            ids = [101]
            ids_for_sentence = [None]
            for word_idx, word in enumerate(words):
                subtoken_count = 2 if word == "longword" else 1
                ids.extend([200 + word_idx] * subtoken_count)
                ids_for_sentence.extend([word_idx] * subtoken_count)
            ids.append(102)
            ids_for_sentence.append(None)
            input_ids.append(ids)
            word_ids.append(ids_for_sentence)
        return BatchEncoding(input_ids, word_ids)

    def tokenize(self, text: str) -> list[str]:
        if text == "pneumonia":
            return ["pneu", "##monia"]
        if text == "contraindication":
            return ["contra", "##ind", "##ication"]
        return [text]


def test_build_label_maps_is_complete_and_bijective():
    labels = ["I-DISO", "B-DISO", "O", "B-CHEM"]

    label2id, id2label = encoder.build_label_maps(labels)

    assert set(label2id) == set(labels)
    assert set(id2label) == set(range(len(labels)))
    assert all(id2label[index] == label for label, index in label2id.items())
    assert len(set(label2id.values())) == len(labels)


def test_tokenize_aligns_only_first_subtoken_and_uses_max_length():
    tokenizer = FakeTokenizer()
    batch = {
        "tokens": [["the", "longword", "end"]],
        "labels": [["O", "B-DISO", "I-DISO"]],
    }

    result = encoder.tokenize_and_align_labels(
        batch,
        tokenizer,
        {"O": 0, "B-DISO": 1, "I-DISO": 2},
        max_length=12,
    )

    assert tokenizer.calls == [{
        "padding": False,
        "truncation": True,
        "max_length": 12,
        "is_split_into_words": True,
    }]
    assert result["labels"] == [[-100, 0, 1, -100, 2, -100]]


def test_to_hf_dataset_returns_tokenized_dataset():
    sentences = [{
        "tokens": ["the", "longword"],
        "labels": ["O", "B-DISO"],
    }]

    ds = encoder.to_hf_dataset(
        sentences,
        FakeTokenizer(),
        {"O": 0, "B-DISO": 1, "I-DISO": 2},
        max_length=12,
    )

    assert ds["labels"] == [[-100, 0, 1, -100, -100]]
    assert ds["input_ids"] == [[101, 200, 201, 201, 102]]


def test_subtokens_per_word_reports_mean_and_max():
    sentences = [
        {"tokens": ["pneumonia", "IL"], "labels": ["B-DISO", "O"]},
        {"tokens": ["contraindication"], "labels": ["B-CHEM"]},
    ]

    result = encoder.subtokens_per_word(FakeTokenizer(), sentences)

    assert result == {"mean": pytest.approx(2.0), "max": 3}


def test_predict_uses_first_subtoken_and_pads_truncated_words():
    class PredictTokenizer:
        def __call__(self, texts, **kwargs):
            return BatchEncoding([[101, 200, 201, 102]], [[None, 0, 1, None]])

    class PredictModel:
        def __call__(self, input_ids=None, attention_mask=None):
            logits = torch.tensor([[
                [8.0, 0.0],
                [0.0, 9.0],
                [7.0, 1.0],
                [0.0, 2.0],
            ]])
            return SimpleNamespace(logits=logits)
        def eval(self):
            return self
        def to(self, device):
            return self
        def device(self):
            return torch.device("cpu")

    predictions = encoder.predict(
        PredictModel(),
        PredictTokenizer(),
        [{"tokens": ["first", "second", "third"], "labels": ["O", "O", "O"]}],
        {0: "O", 1: "B-DISO"},
        max_length=4,
    )

    assert predictions == [["B-DISO", "O", "O"]]


def test_build_model_loads_pretrained_with_label_maps(monkeypatch):
    import transformers

    class DummyModel:
        def to(self, device):
            return self

    sentinel = DummyModel()
    sentinel_tokenizer = object()
    calls = {}

    def fake_from_pretrained(name, **kwargs):
        calls["name"] = name
        calls.update(kwargs)
        return sentinel
    
    def fake_from_pretrained_tokenizer(name, **kwargs):
        calls["tokenizer_name"] = name
        calls.update(kwargs)
        return sentinel_tokenizer

    monkeypatch.setattr(
        transformers.AutoModelForTokenClassification,
        "from_pretrained",
        fake_from_pretrained,
    )

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        fake_from_pretrained_tokenizer,
    )

    config = EncoderConfig(
        name="test",
        level="Z1",
        label_set="med",
        seed=17,
        model_name="example/biomedical-encoder",
    )

    model, tokenizer = encoder.build_model(config, {"O": 0, "B-MED": 1}, {0: "O", 1: "B-MED"})

    assert model is sentinel
    assert tokenizer is sentinel_tokenizer
    assert calls["name"] == "example/biomedical-encoder"
    assert calls["tokenizer_name"] == "example/biomedical-encoder"
    assert calls["num_labels"] == 2
    assert calls["id2label"] == {0: "O", 1: "B-MED"}
    assert calls["label2id"] == {"O": 0, "B-MED": 1}


def test_test_once_evaluates_first_time_then_reads_from_disk(tmp_path, monkeypatch):
    import transformers
    from medner import runs

    monkeypatch.setattr(runs, "log_environment", lambda: {})
    config = EncoderConfig(name="z2_run", level="Z2", label_set="group", model_name="m", max_length=32)
    run_path = runs.run_dir(config, tmp_path / "runs")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "SemGroups.txt").write_text("DISO|Disorders|T047|Disease\n", encoding="utf-8")

    class DummyModel:
        config = SimpleNamespace(id2label={0: "O", 1: "B-DISO"})

        def to(self, device):
            return self

    monkeypatch.setattr(
        transformers.AutoModelForTokenClassification, "from_pretrained", lambda path: DummyModel())
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda path: object())
    calls = []

    def fake_predict(model, tokenizer, sentences, id2label, max_length, batch_size):
        calls.append(max_length)
        return [["B-DISO", "O"]]

    monkeypatch.setattr(encoder, "predict", fake_predict)
    splits = {"test": [{"pmid": "1", "tokens": ["flu", "."], "labels": ["B-T047", "O"]}]}

    first = encoder.test_once("z2_run", splits, tmp_path / "runs", tmp_path / "data")
    second = encoder.test_once("z2_run", splits, tmp_path / "runs", tmp_path / "data")

    assert first["f1"] == 1.0
    assert second == first
    assert calls == [32]
    saved = runs.load_predictions(run_path / "test_predictions.jsonl")
    assert saved[0]["gold_labels"] == ["B-DISO", "O"]


def test_train_and_evaluate_dev_reads_semgroups_from_data_dir(tmp_path, monkeypatch):
    from medner import runs

    class Stop(Exception):
        """Raised once the labels are converted, before any real training."""

    seen = {}

    def fake_build_model(config, label2id, id2label):
        seen.update(label2id)
        raise Stop

    monkeypatch.setattr(runs, "log_environment", lambda: {})
    monkeypatch.setattr(encoder, "build_model", fake_build_model)
    runs_root, data_dir = tmp_path / "runs", tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "SemGroups.txt").write_text("DISO|Disorders|T047|Disease\n", encoding="utf-8")
    config = EncoderConfig(name="z2_run", level="Z2", label_set="group", model_name="m")
    splits = {"train": [{"pmid": "1", "tokens": ["flu", "."], "labels": ["B-T047", "O"]}]}

    with pytest.raises(Stop):
        encoder.train_and_evaluate_dev(config, splits, runs_root, tmp_path / "ck", data_dir)

    assert set(seen) == {"B-DISO", "O"}
    assert not (runs_root / "SemGroups.txt").exists()
