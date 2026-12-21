"""Tests for medner.data functions implemented below ``# Ours``."""
import json

import pytest

from medner import data


def test_first_abstracts_returns_whole_first_n_distinct_pmids():
    sentences = [
        {"pmid": "1", "tokens": ["one"]},
        {"pmid": "1", "tokens": ["again"]},
        {"pmid": "2", "tokens": ["two"]},
        {"pmid": "3", "tokens": ["three"]},
    ]

    assert data.first_abstracts(sentences, 2) == sentences[:3]


def test_group_by_pmid_preserves_sentence_order():
    sentences = [
        {"pmid": "a", "tokens": ["a1"]},
        {"pmid": "b", "tokens": ["b1"]},
        {"pmid": "a", "tokens": ["a2"]},
    ]

    assert data.group_by_pmid(sentences) == {
        "a": [sentences[0], sentences[2]],
        "b": [sentences[1]],
    }


def test_download_skips_existing_and_downloads_missing(tmp_path, monkeypatch):
    existing = tmp_path / "corpus_pubtator.txt.gz"
    existing.write_bytes(b"keep-me")
    monkeypatch.setattr(
        data,
        "FILES",
        {"corpus": "corpus_pubtator.txt.gz", "train": "train.txt"},
    )
    calls = []

    def fake_urlretrieve(url, path):
        calls.append((url, path))
        with open(path, "wb") as f:
            f.write(b"downloaded")

    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    paths = data.download(tmp_path)

    assert existing.read_bytes() == b"keep-me"
    assert paths["train"].read_bytes() == b"downloaded"
    assert [url for url, _ in calls] == [f"{data.URL}/train.txt"]


def test_download_removes_partial_file_and_propagates_error(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FILES", {"train": "train.txt"})

    def failing_urlretrieve(url, path):
        with open(path, "wb") as f:
            f.write(b"partial")
        raise OSError("download interrupted")

    monkeypatch.setattr("urllib.request.urlretrieve", failing_urlretrieve)

    with pytest.raises(OSError, match="download interrupted"):
        data.download(tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_load_splits_reads_cache_without_downloading(tmp_path, monkeypatch):
    cache = tmp_path / "medmentions_bio.json"
    splits = {
        "train": [{} for _ in range(36980)],
        "dev": [{} for _ in range(12093)],
        "test": [{} for _ in range(12302)],
    }
    cache.write_text(json.dumps(splits), encoding="utf-8")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("download should not run for an existing cache")

    monkeypatch.setattr(data, "download", unexpected_download)

    assert data.load_splits(tmp_path) == splits


def test_corpus_stats_counts_abstract_sentences_tokens_and_mentions():
    splits = {
        "train": [
            {"pmid": "1", "tokens": ["Aspirin", "works"], "labels": ["B-T121", "I-T121"]},
            {"pmid": "1", "tokens": ["Yes", "."], "labels": ["O", "O"]},
            {"pmid": "2", "tokens": ["No", "pain"], "labels": ["O", "B-T047"]},
        ]
    }

    stats = data.corpus_stats(splits)

    assert stats.loc["train", "abstracts"] == 2
    assert stats.loc["train", "sentences"] == 3
    assert stats.loc["train", "mentions"] == 2
    assert stats.loc["train", "tokens"] == 6
    assert stats.loc["train", "mean_len"] == 2.0
    assert stats.loc["train", "max_len"] == 2
