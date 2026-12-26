"""Tests for medner.runs experiment bookkeeping.

Run locally: uv run pytest
"""
from __future__ import annotations

import json

import pytest
import yaml

from medner import runs


@pytest.mark.parametrize(
    ("kind", "expected_type"),
    [("encoder", runs.EncoderConfig), ("llm", runs.LLMConfig), ("qlora", runs.QLoRAConfig)],
)
def test_load_config_supported_kinds(tmp_path, kind, expected_type):
    path = tmp_path / "experiment.yaml"
    data = {
        "kind": kind,
        "name": "example",
        "level": "Z1" if kind == "encoder" else "Z3",
        "label_set": "med",
        "seed": 7,
        "model_name": "test/model",
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")

    config = runs.load_config(path)

    assert isinstance(config, expected_type)
    assert config.name == "example"
    assert config.seed == 7
    assert config.model_name == "test/model"


def test_load_config_unknown_kind_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("name: bad\nlevel: Z1\nlabel_set: med\nkind: unknown\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Unknown config kind"):
        runs.load_config(path)


def test_load_config_unknown_field_raises(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text(
        "kind: encoder\nname: bad\nlevel: Z1\nlabel_set: med\nlearnig_rate: 0.1\n",
        encoding="utf-8",
    )

    with pytest.raises(TypeError):
        runs.load_config(path)


def test_run_dir_writes_reloadable_config_and_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "log_environment", lambda: {"python": "test", "gpu_name": None})
    config = runs.EncoderConfig(
        name="z1_test", level="Z1", label_set="med", seed=11,
        model_name="bert/test", learning_rate=2e-5,
    )

    result = runs.run_dir(config, tmp_path)

    assert result == tmp_path / "z1_test"
    assert (result / "environment.json").is_file()
    assert (result / "config.yaml").is_file()
    assert runs.load_config(result / "config.yaml") == config


def test_run_dir_same_config_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "log_environment", lambda: {"python": "test"})
    config = runs.LLMConfig(name="z3_test", level="Z3", label_set="type", seed=4)

    first = runs.run_dir(config, tmp_path)
    second = runs.run_dir(config, tmp_path)

    assert first == second


def test_run_dir_different_config_with_same_name_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "log_environment", lambda: {"python": "test"})
    first = runs.EncoderConfig(name="collision", level="Z1", label_set="med", model_name="model-a")
    second = runs.EncoderConfig(name="collision", level="Z1", label_set="med", model_name="model-b")

    runs.run_dir(first, tmp_path)
    with pytest.raises(ValueError, match="different config"):
        runs.run_dir(second, tmp_path)


def test_save_load_json_preserve_unicode(tmp_path):
    path = tmp_path / "value.json"
    runs.save_json({"label": "réseau"}, path)

    assert json.loads(path.read_text(encoding="utf-8"))["label"] == "réseau"


def test_save_load_predictions_round_trip(tmp_path):
    sentences = [{
        "pmid": 123,
        "tokens": ["cystic", "fibrosis"],
        "labels": ["B-DISO", "I-DISO"],
    }]
    path = tmp_path / "predictions.jsonl"

    runs.save_predictions(sentences, [["B-DISO", "I-DISO"]], path)
    loaded = runs.load_predictions(path)

    assert loaded == [{
        "pmid": 123,
        "tokens": ["cystic", "fibrosis"],
        "gold_labels": ["B-DISO", "I-DISO"],
        "pred_labels": ["B-DISO", "I-DISO"],
    }]


def test_save_predictions_mismatched_lengths_raises(tmp_path):
    sentences = [{"pmid": 1, "tokens": ["a", "b"], "labels": ["O", "O"]}]

    with pytest.raises(ValueError, match="same length"):
        runs.save_predictions(sentences, [["O"]], tmp_path / "predictions.jsonl")


def test_collect_results_reads_test_metrics_and_skips_missing(tmp_path):
    config = runs.EncoderConfig(
        name="run_a", level="Z1", label_set="med", seed=42, model_name="bert-a"
    )
    run_path = tmp_path / config.name
    run_path.mkdir()
    data = {"kind": "encoder", **config.__dict__}
    (run_path / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    runs.save_json({"precision": 0.75, "recall": 0.60, "f1": 0.666}, run_path / "test_metrics.json")

    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()

    frame = runs.collect_results(tmp_path, split="test")

    assert list(frame.columns) == ["name", "level", "label_set", "model_name", "seed", "precision", "recall", "f1"]
    assert frame.to_dict("records") == [{
        "name": "run_a", "level": "Z1", "label_set": "med", "model_name": "bert-a",
        "seed": 42, "precision": 0.75, "recall": 0.60, "f1": 0.666,
    }]


def test_best_run_per_model_picks_highest_metric_and_first_on_ties():
    import pandas as pd
    results = pd.DataFrame({
        "name": ["a_1", "a_2", "b_1", "b_2"],
        "model_name": ["a", "a", "b", "b"],
        "f1": [0.5, 0.6, 0.7, 0.7],
        "recall": [0.9, 0.1, 0.2, 0.3],
    })

    assert runs.best_run_per_model(results) == {"a": "a_2", "b": "b_1"}
    assert runs.best_run_per_model(results, metric="recall") == {"a": "a_1", "b": "b_2"}


def test_every_repo_config_loads_and_matches_its_file_name():
    from pathlib import Path
    from medner import runs
    paths = sorted((Path(__file__).parent.parent / "configs").glob("*.yaml"))
    configs = {path.stem: runs.load_config(path) for path in paths}
    assert all(config.name == stem for stem, config in configs.items())
    assert all(config.encoder_run in configs for config in configs.values() if isinstance(config, runs.HybridConfig))


def test_run_dir_keeps_the_hybrid_kind(tmp_path):
    from medner import runs
    config = runs.HybridConfig(name="h", level="X-hybrid", label_set="group6", encoder_run="z1", oracle_spans=True)
    path = runs.run_dir(config, tmp_path)
    assert runs.load_config(path / "config.yaml") == config
    assert runs.run_dir(config, tmp_path) == path


def test_load_test_subset_checks_the_sentences(tmp_path):
    import pytest
    from medner import runs
    test = [{"pmid": str(i), "tokens": [str(i)], "labels": ["O"]} for i in range(3)]
    (tmp_path / "r").mkdir()
    runs.save_predictions(test, [["O"]] * 3, tmp_path / "r" / "test_predictions.jsonl")
    assert [p["pmid"] for p in runs.load_test_subset("r", test[:2], tmp_path)] == ["0", "1"]
    with pytest.raises(ValueError, match="do not start"):
        runs.load_test_subset("r", test[1:], tmp_path)


def test_aggregate_seeds():
    import pandas as pd
    import pytest
    from medner import runs
    row = {"level": "Z1", "label_set": "med", "precision": 0.5, "recall": 0.5}
    table = runs.aggregate_seeds(pd.DataFrame(
        [{"name": n, "f1": f, **row} for n, f in [("a", 0.6), ("a_s1", 0.7), ("a_s2", 0.8), ("b", 0.4)]]))
    assert table["name"].tolist() == ["a", "b"] and table["seeds"].tolist() == [3, 1]
    assert table["f1"].tolist() == pytest.approx([0.7, 0.4])
    assert table["f1_std"][0] == pytest.approx(0.1) and pd.isna(table["f1_std"][1])
