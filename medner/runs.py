"""Experiment bookkeeping: configs, seeds, run folders and saved results.

Every experiment is described by one YAML file in ``configs/``. Running it
creates ``<RUNS_ROOT>/<config.name>/`` on Drive containing:

    config.yaml           exact copy of the config that produced the run
    environment.json      library versions, GPU name, date
    dev_metrics.json      written by evaluate.evaluate_dev
    test_metrics.json     written ONCE by evaluate.evaluate_test
    dev_predictions.jsonl / test_predictions.jsonl
    llm_raw.jsonl         (LLM runs only) every raw generation, untouched
    llm_stats.json        (LLM runs only) hallucinations, parse failures, seconds

Notebooks never hand Python objects to each other; they only read and write
these folders. That is what lets any notebook restart after Colab drops the
GPU, and lets 06_results rebuild every table from disk.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    import pandas


LabelSet = Literal["med", "group", "type", "group6"]
"""med = single MED class (G1, Z1), group = UMLS semantic groups (G2),
type = all semantic types (G3), group6 = DISO/CHEM/PROC/LIVB/PHYS/ANAT only,
everything else O (the restricted Z3 evaluation)."""


@dataclass
class BaseConfig:
    """Fields shared by every experiment."""

    name: str                      # unique; also the run folder name
    level: str                     # "Z1", "Z2", "Z3", "X-hybrid", "X-qlora"
    label_set: LabelSet
    seed: int = 42
    notes: str = ""                # free text: why this run exists


@dataclass
class EncoderConfig(BaseConfig):
    """Fine-tuning a token-classification encoder (Z1, Z2, Z3 baseline)."""

    model_name: str = ""           # Hugging Face id
    learning_rate: float = 3e-5
    num_epochs: int = 3
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    max_length: int = 256          # longest sentence is 188 words; check subtokens!
    warmup_ratio: float = 0.0
    weight_decay: float = 0.0
    fp16: bool = True              # T4 supports fp16, not bf16


@dataclass
class LLMConfig(BaseConfig):
    """Prompting a generative model (Z3) or using it in the hybrid system."""

    model_name: str = ""
    load_in_4bit: bool = True
    k_shot: int = 0                              # 0, 1, 3, 5
    shot_selection: Literal["random", "similar"] = "random"
    group_description: Literal["name", "types", "definitions", "examples"] = "examples"
    test_abstracts: int = 150                    # first N test abstracts (brief)
    max_new_tokens: int = 256
    generation_batch_size: int = 16              # prompts generated at the same time
    retriever_model: str = "sentence-transformers/all-MiniLM-L6-v2"   # for "similar" shots
    # temperature is not a field on purpose: the brief fixes it at 0 (greedy).


@dataclass
class HybridConfig(LLMConfig):
    """Encoder spans + LLM typing (exploration)."""

    encoder_run: str = ""                        # MED run whose test predictions give the spans
    oracle_spans: bool = False                   # True: gold spans instead (upper limit of the typing)


@dataclass
class QLoRAConfig(LLMConfig):
    """Fine-tuning the same LLM with QLoRA (exploration)."""

    train_sentences: int = 4000                  # brief suggests 3,000-5,000
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 1
    batch_size: int = 4
    gradient_accumulation_steps: int = 4


CONFIG_KINDS = {"encoder": EncoderConfig, "llm": LLMConfig, "hybrid": HybridConfig, "qlora": QLoRAConfig}


def load_config(path: str | Path) -> BaseConfig:
    """Read a YAML config and return the matching dataclass.

    The YAML must have a ``kind`` key, one of CONFIG_KINDS.
    Unknown keys should raise an error rather than be silently ignored
    (a typo like ``learnig_rate`` must not fall back to the default).
    """
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    
    kind = data.pop("kind", None)
    if kind not in CONFIG_KINDS:
        raise ValueError(f"Unknown config kind: {kind}")
    return CONFIG_KINDS[kind](**data)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA).

    Call it BEFORE building the model: the classification head is randomly
    initialised, so seeding after from_pretrained is too late.
    """
    import random
    import numpy as np
    import torch
    import transformers

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    transformers.set_seed(seed)


def run_dir(config: BaseConfig, runs_root: str | Path) -> Path:
    """Create (if needed) and return ``runs_root / config.name``.

    On creation, write config.yaml and environment.json. If the folder
    already exists with a DIFFERENT config.yaml, raise: two experiments must
    never share a name.
    """
    run_path = Path(runs_root) / config.name
    if run_path.exists():
        existing_config_path = run_path / "config.yaml"
        if not existing_config_path.exists():
            raise ValueError(f"Run folder {run_path} exists but contains no config.yaml.")
        existing_config = load_config(existing_config_path)
        if existing_config != config:
            raise ValueError(f"Run folder {run_path} already exists with a different config.")
    else:
        run_path.mkdir(parents=True, exist_ok=False)
        save_json(log_environment(), run_path / "environment.json")

        kind = next(kind for kind, cls in CONFIG_KINDS.items() if type(config) is cls)
        config_data = {"kind": kind, **config.__dict__}
        import yaml
        with open(run_path / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config_data, f, sort_keys=False, allow_unicode=True)
    return run_path


def log_environment() -> dict[str, Any]:
    """Return library versions (torch, transformers, datasets, seqeval, peft,
    trl, bitsandbytes), Python version, GPU name and the current date.

    The README's versions table is filled from these files.
    """
    import datetime
    import platform
    from importlib.metadata import PackageNotFoundError, version
    import torch

    try:
        bnb_version = version("bitsandbytes")
    except PackageNotFoundError:
        bnb_version = None
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": platform.python_version(),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "datasets": version("datasets"),
        "seqeval": version("seqeval"),
        "peft": version("peft"),
        "trl": version("trl"),
        "bitsandbytes": bnb_version,
        "gpu_name": gpu_name,
        "date": datetime.datetime.now().isoformat(),
    }


def save_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` as pretty-printed UTF-8 JSON."""
    import json
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """Read a JSON file written by save_json."""
    import json
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_predictions(
    sentences: list[dict], predictions: list[list[str]], path: str | Path
) -> None:
    """Write one JSON line per sentence: pmid, tokens, gold labels, predicted labels.

    Keeping gold and prediction side by side is what makes error analysis in
    later notebooks possible without re-running the model.
    """
    import json
    if len(sentences) != len(predictions):
        raise ValueError("sentences and predictions must contain the same number of items")
    if any(len(sent["labels"]) != len(pred) for sent, pred in zip(sentences, predictions)):
        raise ValueError("Each prediction must have the same length as its gold labels")
    with open(path, "w", encoding="utf-8") as f:
        for sent, pred in zip(sentences, predictions):
            out = {
                "pmid": sent["pmid"],
                "tokens": sent["tokens"],
                "gold_labels": sent["labels"],
                "pred_labels": pred,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def load_predictions(path: str | Path) -> list[dict]:
    """Read a file written by save_predictions."""
    import json
    sentences = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            sentences.append(json.loads(line))
    return sentences


def load_test_subset(run_name: str, sentences: list[dict], runs_root: str | Path) -> list[dict]:
    """Saved test predictions of a run, only for ``sentences``: the FIRST ones of
    test (data.first_abstracts). Encoders predict the whole test once, and this
    is how they are compared with the LLMs on the same 150 abstracts."""
    predictions = load_predictions(Path(runs_root) / run_name / "test_predictions.jsonl")[:len(sentences)]
    if [p["tokens"] for p in predictions] != [s["tokens"] for s in sentences]:
        raise ValueError(f"The test predictions of {run_name} do not start with these sentences")
    return predictions


def collect_results(runs_root: str | Path, split: str = "test") -> "pandas.DataFrame":
    """One row per run: name, level, label_set, model_name, seed, precision, recall, f1.

    Used by 06_results to build the report tables. Runs with several seeds
    are aggregated later (evaluate.mean_std), not here.
    """
    import pandas as pd

    rows = []
    for run_path in Path(runs_root).iterdir():
        if not run_path.is_dir():
            continue
        config_path = run_path / "config.yaml"
        metrics_path = run_path / f"{split}_metrics.json"
        if not config_path.exists() or not metrics_path.exists():
            continue
        config = load_config(config_path)
        metrics = load_json(metrics_path)
        row = {
            "name": config.name,
            "level": config.level,
            "label_set": config.label_set,
            "model_name": getattr(config, "model_name", None),
            "seed": config.seed,
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def best_run_per_model(results: "pandas.DataFrame", metric: str = "f1") -> dict[str, str]:
    """{model_name: name of its best run} from a collect_results table.

    Pass DEV results, already filtered to the runs that compete (one level and
    label set, no extra seeds). Ties go to the first row.
    """
    best = results.loc[results.groupby("model_name")[metric].idxmax()]
    return dict(zip(best["model_name"], best["name"]))


def aggregate_seeds(results: "pandas.DataFrame") -> "pandas.DataFrame":
    """Join the seeds of each system: runs whose names differ only in the ``_s<seed>``
    ending. One row per system, with "seeds" (how many), the mean of precision,
    recall and f1, and "f1_std" (NaN with one seed)."""
    import pandas as pd
    from .evaluate import mean_std

    rows = []
    systems = results["name"].str.replace(r"_s\d+$", "", regex=True)
    for system, group in results.groupby(systems, sort=False):
        first = group.iloc[0]
        rows.append({
            "name": system, "level": first["level"], "label_set": first["label_set"], "seeds": len(group),
            **{m: group[m].mean() for m in ("precision", "recall", "f1")},
            "f1_std": mean_std(group["f1"].tolist())[1] if len(group) > 1 else float("nan"),
        })
    return pd.DataFrame(rows)
