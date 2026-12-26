"""Fine-tuning token-classification encoders (Z1, Z2 and the Z3 baseline).

Adapted from the course lab (4_NER_klaserako_eu.ipynb): HF Dataset + Trainer.
The difference from the lab is that nothing here is global: label maps,
tokenizer and config are passed in explicitly, so the same functions work for
any model and label set.
"""
from __future__ import annotations

from medner import data
from typing import Any
from pathlib import Path

from .runs import EncoderConfig


def build_label_maps(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Return (label2id, id2label). Store both in the model config so a saved
    model can be reloaded without the notebook."""
    label2id = {label: i for i, label in enumerate(sorted(list(set(labels))))}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label


def tokenize_and_align_labels(
    batch: dict[str, list], tokenizer, label2id: dict[str, int], max_length: int
) -> dict[str, list]:
    """Subword-tokenize pre-split words and align word labels to subtokens.

    First subtoken of a word gets the word's label; other subtokens and
    special tokens get -100 (ignored by the loss). Same idea as the lab.
    Count how many sentences get truncated at ``max_length``: a truncated
    sentence silently loses gold mentions at evaluation time.
    """
    tokenized_inputs = tokenizer(
        batch['tokens'],
        padding=False,
        truncation=True,
        max_length=max_length,
        # We use this argument because the texts in our dataset are lists of words (with a label for each word).
        is_split_into_words=True,
    )
    labels = []
    truncated = []
    for i, label in enumerate(batch['labels']):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None or word_idx == previous_word_idx:
                label_ids.append(-100)
            else:
                label_ids.append(label2id[label[word_idx]])
            previous_word_idx = word_idx

        labels.append(label_ids)
        truncated.append(max([w for w in word_ids if w is not None]) + 1 < len(label))
    tokenized_inputs["labels"] = labels
    tokenized_inputs["truncated"] = truncated
    return tokenized_inputs


def to_hf_dataset(sentences: list[dict], tokenizer, label2id: dict[str, int], max_length: int):
    """Sentence dicts -> tokenized ``datasets.Dataset`` ready for the Trainer."""
    from datasets import Dataset
    ds = Dataset.from_list(sentences)
    return Dataset.map(
        ds,
        lambda batch: tokenize_and_align_labels(batch, tokenizer, label2id, max_length),
        batched=True,
        remove_columns=ds.column_names
    )


def build_model(config: EncoderConfig, label2id: dict[str, int], id2label: dict[int, str]):
    """``AutoModelForTokenClassification`` with the right number of labels.

    Seed first (runs.set_seed): the classifier head is random.
    """
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForTokenClassification.from_pretrained(
        config.model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    return model, tokenizer


def make_compute_metrics(id2label: dict[int, str]):
    """Return a function that computes seqeval metrics from HF Trainer predictions.

    The returned function is called with an ``EvalPrediction`` object, which has
    ``predictions`` (logits) and ``label_ids`` (gold labels). It returns a dict
    of metrics (precision, recall, f1, per_class).
    """
    import numpy as np

    def compute_metrics(eval_pred):
        from .evaluate import span_metrics
        logits, label_ids = eval_pred
        predictions = np.argmax(logits, axis=-1)
        gold_labels = [[id2label[l] for l in label_seq if l != -100] for label_seq in label_ids]
        pred_labels = [[id2label[p] for p, l in zip(pred_seq, label_seq) if l != -100]
                       for pred_seq, label_seq in zip(predictions, label_ids)]
        return span_metrics(gold_labels, pred_labels)

    return compute_metrics


def build_trainer(
    config: EncoderConfig, model, tokenizer, train_ds, dev_ds, output_dir: str
):
    """HF ``Trainer`` with TrainingArguments taken from ``config``.

    Evaluate on dev each epoch with seqeval F1, keep the best checkpoint
    (load_best_model_at_end), save_total_limit small (Drive space!).
    The test set must never be passed in here.
    """
    import torch
    from transformers import Trainer, TrainingArguments, DataCollatorForTokenClassification
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_epochs,
        # transformers 5 dropped warmup_ratio: a warmup_steps below 1 is the ratio
        warmup_steps=config.warmup_ratio,
        weight_decay=config.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=2,
        seed=config.seed,
        # fp16 needs a GPU; without one, fall back to full precision
        fp16=config.fp16 and torch.cuda.is_available(),
    )
    data_collator = DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(model.config.id2label),
    )
    return trainer


def predict(
    model,
    tokenizer,
    sentences: list[dict],
    id2label: dict[int, str],
    max_length: int,
    batch_size: int = 16,
) -> list[list[str]]:
    """Return one predicted label per WORD for every sentence.

    Take the prediction of each word's first subtoken (word_ids()). The output
    must have exactly len(sentence["tokens"]) labels, also for truncated
    sentences (pad with "O" and count how often that happens).
    Sentences go through the model ``batch_size`` at a time, in order, so
    memory use does not grow with the size of the split.
    """
    import torch
    model.eval()
    pred_labels = []
    with torch.no_grad():
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start:start + batch_size]
            tokenized = tokenizer(
                [s['tokens'] for s in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                is_split_into_words=True,
                return_tensors="pt",
            ).to(model.device)
            outputs = model(**tokenized)
            predictions = torch.argmax(outputs.logits, dim=-1).tolist()
            for i, sentence in enumerate(batch):
                word_ids = tokenized.word_ids(batch_index=i)
                sentence_labels = ["O"] * len(sentence['tokens'])
                for j, word_idx in enumerate(word_ids):
                    if word_idx is None:
                        continue
                    if j == 0 or word_idx != word_ids[j - 1]:
                        sentence_labels[word_idx] = id2label[predictions[i][j]]
                pred_labels.append(sentence_labels)
    return pred_labels


def subtokens_per_word(tokenizer, sentences: list[dict]) -> dict[str, float]:
    """Mean (and max) number of subtokens per word for ``tokenizer``.

    Z1 question: does the biomedical vocabulary split words less, and does
    that relate to the results? Consider also measuring it only on words
    inside mentions.
    """
    subtoken_counts = [tokenizer.tokenize(word) for s in sentences for word in s['tokens']]
    mean_subtokens = sum(len(t) for t in subtoken_counts) / len(subtoken_counts)
    max_subtokens = max(len(t) for t in subtoken_counts)
    return {"mean": mean_subtokens, "max": max_subtokens}


def _convert_labels(sentences: list[dict], label_set: str, data_dir: str | Path) -> list[dict]:
    """Convert to ``label_set`` with the SemGroups.txt that notebook 00 saves in
    ``data_dir``. Training and test both go through here, so they always share
    the same mapping."""
    from .labels import convert, load_semgroups
    needs_groups = label_set in ("group", "group6")
    type2group = load_semgroups(Path(data_dir) / "SemGroups.txt") if needs_groups else {}
    return convert(sentences, label_set, type2group)


def train_and_evaluate_dev(
    config: EncoderConfig,
    splits: dict[str, list[dict]],
    runs_root: str | Path,
    checkpoint_path: str | Path,
    data_dir: str | Path,
) -> dict[str, Any]:
    """The whole Z1/Z2 loop for ONE config: seed, convert labels, tokenize,
    train, predict dev, save dev predictions + dev metrics in the run folder.

    Returns the dev metrics. Test is handled separately by evaluate.evaluate_test,
    and only for the configuration chosen on dev.
    """
    from .runs import run_dir, save_json, set_seed, save_predictions
    from .evaluate import evaluate_dev
    set_seed(config.seed)
    runs_root = Path(runs_root)
    checkpoint_path = Path(checkpoint_path)
    run_path = run_dir(config, runs_root)
    splits = {
        split: _convert_labels(sentences, config.label_set, data_dir)
        for split, sentences in splits.items()
    }
    label2id, id2label = build_label_maps([l for split in splits.values() for sentence in split for l in sentence['labels']])
    model, tokenizer = build_model(config, label2id, id2label)
    train_ds = to_hf_dataset(splits['train'], tokenizer, label2id, config.max_length)
    dev_ds = to_hf_dataset(splits['dev'], tokenizer, label2id, config.max_length)
    trainer = build_trainer(config, model, tokenizer, train_ds, dev_ds, checkpoint_path / config.name)
    trainer.train()
    trainer.save_model(run_path / "best_model")
    dev_predictions = predict(model, tokenizer, splits['dev'], id2label, config.max_length, config.batch_size)
    save_predictions(splits['dev'], dev_predictions, run_path / "dev_predictions.jsonl")
    dev_metrics = evaluate_dev(run_path, [s['labels'] for s in splits['dev']], dev_predictions)
    return dev_metrics


def test_once(
    run_name: str, splits: dict[str, list[dict]], runs_root: str | Path, data_dir: str | Path
) -> dict[str, Any]:
    """Test metrics of a trained run: computed and saved the first time, read
    from disk afterwards, so a notebook can restart without touching test again.

    ``splits`` has the original labels; they are converted to the run's own
    label set. Only call it for configurations already chosen on dev.
    """
    from .evaluate import evaluate_test
    from .runs import load_config, load_json, save_predictions
    runs_root = Path(runs_root)
    run_path = runs_root / run_name
    metrics_path = run_path / "test_metrics.json"
    if metrics_path.exists():
        print(f"{run_name}: reading saved test metrics")
        return load_json(metrics_path)

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    config = load_config(run_path / "config.yaml")
    sentences = _convert_labels(splits["test"], config.label_set, data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForTokenClassification.from_pretrained(run_path / "best_model").to(device)
    tokenizer = AutoTokenizer.from_pretrained(run_path / "best_model")
    predictions = predict(model, tokenizer, sentences, model.config.id2label, config.max_length, config.batch_size)
    save_predictions(sentences, predictions, run_path / "test_predictions.jsonl")
    return evaluate_test(run_path, [s["labels"] for s in sentences], predictions)


def prediction_seconds(run_name: str, sentences: list[dict], runs_root: str | Path) -> float:
    """Seconds a trained run needs to predict ``sentences`` (needs a GPU).

    Measured the first time and saved in the run folder, e.g. test150_seconds.json
    for the first 150 test abstracts; read from disk afterwards. Loading the model
    is not included.
    """
    import time
    from .runs import load_config, load_json, save_json

    run_path = Path(runs_root) / run_name
    path = run_path / f"test{len({s['pmid'] for s in sentences})}_seconds.json"
    if not path.exists():
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        config = load_config(run_path / "config.yaml")
        model = AutoModelForTokenClassification.from_pretrained(run_path / "best_model").to("cuda")
        tokenizer = AutoTokenizer.from_pretrained(run_path / "best_model")
        args = (model.config.id2label, config.max_length, config.batch_size)
        predict(model, tokenizer, sentences[:32], *args)   # warm-up, not measured (memory, CUDA kernels)
        start = time.perf_counter()
        predict(model, tokenizer, sentences, *args)
        save_json({"seconds": time.perf_counter() - start}, path)
        del model
        torch.cuda.empty_cache()
    return load_json(path)["seconds"]
