"""Fine-tuning token-classification encoders (Z1, Z2 and the Z3 baseline).

Adapted from the course lab (4_NER_klaserako_eu.ipynb): HF Dataset + Trainer.
The difference from the lab is that nothing here is global: label maps,
tokenizer and config are passed in explicitly, so the same functions work for
any model and label set.
"""
from __future__ import annotations

from typing import Any

from .runs import EncoderConfig


def build_label_maps(labels: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    """Return (label2id, id2label). Store both in the model config so a saved
    model can be reloaded without the notebook."""
    # TODO
    raise NotImplementedError


def tokenize_and_align_labels(
    batch: dict[str, list], tokenizer, label2id: dict[str, int], max_length: int
) -> dict[str, list]:
    """Subword-tokenize pre-split words and align word labels to subtokens.

    First subtoken of a word gets the word's label; other subtokens and
    special tokens get -100 (ignored by the loss). Same idea as the lab.
    Count how many sentences get truncated at ``max_length``: a truncated
    sentence silently loses gold mentions at evaluation time.
    """
    # TODO (you already wrote this in the lab; make tokenizer/label2id parameters)
    raise NotImplementedError


def to_hf_dataset(sentences: list[dict], tokenizer, label2id: dict[str, int], max_length: int):
    """Sentence dicts -> tokenized ``datasets.Dataset`` ready for the Trainer."""
    # TODO
    raise NotImplementedError


def build_model(config: EncoderConfig, label2id: dict[str, int], id2label: dict[int, str]):
    """``AutoModelForTokenClassification`` with the right number of labels.

    Seed first (runs.set_seed): the classifier head is random.
    """
    # TODO
    raise NotImplementedError


def build_trainer(
    config: EncoderConfig, model, tokenizer, train_ds, dev_ds, output_dir: str
):
    """HF ``Trainer`` with TrainingArguments taken from ``config``.

    Evaluate on dev each epoch with seqeval F1, keep the best checkpoint
    (load_best_model_at_end), save_total_limit small (Drive space!).
    The test set must never be passed in here.
    """
    # TODO
    raise NotImplementedError


def predict(model, tokenizer, sentences: list[dict], id2label: dict[int, str], max_length: int) -> list[list[str]]:
    """Return one predicted label per WORD for every sentence.

    Take the prediction of each word's first subtoken (word_ids()). The output
    must have exactly len(sentence["tokens"]) labels, also for truncated
    sentences (pad with "O" and count how often that happens).
    """
    # TODO
    raise NotImplementedError


def subtokens_per_word(tokenizer, sentences: list[dict]) -> dict[str, float]:
    """Mean (and max) number of subtokens per word for ``tokenizer``.

    Z1 question: does the biomedical vocabulary split words less, and does
    that relate to the results? Consider also measuring it only on words
    inside mentions.
    """
    # TODO
    raise NotImplementedError


def train_and_evaluate_dev(config: EncoderConfig, splits: dict[str, list[dict]], runs_root: str) -> dict[str, Any]:
    """The whole Z1/Z2 loop for ONE config: seed, convert labels, tokenize,
    train, predict dev, save dev predictions + dev metrics in the run folder.

    Returns the dev metrics. Test is handled separately by evaluate.evaluate_test,
    and only for the configuration chosen on dev.
    """
    # TODO
    raise NotImplementedError
