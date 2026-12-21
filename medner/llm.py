"""Generative LLMs for NER: prompting (Z3), hybrid system and QLoRA (explorations).

Pipeline for one sentence:
    build_prompt -> generate (temperature 0) -> raw text saved to llm_raw.jsonl
    -> parse_llm_output -> llm_to_bio -> BIO labels evaluated with evaluate.py

Save the raw output BEFORE parsing, so a parsing bug can be fixed and
re-scored without re-running the GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .runs import LLMConfig, QLoRAConfig


@dataclass
class Mention:
    text: str
    type: str


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def load_llm(config: LLMConfig):
    """Return (model, tokenizer), 4-bit quantized (bitsandbytes NF4) on T4.

    Record the exact model id AND revision (commit hash) in the run folder:
    the brief asks for the exact model name and version.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
def group_descriptions(
    variant: str, type2group: dict[str, str], train: list[dict], groups=("DISO", "CHEM", "PROC", "LIVB", "PHYS", "ANAT")
) -> dict[str, str]:
    """Text describing each group in the prompt.

    variant: "name" | "types" | "definitions" | "examples" (cumulative).
    The brief recommends name + member types + a few train examples. Keeping
    the variants separate makes the definitions ablation free later.
    """
    # TODO
    raise NotImplementedError


def build_prompt(
    tokens: list[str], descriptions: dict[str, str], shots: list[dict], label_set: str
) -> list[dict]:
    """Chat messages (system + user) asking for JSON:
    [{"text": "...", "type": "..."}] in order of appearance.

    ``shots`` are train sentences shown as worked examples (k = 0, 1, 3, 5).
    Use tokenizer.apply_chat_template later; don't hand-write special tokens.
    """
    # TODO
    raise NotImplementedError


def select_shots_random(train: list[dict], k: int, seed: int) -> list[dict]:
    """``k`` random train sentences (same seed -> same shots for every query,
    or new shots per query? Decide, and say which in the report)."""
    # TODO
    raise NotImplementedError


class SimilarShotRetriever:
    """Embedding-based nearest neighbours over the train sentences.

    Build once (encode all train sentences with a sentence-transformers model),
    then ``retriever.get(tokens, k)`` returns the k most similar train
    sentences. Cache the train embeddings on Drive.
    """

    def __init__(self, train: list[dict], model_name: str, cache_path: str | Path):
        # TODO
        raise NotImplementedError

    def get(self, tokens: list[str], k: int) -> list[dict]:
        # TODO
        raise NotImplementedError


# --------------------------------------------------------------------------
# Generation and parsing
# --------------------------------------------------------------------------
def generate(model, tokenizer, messages: list[list[dict]], config: LLMConfig, raw_path: str | Path) -> list[str]:
    """Greedy decoding (do_sample=False, i.e. temperature 0) for a batch of prompts.

    Append every output to ``raw_path`` as JSONL with pmid, sentence index,
    prompt hash, raw text and seconds taken (the brief asks for time per
    abstract). Resume support: skip sentences already present in raw_path,
    so a Colab disconnect doesn't cost the whole run.
    """
    # TODO
    raise NotImplementedError


def parse_llm_output(raw: str) -> tuple[list[Mention], bool]:
    """Extract the JSON list from raw text. Returns (mentions, parse_ok).

    Models wrap JSON in prose or ```json fences, or cut it off at
    max_new_tokens. Count failures rather than crash.
    """
    # TODO
    raise NotImplementedError


def llm_to_bio(tokens: list[str], mentions: list[Mention], label_set: str) -> tuple[list[str], dict]:
    """Map LLM mentions back onto the dataset tokens as BIO labels (required by the brief).

    Must handle:
      - hallucination: mention text not found in the sentence -> skip and count
      - several occurrences of the same text -> decide (first free one? all?)
      - case differences -> case-insensitive match
      - tokenization mismatch ("IL-6" vs "IL - 6"): match on token sequences
      - overlapping mentions -> keep one, count the rest
    Returns (labels, stats) with stats = {"hallucinated": n, "overlap": n, ...}.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# Exploration 1: hybrid system
# --------------------------------------------------------------------------
def type_spans_with_llm(
    model, tokenizer, tokens: list[str], spans: list[tuple[int, int]], descriptions: dict[str, str], config: LLMConfig
) -> list[str]:
    """Hybrid: the Z1 encoder found the spans (MED), the LLM only assigns each
    span a group. Return one group per span.

    Compare with the Z2 encoder trained on the same groups: is the error now
    mostly in boundaries (encoder) or in typing (LLM)?
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# Exploration 2: QLoRA fine-tuning
# --------------------------------------------------------------------------
def build_sft_dataset(train: list[dict], config: QLoRAConfig, descriptions: dict[str, str]):
    """Train subset (config.train_sentences, seeded sample) as chat examples whose
    assistant turn is the gold JSON list in order of appearance.

    Use the SAME prompt as zero-shot prompting, so the only difference between
    the two systems is the adaptation (prompting vs fine-tuning).
    """
    # TODO
    raise NotImplementedError


def train_qlora(config: QLoRAConfig, sft_dataset, output_dir: str | Path):
    """Attach LoRA adapters to the 4-bit model (peft) and train (trl SFTTrainer).

    Save only the adapter to Drive. Return the path.
    """
    # TODO
    raise NotImplementedError
