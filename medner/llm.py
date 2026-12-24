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

from .labels import SIX_GROUPS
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
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype="float16",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
# One sentence per group, written by us: UMLS defines the types, not the groups.
# Say so in the report if the "definitions" or "examples" variant is used.
GROUP_DEFINITIONS = {
    "DISO": "Diseases, symptoms, injuries, abnormalities and clinical findings.",
    "CHEM": "Drugs, chemicals, proteins and other substances.",
    "PROC": "Diagnostic, therapeutic, laboratory and research procedures.",
    "LIVB": "Living organisms, including people and groups of people.",
    "PHYS": "Normal processes and functions of organisms, organs, cells and molecules.",
    "ANAT": "Parts of the body, from organs and tissues to cells and their components.",
}


def frequent_mentions(train: list[dict], type2group: dict[str, str], group: str, n: int) -> list[str]:
    """The ``n`` most frequent mention texts of ``group`` in train, lowercased.

    A text counts only if most of its mentions belong to ``group``, so an
    ambiguous word is never shown as a typical example. Ties: alphabetical.
    """
    from collections import Counter
    from .evaluate import get_spans

    in_group, total = Counter(), Counter()
    for sentence in train:
        for start, end, tui in get_spans(sentence["labels"]):
            text = " ".join(sentence["tokens"][start:end]).lower()
            total[text] += 1
            in_group[text] += type2group.get(tui) == group
    typical = [text for text, count in in_group.items() if count > total[text] / 2]
    return sorted(typical, key=lambda text: (-in_group[text], text))[:n]


def group_descriptions(
    variant: str,
    type2group: dict[str, str],
    train: list[dict],
    names: dict[str, str],
    groups: tuple[str, ...] = SIX_GROUPS,
    n_examples: int = 5,
) -> dict[str, str]:
    """Text describing each group in the prompt, e.g. {"DISO": "Disorders. ..."}.

    variant: "name" | "types" | "definitions" | "examples" (cumulative: each one
    adds a part to the previous one).
    The brief recommends name + member types + a few train examples. Keeping
    the variants separate makes the definitions ablation free later.

    ``train`` has the original type labels and ``names`` comes from
    labels.load_semgroup_names. Examples only ever come from train.
    """
    variants = ("name", "types", "definitions", "examples")
    if variant not in variants:
        raise ValueError(f"Unknown variant: {variant!r}; use one of {variants}")
    level = variants.index(variant)

    descriptions = {}
    for group in groups:
        parts = [f"{names[group]}."]
        if level >= 1:
            types = [names[tui] for tui, g in type2group.items() if g == group]
            # ";" because some type names contain commas ("Element, Ion, or Isotope")
            parts.append(f"Includes: {'; '.join(types)}.")
        if level >= 2:
            parts.append(GROUP_DEFINITIONS[group])
        if level >= 3:
            examples = frequent_mentions(train, type2group, group, n_examples)
            parts.append(f"Examples: {'; '.join(examples)}.")
        descriptions[group] = " ".join(parts)
    return descriptions


# MedMentions annotates every UMLS concept, also general ones ("study", "patients"),
# so the single MED class has to be described much more broadly than "medical term".
MED_DESCRIPTIONS = {
    "MED": (
        "Any biomedical concept: disorders, chemicals and drugs, procedures, living beings, "
        "anatomy, physiology, genes, devices, organizations, places, activities and general "
        "research concepts. Examples: patients; study; treatment; increased; cells."
    )
}

SYSTEM_PROMPT = """You are an expert annotator of biomedical text. Extract every mention of the following types from the sentence the user gives you.

Types:
{types}

Rules:
- Answer ONLY with a JSON list, in order of appearance: [{{"text": "...", "type": "..."}}]
- "text" must be copied exactly from the sentence, with the same spaces and punctuation.
- "type" must be one of: {type_names}.
- If the same text is mentioned several times, list it once per mention.
- Mentions must not overlap.
- If there are no mentions, answer []."""


def mentions_to_json(sentence: dict) -> str:
    """Gold mentions of a sentence in the exact format the LLM must answer with."""
    import json
    from .evaluate import get_spans
    return json.dumps(
        [
            {"text": " ".join(sentence["tokens"][start:end]), "type": label}
            for start, end, label in get_spans(sentence["labels"])
        ],
        ensure_ascii=False,
    )


def build_prompt(
    tokens: list[str], descriptions: dict[str, str], shots: list[dict], label_set: str
) -> list[dict]:
    """Chat messages asking for JSON: [{"text": "...", "type": "..."}] in order
    of appearance. System message, then one user/assistant pair per shot, then
    the sentence to annotate as the last user message.

    ``descriptions`` comes from group_descriptions; its keys are the allowed
    types. For label_set "med" it is ignored and MED_DESCRIPTIONS is used.
    ``shots`` are train sentences shown as worked examples (k = 0, 1, 3, 5), in
    the given order, with labels ALREADY converted to ``label_set``.
    Sentences are shown as tokens joined by spaces, so the mentions the LLM
    copies can be matched back to the tokens.
    Use tokenizer.apply_chat_template later; don't hand-write special tokens.
    """
    from .evaluate import get_spans

    if label_set == "med":
        descriptions = MED_DESCRIPTIONS
    unknown = {label for s in shots for _, _, label in get_spans(s["labels"])} - descriptions.keys()
    if unknown:
        raise ValueError(
            f"Shots have types that are not in the prompt: {sorted(unknown)}; "
            f"convert them to label_set={label_set!r} first (labels.convert)"
        )

    system = SYSTEM_PROMPT.format(
        types="\n".join(f"- {name}: {text}" for name, text in descriptions.items()),
        type_names=", ".join(descriptions),
    )
    messages = [{"role": "system", "content": system}]
    for shot in shots:
        messages.append({"role": "user", "content": " ".join(shot["tokens"])})
        messages.append({"role": "assistant", "content": mentions_to_json(shot)})
    messages.append({"role": "user", "content": " ".join(tokens)})
    return messages


def select_shots_random(train: list[dict], k: int, seed: int) -> list[dict]:
    """``k`` random train sentences (same seed -> same shots for every query,
    or new shots per query? Decide, and say which in the report)."""
    import random

    random.seed(seed)
    return random.sample(train, k) if k > 0 else []


class SimilarShotRetriever:
    """Embedding-based nearest neighbours over the train sentences.

    Build once (encode all train sentences with a sentence-transformers model),
    then ``retriever.get(tokens, k)`` returns the k most similar train
    sentences. Cache the train embeddings on Drive.

    The cache also stores a fingerprint of the model name and the sentences: if
    either changes, the embeddings are computed again instead of being reused.
    """

    def __init__(self, train: list[dict], model_name: str, cache_path: str | Path, batch_size: int = 32):
        import hashlib
        import json
        import numpy as np
        from sentence_transformers import SentenceTransformer

        self.train = train
        self.model = SentenceTransformer(model_name)   # uses the GPU if there is one
        texts = [" ".join(s["tokens"]) for s in train]
        fingerprint = hashlib.sha256(json.dumps([model_name, texts]).encode()).hexdigest()

        cache_path = Path(cache_path)
        if cache_path.exists():
            with np.load(cache_path) as cache:
                if str(cache["fingerprint"]) == fingerprint:
                    self.embeddings = cache["embeddings"]
                    return
        # Normalized vectors: their dot product is the cosine similarity
        self.embeddings = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            np.savez(f, embeddings=self.embeddings, fingerprint=fingerprint)

    def get(self, tokens: list[str], k: int) -> list[dict]:
        """The ``k`` most similar train sentences, most similar first.

        A train sentence identical to the query is skipped: when the query comes
        from train itself (QLoRA data), it would give away the answer.
        """
        import numpy as np
        if k <= 0:
            return []
        query = self.model.encode(
            [" ".join(tokens)], normalize_embeddings=True, show_progress_bar=False
        )[0]
        similarity = self.embeddings @ query
        shots = []
        for i in np.argsort(-similarity, kind="stable"):
            if self.train[i]["tokens"] != tokens:
                shots.append(self.train[i])
            if len(shots) == k:
                break
        return shots


# --------------------------------------------------------------------------
# Generation and parsing
# --------------------------------------------------------------------------
def _load_raw(raw_path: Path) -> dict[int, dict]:
    """Rows of llm_raw.jsonl by sentence index. A last line left incomplete by a
    disconnect is removed from the file, so that sentence is generated again."""
    import json

    if not raw_path.exists():
        return {}
    content = raw_path.read_bytes()
    complete = content[:content.rfind(b"\n") + 1]
    if complete != content:
        raw_path.write_bytes(complete)
    rows = [json.loads(line) for line in complete.decode("utf-8").split("\n") if line]
    return {row["sentence_index"]: row for row in rows}


def generate(
    model, tokenizer, sentences: list[dict], messages: list[list[dict]], config: LLMConfig, raw_path: str | Path
) -> list[dict]:
    """Greedy decoding (do_sample=False, i.e. temperature 0), one prompt per sentence.

    Appends every output to ``raw_path`` as JSONL (pmid, sentence index, prompt
    hash, raw text, seconds) and returns those rows in sentence order. Sentences
    already in ``raw_path`` are not generated again, so a Colab disconnect does
    not cost the whole run. If a saved prompt differs from the current one, raise:
    one file must never mix the outputs of two prompts.

    ``seconds`` is the time of the batch divided by its size.
    """
    import hashlib
    import json
    import time
    import torch
    from tqdm.auto import tqdm

    raw_path = Path(raw_path)
    hashes = [hashlib.sha256(json.dumps(m).encode()).hexdigest() for m in messages]
    rows = _load_raw(raw_path)
    if any(i >= len(hashes) or row["prompt_hash"] != hashes[i] for i, row in rows.items()):
        raise ValueError(f"{raw_path} was generated with other prompts; use a new config name")

    prompts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages
    ]
    # Similar lengths together: less padding, and answers that end at similar times
    pending = sorted((i for i in range(len(prompts)) if i not in rows), key=lambda i: -len(prompts[i]))
    tokenizer.padding_side = "left"   # the answer must start right after the prompt
    size = config.generation_batch_size
    for start in tqdm(range(0, len(pending), size), desc=config.name):
        batch = pending[start:start + size]
        started = time.perf_counter()
        # The chat template already contains the special tokens
        inputs = tokenizer(
            [prompts[i] for i in batch], padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=False,
                # Switch off the model's own sampling defaults. The repetition penalty
                # also changes greedy decoding, and copying from the sentence IS repeating.
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        seconds = (time.perf_counter() - started) / len(batch)
        with open(raw_path, "a", encoding="utf-8") as f:
            for i, text in zip(batch, texts, strict=True):
                rows[i] = {
                    "pmid": sentences[i]["pmid"], "sentence_index": i, "prompt_hash": hashes[i],
                    "raw": text, "seconds": seconds,
                }
                f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
    return [rows[i] for i in range(len(messages))]


def parse_llm_output(raw: str) -> tuple[list[Mention], bool]:
    """Extract the JSON list from raw text. Returns (mentions, parse_ok).

    Models wrap JSON in prose or ```json fences, or cut it off at
    max_new_tokens. Count failures rather than crash.
    """
    import json
    import re

    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not match:
        return [], False
    try:
        mentions = [Mention(**m) for m in json.loads(match.group())]
        return mentions, True
    except (json.JSONDecodeError, TypeError):
        return [], False


def llm_to_bio(tokens: list[str], mentions: list[Mention], label_set: str) -> tuple[list[str], dict]:
    """Map LLM mentions back onto the dataset tokens as BIO labels (required by the brief).

    Matching ignores case and spaces, but must start and end at token
    boundaries: "IL-6" matches ["IL", "-", "6"], "cell" does not match ["cells"].

    Mentions are placed in the order the LLM listed them, each one on the first
    occurrence whose tokens are all free. So a text that appears twice is
    labelled twice only if the LLM listed it twice, as the prompt asks.

    Returns (labels, stats). Each skipped mention is counted once in stats:
      - invalid_type: type not allowed in ``label_set`` (checked for med and group6)
      - hallucinated: text not found in the sentence
      - overlap: text found, but every occurrence is (partly) taken by an earlier
        mention. Includes texts listed more times than they appear.
    """
    allowed = {"med": tuple(MED_DESCRIPTIONS), "group6": SIX_GROUPS}.get(label_set)
    stats = {"hallucinated": 0, "overlap": 0, "invalid_type": 0}
    labels = ["O"] * len(tokens)

    for mention in mentions:
        if allowed is not None and mention.type not in allowed:
            stats["invalid_type"] += 1
            continue

        # str(): the LLM can answer with a number, e.g. {"text": 5, ...}
        target = "".join(str(mention.text).split()).lower()
        spans = [
            (start, end)
            for start in range(len(tokens))
            for end in range(start + 1, len(tokens) + 1)
            if "".join(tokens[start:end]).lower() == target
        ]
        free = [(start, end) for start, end in spans if set(labels[start:end]) == {"O"}]
        if not spans:
            stats["hallucinated"] += 1
        elif not free:
            stats["overlap"] += 1
        else:
            start, end = free[0]
            labels[start:end] = [f"B-{mention.type}"] + [f"I-{mention.type}"] * (end - start - 1)

    return labels, stats


# --------------------------------------------------------------------------
# One Z3 run
# --------------------------------------------------------------------------
def build_prompts(
    config: LLMConfig, sentences: list[dict], train: list[dict], data_dir: str | Path
) -> list[list[dict]]:
    """The prompt of every sentence, with the descriptions and shots of ``config``.

    ``train`` has the original type labels. Random shots are drawn once with
    config.seed, so every sentence sees the same ones; similar shots are chosen
    per sentence.
    """
    from .labels import convert, load_semgroup_names, load_semgroups

    semgroups_path = Path(data_dir) / "SemGroups.txt"
    type2group = load_semgroups(semgroups_path)
    descriptions = group_descriptions(
        config.group_description, type2group, train, load_semgroup_names(semgroups_path)
    )
    shots_train = convert(train, config.label_set, type2group)
    if config.k_shot > 0 and config.shot_selection == "similar":
        retriever = SimilarShotRetriever(
            shots_train, config.retriever_model, Path(data_dir) / "shot_embeddings.npz"
        )
        shots = [retriever.get(s["tokens"], config.k_shot) for s in sentences]
    else:
        shots = [select_shots_random(shots_train, config.k_shot, config.seed)] * len(sentences)
    return [
        build_prompt(s["tokens"], descriptions, sentence_shots, config.label_set)
        for s, sentence_shots in zip(sentences, shots)
    ]


def outputs_to_bio(sentences: list[dict], rows: list[dict], label_set: str) -> tuple[list[list[str]], dict]:
    """Raw generations -> BIO labels per sentence, plus totals over all of them.

    A sentence whose output does not parse gets only "O". Totals: abstracts,
    sentences, parse_failures, mentions (listed by the LLM), the llm_to_bio
    counts (hallucinated, overlap, invalid_type) and generation seconds.
    """
    from collections import Counter

    predictions, counts = [], Counter()
    for sentence, row in zip(sentences, rows, strict=True):
        mentions, parse_ok = parse_llm_output(row["raw"])
        labels, stats = llm_to_bio(sentence["tokens"], mentions, label_set)
        predictions.append(labels)
        counts.update(stats, mentions=len(mentions), parse_failures=int(not parse_ok))
    totals = {
        "abstracts": len({s["pmid"] for s in sentences}),
        "sentences": len(sentences),
        **{key: counts[key] for key in
           ("parse_failures", "mentions", "hallucinated", "overlap", "invalid_type")},
        "seconds": sum(row["seconds"] for row in rows),
    }
    return predictions, totals


def model_revision(model_name: str) -> str | None:
    """Commit hash of the downloaded model, or None if it is not in the Hugging
    Face cache. Files are cached under ``snapshots/<commit hash>/``, and
    transformers 5 no longer keeps the hash in the model's config."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(model_name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def prompt_and_evaluate_test(
    config: LLMConfig, model, tokenizer, splits: dict[str, list[dict]],
    runs_root: str | Path, data_dir: str | Path,
) -> dict:
    """One Z3 run on the first config.test_abstracts test abstracts: prompts,
    generation, parsing, and test metrics saved ONCE. Returns the metrics.

    Also writes llm_raw.jsonl, test_predictions.jsonl and llm_stats.json, and
    adds the model revision to environment.json. ``splits`` has the original
    labels. To re-score after fixing a parsing bug, delete test_metrics.json:
    the generations are read from llm_raw.jsonl.
    """
    from .data import first_abstracts
    from .evaluate import evaluate_test
    from .labels import convert, load_semgroups
    from .runs import load_json, run_dir, save_json, save_predictions, set_seed

    set_seed(config.seed)
    run_path = run_dir(config, runs_root)
    environment = load_json(run_path / "environment.json")
    environment.update(model=config.model_name, model_revision=model_revision(config.model_name))
    save_json(environment, run_path / "environment.json")

    sentences = first_abstracts(splits["test"], config.test_abstracts)
    messages = build_prompts(config, sentences, splits["train"], data_dir)
    rows = generate(model, tokenizer, sentences, messages, config, run_path / "llm_raw.jsonl")

    gold = convert(sentences, config.label_set, load_semgroups(Path(data_dir) / "SemGroups.txt"))
    predictions, totals = outputs_to_bio(gold, rows, config.label_set)
    save_predictions(gold, predictions, run_path / "test_predictions.jsonl")
    save_json(totals, run_path / "llm_stats.json")
    return evaluate_test(run_path, [s["labels"] for s in gold], predictions)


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
