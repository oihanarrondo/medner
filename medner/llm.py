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
from .runs import HybridConfig, LLMConfig, QLoRAConfig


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

    A batch that does not fit in the GPU is split in two and tried again (the
    failed attempt is not timed). Only the longest prompts need it, so the next
    batches start again from config.generation_batch_size.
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
    batches = [pending[start:start + size] for start in range(0, len(pending), size)][::-1]   # a stack
    progress = tqdm(total=len(pending), desc=config.name)

    def answer(batch: list[int]) -> list[str]:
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
        return tokenizer.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    while batches:
        batch = batches.pop()
        started = time.perf_counter()
        try:
            texts = answer(batch)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            texts = None
        if texts is None:   # outside "except": there the error still holds the tensors of the failed batch
            torch.cuda.empty_cache()
            half = len(batch) // 2
            print(f"{config.name}: {len(batch)} prompts do not fit in the GPU, trying {len(batch) - half}")
            batches += [batch[half:], batch[:half]]
            continue
        seconds = (time.perf_counter() - started) / len(batch)
        with open(raw_path, "a", encoding="utf-8") as f:
            for i, text in zip(batch, texts, strict=True):
                rows[i] = {
                    "pmid": sentences[i]["pmid"], "sentence_index": i, "prompt_hash": hashes[i],
                    "raw": text, "seconds": seconds,
                }
                f.write(json.dumps(rows[i], ensure_ascii=False) + "\n")
        progress.update(len(batch))
    progress.close()
    return [rows[i] for i in range(len(messages))]


def parse_llm_output(raw: str) -> tuple[list[Mention], bool]:
    """Extract the mentions from raw text. Returns (mentions, parse_ok).

    Models wrap JSON in prose or ```json fences, cut it off at max_new_tokens,
    or break ONE object of the list ({"text": "organs", "typ?": "DISO"}). So if
    the list as a whole is not valid, every object that is valid on its own is
    kept and only the broken ones are lost. parse_ok is False in that case too:
    it says whether the model followed the format, not whether mentions were found.
    """
    import json
    import re

    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if match:
        try:
            return [Mention(**m) for m in json.loads(match.group())], True
        except (json.JSONDecodeError, TypeError):
            pass

    mentions, decoder = [], json.JSONDecoder()
    position = raw.find("{")
    while position != -1:
        end = position + 1   # not a mention: look for the next "{", also inside this object
        try:
            item, item_end = decoder.raw_decode(raw, position)
            if isinstance(item.get("text"), str) and isinstance(item.get("type"), str):
                mentions.append(Mention(item["text"], item["type"]))
                end = item_end
        except json.JSONDecodeError:
            pass
        position = raw.find("{", end)
    return mentions, False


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
def load_descriptions(config: LLMConfig, train: list[dict], data_dir: str | Path) -> dict[str, str]:
    """group_descriptions with the variant of ``config`` and the SemGroups.txt of
    ``data_dir``. ``train`` has the original type labels."""
    from .labels import load_semgroup_names, load_semgroups

    path = Path(data_dir) / "SemGroups.txt"
    return group_descriptions(
        config.group_description, load_semgroups(path), train, load_semgroup_names(path)
    )


def select_shots(
    config: LLMConfig, shots_train: list[dict], sentences: list[dict], cache_path: str | Path
) -> list[list[dict]]:
    """The shots of every sentence. Random shots are drawn once with config.seed,
    so every sentence sees the same ones; similar shots are chosen per sentence
    (``cache_path`` keeps the embeddings of ``shots_train``)."""
    if config.k_shot > 0 and config.shot_selection == "similar":
        retriever = SimilarShotRetriever(shots_train, config.retriever_model, cache_path)
        return [retriever.get(s["tokens"], config.k_shot) for s in sentences]
    return [select_shots_random(shots_train, config.k_shot, config.seed)] * len(sentences)


def build_prompts(
    config: LLMConfig, sentences: list[dict], train: list[dict], data_dir: str | Path
) -> list[list[dict]]:
    """The prompt of every sentence, with the descriptions and shots of ``config``.

    ``train`` has the original type labels.
    """
    from .labels import convert, load_semgroups

    descriptions = load_descriptions(config, train, data_dir)
    shots_train = convert(train, config.label_set, load_semgroups(Path(data_dir) / "SemGroups.txt"))
    shots = select_shots(config, shots_train, sentences, Path(data_dir) / "shot_embeddings.npz")
    return [
        build_prompt(s["tokens"], descriptions, sentence_shots, config.label_set)
        for s, sentence_shots in zip(sentences, shots)
    ]


def outputs_to_bio(sentences: list[dict], rows: list[dict], label_set: str) -> tuple[list[list[str]], dict]:
    """Raw generations -> BIO labels per sentence, plus totals over all of them.

    An output that is not a valid JSON list counts as a parse failure, but its
    valid objects are still used (parse_llm_output). Totals: abstracts,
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


def _start_run(config: LLMConfig, runs_root: str | Path) -> Path:
    """Seed, create the run folder and note the model revision in environment.json."""
    from .runs import load_json, run_dir, save_json, set_seed

    set_seed(config.seed)
    run_path = run_dir(config, runs_root)
    environment = load_json(run_path / "environment.json")
    environment.update(model=config.model_name, model_revision=model_revision(config.model_name))
    save_json(environment, run_path / "environment.json")
    return run_path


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
    from .runs import save_json, save_predictions

    run_path = _start_run(config, runs_root)
    sentences = first_abstracts(splits["test"], config.test_abstracts)
    messages = build_prompts(config, sentences, splits["train"], data_dir)
    rows = generate(model, tokenizer, sentences, messages, config, run_path / "llm_raw.jsonl")

    gold = convert(sentences, config.label_set, load_semgroups(Path(data_dir) / "SemGroups.txt"))
    predictions, totals = outputs_to_bio(gold, rows, config.label_set)
    save_predictions(gold, predictions, run_path / "test_predictions.jsonl")
    save_json(totals, run_path / "llm_stats.json")
    return evaluate_test(run_path, [s["labels"] for s in gold], predictions)


def test_once(
    config: LLMConfig, model, tokenizer, splits: dict[str, list[dict]],
    runs_root: str | Path, data_dir: str | Path,
) -> dict:
    """Test metrics of one LLM run (prompting, hybrid or QLoRA): computed and saved
    the first time, read from disk afterwards, like encoder.test_once."""
    from .runs import load_json

    metrics_path = Path(runs_root) / config.name / "test_metrics.json"
    if metrics_path.exists():
        print(f"{config.name}: reading saved test metrics")
        return load_json(metrics_path)
    run = hybrid_and_evaluate_test if isinstance(config, HybridConfig) else prompt_and_evaluate_test
    metrics = run(config, model, tokenizer, splits, runs_root, data_dir)
    print(f"{config.name}: F1 = {100 * metrics['f1']:.2f}")
    return metrics


# --------------------------------------------------------------------------
# Exploration 1: hybrid system
# --------------------------------------------------------------------------
TYPING_SYSTEM_PROMPT = """You are an expert annotator of biomedical text. The user gives you a sentence whose mentions are marked as [number: text]. Assign one type to every marked mention.

Types:
{types}

Rules:
- Answer ONLY with a JSON object from mention number to type: {{"1": "...", "2": "..."}}
- Include every number exactly once.
- Each type must be one of: {type_names}."""


def mark_spans(tokens: list[str], spans: list[tuple[int, int]]) -> str:
    """Sentence with numbered spans: "[1: Metformin] reduced [2: glucose]".
    Spans must be sorted and must not overlap."""
    parts, previous = [], 0
    for number, (start, end) in enumerate(spans, 1):
        parts += tokens[previous:start]
        parts.append(f"[{number}: {' '.join(tokens[start:end])}]")
        previous = end
    return " ".join(parts + tokens[previous:])


def typing_answer(groups: list[str], descriptions: dict[str, str]) -> str:
    """Gold groups of a shot in the format the LLM must answer with:
    '{"1": "CHEM", "2": "OTHER"}'. A group that is not in ``descriptions``
    becomes "OTHER", or raises if "OTHER" is not in the prompt either."""
    import json

    answer = {}
    for number, group in enumerate(groups, 1):
        if group not in descriptions:
            if "OTHER" not in descriptions:
                raise ValueError(f"Shot has a type that is not in the prompt: {group!r}")
            group = "OTHER"
        answer[str(number)] = group
    return json.dumps(answer)


def build_typing_prompt(
    tokens: list[str], spans: list[tuple[int, int]], descriptions: dict[str, str], shots: list[dict]
) -> list[dict]:
    """Chat messages asking for the type of each span. System message, then one
    user/assistant pair per shot, then the sentence to annotate.

    ``shots`` are train sentences converted to label_set "group", NOT "group6":
    group6 turns the mentions outside the six groups into "O", so the shots
    would never show an "OTHER".
    """
    from .evaluate import get_spans

    system = TYPING_SYSTEM_PROMPT.format(
        types="\n".join(f"- {name}: {text}" for name, text in descriptions.items()),
        type_names=", ".join(descriptions),
    )
    messages = [{"role": "system", "content": system}]
    for shot in shots:
        gold = get_spans(shot["labels"])
        shot_spans = [(start, end) for start, end, _ in gold]
        messages.append({"role": "user", "content": mark_spans(shot["tokens"], shot_spans)})
        messages.append(
            {"role": "assistant", "content": typing_answer([group for _, _, group in gold], descriptions)}
        )
    messages.append({"role": "user", "content": mark_spans(tokens, spans)})
    return messages


def parse_typing_output(
    raw: str, n_spans: int, descriptions: dict[str, str], fallback: str
) -> tuple[list[str], dict]:
    """Raw answer -> one group per span, plus counts of the spans that got ``fallback``:
      - missing: the answer has no entry for that number
      - invalid_type: the entry is not a type of ``descriptions``

    Reads the "number": "type" pairs one by one instead of the whole JSON, so an
    answer cut off at max_new_tokens only loses its last spans.
    """
    import re

    answer = {int(number): group for number, group in re.findall(r'"?(\d+)"?\s*:\s*"([^"]*)"', raw)}
    stats = {"missing": 0, "invalid_type": 0}
    groups = []
    for number in range(1, n_spans + 1):
        group = answer.get(number)
        if group not in descriptions:
            stats["missing" if group is None else "invalid_type"] += 1
            group = fallback
        groups.append(group)
    return groups, stats


def type_spans_with_llm(
    model, tokenizer, sentences: list[dict], spans: list[list[tuple[int, int]]],
    descriptions: dict[str, str], shots: list[list[dict]], config: LLMConfig, raw_path: str | Path,
    fallback: str,
) -> tuple[list[list[str]], dict]:
    """Hybrid: the Z1 encoder found the spans (MED), the LLM only assigns each
    span a group. Return one group per span (same shape as ``spans``) and totals:
    sentences, spans, missing, invalid_type and generation seconds.

    ``fallback`` is the group of a span without a valid answer, e.g. the most
    frequent one in train. "OTHER" is returned as it is: turn it into "O" when
    writing BIO labels.

    Sentences without spans are not sent to the LLM, so sentence_index in
    ``raw_path`` counts only the sentences that have spans.

    Compare with the Z2 encoder trained on the same groups: is the error now
    mostly in boundaries (encoder) or in typing (LLM)?
    """
    from collections import Counter

    if fallback not in descriptions:
        raise ValueError(f"fallback {fallback!r} is not one of the types: {list(descriptions)}")
    if not len(sentences) == len(spans) == len(shots):
        raise ValueError("sentences, spans and shots must have the same length")

    with_spans = [i for i, sentence_spans in enumerate(spans) if sentence_spans]
    messages = [
        build_typing_prompt(sentences[i]["tokens"], spans[i], descriptions, shots[i]) for i in with_spans
    ]
    rows = generate(model, tokenizer, [sentences[i] for i in with_spans], messages, config, raw_path)

    groups, counts = [[] for _ in sentences], Counter()
    for i, row in zip(with_spans, rows, strict=True):
        groups[i], stats = parse_typing_output(row["raw"], len(spans[i]), descriptions, fallback)
        counts.update(stats)
    totals = {
        "sentences": len(with_spans),
        "spans": sum(map(len, spans)),
        "missing": counts["missing"],
        "invalid_type": counts["invalid_type"],
        "seconds": sum(row["seconds"] for row in rows),
    }
    return groups, totals


def hybrid_predict(
    config: HybridConfig, model, tokenizer, sentences: list[dict], spans: list[list[tuple[int, int]]],
    train: list[dict], data_dir: str | Path, raw_path: str | Path,
) -> tuple[list[list[str]], dict]:
    """BIO labels of the hybrid: ``spans`` typed by the LLM as one of the six groups
    or OTHER, plus the totals of type_spans_with_llm. ``train`` has the original labels.

    OTHER is kept (B-OTHER); labels.group_to_group6 turns it into "O". It is also
    the fallback of spans without a valid answer: almost half of the train
    mentions are outside the six groups, so it is the most frequent answer.
    """
    from .evaluate import get_spans
    from .labels import convert, load_semgroups

    descriptions = {
        **load_descriptions(config, train, data_dir),
        "OTHER": "Any concept that does not fit the types above.",
    }
    # "group", not "group6", so the shots also show OTHER. Without mentions there is nothing to show
    shots_train = convert(train, "group", load_semgroups(Path(data_dir) / "SemGroups.txt"))
    shots_train = [s for s in shots_train if get_spans(s["labels"])]
    shots = select_shots(config, shots_train, sentences, Path(data_dir) / "shot_embeddings_typing.npz")

    groups, totals = type_spans_with_llm(
        model, tokenizer, sentences, spans, descriptions, shots, config, raw_path, fallback="OTHER"
    )
    predictions = []
    for sentence, sentence_spans, sentence_groups in zip(sentences, spans, groups, strict=True):
        labels = ["O"] * len(sentence["tokens"])
        for (start, end), group in zip(sentence_spans, sentence_groups, strict=True):
            labels[start:end] = [f"B-{group}"] + [f"I-{group}"] * (end - start - 1)
        predictions.append(labels)
    return predictions, totals


def hybrid_and_evaluate_test(
    config: HybridConfig, model, tokenizer, splits: dict[str, list[dict]],
    runs_root: str | Path, data_dir: str | Path,
) -> dict:
    """One hybrid run on the first config.test_abstracts test abstracts, with the
    same files and group6 evaluation as prompt_and_evaluate_test.

    The spans are the saved test predictions of config.encoder_run or, with
    config.oracle_spans, the gold MED ones (NOT the group6 ones: those would tell
    the LLM which mentions are outside the six groups).

    typing_predictions.jsonl also keeps the mentions of the other groups, as
    OTHER in both gold and predictions. Use it for the error analysis: in
    group6 an LLM answer of OTHER looks like a mention the encoder missed.
    """
    from .data import first_abstracts
    from .evaluate import evaluate_test, get_spans
    from .labels import convert, group_to_group6, load_semgroups
    from .runs import load_test_subset, save_json, save_predictions

    if config.label_set != "group6":
        raise ValueError(f"The hybrid is evaluated with group6, not {config.label_set!r}")
    run_path = _start_run(config, runs_root)
    sentences = first_abstracts(splits["test"], config.test_abstracts)
    if config.oracle_spans:
        span_labels = [s["labels"] for s in convert(sentences, "med", {})]
    else:
        span_labels = [p["pred_labels"] for p in load_test_subset(config.encoder_run, sentences, runs_root)]
    spans = [[(start, end) for start, end, _ in get_spans(labels)] for labels in span_labels]

    predictions, totals = hybrid_predict(
        config, model, tokenizer, sentences, spans, splits["train"], data_dir, run_path / "llm_raw.jsonl"
    )
    totals = {"abstracts": len({s["pmid"] for s in sentences}), **totals}

    gold = convert(sentences, "group", load_semgroups(Path(data_dir) / "SemGroups.txt"))
    gold_labels = [s["labels"] for s in gold]
    for other, name in (("OTHER", "typing_predictions.jsonl"), ("O", "test_predictions.jsonl")):
        rows = [{**s, "labels": l} for s, l in zip(gold, group_to_group6(gold_labels, other))]
        save_predictions(rows, group_to_group6(predictions, other), run_path / name)
    save_json(totals, run_path / "llm_stats.json")
    return evaluate_test(run_path, group_to_group6(gold_labels), group_to_group6(predictions))


# --------------------------------------------------------------------------
# Exploration 2: QLoRA fine-tuning
# --------------------------------------------------------------------------
def build_sft_dataset(train: list[dict], config: QLoRAConfig, descriptions: dict[str, str]):
    """Train subset (config.train_sentences, seeded sample) as chat examples whose
    assistant turn is the gold JSON list in order of appearance.

    Use the SAME prompt as zero-shot prompting, so the only difference between
    the two systems is the adaptation (prompting vs fine-tuning).

    ``train`` must ALREADY be converted to config.label_set. Returns a Dataset
    with "prompt" and "completion" columns: with that format SFTTrainer computes
    the loss only on the answer, not on the prompt.
    """
    import random
    from datasets import Dataset
    from .evaluate import get_spans

    if config.k_shot != 0:
        raise ValueError("QLoRA trains with the zero-shot prompt; set k_shot: 0")
    allowed = MED_DESCRIPTIONS if config.label_set == "med" else descriptions
    unknown = {label for s in train for _, _, label in get_spans(s["labels"])} - allowed.keys()
    if unknown:
        raise ValueError(
            f"Train has types that are not in the prompt: {sorted(unknown)}; "
            f"convert it to label_set={config.label_set!r} first (labels.convert)"
        )

    sample = random.Random(config.seed).sample(train, min(config.train_sentences, len(train)))
    return Dataset.from_list([
        {
            "prompt": build_prompt(s["tokens"], descriptions, [], config.label_set),
            "completion": [{"role": "assistant", "content": mentions_to_json(s)}],
        }
        for s in sample
    ])


def train_qlora(config: QLoRAConfig, sft_dataset, output_dir: str | Path):
    """Attach LoRA adapters to the 4-bit model (peft) and train (trl SFTTrainer).

    Save only the adapter to Drive. Return the path (``output_dir/adapter``).

    If the adapter already exists it is not trained again. Checkpoints are kept in
    ``output_dir/checkpoints`` during training, so it continues after a Colab
    disconnect, and are deleted at the end. The loss goes to train_log.json.

    To evaluate: load_qlora, then test_once. Restart the runtime first if the
    GPU is full.
    """
    import shutil
    from peft import LoraConfig
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer
    from .runs import save_json, set_seed

    output_dir = Path(output_dir)
    adapter_path = output_dir / "adapter"
    if (adapter_path / "adapter_config.json").exists():
        return adapter_path

    set_seed(config.seed)   # before the trainer: LoRA weights are initialised randomly
    model, tokenizer = load_llm(config)
    checkpoints = output_dir / "checkpoints"
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_dataset,
        peft_config=LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules="all-linear",   # as in the QLoRA paper
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=str(checkpoints),
            num_train_epochs=config.num_epochs,
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            fp16=True,         # the T4 has no native bf16, which is trl's default
            max_length=None,   # the default (1024) would cut the answers of long examples
            save_strategy="steps",
            save_steps=50,
            save_total_limit=1,
            seed=config.seed,
            report_to="none",
        ),
    )
    last_checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None
    trainer.train(resume_from_checkpoint=last_checkpoint)

    save_json(trainer.state.log_history, output_dir / "train_log.json")
    trainer.model.save_pretrained(str(adapter_path))
    shutil.rmtree(checkpoints, ignore_errors=True)
    return adapter_path


def load_qlora(config: QLoRAConfig, adapter_path: str | Path):
    """(model, tokenizer) of load_llm with the trained adapter on top, for generation."""
    from peft import PeftModel

    model, tokenizer = load_llm(config)
    return PeftModel.from_pretrained(model, str(adapter_path)).eval(), tokenizer
