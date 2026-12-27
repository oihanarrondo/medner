"""Tests for medner.llm's pure functions (no model needed). Run locally: uv run pytest"""
import pytest

from medner import llm


def test_parse_llm_output_with_code_fence():
    """```json [...] ``` wrapped in prose still parses."""
    raw = (
        "Here are the mentions:\n```json\n"
        '[{"text": "aspirin", "type": "CHEM"},\n {"text": "pain", "type": "DISO"}]\n'
        "```\nLet me know if you need more."
    )
    mentions, parse_ok = llm.parse_llm_output(raw)
    assert parse_ok
    assert mentions == [llm.Mention("aspirin", "CHEM"), llm.Mention("pain", "DISO")]


@pytest.mark.parametrize("raw, texts", [
    # Cut off at max_new_tokens
    ('[{"text": "aspirin", "type": "CHEM"}, {"text": "pa', ["aspirin"]),
    # Brackets and braces inside a mention are not the end of anything
    ('[{"text": "[3H] {x} thymidine", "type": "CHEM"}, {"text": "pa', ["[3H] {x} thymidine"]),
    # Real zero-shot answers on dev: one broken object in the middle
    ('[{"text": "a", "type": "LIVB"}, {"text": "b", "type\ufffd\ufffd": "DISO"}, {"text": "c", "type": "DISO"}]', ["a", "c"]),
    ('[{"text": "a", "type": "ANAT"},\n {"text": "b", "type\ufffd\ufffdb"},\n {"text": "c", "type": "PROC"}]', ["a", "c"]),
    # Missing comma between objects, and a type that is not a text
    ('[{"text": "a", "type": "ANAT"} {"text": "b", "type": null} {"text": "c", "type": "PROC"}]', ["a", "c"]),
    ("I cannot help with that.", []),
])
def test_parse_llm_output_keeps_the_valid_objects(raw, texts):
    """parse_ok is False (the format was not followed), but no valid mention is lost."""
    mentions, parse_ok = llm.parse_llm_output(raw)
    assert [m.text for m in mentions] == texts
    assert not parse_ok


def to_bio(tokens, *mentions, label_set="group6"):
    return llm.llm_to_bio(tokens, [llm.Mention(*m) for m in mentions], label_set)


def test_llm_to_bio_hallucination_counted():
    """Mention text not in the sentence -> skipped, stats['hallucinated'] == 1."""
    labels, stats = to_bio(["the", "cells"], ("aspirin", "CHEM"))
    assert labels == ["O", "O"]
    assert stats == {"hallucinated": 1, "overlap": 0, "invalid_type": 0}

    # Part of a token is not a match, and neither is an empty text
    assert to_bio(["the", "cells"], ("cell", "ANAT"), ("", "ANAT"))[1]["hallucinated"] == 2


def test_llm_to_bio_case_insensitive():
    """'Cystic Fibrosis' matches tokens ['cystic', 'fibrosis']."""
    labels, stats = to_bio(["cystic", "fibrosis"], ("Cystic Fibrosis", "DISO"))
    assert labels == ["B-DISO", "I-DISO"]
    assert not any(stats.values())


def test_llm_to_bio_repeated_mention():
    """Same text twice in the sentence: each listed mention takes the first free one."""
    tokens = ["pain", "and", "pain"]
    pain = ("pain", "DISO")

    assert to_bio(tokens, pain)[0] == ["B-DISO", "O", "O"]
    assert to_bio(tokens, pain, pain)[0] == ["B-DISO", "O", "B-DISO"]
    labels, stats = to_bio(tokens, pain, pain, pain)
    assert labels == ["B-DISO", "O", "B-DISO"]
    assert stats["overlap"] == 1


def test_llm_to_bio_tokenization_mismatch():
    """'IL-6' matches tokens ['IL', '-', '6']."""
    labels, stats = to_bio(["IL", "-", "6", "rose"], ("IL-6", "CHEM"))
    assert labels == ["B-CHEM", "I-CHEM", "I-CHEM", "O"]
    assert not any(stats.values())


def test_llm_to_bio_overlap_keeps_first_listed():
    tokens = ["stem", "cell", "growth"]
    labels, stats = to_bio(tokens, ("stem cell", "ANAT"), ("cell growth", "PHYS"))
    assert labels == ["B-ANAT", "I-ANAT", "O"]
    assert stats["overlap"] == 1

    # A nested text still goes to a later free occurrence
    labels, stats = to_bio(tokens + ["cell"], ("stem cell", "ANAT"), ("cell", "ANAT"))
    assert labels == ["B-ANAT", "I-ANAT", "O", "B-ANAT"]
    assert stats["overlap"] == 0


@pytest.mark.parametrize("label_set, valid", [("group6", "DISO"), ("med", "MED")])
def test_llm_to_bio_invalid_type_counted(label_set, valid):
    labels, stats = to_bio(["flu", "pain"], ("flu", "GENE"), ("pain", valid), label_set=label_set)
    assert labels == ["O", f"B-{valid}"]
    assert stats["invalid_type"] == 1


def test_llm_to_bio_recovers_gold_labels():
    """Gold mentions in the prompt's answer format -> the same BIO labels."""
    sentence = {"tokens": ["β", "-", "blockers", "aspirin", "for", "pain"],
                "labels": ["B-CHEM", "I-CHEM", "I-CHEM", "B-CHEM", "O", "B-DISO"]}
    mentions, parse_ok = llm.parse_llm_output(llm.mentions_to_json(sentence))
    assert parse_ok
    labels, stats = llm.llm_to_bio(sentence["tokens"], mentions, "group6")
    assert labels == sentence["labels"]
    assert not any(stats.values())


TYPE2GROUP = {"T047": "DISO", "T184": "DISO", "T121": "CHEM"}
NAMES = {
    "DISO": "Disorders", "CHEM": "Chemicals & Drugs", "T047": "Disease or Syndrome",
    "T184": "Sign or Symptom", "T121": "Pharmacologic Substance",
}
TRAIN = [
    {"tokens": ["Cystic", "fibrosis", "pain"], "labels": ["B-T047", "I-T047", "B-T184"]},
    {"tokens": ["cystic", "fibrosis", "aspirin"], "labels": ["B-T047", "I-T047", "B-T121"]},
    # "cold" is CHEM twice and DISO once: not a typical DISO example
    {"tokens": ["cold", "cold", "cold"], "labels": ["B-T047", "B-T121", "B-T121"]},
]


def test_group_descriptions_variants_are_cumulative():
    def describe(variant):
        return llm.group_descriptions(variant, TYPE2GROUP, TRAIN, NAMES, groups=("DISO", "CHEM"))

    assert describe("name") == {"DISO": "Disorders.", "CHEM": "Chemicals & Drugs."}
    assert describe("types")["DISO"] == "Disorders. Includes: Disease or Syndrome; Sign or Symptom."
    assert describe("definitions")["DISO"] == (
        describe("types")["DISO"] + " " + llm.GROUP_DEFINITIONS["DISO"])
    assert describe("examples")["DISO"] == (
        describe("definitions")["DISO"] + " Examples: cystic fibrosis; pain.")
    assert describe("examples")["CHEM"].endswith("Examples: cold; aspirin.")


def test_group_descriptions_unknown_variant_raises():
    with pytest.raises(ValueError, match="variant"):
        llm.group_descriptions("typo", TYPE2GROUP, TRAIN, NAMES)


@pytest.fixture
def fake_encoder(monkeypatch):
    """Embeds a text as its normalized counts of a, b and c. Records what it encodes."""
    import numpy as np
    import sentence_transformers

    encoded = []

    class FakeSentenceTransformer:
        def __init__(self, name):
            pass

        def encode(self, texts, normalize_embeddings, **kwargs):
            assert normalize_embeddings
            encoded.append(list(texts))
            counts = np.array([[t.count(c) for c in "abc"] for t in texts], dtype=float)
            return counts / np.linalg.norm(counts, axis=1, keepdims=True)

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", FakeSentenceTransformer)
    return encoded


SHOTS = [{"tokens": list(text)} for text in ["ccc", "aab", "aaa", "abb"]]


def test_retriever_returns_most_similar_first(tmp_path, fake_encoder):
    retriever = llm.SimilarShotRetriever(SHOTS, "m", tmp_path / "cache.npz")

    # "aaa" itself is in train, so it is skipped
    assert retriever.get(["a", "a", "a"], 2) == [SHOTS[1], SHOTS[3]]
    assert retriever.get(["c"], 1) == [SHOTS[0]]
    assert retriever.get(["a"], 0) == []
    assert len(retriever.get(["a"], 10)) == 4


def test_retriever_reuses_cache_until_something_changes(tmp_path, fake_encoder):
    path = tmp_path / "embeddings" / "cache.npz"
    first = llm.SimilarShotRetriever(SHOTS, "m", path)
    second = llm.SimilarShotRetriever(SHOTS, "m", path)
    assert len(fake_encoder) == 1
    assert (first.embeddings == second.embeddings).all()

    llm.SimilarShotRetriever(SHOTS[:2], "m", path)       # other sentences
    llm.SimilarShotRetriever(SHOTS[:2], "other", path)   # other model
    assert [len(texts) for texts in fake_encoder] == [4, 2, 2]


def test_build_prompt_zero_shot():
    messages = llm.build_prompt(["IL", "-", "6", "rose"], {"DISO": "Disorders.", "CHEM": "Drugs."}, [], "group6")

    assert [m["role"] for m in messages] == ["system", "user"]
    assert "- DISO: Disorders.\n- CHEM: Drugs." in messages[0]["content"]
    assert "one of: DISO, CHEM." in messages[0]["content"]
    assert '[{"text": "...", "type": "..."}]' in messages[0]["content"]
    assert messages[1]["content"] == "IL - 6 rose"


def test_build_prompt_shots_are_worked_examples_in_order():
    import json
    shots = [
        {"tokens": ["cystic", "fibrosis", "and", "β", "-", "blockers"],
         "labels": ["B-DISO", "I-DISO", "O", "B-CHEM", "I-CHEM", "I-CHEM"]},
        {"tokens": ["none", "here"], "labels": ["O", "O"]},
    ]

    messages = llm.build_prompt(["query"], {"DISO": "d", "CHEM": "c"}, shots, "group6")

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == "cystic fibrosis and β - blockers"
    assert json.loads(messages[2]["content"]) == [
        {"text": "cystic fibrosis", "type": "DISO"},
        {"text": "β - blockers", "type": "CHEM"},
    ]
    assert "β" in messages[2]["content"]   # not escaped as \\u03b2
    assert messages[4]["content"] == "[]"
    assert messages[-1]["content"] == "query"


def test_build_prompt_med_uses_its_own_description():
    shot = {"tokens": ["flu"], "labels": ["B-MED"]}

    messages = llm.build_prompt(["x"], {"DISO": "Disorders."}, [shot], "med")

    assert "- MED: " in messages[0]["content"]
    assert "DISO" not in messages[0]["content"]
    assert messages[2]["content"] == '[{"text": "flu", "type": "MED"}]'


def test_build_prompt_rejects_unconverted_shots():
    shot = {"tokens": ["flu"], "labels": ["B-T047"]}
    with pytest.raises(ValueError, match="T047"):
        llm.build_prompt(["x"], {"DISO": "Disorders."}, [shot], "group6")


class FakeTokenizer:
    """One token per character; the chat template is the last user message."""
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return messages[-1]["content"]

    def __call__(self, texts, padding, add_special_tokens, return_tensors):
        import torch
        from transformers import BatchEncoding
        assert self.padding_side == "left" and not add_special_tokens
        width = max(map(len, texts))
        return BatchEncoding({"input_ids": torch.tensor(
            [[0] * (width - len(t)) + [ord(c) for c in t] for t in texts])})

    def batch_decode(self, ids, skip_special_tokens):
        return ["".join(chr(i) for i in row if i) for row in ids.tolist()]


class FakeModel:
    """Answers with the upper-cased prompt."""
    device = "cpu"

    def __init__(self):
        self.batches = []

    def generate(self, input_ids, max_new_tokens, do_sample, **kwargs):
        import torch
        assert not do_sample and kwargs["repetition_penalty"] == 1.0
        prompts = FakeTokenizer().batch_decode(input_ids, True)
        self.batches.append(prompts)
        width = input_ids.shape[1]
        answers = [[ord(c) for c in p.upper()] + [0] * (width - len(p)) for p in prompts]
        return torch.cat([input_ids, torch.tensor(answers)], dim=1)


def run_generate(model, raw_path, texts=("a", "bbb", "cc")):
    from medner.runs import LLMConfig
    config = LLMConfig(name="t", level="Z3", label_set="med", generation_batch_size=2)
    sentences = [{"pmid": str(i), "tokens": [t]} for i, t in enumerate(texts)]
    messages = [[{"role": "user", "content": t}] for t in texts]
    return llm.generate(model, FakeTokenizer(), sentences, messages, config, raw_path)


def test_generate_returns_sentence_order_and_resumes(tmp_path):
    path = tmp_path / "llm_raw.jsonl"
    model = FakeModel()
    rows = run_generate(model, path)
    assert [r["raw"] for r in rows] == ["A", "BBB", "CC"]
    assert [r["pmid"] for r in rows] == ["0", "1", "2"]
    assert model.batches == [["bbb", "cc"], ["a"]]

    # Disconnected while writing the last line: only that sentence is repeated
    path.write_bytes(path.read_bytes()[:-5])
    resumed = FakeModel()
    assert [r["raw"] for r in run_generate(resumed, path)] == ["A", "BBB", "CC"]
    assert resumed.batches == [["a"]]
    assert len(path.read_text().splitlines()) == 3


def test_generate_refuses_to_mix_prompts(tmp_path):
    path = tmp_path / "llm_raw.jsonl"
    run_generate(FakeModel(), path)
    with pytest.raises(ValueError, match="other prompts"):
        run_generate(FakeModel(), path, texts=("a", "changed", "cc"))


def test_outputs_to_bio_totals():
    sentences = [{"pmid": "1", "tokens": ["flu"]}, {"pmid": "1", "tokens": ["pain"]}]
    rows = [
        {"raw": '[{"text": "flu", "type": "MED"}, {"text": "x", "type": "MED"}]', "seconds": 1.5},
        {"raw": '[{"text": "pain", "ty', "seconds": 0.5},
    ]
    predictions, totals = llm.outputs_to_bio(sentences, rows, "med")
    assert predictions == [["B-MED"], ["O"]]
    assert totals == {"abstracts": 1, "sentences": 2, "parse_failures": 1, "mentions": 2,
                      "hallucinated": 1, "overlap": 0, "invalid_type": 0, "seconds": 2.0}


def test_model_revision_comes_from_the_cache(monkeypatch):
    import huggingface_hub
    cache = {"org/model": "/cache/models--org--model/snapshots/abc123/config.json"}
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda name, file: cache.get(name))
    assert llm.model_revision("org/model") == "abc123"
    assert llm.model_revision("org/missing") is None


def test_build_typing_prompt_shots_use_the_answer_format():
    descriptions = {"CHEM": "Drugs.", "OTHER": "Anything else."}
    shot = {"tokens": ["Aspirin", "in", "New", "York"], "labels": ["B-CHEM", "O", "B-GEOG", "I-GEOG"]}
    messages = llm.build_typing_prompt(["Oral", "metformin", "works"], [(1, 2)], descriptions, [shot])

    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in messages[1:]] == [
        "[1: Aspirin] in [2: New York]",
        '{"1": "CHEM", "2": "OTHER"}',
        "Oral [1: metformin] works",
    ]
    # Zero-shot: only the system message and the sentence
    assert len(llm.build_typing_prompt(["metformin"], [(0, 1)], descriptions, [])) == 2


def test_build_typing_prompt_rejects_unknown_group_without_other():
    shot = {"tokens": ["York"], "labels": ["B-GEOG"]}
    with pytest.raises(ValueError, match="GEOG"):
        llm.build_typing_prompt(["metformin"], [(0, 1)], {"CHEM": "Drugs."}, [shot])


TYPES = {"CHEM": "Drugs.", "DISO": "Disorders.", "OTHER": "Anything else."}


@pytest.mark.parametrize("raw, groups, missing, invalid", [
    ('```json\n{"1": "CHEM", "2": "DISO"}\n```', ["CHEM", "DISO"], 0, 0),
    ('{"2": "DISO"}', ["OTHER", "DISO"], 1, 0),        # a skipped span does not shift the rest
    ('{"1": "CHEM", "2": "DI', ["CHEM", "OTHER"], 1, 0),  # cut off at max_new_tokens
    ('{"1": "DRUG", "2": "DISO", "3": "CHEM"}', ["OTHER", "DISO"], 0, 1),
    ("I cannot help with that.", ["OTHER", "OTHER"], 2, 0),
])
def test_parse_typing_output(raw, groups, missing, invalid):
    assert llm.parse_typing_output(raw, 2, TYPES, "OTHER") == (
        groups, {"missing": missing, "invalid_type": invalid}
    )


def test_type_spans_with_llm_keeps_sentences_aligned(monkeypatch, tmp_path):
    """Sentences without spans are not generated, but keep their (empty) place."""
    sentences = [{"pmid": str(i), "tokens": t.split()} for i, t in enumerate(["aspirin helps", "so it is", "flu"])]
    prompts = []

    def fake_generate(model, tokenizer, sentences, messages, config, raw_path):
        prompts.extend(m[-1]["content"] for m in messages)
        return [{"raw": raw, "seconds": 0.5} for raw in ('{"1": "CHEM"}', "{}")]

    monkeypatch.setattr(llm, "generate", fake_generate)
    args = (None, None, sentences, [[(0, 1)], [], [(0, 1)]], TYPES, [[], [], []], None, tmp_path / "raw.jsonl")
    groups, totals = llm.type_spans_with_llm(*args, fallback="DISO")

    assert prompts == ["[1: aspirin] helps", "[1: flu]"]
    assert groups == [["CHEM"], [], ["DISO"]]
    assert totals == {"sentences": 2, "spans": 2, "missing": 1, "invalid_type": 0, "seconds": 1.0}
    with pytest.raises(ValueError, match="fallback"):
        llm.type_spans_with_llm(*args, fallback="LIVB")


def qlora_config(**kwargs):
    from medner.runs import QLoRAConfig
    return QLoRAConfig(name="q", level="X-qlora", label_set="group6", **kwargs)


def test_build_sft_dataset_uses_the_zero_shot_prompt():
    train = [{"pmid": str(i), "tokens": ["flu", str(i)], "labels": ["B-DISO", "O"]} for i in range(10)]
    dataset = llm.build_sft_dataset(train, qlora_config(train_sentences=4), TYPES)

    assert len(dataset) == 4
    assert dataset.to_list() == llm.build_sft_dataset(train, qlora_config(train_sentences=4), TYPES).to_list()
    example = dataset[0]
    tokens = example["prompt"][-1]["content"].split()
    assert example["prompt"] == llm.build_prompt(tokens, TYPES, [], "group6")
    assert example["completion"] == [{"role": "assistant", "content": '[{"text": "flu", "type": "DISO"}]'}]


def test_build_sft_dataset_rejects_wrong_input():
    train = [{"pmid": "1", "tokens": ["flu"], "labels": ["B-T047"]}]
    with pytest.raises(ValueError, match="T047"):
        llm.build_sft_dataset(train, qlora_config(), TYPES)
    with pytest.raises(ValueError, match="k_shot"):
        llm.build_sft_dataset([], qlora_config(k_shot=1), TYPES)


def test_hybrid_run_end_to_end(tmp_path, monkeypatch):
    """Z1 spans typed by a fake LLM: OTHER is "O" in group6 but kept in typing_predictions."""
    import dataclasses
    from medner import runs

    (tmp_path / "SemGroups.txt").write_text(
        "DISO|Disorders|T047|Disease\nCHEM|Chemicals|T109|Organic Chemical\nCONC|Concepts|T080|Qualitative\n")
    train = [{"pmid": "0", "tokens": ["flu"], "labels": ["B-T047"]}]
    test = [
        {"pmid": "1", "tokens": ["aspirin", "treats", "severe", "flu"], "labels": ["B-T109", "O", "B-T080", "B-T047"]},
        {"pmid": "2", "tokens": ["so"], "labels": ["O"]},
        {"pmid": "3", "tokens": ["ignored"], "labels": ["O"]},
    ]
    (tmp_path / "z1").mkdir()
    med = [{**s, "labels": [l[:2] + "MED" if l != "O" else l for l in s["labels"]]} for s in test]
    # Z1 misses "aspirin"
    runs.save_predictions(med, [["O", "O", "B-MED", "B-MED"], ["O"], ["O"]], tmp_path / "z1" / "test_predictions.jsonl")

    prompts = []
    def fake_generate(model, tokenizer, sentences, messages, config, raw_path):
        prompts.extend(m[-1]["content"] for m in messages)
        answers = {"aspirin treats [1: severe] [2: flu]": '{"1": "OTHER", "2": "DISO"}',
                   "[1: aspirin] treats [2: severe] [3: flu]": '{"1": "CHEM", "2": "DISO", "3": "DISO"}'}
        return [{"raw": answers[m[-1]["content"]], "seconds": 1.0} for m in messages]
    monkeypatch.setattr(llm, "generate", fake_generate)
    monkeypatch.setattr(llm, "group_descriptions", lambda *a, **k: {g: g for g in llm.SIX_GROUPS})

    config = runs.HybridConfig(name="h", level="X-hybrid", label_set="group6", test_abstracts=2, encoder_run="z1",
                               model_name="org/model")
    args = (None, None, {"train": train, "test": test}, tmp_path, tmp_path)
    metrics = llm.test_once(config, *args)
    assert (metrics["precision"], metrics["recall"]) == (1.0, 0.5)
    rows = runs.load_predictions(tmp_path / "h" / "test_predictions.jsonl")
    assert rows[0]["gold_labels"] == ["B-CHEM", "O", "O", "B-DISO"]
    assert rows[0]["pred_labels"] == ["O", "O", "O", "B-DISO"]
    typed = runs.load_predictions(tmp_path / "h" / "typing_predictions.jsonl")
    assert typed[0]["gold_labels"] == ["B-CHEM", "O", "B-OTHER", "B-DISO"]
    assert typed[0]["pred_labels"] == ["O", "O", "B-OTHER", "B-DISO"]
    assert runs.load_json(tmp_path / "h" / "llm_stats.json")["abstracts"] == 2

    assert llm.test_once(config, *args) == metrics and len(prompts) == 1   # second time: from disk
    oracle = llm.test_once(dataclasses.replace(config, name="o", oracle_spans=True), *args)
    assert prompts[-1] == "[1: aspirin] treats [2: severe] [3: flu]"
    assert (round(oracle["precision"], 3), oracle["recall"]) == (0.667, 1.0)


def test_generate_splits_batches_that_do_not_fit(tmp_path):
    import torch

    class SmallGPU(FakeModel):
        def __init__(self, max_width, max_batch):
            super().__init__()
            self.max_width, self.max_batch = max_width, max_batch

        def generate(self, input_ids, **kwargs):
            if input_ids.shape[1] > self.max_width and len(input_ids) > self.max_batch:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return super().generate(input_ids, **kwargs)

    # Only the long prompts are split; the short ones keep the batch size of the config (2)
    model = SmallGPU(max_width=2, max_batch=1)
    rows = run_generate(model, tmp_path / "raw.jsonl", texts=("a", "bbb", "cccc", "d"))
    assert [r["raw"] for r in rows] == ["A", "BBB", "CCCC", "D"]
    assert model.batches == [["cccc"], ["bbb"], ["a", "d"]]
    assert len((tmp_path / "raw.jsonl").read_text().splitlines()) == 4

    with pytest.raises(torch.OutOfMemoryError):   # not even one prompt fits
        run_generate(SmallGPU(max_width=0, max_batch=0), tmp_path / "other.jsonl")
