"""Tests for medner.llm's pure functions (no model needed). Run locally: uv run pytest"""
import pytest

from medner import llm


@pytest.mark.skip(reason="TODO")
def test_parse_llm_output_with_code_fence():
    """```json [...] ``` wrapped in prose still parses."""


@pytest.mark.skip(reason="TODO")
def test_parse_llm_output_truncated():
    """JSON cut off at max_new_tokens -> parse_ok False, no exception."""


@pytest.mark.skip(reason="TODO")
def test_llm_to_bio_hallucination_counted():
    """Mention text not in the sentence -> skipped, stats['hallucinated'] == 1."""


@pytest.mark.skip(reason="TODO")
def test_llm_to_bio_case_insensitive():
    """'Cystic Fibrosis' matches tokens ['cystic', 'fibrosis']."""


@pytest.mark.skip(reason="TODO")
def test_llm_to_bio_repeated_mention():
    """Same text twice in the sentence: the rule you chose in llm_to_bio."""


@pytest.mark.skip(reason="TODO")
def test_llm_to_bio_tokenization_mismatch():
    """'IL-6' matches tokens ['IL', '-', '6']."""
