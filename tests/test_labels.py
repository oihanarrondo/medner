"""Tests for medner.labels. Run locally: uv run pytest"""
import pytest

from medner import labels


@pytest.mark.skip(reason="TODO")
def test_convert_label_keeps_prefix():
    """B-T047 -> B-MED / B-DISO / B-T047 for med / group / type."""


@pytest.mark.skip(reason="TODO")
def test_convert_label_group6_drops_other_groups():
    """A type outside the six groups becomes O (both B- and I-)."""


@pytest.mark.skip(reason="TODO")
def test_convert_does_not_mutate_input():
    """The original sentence dicts are unchanged after convert()."""


def test_collapse_to_med_mixed_types():
    """B-DISO I-CHEM -> B-MED I-MED. Write down why this matters for Z2."""
    original_labels = [["B-DISO"], ["I-CHEM"]]
    expected = [["B-MED"], ["I-MED"]]
    assert labels.collapse_to_med(original_labels) == expected