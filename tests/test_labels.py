"""Tests for medner.labels. Run locally: uv run pytest"""
import copy
import pytest

from medner import labels


@pytest.mark.parametrize("label_set, expected", [
    ("med", "B-MED"),
    ("group", "B-DISO"),
    ("type", "B-T047"),
])
def test_convert_label_keeps_prefix(label_set, expected):
    """B-T047 -> B-MED / B-DISO / B-T047 for med / group / type."""
    type2group = {"T047": "DISO"}

    assert labels.convert_label("B-T047", label_set, type2group) == expected
    assert labels.convert_label("I-T047", label_set, type2group).startswith("I-")


def test_convert_label_group6_drops_other_groups():
    """A type outside the six groups becomes O (both B- and I-)."""
    type2group = {"T999": "OTHER"}

    assert labels.convert_label("B-T999", "group6", type2group) == "O"
    assert labels.convert_label("I-T999", "group6", type2group) == "O"


def test_convert_does_not_mutate_input():
    """The original sentence dicts are unchanged after convert()."""
    sentences = [{
        "pmid": "123",
        "tokens": ["heart", "failure"],
        "labels": ["B-DISO", "I-DISO"],
    }]
    original = copy.deepcopy(sentences)

    converted = labels.convert(sentences, "med", {"T047": "DISO"})

    assert sentences == original
    assert converted is not sentences
    assert converted[0] is not sentences[0]
    assert converted[0]["labels"] == ["B-MED", "I-MED"]


def test_collapse_to_med_mixed_types():
    """B-DISO I-CHEM -> B-MED I-MED. Write down why this matters for Z2."""
    original_labels = [["B-DISO"], ["I-CHEM"]]
    expected = [["B-MED"], ["I-MED"]]
    assert labels.collapse_to_med(original_labels) == expected


def test_load_semgroup_names_has_groups_and_types(tmp_path):
    path = tmp_path / "SemGroups.txt"
    path.write_text("DISO|Disorders|T047|Disease or Syndrome\n", encoding="utf-8")

    assert labels.load_semgroup_names(path) == {"DISO": "Disorders", "T047": "Disease or Syndrome"}


def test_group_to_group6():
    from medner.labels import group_to_group6
    seq = [["B-DISO", "I-DISO", "O", "B-CONC", "I-CONC", "B-UnknownGroup"]]
    assert group_to_group6(seq) == [["B-DISO", "I-DISO", "O", "O", "O", "O"]]
    assert group_to_group6(seq, "OTHER") == [["B-DISO", "I-DISO", "O", "B-OTHER", "I-OTHER", "B-OTHER"]]
