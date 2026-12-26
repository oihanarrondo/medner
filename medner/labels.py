"""Label sets and the mappings between them.

The corpus labels are UMLS semantic type ids (B-T047, I-T116, ...).
Every experiment converts them on the fly with ``convert``; the cached data
on Drive always keeps the original types, so nothing is ever lost.

    type   (G3)  127 types + UnknownType    B-T047
    group  (G2)  UMLS semantic groups        B-DISO
    med    (G1)  single class                B-MED
    group6       DISO/CHEM/PROC/LIVB/PHYS/ANAT, rest -> O (Z3 restricted eval)

SemGroups.txt (McCray et al., 2001) gives type -> group, one line per type:
    GROUP_ABBR|Group Name|TUI|Type Name
"""
from __future__ import annotations

from pathlib import Path

SEMGROUPS_URL = "https://www.nlm.nih.gov/research/umls/knowledge_sources/semantic_network/SemGroups.txt"

SIX_GROUPS = ("DISO", "CHEM", "PROC", "LIVB", "PHYS", "ANAT")


def _read_semgroups(path: str | Path) -> list[tuple[str, str, str, str]]:
    """Rows of SemGroups.txt (group, group name, TUI, type name), downloaded if missing."""
    import os
    if not os.path.exists(path):
        import urllib.request
        urllib.request.urlretrieve(SEMGROUPS_URL, path)
    with open(path, "r") as f:
        return [
            tuple(line.strip().split("|"))
            for line in f
            if line.strip() and not line.startswith("GROUP_ABBR")
        ]


def load_semgroup_names(path: str | Path) -> dict[str, str]:
    """Readable names of groups AND types, e.g. {"DISO": "Disorders",
    "T047": "Disease or Syndrome"}. Used to describe them in the LLM prompts."""
    names = {}
    for group, group_name, tui, type_name in _read_semgroups(path):
        names[group] = group_name
        names[tui] = type_name
    return names


def load_semgroups(path: str | Path) -> dict[str, str]:
    """Return {TUI: group abbreviation}, e.g. {"T047": "DISO"}.

    Decide (and write in the report) what to do with "UnknownType", which is
    not in SemGroups.txt.
    """
    type2group = {tui: group for group, _, tui, _ in _read_semgroups(path)}
    type2group["UnknownType"] = "UnknownGroup"
    return type2group


def split_label(label: str) -> tuple[str, str | None]:
    """"B-T047" -> ("B", "T047"); "O" -> ("O", None)."""
    return tuple(label.split("-", 1)) if label != "O" else ("O", None)
    


def convert_label(label: str, label_set: str, type2group: dict[str, str]) -> str:
    """Map ONE original BIO label to ``label_set`` (med / group / type / group6).

    Keeps the B-/I- prefix. For group6, labels outside SIX_GROUPS become "O".
    """
    prefix, type_id = split_label(label)
    if type_id is None:
        return "O"

    if label_set == "med":
        return f"{prefix}-MED"

    if label_set == "type":
        return f"{prefix}-{type_id}"

    group = type2group.get(type_id)
    if label_set == "group":
        return f"{prefix}-{group}" if group is not None else "O"

    if label_set == "group6":
        return f"{prefix}-{group}" if group in SIX_GROUPS else "O"

    raise NotImplementedError(f"convert_label not implemented for label_set={label_set}")


def convert(sentences: list[dict], label_set: str, type2group: dict[str, str]) -> list[dict]:
    """Return NEW sentence dicts with converted labels (never mutate the input:
    the same cached data feeds several label sets in one notebook)."""
    return [
        {
            "pmid": s["pmid"],
            "tokens": s["tokens"],
            "labels": [convert_label(l, label_set, type2group) for l in s["labels"]],
        }
        for s in sentences
    ]


def group_to_group6(labels: list[list[str]], other: str = "O") -> list[list[str]]:
    """Restrict BIO labels that are ALREADY at group level (B-DISO, B-CONC, ...)
    to SIX_GROUPS, so a model trained on every group can be scored as group6.

    Mentions of the other groups become "O", as in group6. With other="OTHER"
    they stay as mentions of one extra class (B-OTHER): then an error in typing
    is not confused with an undetected mention.
    """
    def restrict(label: str) -> str:
        prefix, group = split_label(label)
        if group is None or group in SIX_GROUPS:
            return label
        return "O" if other == "O" else f"{prefix}-{other}"

    return [[restrict(label) for label in seq] for seq in labels]


def label_list(sentences: list[dict]) -> list[str]:
    """Sorted list of every label in ``sentences`` ("O" included).

    Build it from train + dev + test together, as in the lab: a label that only
    appears in test must still have an id.
    """
    return sorted({l for s in sentences for l in s["labels"]})


def collapse_to_med(labels: list[list[str]]) -> list[list[str]]:
    """Map any predicted/gold label sequence to B-MED/I-MED/O.

    Z2 question "collapsed evaluation": G2 and G3 predictions collapsed to MED
    and compared with G1. Note what happens to a span whose tokens got
    different types (B-DISO I-CHEM): collapsing can MERGE it into one correct
    MED span. Is that fair? Discuss in the report.
    """
    return [[l[0] + "-MED" if l != "O" else "O" for l in seq] for seq in labels]


def train_frequency(sentences: list[dict]) -> dict[str, int]:
    """Number of mentions (B- tags) per class in the training set.

    Used for the long-tail plot (per-class F1 vs train frequency).
    """
    from collections import Counter

    return dict(Counter(l[2:] for s in sentences for l in s["labels"] if l.startswith("B-")))
