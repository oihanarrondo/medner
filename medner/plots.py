"""Figures of the report. Every function returns a matplotlib figure and reads
nothing from disk, so the notebooks draw exactly the same figure."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def _clean(ax) -> None:
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0, which="both")


def few_shot_curve(llm_f1: dict[str, dict[str, dict[int, float]]], encoder_f1: dict[str, float]):
    """F1 against the number of shots, one panel per label set.

    ``llm_f1[label_set][selection][k]`` and ``encoder_f1[label_set]`` are in 0-1.
    Drawn at the size of a full-width (two-column) figure of the report.
    """
    import matplotlib.pyplot as plt

    # Random is drawn first and bigger, so it still shows where both scores are the same
    styles = {"random": ("#257de0", "o", 10, "ausazko adibideak"), "similar": ("#f47230", "s", 5.5, "antzeko adibideak")}
    titles = {"med": "MED", "group6": "group6"}
    fig, axes = plt.subplots(
        1, len(llm_f1), figsize=(3.15 * len(llm_f1), 2.5), sharey=True, layout="constrained", squeeze=False
    )
    axes = axes[0]
    for ax, (label_set, by_selection) in zip(axes, llm_f1.items()):
        for selection, by_k in by_selection.items():
            ks = sorted(by_k)
            color, marker, size, name = styles[selection]
            ax.plot(ks, [100 * by_k[k] for k in ks], color=color, linewidth=1.8, marker=marker,
                    markersize=size, markeredgecolor="white", markeredgewidth=1, label=f"LLM, {name}")
        ax.axhline(100 * encoder_f1[label_set], color=MUTED, linewidth=1.3, linestyle="--", label="Kodetzailea")
        ax.set_title(titles.get(label_set, label_set), loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Adibide kopurua (k)", color=MUTED)
        ax.set_xticks(ks)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        _clean(ax)
    axes[0].set_ylim(0, 80)
    axes[0].set_ylabel("F1 (span zehatza)", color=MUTED)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3, frameon=False, fontsize=9)
    return fig


def f1_by_subtokens(table: "pandas.DataFrame"):
    """F1 per bin of subtokens per word, one line per model, from
    evaluate.scores_by_subtokens. Under each bin, its number of gold mentions."""
    import matplotlib.pyplot as plt

    colors = ["#257de0", "#f47230"]
    f1 = 100 * table["f1"]
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    for color, model in zip(colors, f1.columns, strict=True):
        ax.plot(range(len(f1)), f1[model], color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=model)
    ax.set_xticks(range(len(f1)), [f"{name}\nn={n}" for name, n in table["count", "gold"].items()])
    ax.set_xlabel("Azpi-tokenak hitzeko, batez beste (n: urrezko aipamenak)", color=MUTED)
    ax.set_ylabel("F1 (span zehatza)", color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    _clean(ax)
    fig.legend(loc="outside upper center", ncols=2, frameon=False)
    return fig


def long_tail(table: "pandas.DataFrame"):
    """F1 of each class against its train frequency, from evaluate.f1_vs_frequency.
    Classes never seen in train or without gold mentions are left out."""
    import matplotlib.pyplot as plt

    table = table[(table["train_freq"] > 0) & table["f1"].notna()]
    fig, ax = plt.subplots(figsize=(5, 3.6), layout="constrained")
    ax.scatter(table["train_freq"], 100 * table["f1"], s=28, color="#257de0", edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Aipamenak train-en (eskala logaritmikoa)", color=MUTED)
    ax.set_ylabel("F1 (span zehatza)", color=MUTED)
    ax.grid(color=GRID, linewidth=0.8)
    _clean(ax)
    return fig


def confusion_heatmap(confusion: "pandas.DataFrame"):
    """evaluate.group_confusion as row percentages: of the gold mentions of a group
    in the table, how many got each predicted group. The "spurious" row is left
    out (it has no gold group)."""
    import matplotlib.pyplot as plt

    counts = confusion.drop(index="spurious")
    percent = 100 * counts.div(counts.sum(axis=1).clip(lower=1), axis=0)
    fig, ax = plt.subplots(figsize=(0.42 * len(percent.columns) + 1.6, 0.36 * len(percent) + 1.4),
                           layout="constrained")
    ax.imshow(percent, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(percent.to_numpy()):
        for j, value in enumerate(row):
            if value >= 1:
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if value > 55 else INK)
    ax.set_xticks(range(len(percent.columns)), percent.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(percent)), percent.index, fontsize=8)
    ax.set_xlabel("Iragarritakoa (errenkadako %)", color=MUTED)
    ax.set_ylabel("Urrezkoa", color=MUTED)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    return fig
