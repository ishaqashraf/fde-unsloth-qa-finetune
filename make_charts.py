#!/usr/bin/env python3
"""Builds the README charts in charts/ from scorecard.csv."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)
ORIG, FT = "#9aa3b2", "#6a3fb5"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
c = pd.read_csv(HERE / "scorecard.csv")


def label(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", xytext=(0, 2), textcoords="offset points", fontsize=10)


# 1. Before vs after: EM, F1, answer length
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
items = [("Exact match (out of 20)", c.orig_em.sum(), c.ft_em.sum(), "{:.0f}"),
         ("Mean F1", c.orig_f1.mean(), c.ft_f1.mean(), "{:.2f}"),
         ("Median answer length (words)", c.orig_words.median(), c.ft_words.median(), "{:.0f}")]
for ax, (title, o, f, fmt) in zip(axes, items):
    label(ax, ax.bar(["Original", "Fine-tuned"], [o, f], color=[ORIG, FT], width=0.55), fmt)
    ax.set_title(title)
fig.suptitle("gemma-3-270m-it on 20 held-out SQuAD tests: before vs after fine-tuning")
fig.tight_layout()
fig.savefig(OUT / "before_after.png", dpi=140)

# 2. Per-test F1, original vs fine-tuned
fig, ax = plt.subplots(figsize=(13, 4.4))
x = range(len(c))
w = 0.4
ax.bar([i - w / 2 for i in x], c.orig_f1, w, color=ORIG, label="Original")
ax.bar([i + w / 2 for i in x], c.ft_f1, w, color=FT, label="Fine-tuned")
for i, v in enumerate(c.verdict):
    ax.annotate({"better": "▲", "worse": "▼", "same": "="}[v], (i, 1.04), ha="center",
                color={"better": "#2f8f5b", "worse": "#c0392b", "same": "#777"}[v], fontsize=11)
ax.set_xticks(list(x), [str(t) for t in c.test])
ax.set_xlabel("test")
ax.set_ylabel("F1")
ax.set_ylim(0, 1.12)
ax.set_title("F1 per test (▲ better, = same, ▼ worse: F1 moved by more than 0.1)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "per_test_f1.png", dpi=140)

# 3. Verdict counts
v = c.verdict.value_counts().reindex(["better", "same", "worse"], fill_value=0)
fig, ax = plt.subplots(figsize=(6, 3.6))
label(ax, ax.bar(["Better", "Same", "Worse"], v.values, color=["#2f8f5b", "#9aa3b2", "#c0392b"]), "{:.0f}")
ax.set_ylabel("tests")
ax.set_title("Verdict on 20 tests")
fig.tight_layout()
fig.savefig(OUT / "verdicts.png", dpi=140)
print("Saved", ", ".join(p.name for p in sorted(OUT.glob("*.png"))))
