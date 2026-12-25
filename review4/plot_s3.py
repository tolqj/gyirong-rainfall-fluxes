"""Render Figure S3 from its companion CSV. No fitted curves are used."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
with (HERE / "Figure_S3.csv").open(encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 12
x = range(len(rows))
post = [float(r["post_pct"]) for r in rows]
dry = [float(r["dry_pct"]) for r in rows]
ticks = [r["lag_start"] + "–" + r["lag_end"] for r in rows]
ink, muted, line = "#172F42", "#40566A", "#D7E1E7"
teal, rust = "#006B74", "#A53F17"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
    }
)
fig = plt.figure(figsize=(6.42, 4.02), facecolor="white")
fig.text(0.012, 0.952, "(a)  Joint availability of $H$ and $LE$", fontsize=10.5, weight="bold")
ax = fig.add_axes([0.139, 0.382, 0.853, 0.489])
ax.set_xlim(-0.5, 11.5)
ax.set_ylim(55, 85)
ax.set_xticks([])
ax.set_yticks(range(55, 86, 5))
ax.tick_params(axis="y", length=0, pad=5)
ax.set_ylabel("Valid hours (%)", labelpad=6, fontsize=9)
for s in ax.spines.values():
    s.set_visible(False)
ax.axvspan(3.5, 7.5, color="#F1F6F9", linewidth=0, zorder=0)
for boundary in (3.5, 7.5):
    ax.axvline(boundary, color="#9DB0BD", ls=(0, (3, 2)), linewidth=0.75, zorder=1)
for y in range(55, 86, 5):
    ax.axhline(y, color=line, linewidth=0.56, zorder=1)
# Separate the two symbols horizontally only when their outlines overlap.
dx = [0.07 if abs(post[i] - dry[i]) < 1.4 else 0 for i in x]
x1 = [i - dx[i] for i in x]
x2 = [i + dx[i] for i in x]
for i in x:
    ax.plot([x1[i], x2[i]], [post[i], dry[i]], color="#99ABB8", linewidth=1.4, zorder=2)
ax.scatter(
    x1,
    post,
    marker="o",
    color=teal,
    s=23,
    edgecolor="white",
    linewidth=0.5,
    zorder=3,
    label="Post-rainfall hours",
)
ax.scatter(
    x2,
    dry,
    marker="s",
    facecolor="white",
    edgecolor=rust,
    s=15,
    linewidth=1.25,
    zorder=3,
    label="Candidate dry hours",
)
ax.legend(
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.035),
    ncol=2,
    fontsize=8.6,
    handletextpad=0.35,
    columnspacing=2.5,
    borderaxespad=0,
)
for i in x:
    for perc, offset, align, col in [(post[i], 4.2, "bottom", teal), (dry[i], -4.2, "top", rust)]:
        ax.annotate(
            f"{perc:.1f}",
            (i, perc),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=align,
            color=col,
            fontsize=7.9,
            zorder=5,
            bbox=dict(
                boxstyle="square,pad=.05", fc="#F1F6F9" if 4 <= i <= 7 else "white", ec="none"
            ),
        )
fig.text(
    0.012,
    0.307,
    "(b)  Hours before flux screening and contributing events",
    fontsize=10.2,
    weight="bold",
)
b = fig.add_axes([0.139, 0.125, 0.853, 0.150])
b.set_xlim(-0.5, 11.5)
b.set_ylim(-0.5, 2.5)
for s in b.spines.values():
    s.set_visible(False)
b.tick_params(length=0, pad=4.2)
b.set_xticks(list(x), labels=ticks, fontsize=7.9)
b.set_xlabel("Hours since the last wet hour", fontsize=9.1, labelpad=4.8)
b.set_yticks([])
for y, (var, title, col, fill) in enumerate(
    [
        ("events", "Events", ink, "#EDF1F5"),
        ("dry_total", "Dry", rust, "#FBF0E8"),
        ("post_total", "Post-rain", teal, "#E3F3F4"),
    ]
):
    b.text(-0.68, y, title, color=col, ha="right", va="center", fontsize=8.3, weight="bold")
    for i in x:
        b.add_patch(
            Rectangle((i - 0.5, y - 0.5), 1, 1, facecolor=fill, edgecolor="white", linewidth=0.8)
        )
        b.text(i, y, rows[i][var], color=col, ha="center", va="center", fontsize=8.3)
for boundary in (3.5, 7.5):
    b.axvline(boundary, color="#9DB0BD", linewidth=0.9)
fig.savefig(HERE / "Figure_S3.png", dpi=600, facecolor="white")
plt.close(fig)
