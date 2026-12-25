from pathlib import Path

P = Path(__file__).resolve().parents[1]
import matplotlib

matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = P / "Delivery/Figures"
out.mkdir(exist_ok=True, parents=True)


def save(fig, stem):
    for fmt in ("png", "pdf", "svg"):
        fig.savefig(out / (stem + "." + fmt), dpi=600, facecolor="white")
    fig.savefig(P / ("QA/" + stem + ".png"), dpi=145)
    plt.close(fig)


ink = "#1E3847"
muted = "#48636F"
teal = "#12818D"
rust = "#CB5727"
navy = "#234C66"
gray = "#72868D"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#9aabb1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.axisbelow": True,
    }
)
dat = pd.read_csv(P / "analysis_energy/Figure_S1_data.csv")
W = 180 / 25.4
fig, axs = plt.subplots(2, 1, figsize=(W, 4.8))
fig.subplots_adjust(left=0.10, right=0.977, top=0.895, bottom=0.20, hspace=0.58)
for z, (window, ax) in enumerate(zip(["early", "delayed"], axs)):
    o = dat[dat.window.eq(window)].sort_values(
        ["n", "complete72", "event_end"], ascending=[True, False, True]
    )
    a = o[o.n >= 3]
    assert len(o) == 48
    ax.set_title(["(a)  1–24 h after rain", "(b)  25–72 h after rain"][z], loc="left", pad=8)
    ax.text(
        1,
        1.07,
        f"{len(a)} events     {a.n.sum()} matched times     Median {a.n.median():.0f}",
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        fontsize=8.1,
    )
    ax.axvspan(-0.65, 2.5, color="#f0f2f1", zorder=0)
    ax.axvline(3, c=gray, lw=0.9, ls=(0, (3, 2)))
    ax.set_xlim(-0.7, 26)
    ax.set_xticks([0, 3, 5, 8, 11, 14, 17, 20, 23, 25])
    maxn = o.n.value_counts().max()
    ax.set_ylim(0.1, maxn + 1.3)
    ax.set_yticks(np.arange(2, maxn + 1, 2))
    ax.set_ylabel("Events")
    ax.grid(axis="y", color="#e4eaed", lw=0.65)
    for n, g in o.groupby("n"):
        for j, r in enumerate(g.itertuples(), 1):
            mk, c = (
                ("X", rust) if not r.supported else (("o", teal) if r.complete72 else ("s", navy))
            )
            ax.scatter(
                [n],
                [j],
                s=33 if maxn <= 9 else 24,
                marker=mk,
                c=c,
                zorder=3,
                edgecolor="white",
                lw=0.45,
            )
    ax.text(
        3.28,
        maxn + 0.42,
        "Eligibility threshold = 3",
        ha="left",
        va="center",
        color=muted,
        fontsize=7.4,
    )
axs[-1].set_xlabel("Matched daytime observations per event")
fig.legend(
    [
        Line2D([], [], marker=m, markersize=6, c=c, ls="")
        for m, c in [("o", teal), ("s", navy), ("X", rust)]
    ],
    ["Dry through 72 h", "Rain resumed by 72 h", "No daytime follow-up in window"],
    ncol=3,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.014),
    fontsize=7.65,
    handletextpad=0.2,
    columnspacing=1,
)
save(fig, "FigureS1_Observation_counts")
import json

v = pd.DataFrame(
    json.loads((P / "analysis_reuse/figure_S2_exact_data.json").read_text(encoding="utf8"))[
        "data"
    ]
).rename(columns={"ci_low": "lo", "ci_high": "hi"})
v.window = v.window.str.lower()
fig, axs = plt.subplots(1, 2, figsize=(W, 3.55))
fig.subplots_adjust(left=0.127, right=0.97, top=0.841, bottom=0.23, wspace=0.28)
for ix, (target, ax) in enumerate(zip(["H", "LE"], axs)):
    sub = v[v.target == target]
    col = [rust, teal][ix]
    ax.set_title(["(a)  Sensible heat", "(b)  Latent heat"][ix], loc="left", color=col, pad=11)
    ax.set_ylim(-0.6, 6.95)
    ax.set_xlim([(-51, 2), (-2, 52)][ix])
    ax.set_xticks([[-50, -40, -30, -20, -10, 0], [0, 10, 20, 30, 40, 50]][ix])
    ax.axvline(0, c=gray, lw=0.9, ls="--")
    ax.axhspan(-0.5, 2.59, color="#edf4f5", zorder=-1)
    ax.grid(axis="x", color="#d7e0e1", lw=0.5)
    ax.set_yticks([6, 5, 4, 2, 1, 0], ["A", "B", "C", "A", "B", "C"])
    ax.tick_params(axis="y", length=0, pad=5)
    for j, (w, y) in enumerate([("early", 6), ("delayed", 2)]):
        part = sub[sub.window == w]
        for i, m in enumerate(["A", "B", "C"]):
            r = part[part.method == m].iloc[0]
            c = [navy, gray, col][i]
            ax.errorbar(
                [r["mean"]],
                [y - i],
                xerr=[[r["mean"] - r.lo], [r.hi - r["mean"]]],
                fmt=["o", "s", "D"][i],
                ms=4.4,
                mfc=c if i != 1 else "white",
                mec=c,
                ecolor=c,
                elinewidth=1.4,
                capsize=3,
                capthick=1.05,
            )
            edge = [-0.19, 1.19][ix]
            ax.text(
                0.955 if ix == 0 else 0.045,
                y - i,
                f"{r.hi - r.lo:.2f}",
                transform=ax.get_yaxis_transform(),
                ha="right" if ix == 0 else "left",
                va="center",
                color=c,
                fontsize=7.2,
            )
        if ix == 0:
            ax.text(
                -0.195,
                y - 1,
                ["1–24 h", "25–72 h"][j],
                transform=ax.get_yaxis_transform(),
                rotation=90,
                ha="center",
                va="center",
                weight="bold",
                fontsize=8.4,
            )
    ax.text(
        0.955 if ix == 0 else 0.045,
        6.74,
        "Width",
        transform=ax.get_yaxis_transform(),
        ha="right" if ix == 0 else "left",
        va="center",
        color=muted,
        fontsize=7.2,
    )
    ax.set_xlabel("Post-rainfall minus dry (W m⁻²)")
fig.legend(
    [
        Line2D([], [], marker=m, c=c, ms=5, mfc="white" if m == "s" else c)
        for m, c in [("o", navy), ("s", gray), ("D", ink)]
    ],
    ["A   Block bootstrap", "B   Block clustering", "C   Block + reference clustering"],
    frameon=False,
    ncol=3,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.006),
    fontsize=7.65,
    columnspacing=1,
    handlelength=1.6,
    handletextpad=0.4,
)
save(fig, "FigureS2_Interval_widths")
