"""Paired effects and absolute performance computed from the frozen CSV."""

import csv
import numpy as np
from .protocol import KINDS, CHAINS


def plot(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    with (path / "effects.csv").open() as f:
        estimates = {
            (r["scope"], r["baseline"], r["metric"]): [
                float(r[k]) for k in ["estimate", "low", "high"]
            ]
            for r in csv.DictReader(f)
            if r["arm"] == "pooled"
        }
    with (path / "stage3_sealed_results.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = plt.figure(figsize=(14, 8.2), facecolor="#f6f8fa")
    ink = "#132940"
    colors = ["#124f78", "#d06f36", "#168575"]
    fig.text(
        0.045,
        0.935,
        "Franka RSI    /    V7.2",
        fontsize=12,
        fontweight="bold",
        color=colors[0],
    )
    fig.text(
        0.045,
        0.876,
        "Strict completion and physical cost on unseen configurations",
        fontsize=21,
        fontweight="bold",
        color=ink,
    )
    fig.text(
        0.045,
        0.835,
        "96 paired configurations     •     24 per task     •     5 equally weighted descendants     •     10,000 stratified draws",
        fontsize=12,
        color=ink,
    )
    axes = [
        fig.add_axes([left, 0.185, 0.34, 0.555], facecolor="white")
        for left in [0.142, 0.61]
    ]
    labels = ["All tasks", "Drawer", "Cup", "Latch", "Cam detent"]
    for ax, metric, unit, title in zip(
        axes,
        ["strict", "steps"],
        [100, 1],
        ["Strict pass gain  (pp)", "Physical steps saved per case"],
    ):
        ax.axvline(0, color="#6b7986", lw=1.2, ls="--")
        ax.set_title(title, loc="left", pad=18, fontweight="bold", color=ink)
        for i, a in enumerate(["U0", "hand", "fixed"]):
            v = np.array([estimates[k, a, metric] for k in ["all"] + KINDS]) * unit
            ax.errorbar(
                v[:, 0],
                np.arange(5) + (i - 1) * 0.22,
                xerr=np.maximum(0, np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])),
                fmt=["o", "s", "^"][i],
                color=colors[i],
                ms=6,
                lw=2,
                capsize=3,
                label=["U1 vs U0", "U1 vs hand-adaptive", "U1 vs Dev fixed"][i],
            )
        ax.set_yticks(range(5), labels)
        ax.set_ylim(4.5, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.grid(axis="x", color="#dde5ea", lw=0.6)
        ax.tick_params(length=0, pad=9, labelcolor=ink)
        ax.margins(x=0.12)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].legend(
        bbox_to_anchor=(-0.01, -0.11),
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=11,
    )
    rates = []
    for a in ["U0", "pooled"]:
        vals = [
            int(r["strict"])
            for r in rows
            if r["arm"] in (CHAINS if a == "pooled" else [a])
        ]
        rates.append(np.mean(vals) * 100)
    fig.text(
        0.60,
        0.086,
        f"Strict pass      U0  {rates[0]:.2f}%       U1  {rates[1]:.2f}%",
        fontsize=13,
        color=ink,
        fontweight="bold",
    )
    fig.text(
        0.045,
        0.033,
        "Intervals are pointwise 95% bootstrap percentiles, conditional on these chains. Positive values favour U1. Costs include all three external episodes.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(path / "effects.png", dpi=150)
    plt.close(fig)
