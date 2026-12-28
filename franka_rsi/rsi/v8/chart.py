"""Render the V8 results from the same tables checked by the offline recount."""

import csv

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np

from .recount import BASELINES, ROUTES


def render(root):
    def read(name):
        with (root / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    summary = {r["method"]: r for r in read("summary.csv") if r["scope"] == "all"}
    selection = {
        (r["method"], r["scope"]): r for r in read("method_selection_matrix.csv")
    }
    strict = {
        r["scope"]: r
        for r in read("effects.csv")
        if r["metric"] == "strict" and r["baseline"] == "U0" and r["method"] == "pooled"
    }

    ink, faint, grid = "#142e42", "#4b6071", "#dae4eb"
    blue, teal, gold = "#37678d", "#007766", "#bd5718"
    fig = Figure(figsize=(15, 9), facecolor="white")
    fig.text(
        0.04,
        0.938,
        "Franka RSI    /    V8      •      Sealed evaluation",
        color=ink,
        weight="bold",
        size=22,
    )
    fig.text(
        0.04,
        0.897,
        "80 paired configurations   /   4 tasks   /   2 perturbations   /   U₁ averages five chains within each configuration",
        color=faint,
        size=12,
    )
    methods = ("pooled", *BASELINES)
    labels = [
        "U₁",
        "U₀",
        "Parametric",
        "BC",
        "DAgger",
        "ES-RL",
        "Hand adaptive",
        "Fixed prior",
    ]
    y = np.arange(len(methods))

    def panel(bounds, title, ticks):
        ax = fig.add_axes(bounds)
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=14, size=13)
        ax.set_yticks(np.arange(len(ticks)), ticks)
        ax.set_ylim(len(ticks) - 0.5, -0.5)
        ax.tick_params(length=0, pad=8, labelcolor=faint, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid, lw=0.7)
        ax.spines[:].set_visible(False)
        return ax

    ax = panel([0.135, 0.515, 0.305, 0.292], "Strict pass rate", labels)
    rates = [float(summary[m]["strict"]) for m in methods]
    bars = ax.barh(y, rates, height=0.59, color=[teal] + [blue] * (len(methods) - 1))
    ax.bar_label(
        bars, labels=[f"{r:.1%}" for r in rates], color=ink, size=10, padding=5
    )
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0, 1.19)

    ax = panel([0.592, 0.515, 0.356, 0.292], "Mean steps per configuration", labels)
    total = np.array([float(summary[m]["steps"]) for m in methods])
    teacher = np.array([float(summary[m]["teacher_steps"]) for m in methods])
    ax.barh(y, teacher, height=0.59, color=gold, label="Teacher")
    bars = ax.barh(
        y, total - teacher, height=0.59, left=teacher, color=blue, label="Other"
    )
    ax.bar_label(
        bars, labels=[f"{v:,.0f}" for v in total], color=ink, size=10, padding=5
    )
    ax.set_xlim(0, max(total) * 1.19)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(1.055, 1.171),
        fontsize=10,
        handlelength=1.0,
        columnspacing=1.0,
        labelcolor=ink,
    )

    names = ["Drawer", "Latch", "Slot", "Ratchet"]
    tasks = ["drawer_v8", "latch_v8", "nonlinear_slot", "ratchet_peg"]
    ax = panel(
        [0.135, 0.117, 0.305, 0.264],
        "Method selection by task",
        [f"{name}   {arm}" for name in names for arm in ("U₀", "U₁")],
    )
    fractions = np.array(
        [
            [float(selection[arm, t][r]) for r in ROUTES]
            for t in tasks
            for arm in ("U0", "pooled")
        ]
    )
    ax.grid(False)
    ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ROUTES)), ["Parametric", "BC", "DAgger", "ES-RL", "Fixed"])
    for i, j in np.ndindex(fractions.shape):
        value = fractions[i, j]
        ax.text(
            j,
            i,
            f"{value:.1%}",
            ha="center",
            va="center",
            size=9.5,
            color="white" if value > 0.62 else ink,
        )
    for i in (1.5, 3.5, 5.5):
        ax.axhline(i, color="white", lw=2)

    ax = panel(
        [0.592, 0.117, 0.356, 0.264],
        "Strict pass gain    U₁ − U₀    (percentage points)",
        [
            "All   ·   80",
            "Parametric   ·   40",
            "Nonlinear   ·   40",
            "Unseen D   ·   20",
        ],
    )
    ax.axvline(0, color=faint, lw=1, ls="--")
    for i, scope in enumerate(("all", "parametric", "nonlinear", "unseen_D")):
        point, lo, hi = [
            100 * float(strict[scope][k]) for k in ("estimate", "low", "high")
        ]
        color = teal if i == 0 else blue
        ax.hlines(i, lo, hi, color=color, lw=2)
        ax.plot(point, i, marker="o", color=color, ms=7)
        ax.annotate(
            f"{point:+.1f}",
            (point, i),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            size=10,
            color=ink,
        )
    ax.margins(x=0.12)
    fig.text(
        0.04,
        0.03,
        "Steps include teacher interactions. Intervals are pointwise 95% percentiles from 10,000 paired draws stratified by task and perturbation.",
        color=faint,
        size=11,
    )
    fig.savefig(root / "effects.png", dpi=180)
