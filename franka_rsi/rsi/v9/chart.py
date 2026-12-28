"""Render the V9 evidence figure from the recounted CSVs. Run python -I chart.py [run]."""

import csv
from pathlib import Path
import sys

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


INK, MUTED, GRID = "#122F41", "#465F70", "#D7E1E6"
TEAL, BLUE, RUST = "#006A63", "#345B9D", "#B84D19"
HEAT = LinearSegmentedColormap.from_list(
    "rates", ["#EDF5F5", "#A6DDD2", "#3DA696", "#006A63", "#003C46"]
)
BLIND = "matched_blind_order"
NAIVE = "naive_continual"
NAMES = {
    "U1": "U₁",
    "U0": "U₀",
    BLIND: "Matched blind order",
    "hand_continual_composer": "Hand composer",
    NAIVE: "Naive continual",
    "flat_no_library": "Flat, no library",
    "fixed_order_baseline": "Fixed order",
}


def read(root, table):
    with (root / table).open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["chain"] in ("0", "mean")]


def axes(fig, box):
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelcolor=MUTED, labelsize=10.5)
    return ax


def heading(fig, x, y, tag, title):
    fig.text(x, y, tag, color=TEAL, weight="bold", size=15)
    fig.text(x + 0.027, y, title, color=INK, weight="bold", size=15)


def heatmap(fig, box, data, columns, labels, title, above=False):
    ax = axes(fig, box)
    array = np.asarray(data, dtype=float)
    ax.imshow(array, aspect="auto", cmap=HEAT, vmin=0, vmax=1)
    ax.set_xticks(range(len(columns)), columns)
    if above:
        ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    for y, x in np.ndindex(array.shape):
        value = array[y, x]
        label = (
            f"{value:.0%}"
            if np.isclose(value * 100, round(value * 100))
            else f"{value:.1%}"
        )
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            size=10,
            color="white" if value >= 0.60 else INK,
        )
    for axis, size in zip((ax.axhline, ax.axvline), array.shape):
        for pos in range(1, size):
            axis(pos - 0.5, lw=1.2, color="white")
    ax.set_title(title, size=12, color=INK, weight="bold", pad=11)


def retention(fig, rows):
    heading(fig, 0.035, 0.897, "A", "Pass rates across checkpoints")
    fig.text(
        0.035,
        0.875,
        "K0 is the cold start. Each subsequent row follows one more task.",
        color=MUTED,
        size=11,
    )
    tasks = ["T1", "T2", "T3", "T4"]
    stages = [f"K{i}" for i in range(5)]
    lookup = {(r["method"], r["checkpoint"]): r for r in rows}
    methods = NAIVE, "U0", "U1"
    matrices = {}
    for i, method in enumerate(methods):
        matrices[method] = np.array(
            [[lookup[method, stage][t] for t in tasks] for stage in stages], dtype=float
        )
        heatmap(
            fig,
            [0.065 + 0.17 * i, 0.713, 0.143, 0.12],
            matrices[method],
            tasks,
            stages,
            NAMES[method],
        )

    heading(fig, 0.59, 0.897, "B", "Forgetting after acquisition")
    fig.text(
        0.59,
        0.875,
        "Pass rate at acquisition minus later pass rate, in points.",
        color=MUTED,
        size=11,
    )
    drops = {
        (m, j): 100 * (a[j + 1, j] - a[j + 1 :, j])
        for m, a in matrices.items()
        for j in range(3)
    }
    lo = min(-5, min(d.min() for d in drops.values()))
    hi = max(5, max(d.max() for d in drops.values()))
    margin = (hi - lo) * 0.07
    # Nested markers keep coincident observations visible.
    for j in range(3):
        ax = axes(fig, [0.63 + 0.119 * j, 0.713, 0.098, 0.12])
        ax.set_title(tasks[j], size=12, color=INK, weight="bold", pad=11)
        ax.set_ylim(lo - margin, hi + margin)
        ax.set_xticks(range(j + 1, 5), stages[j + 1 :])
        ax.margins(x=0.085)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=GRID, lw=0.9)
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.tick_params(labelleft=(j == 0))
        for m, color, marker, size, line in zip(
            methods, (RUST, BLUE, TEAL), ("o", "s", "D"), (10, 6, 4), ("-", "--", ":")
        ):
            ax.plot(
                range(j + 1, 5),
                drops[m, j],
                line,
                color=color,
                lw=1.8,
                label=NAMES[m],
                marker=marker,
                ms=size,
                mec="white",
                mew=0.6,
                clip_on=False,
            )
        if j == 1:
            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.35),
                ncol=3,
                frameon=False,
                fontsize=10,
                labelcolor=INK,
                columnspacing=1.3,
                handlelength=2,
            )


def composition(fig, rows):
    heading(fig, 0.035, 0.649, "C", "Composition and discovery")
    fig.text(
        0.335,
        0.65,
        "Each cell shows the share of configurations meeting the criterion.",
        color=MUTED,
        size=11,
    )
    lookup = {(r["method"], r["scope"]): r for r in rows}
    for i, (metric, title) in enumerate(
        (
            ("strict", "Strict pass"),
            ("order_correct", "Correct order"),
            ("distractor_skip", "Distractor skipped"),
        )
    ):
        data = [[lookup[m, t][metric] for t in ("T5", "T6", "combo")] for m in NAMES]
        heatmap(
            fig,
            [0.18 + 0.267 * i, 0.48, 0.25, 0.113],
            data,
            ["T5", "T6", "Both"],
            list(NAMES.values()) if i == 0 else (),
            title,
            above=True,
        )


def forest(fig, rows):
    heading(fig, 0.035, 0.443, "D", "Paired effects of U₁")
    fig.text(
        0.274,
        0.444,
        "Positive estimates favor U₁. The step count includes failed runs and early stops.",
        color=MUTED,
        size=11,
    )
    effects = {(r["scope"], r["baseline"], r["metric"]): r for r in rows}
    headings, points = {}, {}
    for scope, title in (
        ("all", "All configurations"),
        ("stream", "Continual stream"),
        ("combo", "Composition"),
        ("T5", "T5"),
        ("T6", "T6"),
    ):
        at = len(headings) + len(points)
        n = effects[scope, "U0", "strict"]["configs"]
        headings[at] = f"{title}    /    {n}"
        for i, baseline in enumerate(
            list(NAMES)[1 : 3 if scope in ("T5", "T6") else None]
        ):
            points[at + i + 1] = scope, baseline

    for x, metric, title, color, scale, fmt in (
        (0.217, "strict", "Strict pass gain (pp)", TEAL, 100, "+.2f"),
        (0.608, "steps", "Physical steps saved", BLUE, 1, "+,.1f"),
    ):
        ax = axes(fig, [x, 0.078, 0.173, 0.316])
        ax.set_yticks([])
        ax.set_ylim(len(headings) + len(points) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, color=MUTED, lw=1.1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
        ax.margins(x=0.06)
        fig.text(x, 0.405, title, size=12, weight="bold", color=color)
        fig.text(x + 0.184, 0.405, "Estimate  [95% CI]", size=11, color=MUTED)
        transform = ax.get_yaxis_transform()
        for y, heading_text in headings.items():
            ax.axhspan(y - 0.48, y + 0.48, color="#EAF1F4", zorder=3)
            if metric == "strict":
                ax.text(
                    -1.05,
                    y,
                    heading_text,
                    va="center",
                    transform=transform,
                    size=10.4,
                    weight="bold",
                    color=INK,
                )
        for y, (scope, baseline) in points.items():
            effect = effects[scope, baseline, metric]
            values = [scale * float(effect[k]) for k in ("estimate", "low", "high")]
            point, low, high = values
            parent = baseline == "U0"
            if metric == "strict":
                ax.text(
                    -0.98,
                    y,
                    NAMES[baseline],
                    transform=transform,
                    va="center",
                    weight="bold" if parent else "normal",
                    size=10.3,
                    color=INK,
                )
            ax.hlines(y, low, high, color=color, lw=1.75)
            ax.plot(point, y, marker="D" if parent else "o", color=color, ms=5.2)
            labels = [format(v, fmt) if abs(v) > 1e-8 else "0" for v in values]
            text = "{}  [{}, {}]".format(*labels).replace("-", "−")
            ax.text(
                1.063,
                y,
                text,
                transform=transform,
                va="center",
                color=INK,
                weight="bold" if parent else "normal",
                size=9.6,
            )


def draw(root: Path):
    root = Path(root)
    fig = Figure(figsize=(16, 15.6), facecolor="white")
    fig.text(
        0.035,
        0.953,
        "Continual learning and composition",
        size=24,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.965,
        0.956,
        "FRANKA RSI    /    V9    /    SEALED",
        color=MUTED,
        size=12,
        weight="bold",
        ha="right",
    )
    fig.text(
        0.035,
        0.929,
        "80 paired configurations     •     40 continual streams     •     20 interlock chains (T5)     •     20 vaults (T6)",
        color=MUTED,
        size=12,
    )
    retention(fig, read(root, "retention_matrix.csv"))
    composition(fig, read(root, "composition_discovery_matrix.csv"))
    forest(fig, read(root, "effects.csv"))
    fig.text(
        0.035,
        0.031,
        "Pointwise 95% intervals use 10,000 paired bootstrap draws within task and perturbation. "
        "U₁ and matched blind order average five frozen chains per configuration.",
        color=MUTED,
        size=10.8,
    )
    fig.savefig(root / "effects.png", dpi=180)


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
