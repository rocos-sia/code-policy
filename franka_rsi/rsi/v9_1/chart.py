"""Render the recounted V9.1 study. Run python -I chart.py [run directory]."""

from collections import defaultdict
from dataclasses import dataclass
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np


INK, MUTED, GRID = "#122F41", "#465F70", "#D7E1E6"
TEAL, BLUE, RUST = "#006A63", "#345B9D", "#B84D19"
LIMIT, HISTORY = "#A82643", "#755D9E"
RATES = LinearSegmentedColormap.from_list(
    "rates", ["#EDF5F5", "#A6DDD2", "#3DA696", "#006A63", "#003C46"]
)
STOPS = LinearSegmentedColormap.from_list("stops", ["#FFF7F2", "#D9835B", "#8A3217"])
LEGACY = "v9_legacy_no_guard"
BLIND = "matched_blind_order"
NAIVE = "naive_continual"
NAMES = {
    "U1": "U₁",
    LEGACY: "Legacy, no guard",
    "U0": "U₀",
    BLIND: "Matched blind order",
    "hand_continual_composer": "Hand composer",
    NAIVE: "Naive continual",
    "flat_no_library": "Flat, no library",
    "fixed_order_baseline": "Fixed order",
}
COMBO = ("T5", "T6", "T7")
FORCE_ARMS = ((LEGACY, RUST), ("U1", TEAL))
V9_MAX = 16.375


def read(root, filename):
    with (root / filename).open(encoding="utf-8", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["chain"] in ("0", "mean")]


def axes(fig, box):
    ax = fig.add_axes(box)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelcolor=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    return ax


def header(fig, title, detail):
    fig.text(0.035, 0.95, title, size=24, weight="bold", color=INK)
    fig.text(
        0.965,
        0.953,
        "FRANKA RSI    /    V9.1    /    SEALED",
        color=MUTED,
        size=12,
        weight="bold",
        ha="right",
    )
    fig.text(0.035, 0.925, detail, color=MUTED, size=12)


def heading(fig, x, y, tag, title):
    fig.text(x, y, tag, color=TEAL, weight="bold", size=15)
    fig.text(x + 0.026, y, title, color=INK, weight="bold", size=15)


def heatmap(fig, box, data, columns, labels, title, *, above=False, stops=False):
    ax = axes(fig, box)
    values = np.asarray(data, dtype=float)
    ax.imshow(values, aspect="auto", cmap=STOPS if stops else RATES, vmin=0, vmax=1)
    ax.set_xticks(range(len(columns)), columns)
    if above:
        ax.xaxis.tick_top()
    ax.set_yticks(range(len(labels)), labels)
    for y, x in np.ndindex(values.shape):
        rate = values[y, x]
        label = (
            f"{rate:.0%}"
            if np.isclose(rate * 100, round(rate * 100))
            else f"{rate:.1%}"
        )
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            size=10,
            color="white" if rate >= 0.63 else INK,
        )
    for draw, count in zip((ax.axhline, ax.axvline), values.shape):
        for pos in range(1, count):
            draw(pos - 0.5, lw=1.2, color="white")
    ax.set_title(title, size=12, color=INK, weight="bold", pad=10)


def retention(fig, rows):
    heading(fig, 0.035, 0.89, "A", "Continual task pass rates")
    fig.text(
        0.035,
        0.87,
        "K0 is the cold start. Each subsequent row follows one more task.",
        color=MUTED,
        size=11,
    )
    tasks = ("T1", "T2", "T3", "T4")
    stages = [f"K{i}" for i in range(5)]
    lookup = {(r["method"], r["checkpoint"]): r for r in rows}
    matrices = {}
    for i, method in enumerate((NAIVE, "U0", "U1")):
        matrices[method] = np.array(
            [[lookup[method, stage][t] for t in tasks] for stage in stages], dtype=float
        )
        heatmap(
            fig,
            [0.062 + 0.17 * i, 0.72, 0.14, 0.11],
            matrices[method],
            tasks,
            stages,
            NAMES[method],
        )

    heading(fig, 0.59, 0.89, "B", "Forgetting after acquisition")
    fig.text(
        0.59,
        0.87,
        "Pass rate at acquisition minus later pass rate (pp).",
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
    margin = (hi - lo) * 0.08
    for j in range(3):
        ax = axes(fig, [0.63 + 0.119 * j, 0.72, 0.098, 0.11])
        ax.set_title(tasks[j], size=12, color=INK, weight="bold", pad=10)
        ax.set_ylim(lo - margin, hi + margin)
        ax.set_xticks(range(j + 1, 5), stages[j + 1 :])
        ax.margins(x=0.085)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=GRID, lw=0.9)
        ax.axhline(0, color=MUTED, lw=0.9)
        ax.tick_params(labelleft=j == 0)
        for m, color, marker, size, line in (
            (NAIVE, RUST, "o", 10, "-"),
            ("U0", BLUE, "s", 6, "--"),
            ("U1", TEAL, "D", 4, ":"),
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
    heading(fig, 0.035, 0.668, "C", "Composition and discovery")
    fig.text(
        0.329,
        0.669,
        "Pooled rates cover all 60 compositions. A lower recontact stop rate is better.",
        color=MUTED,
        size=11,
    )
    lookup = {(r["method"], r["scope"]): r for r in rows}
    for i, (metric, title) in enumerate(
        (
            ("strict", "Strict pass"),
            ("order_correct", "Correct order"),
            ("distractor_skip", "Distractor skipped"),
            ("recontact_hard", "Recontact force stop"),
        )
    ):
        data = [[lookup[m, t][metric] for t in (*COMBO, "combo")] for m in NAMES]
        heatmap(
            fig,
            [0.178 + 0.2 * i, 0.491, 0.187, 0.12],
            data,
            [*COMBO, "Pool"],
            list(NAMES.values()) if i == 0 else (),
            title,
            above=True,
            stops=metric == "recontact_hard",
        )


def forest(fig, rows):
    heading(fig, 0.035, 0.455, "D", "Paired effects of U₁")
    fig.text(
        0.26,
        0.456,
        "Positive values favor U₁. Physical steps include failed runs and early stops.",
        color=MUTED,
        size=11,
    )
    effects = {(r["scope"], r["baseline"], r["metric"]): r for r in rows}
    headings, points = {}, {}
    controls = list(NAMES)[1:]
    for scope, title, methods in (
        ("all", "All tasks", controls),
        ("stream", "Continual", controls[1:]),
        ("combo", "Composition", controls),
        ("T5", "T5", controls[:3]),
        ("T6", "T6", controls[:3]),
        ("T7", "T7", controls[:3]),
        ("T6+T7", "T6 + T7", controls[:1]),
    ):
        at = len(headings) + len(points)
        n = effects[scope, methods[0], "strict"]["configs"]
        headings[at] = f"{title}    /    {n}"
        for i, method in enumerate(methods):
            points[at + i + 1] = scope, method

    for x, metric, title, color, scale, fmt in (
        (0.214, "strict", "Strict pass gain (pp)", TEAL, 100, "+.2f"),
        (0.61, "steps", "Physical steps saved", BLUE, 1, "+,.1f"),
    ):
        ax = axes(fig, [x, 0.073, 0.17, 0.34])
        ax.set_yticks([])
        ax.set_ylim(len(headings) + len(points) - 0.5, -0.5)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.axvline(0, color=MUTED, lw=1.0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
        ax.margins(x=0.06)
        fig.text(x, 0.425, title, size=12, weight="bold", color=color)
        fig.text(x + 0.181, 0.425, "Estimate  [95% CI]", size=11, color=MUTED)
        transform = ax.get_yaxis_transform()
        for y, heading_text in headings.items():
            ax.axhspan(y - 0.45, y + 0.45, color="#EAF1F4", zorder=3)
            if metric == "strict":
                ax.text(
                    -1.05,
                    y,
                    heading_text,
                    va="center",
                    transform=transform,
                    size=10.2,
                    weight="bold",
                    color=INK,
                )
        for y, (scope, baseline) in points.items():
            effect = effects[scope, baseline, metric]
            values = [scale * float(effect[k]) for k in ("estimate", "low", "high")]
            point, low, high = values
            emphasis = baseline == LEGACY
            if metric == "strict":
                ax.text(
                    -0.98,
                    y,
                    NAMES[baseline],
                    transform=transform,
                    va="center",
                    weight="bold" if emphasis else "normal",
                    size=10,
                    color=INK,
                )
            ax.hlines(y, low, high, color=color, lw=1.75)
            ax.plot(point, y, marker="D" if emphasis else "o", color=color, ms=5)
            labels = [format(v, fmt) if abs(v) > 1e-8 else "0" for v in values]
            text = "{}  [{}, {}]".format(*labels).replace("-", "−")
            ax.text(
                1.063,
                y,
                text,
                transform=transform,
                va="center",
                color=INK,
                weight="bold" if emphasis else "normal",
                size=9.4,
            )


def effects_figure(root):
    fig = Figure(figsize=(16, 18), facecolor="white")
    header(
        fig,
        "Continual learning and composition",
        "80 paired configurations    •    20 streams    •    20 interlocks (T5)    •    20 vaults (T6)    •    20 double-crest vaults (T7)",
    )
    retention(fig, read(root, "retention_matrix.csv"))
    composition(fig, read(root, "stage3_sealed_results.csv"))
    forest(fig, read(root, "effects.csv"))
    fig.text(
        0.035,
        0.031,
        "Pointwise 95% intervals use 10,000 paired bootstrap draws within task and perturbation. "
        "U₁, legacy and matched blind order average five frozen chains per configuration.",
        color=MUTED,
        size=10.5,
    )
    return fig


@dataclass
class Trace:
    total: np.ndarray
    travel: np.ndarray
    renewal: int | None


def trace(root, row):
    path = (root / row["trace"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("trace outside run")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["trace_sha256"]:
        raise ValueError("trace digest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        total, travel = data["totals"], data["travel"]
        force, tip, contacts = data["force"], data["tip_force"], data["contacts"]

    # Use the force-stop diagnostic's window test, restricted to the target
    # (id 0) and applied to every command, including successful trajectories.
    touches = np.flatnonzero((contacts == 0) & (tip >= 0.25))
    candidates = []
    if touches.size:
        for k in np.flatnonzero((force[:-1] < 0.25) & (force[1:] >= 0.25)):
            start = 10 * k
            if start <= touches[0]:
                continue
            window = slice(start, start + 10)
            if contacts[start + tip[window].argmax()] == 0:
                candidates.append(start + total[window].argmax())
    peak = max(candidates, key=total.__getitem__, default=None)
    return Trace(total, travel, peak)


def pairs(root):
    result = defaultdict(lambda: defaultdict(dict))
    with (root / "decisions.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["stage"] != "sealed" or row["task"] not in COMBO:
                continue
            method = row["method"]
            if method not in ("U1", LEGACY):
                continue
            key = row["perturbation"], row["config"], row["chain"]
            arms = result[row["task"]][key]
            if method in arms:
                raise ValueError("duplicate force trace")
            arms[method] = trace(root, row)
    for task in COMBO:
        for perturbation in ("nominal", "drift"):
            seeds = {c for p, c, _ in result[task] if p == perturbation}
            if (
                len(seeds) != 10
                or any(
                    set(result[task][perturbation, c, i]) != {LEGACY, "U1"}
                    for c in seeds
                    for i in range(1, 6)
                )
                or len(result[task]) != 100
            ):
                raise ValueError("incomplete force pairing")
    return result


def force_axis(fig, box, upper, left):
    ax = axes(fig, box)
    ax.set_ylim(-0.55, upper)
    ax.set_yticks(np.arange(0, upper, 5))
    ax.tick_params(labelleft=left)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.axhline(15, color=LIMIT, ls="--", lw=1.15, zorder=1)
    ax.axhline(V9_MAX, color=HISTORY, ls=":", lw=1.45, zorder=1)
    if left:
        ax.set_ylabel("Total force (N)", color=MUTED, fontsize=11, labelpad=7)
    return ax


def peak_panel(fig, trials, upper):
    heading(fig, 0.035, 0.845, "A", "Peak force by configuration")
    fig.text(
        0.335,
        0.846,
        "Dots show five-chain means. Whiskers span the five peaks. Seeds increase within each group.",
        color=MUTED,
        size=11,
    )
    for j, task in enumerate(COMBO):
        ax = force_axis(fig, [0.082 + j * 0.302, 0.635, 0.277, 0.154], upper, j == 0)
        ax.set_title(task, color=INK, size=13, weight="bold", pad=23)
        ax.set_xlim(0.35, 20.65)
        ax.axvline(10.5, color=GRID, lw=1.1)
        ax.set_xticks([5.5, 15.5], ["Nominal  ·  10 seeds", "Drift  ·  10 seeds"])
        keys = sorted(trials[task], key=lambda k: (k[0] == "drift", k[1], k[2]))
        for i, (method, color) in enumerate(FORCE_ARMS):
            peaks = np.array(
                [trials[task][k][method].total.max() for k in keys]
            ).reshape(20, 5)
            x = np.arange(1, 21) + (i - 0.5) * 0.36
            ax.vlines(x, peaks.min(axis=1), peaks.max(axis=1), lw=1.4, color=color)
            ax.scatter(
                x,
                peaks.mean(axis=1),
                s=21,
                color=color,
                edgecolors="white",
                linewidths=0.45,
                zorder=3,
            )
            ax.text(
                0.24 + i * 0.52,
                1.045,
                f"{peaks.max():.3f} N max  ·  {(peaks >= 15).sum()}/100 stops",
                color=color,
                size=9.8,
                ha="center",
                transform=ax.transAxes,
            )


def envelopes(fig, trials, upper):
    heading(fig, 0.035, 0.564, "B", "Target recontact")
    fig.text(
        0.243,
        0.565,
        "Only pairs with target recontact in both arms enter. Each curve covers the 50 ms before peak force and the peak itself.",
        color=MUTED,
        size=11,
    )
    fig.text(
        0.035,
        0.54,
        "Median (line), 10th–90th percentiles (dark band) and full range (light band) across paired runs. Time zero is each run’s strongest target recontact.",
        color=MUTED,
        size=11,
    )
    time = np.arange(-10, 1) * 5
    for j, task in enumerate(("T6", "T7")):
        matched = [
            arms
            for arms in trials[task].values()
            if all(t.renewal is not None for t in arms.values())
        ]
        for i, (method, color) in enumerate(FORCE_ARMS):
            ax = force_axis(
                fig,
                [0.082 + j * 0.457 + i * 0.222, 0.347, 0.202, 0.13],
                upper,
                i == j == 0,
            )
            ax.set_title(
                f"{task}    /    {NAMES[method]}    /    {len(matched)} pairs",
                size=11,
                weight="bold",
                color=color,
                pad=22,
            )
            ax.set_xticks(time[::2])
            ax.set_xlim(-50.5, 1)
            if not matched:
                ax.text(
                    0.5,
                    0.5,
                    "No paired recontacts",
                    ha="center",
                    va="center",
                    color=MUTED,
                    transform=ax.transAxes,
                )
                continue
            samples = np.array(
                [
                    t.total[t.renewal - 10 : t.renewal + 1]
                    for t in (a[method] for a in matched)
                ]
            )
            lo, p10, median, p90, hi = np.percentile(
                samples, [0, 10, 50, 90, 100], axis=0
            )
            ax.fill_between(time, lo, hi, color=color, alpha=0.13, lw=0)
            ax.fill_between(time, p10, p90, color=color, alpha=0.25, lw=0)
            ax.plot(time, hi, color=color, lw=0.85, alpha=0.7)
            ax.plot(time, median, color=color, lw=1.9, marker="o", ms=3.2)
            ax.scatter(0, hi[-1], s=17, color=color, zorder=3)
            ax.text(
                0.5,
                1.048,
                f"Peak   {hi[-1]:.3f} N",
                ha="center",
                color=color,
                transform=ax.transAxes,
                size=10,
            )
    fig.text(
        0.521,
        0.308,
        "Time before the recontact peak (ms)",
        ha="center",
        size=11,
        color=MUTED,
    )


def example(fig, task, upper):
    heading(fig, 0.035, 0.259, "C", "T7 paired trajectories")
    eligible = [k for k, arms in task.items() if arms[LEGACY].renewal is not None]
    if eligible:
        key = max(
            sorted(eligible),
            key=lambda k: task[k][LEGACY].total[task[k][LEGACY].renewal],
        )
        selection = "largest legacy target recontact"
    else:
        key = max(sorted(task), key=lambda k: task[k][LEGACY].total.max())
        selection = "largest legacy peak (no legacy target recontacts)"
    perturbation, config, chain = key
    fig.text(
        0.291,
        0.26,
        f"Selected for the {selection}    /    {perturbation}    /    seed {config}    /    chain {chain}",
        color=MUTED,
        size=11,
    )
    end = max(len(t.total) for t in task[key].values()) / 200
    for i, (method, color) in enumerate(FORCE_ARMS):
        t = task[key][method]
        ax = force_axis(fig, [0.082 + i * 0.457, 0.093, 0.425, 0.116], upper, i == 0)
        ax.plot(np.arange(1, len(t.total) + 1) / 200, t.total, color=color, lw=0.95)
        ax.set_xlim(0, end * 1.015)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
        ax.set_xlabel("Elapsed time (s)", fontsize=11, color=MUTED, labelpad=6)
        desc = "no target recontact"
        if t.renewal is not None:
            idx = t.renewal
            ax.scatter(
                (idx + 1) / 200,
                t.total[idx],
                marker="D",
                s=35,
                color=color,
                edgecolors="white",
                lw=0.7,
                zorder=4,
            )
            desc = f"◆  recontact {t.total[idx]:.3f} N at {1000 * t.travel[idx]:.1f} mm"
        ax.set_title(
            f"{NAMES[method]}    /    max {t.total.max():.3f} N    /    {desc}",
            size=11,
            weight="bold",
            color=color,
            pad=11,
        )


def force_figure(root):
    trials = pairs(root)
    maximum = max(
        t.total.max()
        for group in trials.values()
        for arms in group.values()
        for t in arms.values()
    )
    upper = max(18.3, maximum * 1.08)
    fig = Figure(figsize=(16, 13.5), facecolor="white")
    header(
        fig,
        "Contact forces in the sealed compositions",
        "60 configurations    ×    5 matched chains per method    •    200 Hz force samples    •    50 ms control windows",
    )
    handles = [
        Line2D([], [], color=color, lw=2, marker="o", ms=5, label=NAMES[method])
        for method, color in FORCE_ARMS
    ] + [
        Line2D([], [], color=LIMIT, ls="--", lw=1.3, label="15 N hard stop"),
        Line2D(
            [],
            [],
            color=HISTORY,
            ls=":",
            lw=1.6,
            label="16.375 N historical V9 maximum (different seeds, unpaired)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.028, 0.892),
        ncol=4,
        frameon=False,
        fontsize=11,
        labelcolor=INK,
        columnspacing=2.8,
    )
    peak_panel(fig, trials, upper)
    envelopes(fig, trials, upper)
    example(fig, trials["T7"], upper)
    fig.text(
        0.035,
        0.019,
        "A target recontact window starts below 0.25 N and ends at or above 0.25 N at the tip. "
        "Peak tip force must be on the target, with prior target contact ≥ 0.25 N.",
        color=MUTED,
        size=10.5,
    )
    return fig


def make(root):
    root = Path(root).resolve()
    effects_figure(root).savefig(root / "effects.png", dpi=180)
    force_figure(root).savefig(root / "recontact_forces.png", dpi=180)


if __name__ == "__main__":
    make(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
