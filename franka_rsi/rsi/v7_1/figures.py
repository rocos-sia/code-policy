"""Offline figure from the paired counts. Rendering never queries a learner."""

import csv
import numpy as np
from .baseline import read
from .protocol import CHAINS


def plot(path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    table = list(csv.DictReader((path / "stage3_sealed_results.csv").open()))
    effects = read(path / "effects.json")
    fig = plt.figure(figsize=(14, 8), facecolor="#f8fafb")
    axes = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.14, 1]))
    fig.subplots_adjust(left=0.15, right=0.965, bottom=0.225, top=0.765, wspace=0.41)
    ink, teal, red = "#112c42", "#00786e", "#bd4937"
    fig.text(
        0.04,
        0.92,
        "Franka RSI V7.1   /   One sealed simulation study",
        size=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.04,
        0.86,
        "72 configurations   ·   3 perturbation strata per task   ·   12,800 steps per configuration   ·   15 N hard stop",
        size=12,
        color="#46637a",
    )
    ax, bx = axes
    kinds = ["drawer", "cup", "slide", "latch", "all"]
    labels = ["Drawer", "Cup", "Slider", "Latch", "All"]
    arms = ["original", "new", "best", "hand", "U0", *CHAINS]
    names = [
        "Original fixed",
        "Capped fixed",
        "Dev fixed",
        "Hand adaptive",
        "Parent U0",
        "U1  /  chain 1",
        "U1  /  chain 2",
        "U1  /  chain 3",
    ]
    vals = {(r["arm"], r["kind"]): int(r["passed"]) / int(r["n"]) for r in table}
    data = np.array([[vals[a, k] for k in kinds] for a in arms])
    ax.imshow(
        data,
        vmin=0,
        vmax=1,
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list(
            "water", ["#edf3f6", "#9bcec7", "#00675f"]
        ),
    )
    ax.set_xticks(range(5), labels)
    ax.set_yticks(range(8), names)
    ax.set_title("Full-process pass rate", loc="left", weight="bold", pad=15, color=ink)
    for (i, j), v in np.ndenumerate(data):
        ax.text(
            j,
            i,
            f"{100 * v:.1f}",
            ha="center",
            va="center",
            color="white" if v > 0.70 else ink,
            weight="bold" if j == 3 else "normal",
        )
    ax.axhline(4.5, color="white", lw=2)
    ax.axvline(3.5, color="white", lw=2)
    ax.set_xlabel("Percent of configurations passing all gates", labelpad=12, color=ink)
    bx.set_title(
        "U1 minus U0   /   paired difference",
        loc="left",
        weight="bold",
        pad=15,
        color=ink,
    )
    bx.axvline(0, c=ink, lw=1.2)
    limit = 0
    for i, k in enumerate(kinds):
        bx.axhline(i + 0.5, color="#dae4e9", lw=1)
        for j, a in enumerate([*CHAINS, "pooled"]):
            e = next(
                r
                for r in effects
                if r["child"] == a and r["kind"] == k and r["baseline"] == "U0"
            )
            v, l, h = [e[key] * 100 for key in ("effect", "lo", "hi")]
            limit = max(limit, abs(l), abs(h))
            color = (teal if v >= 0 else red) if j == 3 else "#93a8b7"
            bx.plot(
                [l, h],
                [i + (j - 1.5) * 0.18] * 2,
                color=color,
                lw=2.2 if j == 3 else 1.1,
            )
            bx.scatter(
                v,
                i + (j - 1.5) * 0.18,
                s=44 if j == 3 else 16,
                color=color,
                marker="D" if j == 3 else "o",
                zorder=4,
            )
    bound = max(10, 10 * np.ceil(limit / 10))
    bx.set_xlim(-bound - 3, bound + 3)
    bx.set_ylim(4.55, -0.55)
    bx.set_yticks(range(5), labels)
    bx.set_xlabel(
        "Percentage points with 95% bootstrap intervals", labelpad=12, color=ink
    )
    for a in axes:
        a.tick_params(length=0, pad=8, color=ink, labelcolor=ink)
        a.spines[:].set_visible(False)
    fig.text(
        0.04,
        0.105,
        "Each task has 18 paired configurations. Circles show chains 1, 2 and 3 in order. Diamonds show the mean across chains.",
        size=11,
        color=ink,
    )
    fig.text(
        0.04,
        0.058,
        "Bootstrap resamples whole configurations within task and perturbation strata (10,000 draws). The latch is the primary transfer test.",
        size=10,
        color="#46637a",
    )
    fig.savefig(path / "effects.png", dpi=170)
    plt.close(fig)
