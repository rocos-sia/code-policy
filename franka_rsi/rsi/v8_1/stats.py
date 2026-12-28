"""Paired, configuration-level inference conditional on the five frozen chains."""

from collections import defaultdict
from pathlib import Path

import numpy as np


BOOTSTRAP_SEED = 810401
DRAWS = 10_000
SCOPES = {"all": "ABCD", "CD": "CD", "D": "D", "A": "A", "B": "B", "C": "C"}
BASELINES = (
    "always_parametric",
    "unshielded_es_rl",
    "always_safe_rl",
    "no_switch_adaptive",
    "hand_adaptive_router",
    "U0",
    "oracle_bc_ref",
)
CHAINS = tuple(f"chain-{i}" for i in range(1, 6))
HOLDS = tuple(f"hold-{i}" for i in range(1, 6))
METHODS = BASELINES + CHAINS + HOLDS
POOLS = {"pooled": CHAINS, "matched_hold": HOLDS}
COMPARISONS = {
    "pooled": (*BASELINES, "matched_hold"),
    **{chain: ("U0", hold) for chain, hold in zip(CHAINS, HOLDS)},
}
METRICS = (
    "strict",
    "safe_sr",
    "steps",
    "teacher_steps",
    "failed",
    "switched",
    "rescued",
    "rescue_rate",
    "shield_abort",
    "hard_overload",
    "timeout",
)
RAW = tuple(metric for metric in METRICS if metric != "rescue_rate")


def _paired(rows):
    """Reject missing, repeated or misassigned observations before pooling."""
    strata = defaultdict(lambda: defaultdict(dict))
    assignment = {}
    for row in rows:
        key = row["task"], row["perturbation"]
        config, method = row["config"], row["method"]
        if type(config) is not int or assignment.setdefault(config, key) != key:
            raise ValueError("invalid or cross-stratum configuration")
        cell = strata[key][config]
        if method in cell:
            raise ValueError("duplicate configuration × method")
        if (
            any(
                row[k] not in (0, 1)
                for k in ("strict", "failed", "switched", "rescued")
            )
            or not 0 <= row["safe_sr"] <= 1
            or not 0 <= row["teacher_steps"] <= row["steps"]
            or row["rescued"]
            != int(row["failed"] and row["switched"] and row["strict"])
        ):
            raise ValueError("invalid outcome")
        cell[method] = row
    expected = {(task, p) for task in "ABCD" for p in ("drift", "new")}
    if set(strata) != expected:
        raise ValueError("incomplete or unknown strata")
    for group in strata.values():
        if len(group) != 10 or any(
            cell.keys() != set(METHODS) for cell in group.values()
        ):
            raise ValueError("incomplete pairing")
        for cell in group.values():
            for chain, hold in zip(CHAINS, HOLDS):
                active, control = cell[chain], cell[hold]
                if (
                    control["switched"]
                    or control["initial"] != control["final"]
                    or control["initial"] != active["initial"]
                    or control["failed"] != active["failed"]
                ):
                    raise ValueError("invalid matched hold")
    return strata


def _scores(blocks, tasks):
    """Row zero is the observation. Each subsequent row is one shared draw."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    totals = np.zeros((DRAWS + 1, len(METHODS) * len(RAW)))
    n = 0
    for (task, _), block in blocks.items():
        if task not in tasks:
            continue
        size = len(block)
        n += size
        totals[0] += block.sum(axis=0)
        indices = rng.integers(size, size=(DRAWS, size))
        # Each configuration's multiplicity applies to every chain and baseline.
        weights = np.column_stack([(indices == i).sum(axis=1) for i in range(size)])
        totals[1:] += weights @ block

    raw = totals.reshape(DRAWS + 1, len(METHODS), len(RAW))
    # Paired weights are common, so this equals averaging within each config.
    pooled = [
        raw[:, [METHODS.index(m) for m in members]].mean(axis=1, keepdims=True)
        for members in POOLS.values()
    ]
    combined = np.concatenate((raw, *pooled), axis=1)
    scores = {metric: combined[:, :, j] for j, metric in enumerate(RAW)}
    # A conditional rate pools the numerators and denominators separately.
    failed = scores["failed"]
    scores["rescue_rate"] = np.divide(
        100 * scores["rescued"],
        failed,
        out=np.full_like(failed, np.nan),
        where=failed > 0,
    )
    for name in RAW:
        factor = (
            100 if name in ("strict", "safe_sr", "failed", "switched", "rescued") else 1
        )
        scores[name] *= factor / n
    values = np.stack([scores[k] for k in METRICS], axis=-1)
    return n, {method: values[:, j] for j, method in enumerate((*METHODS, *POOLS))}


def _number(x):
    return float(x) if np.isfinite(x) else "NA"


def compute(rows):
    """Return effects.csv records. Rate contrasts are in percentage points.

    Step contrasts are baseline minus policy, in actual physical steps. Counts
    of aborts, overloads and timeouts are policy minus baseline per config.
    Conditional rescue contrasts exclude draws with no failures on either side.
    """
    blocks = {}
    for key, group in sorted(_paired(rows).items()):
        blocks[key] = np.asarray(
            [
                [cell[m][k] for m in METHODS for k in RAW]
                for _, cell in sorted(group.items())
            ],
            dtype=float,
        )
    records = []
    signs = np.array([-1 if k in ("steps", "teacher_steps") else 1 for k in METRICS])
    for scope, tasks in SCOPES.items():
        n, scores = _scores(blocks, tasks)
        for method, baselines in COMPARISONS.items():
            value = scores[method]
            for baseline in baselines:
                base = scores[baseline]
                delta = (value - base) * signs
                for j, name in enumerate(METRICS):
                    draws = delta[1:, j]
                    valid = draws[np.isfinite(draws)]
                    low, high = (
                        np.percentile(valid, (2.5, 97.5)).tolist()
                        if len(valid)
                        else ("NA", "NA")
                    )
                    records.append(
                        dict(
                            scope=scope,
                            method=method,
                            baseline=baseline,
                            metric=name,
                            configs=n,
                            value=_number(value[0, j]),
                            base_value=_number(base[0, j]),
                            estimate=_number(delta[0, j]),
                            low=low,
                            high=high,
                            valid_draws=len(valid),
                        )
                    )
    return records


def matrix(rows):
    """Observed initial → final routes. Pooled counts are means over chains."""
    strata = _paired(rows)
    result = []
    for scope, tasks in SCOPES.items():
        groups = defaultdict(lambda: defaultdict(list))
        n = 0
        for (task, _), block in strata.items():
            if task not in tasks:
                continue
            n += len(block)
            for cell in block.values():
                for method, row in cell.items():
                    pair = row["initial"], row["final"]
                    groups[method][pair].append(row)
                    for label, members in POOLS.items():
                        if method in members:
                            groups[label][pair].append(row)
        for method in (*METHODS, *POOLS):
            divisor = len(POOLS[method]) if method in POOLS else 1
            for (initial, final), group in sorted(groups[method].items()):
                counts = {
                    name: sum(r[name] for r in group) / divisor
                    for name in ("failed", "switched", "rescued", "strict")
                }
                result.append(
                    dict(
                        scope=scope,
                        method=method,
                        initial=initial,
                        final=final,
                        configs=n,
                        count=len(group) / divisor,
                        fraction=len(group) / (n * divisor),
                        **counts,
                    )
                )
    return result


def plot(root: Path, rows, effects):
    """Draw the two paired endpoints using the estimates exported in effects.csv."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    estimates = {
        (r["scope"], r["baseline"], r["metric"]): r
        for r in effects
        if r["method"] == "pooled"
    }
    names = {
        "U0": "Parent U₀",
        "matched_hold": "Same chains, no switch",
        "no_switch_adaptive": "Adaptive, no switch",
        "always_safe_rl": "Always safe RL",
        "hand_adaptive_router": "Hand router",
        "always_parametric": "Always parametric",
        "unshielded_es_rl": "Unshielded ES-RL",
        "oracle_bc_ref": "Oracle BC reference",
    }
    headers, comparisons = {}, {}
    for scope, label in (("all", "All tasks"), ("CD", "C + D"), ("D", "D only")):
        n = len({r["config"] for r in rows if r["task"] in SCOPES[scope]})
        index = len(headers) + len(comparisons)
        headers[index] = f"{label}    ·    {n} configurations"
        for offset, key in enumerate(names if scope == "all" else list(names)[:5], 1):
            comparisons[index + offset] = scope, key

    ink, muted, grid = "#132F43", "#485F70", "#D5E1E8"
    fig = Figure(figsize=(16, 11), facecolor="white")
    fig.text(
        0.035, 0.936, "Five-chain policy effects", size=23, weight="bold", color=ink
    )
    fig.text(
        0.96,
        0.94,
        "FRANKA RSI    /    V8.1    /    SEALED",
        ha="right",
        size=12,
        weight="bold",
        color=muted,
    )
    fig.text(
        0.035,
        0.894,
        "Each configuration receives equal weight. Positive values "
        "indicate more strict passes or fewer physical steps than the comparison policy.",
        size=12,
        color=muted,
    )

    for left, metric, title, color, fmt in (
        (0.219, "strict", "Strict pass gain  (pp)", "#006D64", "+.2f"),
        (0.606, "steps", "Physical steps saved", "#385C9D", "+,.0f"),
    ):
        ax = fig.add_axes([left, 0.139, 0.197, 0.671])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8, labelsize=10, labelcolor=muted)
        ax.set_yticks([])
        ax.set_ylim(len(headers) + len(comparisons) - 0.4, -0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
        ax.grid(axis="x", color=grid, lw=0.75)
        ax.axvline(0, lw=1.15, color=muted)
        ax.margins(x=0.055)
        fig.text(left, 0.83, title, color=color, size=13, weight="bold")
        fig.text(left + 0.21, 0.83, "Estimate  [95% CI]", size=11, color=muted)
        transform = ax.get_yaxis_transform()
        for i, label in headers.items():
            ax.axhspan(i - 0.45, i + 0.45, color="#EDF3F6", zorder=3)
            if metric == "strict":
                ax.text(
                    -0.935,
                    i,
                    label,
                    transform=transform,
                    color=ink,
                    va="center",
                    size=11,
                    weight="bold",
                )
        for i, (scope, key) in comparisons.items():
            effect = estimates[scope, key, metric]
            point, lo, hi = [float(effect[k]) for k in ("estimate", "low", "high")]
            parent = key == "U0"
            if metric == "strict":
                ax.text(
                    -0.89,
                    i,
                    names[key],
                    transform=transform,
                    va="center",
                    color=ink,
                    size=11,
                    weight="bold" if parent else "normal",
                )
            ax.hlines(i, lo, hi, color=color, lw=1.9)
            ax.plot(point, i, marker="D" if parent else "o", color=color, ms=6.4)
            labels = [f"{v:{fmt}}" if v else "0" for v in (point, lo, hi)]
            text = "{}  [{}, {}]".format(*labels).replace("-", "−")
            ax.text(
                1.066,
                i,
                text,
                transform=transform,
                va="center",
                color=ink,
                size=10.3,
                weight="bold" if parent else "normal",
            )

    fig.text(
        0.035,
        0.052,
        "Intervals use 10,000 paired bootstrap draws stratified by "
        "task and perturbation, averaging five frozen chains within each configuration.",
        color=muted,
        size=11,
    )
    fig.text(
        0.035,
        0.028,
        "Step differences include failed runs. Early termination can "
        "reduce cost even when the task fails.",
        color=muted,
        size=11,
    )
    fig.savefig(root / "effects.png", dpi=180)
