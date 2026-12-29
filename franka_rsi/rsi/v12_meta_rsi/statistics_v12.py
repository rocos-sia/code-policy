"""Paired F3 effects conditional on the five trained chains. Requires only NumPy."""

from collections import Counter, defaultdict

import numpy as np


CHAINS = {gen: tuple(f"{gen}-{i}" for i in range(1, 6)) for gen in ("U1", "U2")}
ARMS = ("frozen_no_learning", "hand_tool_selector", "U0", *CHAINS["U1"], *CHAINS["U2"])
FIELDS = ("strict", "charge", "steps", "first_hit", "teacher_steps", "unsafe")
RESAMPLES = 10_000
BOOTSTRAP_SEED = 12012


def metrics(records):
    """Resample configurations within strata, keeping every arm of a pair together.

    Matrix entries are counts, pooled across all five chains for generation rows.
    Effects use a single equally weighted chain mean per configuration.
    """
    cells = {}
    families = {}
    groups = defaultdict(list)
    for row in records:
        arm, seed, family = row["arm"], row["seed"], row["family"]
        if arm not in ARMS or (arm, seed) in cells:
            raise ValueError("unexpected or duplicate F3 arm")
        if families.setdefault(seed, family) != family:
            raise ValueError("inconsistent paired stratum")
        cells[arm, seed] = [row[k] for k in FIELDS]
        groups[arm, family, row["first"]].append(row)
        if arm in CHAINS["U1"] + CHAINS["U2"]:
            groups[arm.split("-")[0], family, row["first"]].append(row)

    n = len(families)
    sizes = Counter(families.values())
    if n < 60 or len(sizes) < 3 or len(set(sizes.values())) != 1:
        raise ValueError("F3 requires at least 60 configurations in 3+ balanced strata")
    if len(cells) != n * len(ARMS):
        raise ValueError("incomplete F3 pairs")
    seeds = sorted(families, key=lambda s: (families[s], s))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Multiplicities are shared by all contrasts. Each stratum retains its size.
    weights = np.hstack(
        [rng.multinomial(m, np.full(m, 1 / m), size=RESAMPLES) for m in sizes.values()]
    ).astype(float)
    data = {a: np.array([cells[a, s] for s in seeds], dtype=float) for a in ARMS}
    effects = []
    for arm in (*ARMS, *CHAINS):
        members = CHAINS.get(arm, (arm,))
        # Delay division until after summation to preserve exact zero contrasts.
        totals = np.sum([data[a] for a in members], axis=0)
        delta = totals - len(members) * data["U0"]
        values = np.column_stack((totals, delta[:, 0], -delta[:, 1]))
        if not np.isfinite(values).all():
            raise ValueError("nonfinite F3 measurement")
        denom = n * len(members)
        means = values.sum(axis=0) / denom
        lo, hi = np.percentile(weights @ values, [2.5, 97.5], axis=0) / denom
        for j, name in enumerate((*FIELDS, "R_strict", "R_steps")):
            effects.append(
                dict(
                    method=arm,
                    metric=name,
                    mean=float(means[j]),
                    lower=float(lo[j]),
                    upper=float(hi[j]),
                )
            )

    matrix = [
        dict(
            arm=arm,
            family=family,
            first_tool=tool,
            n=len(group),
            first_hit=sum(r["first_hit"] for r in group),
            strict=sum(r["strict"] for r in group),
            unsafe=sum(r["unsafe"] for r in group),
        )
        for (arm, family, tool), group in sorted(groups.items())
    ]
    return effects, matrix
