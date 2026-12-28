"""Configuration-level paired percentile bootstrap, conditional on five chains."""

from collections import defaultdict
import numpy as np
from .protocol import CHAINS, KINDS, BOOT


def effects(rows):
    matrix = defaultdict(dict)
    baselines = ["U0", "fixed", "hand"]
    for r in rows:
        cell = (r["kind"], r["stratum"], r["seed"])
        if r["arm"] in matrix[cell]:
            raise ValueError("duplicate configuration")
        matrix[cell][r["arm"]] = [r["strict"], r["full"], -r["total"]]
    if len(matrix) != 96 or any(
        set(g) != set(CHAINS + baselines) for g in matrix.values()
    ):
        raise ValueError("incomplete pairing")
    records = []
    for scope in ["all"] + KINDS:
        keys = sorted(k for k in matrix if scope in ("all", k[0]))
        groups = sorted(set(k[:2] for k in keys))
        rng = np.random.default_rng(BOOT)
        draws = []
        for group in groups:
            idx = [j for j, k in enumerate(keys) if k[:2] == group]
            if len(idx) != 8:
                raise ValueError("stratum count")
            draws.append(
                np.array(idx)[rng.integers(0, len(idx), size=(10000, len(idx)))]
            )
        indices = np.column_stack(draws)
        for arm in CHAINS + ["pooled"]:
            target = np.array(
                [
                    np.mean([matrix[k][a] for a in CHAINS], axis=0)
                    if arm == "pooled"
                    else matrix[k][arm]
                    for k in keys
                ]
            )
            for base in baselines:
                delta = target - np.array([matrix[k][base] for k in keys])
                estimates = delta.mean(axis=0)
                lo, hi = np.quantile(
                    delta[indices].mean(axis=1), [0.025, 0.975], axis=0
                )
                for j, m in enumerate(["strict", "full", "steps"]):
                    records.append(
                        dict(
                            scope=scope,
                            arm=arm,
                            baseline=base,
                            metric=m,
                            estimate=float(estimates[j]),
                            low=float(lo[j]),
                            high=float(hi[j]),
                        )
                    )
    return records
