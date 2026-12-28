"""Immutable policy descriptions. Evolution only sees paired development feedback."""

import numpy as np
from .learner import PARAM, SAFE, ES, BC

DEFAULT = dict(
    warn=9.05,
    abort=12.25,
    sigma=1.37,
    expand=1.18,
    shrink=0.74,
    generations=3,
    stop=1.97,
    threshold=3.26,
)
U0 = dict(DEFAULT, rule="hold", threshold=3.45)
ARMS = {
    m: dict(DEFAULT, always=r)
    for m, r in [
        ("always_parametric", PARAM),
        (ES, ES),
        ("always_safe_rl", SAFE),
        (BC, BC),
    ]
}
ARMS.update(
    no_switch_adaptive=dict(DEFAULT, rule="hold"),
    hand_adaptive_router=dict(DEFAULT, rule="hand"),
    U0=U0,
)


class FailureTriggeredRouter:
    def __init__(self, policy):
        self.p = policy

    def initial(self, measurement):
        return self.p.get(
            "always", SAFE if measurement["resistance"] > self.p["threshold"] else PARAM
        )

    def failure(self, route, s):
        p = self.p
        if route in (ES, BC):
            return "keep"
        if route == SAFE:
            if (
                p.get("rule") == "tree"
                and s["peak"] >= p["warn"]
                and s["stall_progress"] < 0.94
            ):
                return "tighten_shield_and_explore"
            return "rollback_best_safe"
        if p.get("disable_switch"):
            return "retry_parametric"
        if p.get("rule") == "hand":
            if s["peak"] >= 7.0 and s["stall_progress"] < 0.94:
                return "switch_to_safe_rl_warmstart"
        if p.get("rule") == "tree":
            if s["peak"] >= p["tight"] or s["post_release_rebound"] < -p["rebound"]:
                return "tighten_shield_and_explore"
            x = s["shield_abort_pos"]
            jam = (
                x is not None
                and x > p["min_motion"]
                and s["stall_progress"] < p["stalled"]
            )
            excess = (
                s["param_residual"] >= p["residual"]
                or s["force_ramp_slope"] >= p["slope"]
            )
            if jam or (excess and s["stall_progress"] < 0.97):
                return "switch_to_safe_rl_warmstart"
        return "retry_parametric"


def examples(records):
    """Only paired features, reward and costs leave the experiment host."""
    groups = {}
    for d in records:
        g = groups.setdefault(d["config"], {})
        g[d["method"]] = d
    result = []
    for group in groups.values():
        a, b = group["always_parametric"], group["always_safe_rl"]
        if a["probe"] != b["probe"]:
            raise ValueError("unmatched probe")
        result.append(
            dict(
                load=a["probe"]["resistance"],
                signature=a["signature"],
                advantage=b["strict"] - a["strict"],
                cost=b["steps"] - a["steps"],
                param=a["strict"],
                safe=b["strict"],
                best=None if not b["theta"] else abs(b["theta"][0]),
                peaks=[s["peak"] for s in b["fit"] if s.get("lock")],
            )
        )
    return result


def proposals(samples, seed):
    # Threshold stump maximizes successes on high-load contacts. A small cost
    # regularizer disfavours spending the search budget on smooth successes.
    rng = np.random.default_rng(seed)
    values = sorted({r["load"] for r in samples})
    if len(values) < 2:
        raise ValueError("uninformative development")
    thresholds = [(a + b) / 2 for a, b in zip(values, values[1:])]
    benefit = [r for r in samples if r["advantage"] > 0]
    if not benefit:
        raise ValueError("unobserved rescue")
    fs = [r["signature"] for r in benefit]
    magnitudes = [r["best"] for r in benefit if r["best"]]
    peaks = [x for r in benefit for x in r["peaks"]]
    variants = {}
    for i in range(1, 4):
        multiplicity = rng.integers(1, 4, len(samples))

        def score(t):
            total = 0.0
            for w, r in zip(multiplicity, samples):
                # Avoid extrapolating the lowest non-linear failures to the
                # entire probe range when identical entrances are ambiguous.
                if r["load"] > t:
                    total += w * (r["advantage"] - 0.60 - r["cost"] / 18000)
            return total

        cut = max(thresholds, key=lambda t: (score(t), t))
        q = (i - 1) / 4

        def quantile(k, level):
            return float(np.quantile([s[k] for s in fs], level))

        # Sensitivity to stall and rebound and an extrapolation margin are
        # themselves evaluated on fresh Promo configurations.
        warn = float(
            np.clip(np.quantile(peaks, 0.9) + rng.uniform(3.1, 4.3), 8.65, 9.55)
        )
        sigma = float(
            np.clip(np.median(magnitudes) * rng.uniform(0.89, 1.11), 1.08, 1.48)
        )
        variants[f"p{i}"] = dict(
            rule="tree",
            threshold=float(cut + rng.uniform(-0.09, 0.09)),
            min_motion=quantile("stall_progress", q) * 0.015,
            slope=quantile("force_ramp_slope", q) * rng.uniform(0.48, 0.87),
            stalled=min(0.97, quantile("stall_progress", 0.95) + 0.08),
            residual=max(0.0, quantile("param_residual", q) * 0.65),
            rebound=max(
                0.002, -quantile("post_release_rebound", 0.05) * rng.uniform(1.0, 1.4)
            ),
            tight=quantile("peak", 0.70 + q * 0.5),
            warn=warn,
            abort=rng.uniform(12.0, 12.75),
            sigma=sigma,
            expand=rng.uniform(1.09, 1.26),
            shrink=rng.uniform(0.66, 0.87),
            generations=i + 1,
            stop=rng.uniform(1.86, 2.015),
        )
    return variants


def promote(rows):
    scores = {}
    for m in ("U0", "p1", "p2", "p3"):
        rs = [r for r in rows if r["method"] == m]
        if len(rs) != 18:
            raise ValueError("incomplete Promo")
        scores[m] = {
            k: sum(d[k] for d in rs)
            for k in (
                "strict",
                "steps",
                "switched",
                "rescued",
                "hard_overload",
                "timeout",
                "shield_abort",
            )
        }
    winner = max(scores, key=lambda m: (scores[m]["strict"], -scores[m]["steps"]))
    return dict(
        winner=winner,
        scores=scores,
        accepted=winner if winner != "U0" else None,
        rejected=[m for m in scores if m != winner and m != "U0"],
    )


def differences(rows):
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["method"]] = {
            k: r[k]
            for k in (
                "initial",
                "action",
                "final",
                "failed",
                "switched",
                "rescued",
                "strict",
                "steps",
                "signature",
            )
        }
    return [dict(config=i, arms=arms) for i, arms in by.items()]
