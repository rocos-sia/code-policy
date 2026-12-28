"""One meta-update per chain. No learning from promotion or deployment records."""

import numpy as np
from .learner import PARENT


def experience(rows, d):
    return dict(
        public=d["inputs"],
        support=[r["feedback"] for r in rows if r["role"] == "support"],
        first=d["decision"]["first"],
        steps=d["metrics"]["total"],
        unsafe=d["metrics"]["unsafe"],
        strict=d["metrics"]["strict"],
        model=d["decision"]["model"],
    )


def proposals(experiences, seed):
    """Use Dev residuals, observed risk and consistency to propose a bounded family."""
    rng = np.random.default_rng(seed)
    first = [e["support"][0] for e in experiences if e["support"][0]["valid"]]
    if len(first) < len(experiences) // 2:
        raise ValueError("insufficient public evidence")
    risk = float(np.mean([e["unsafe"] for e in experiences]))
    lag_errors = [
        abs(e["public"]["tau"] - e["model"]["lag"])
        for e in experiences
        if e["model"] and e["public"]["tau"] is not None
    ]
    spread = float(np.std(lag_errors))
    rmse = float(np.median([f["contact_force_profile"]["rmse"] for f in first]))
    travel = np.array([f["post_release_disp"] for f in first])
    summary = dict(
        risk=risk,
        spread=spread,
        force_rmse=rmse,
        valid=len(first),
        positive=float(np.mean(travel > 0.0006)),
        rebound=float(np.mean(travel < -0.001)),
    )

    def perturb(scale):
        return float(rng.uniform(-scale, scale))

    core = dict(
        PARENT,
        consistency=max(0.022, min(0.049, spread + perturb(0.005))),
        blend=0.12,
        early=float(np.clip(np.quantile(abs(travel), 0.65), 0.001, 0.006)),
        local=max(0.20, rmse + perturb(0.06)),
        tracking=0.90,
        risk=0.55 + min(0.40, 2 * risk),
        guard=min(0.00345, 0.00265 + 0.004 * risk),
        coast=0.68 + 0.3 * summary["positive"],
        rebound=0.2 + 0.45 * summary["rebound"],
    )
    slow = dict(
        core,
        stroke=0.018 + perturb(0.0007),
        speed=0.0047 + perturb(0.0002),
        dual=False,
        crawl=0.00385,
        cruise=0.0058,
        guard=min(0.0036, core["guard"] + 0.0003),
    )
    fast = dict(
        core,
        stroke=0.020 + perturb(0.001),
        speed=0.005 + perturb(0.0002),
        dual=False,
        cruise=0.0064 + perturb(0.00015),
        crawl=0.0042,
        guard=core["guard"] - 0.00012,
    )
    return summary, dict(refit=core, cautious=slow, rapid=fast)


def score(rows):
    return [sum(r["strict"] for r in rows), -sum(r["total"] for r in rows)]


def gate(groups):
    base = score(groups["U0"])
    unsafe = sum(r["unsafe"] for r in groups["U0"])
    verdicts = {}
    winner = "U0"
    for name in ("refit", "cautious", "rapid"):
        rows = groups[name]
        if [r["case"] for r in rows] != [r["case"] for r in groups["U0"]]:
            raise ValueError("not paired")
        violations = sum(r["unsafe"] for r in rows)
        eligible = violations <= unsafe and score(rows) > base
        verdicts[name] = dict(score=score(rows), unsafe=violations, eligible=eligible)
        if eligible and score(rows) > score(groups[winner]):
            winner = name
    return dict(
        base=base,
        unsafe=unsafe,
        verdicts=verdicts,
        winner=winner,
        promoted=winner != "U0",
    )
