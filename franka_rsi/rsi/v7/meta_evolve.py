"""Evidence-driven mutations and a paired lexicographic promotion gate.

The updater sees numerical experience summaries. Gate results never go back
into the proposal step and the same program is used at both generations.
"""

from dataclasses import asdict, dataclass, replace
from statistics import mean
from .stores import digest

BUDGET = 12800
FIELDS = {"error", "peak", "tilt", "scatter", "speed_span", "load", "lag"}


@dataclass(frozen=True)
class MetaImprover:
    design: str = "repeat"
    degree: int = 0
    local_min: int = 9
    support: int = 5
    validation: int = 2
    tolerance: float = 0.001
    retrieval: str = "refit"
    safety_scale: float = 0.75

    def __post_init__(self):
        if not (
            self.design in {"repeat", "sweep", "step", "micro", "blind"}
            and self.degree in (0, 1, 2)
            and 1 <= self.support <= 7
            and self.validation in (1, 2, 3)
            and self.support + self.validation <= 8
            and self.retrieval in {"trust", "check", "refit"}
            and 0.45 <= self.safety_scale <= 1
            and 0 < self.tolerance <= 0.005
            and 7 <= self.local_min <= 10
        ):
            raise ValueError("invalid learning program")

    @property
    def sha(self):
        return digest(asdict(self))

    def decide(self, state, known):
        if set(state) != FIELDS:
            raise ValueError("ungranted feature")
        risky = state["peak"] > 12 or state["tilt"] > 9
        probe = self.design
        if risky or (state["error"] < -0.01 and state["load"] > 4):
            probe = "micro"
        elif state["scatter"] > 0.004 and self.design != "blind":
            probe = "repeat"
        elif self.degree and state["lag"] and not state["speed_span"]:
            probe = "step"
        return dict(
            probe=probe,
            degree=self.degree,
            local_min=self.local_min,
            support=self.support,
            validation=self.validation,
            tolerance=self.tolerance,
            retrieval=self.retrieval if known else "fit",
            scale=self.safety_scale if risky else 1.0,
        )


def proposals(parent, rows):
    """Mutate toward observed model utility and compress redundant experiments.

    Every proposal is built before seeing any paired development score.
    """
    if not rows:
        raise ValueError("empty evidence")
    useful = mean(r["constant_mae"] - r["law_mae"] for r in rows)
    unsafe = mean(r["state"]["peak"] > 12 or r["state"]["tilt"] > 9 for r in rows)
    repeated = mean(r["redundancy"] for r in rows)
    gain = mean(r["gain"] for r in rows)
    quality = mean(r["validated"] for r in rows)
    noisy = mean(r["state"]["scatter"] > 0.002 for r in rows)
    evidence = dict(
        utility=useful,
        risk=unsafe,
        redundancy=repeated,
        gain=gain,
        quality=quality,
        noise=noisy,
        count=len(rows),
    )
    target = replace(
        parent,
        design="sweep" if useful > 0 or gain < 0 else "step",
        degree=min(2, parent.degree + 1) if useful > 0 else parent.degree,
        local_min=7 if noisy > 0 else 9,
        safety_scale=round(max(0.5, parent.safety_scale - 0.1 * unsafe), 3),
    )
    reduction = 1 + int(repeated > 0.6)
    check = replace(
        target,
        support=max(2, parent.support - reduction),
        validation=1 if quality >= 0.6 else 2,
        tolerance=min(0.004, round(parent.tolerance + 0.001 * quality, 6)),
        retrieval="check" if quality > 0.25 else "refit",
    )
    variants = [
        target,
        check,
        replace(check, design="blind", degree=0, retrieval="trust"),
        replace(
            check,
            degree=2,
            design="micro" if unsafe > 0.2 else "sweep",
            validation=2,
            support=min(6, max(3, check.support)),
        ),
    ]
    if noisy > 0:
        variants.append(replace(target, degree=2, support=7, local_min=7, validation=1))
    return list(dict.fromkeys(p for p in variants if p != parent)), evidence


def verdict(base, challenger):
    if not base or len(base) != len(challenger):
        raise ValueError("unpaired gate")
    reasons = []
    for a, b in zip(base, challenger):
        if a["case"] != b["case"] or len(a["success"]) != len(b["success"]):
            raise ValueError("unpaired gate")
        if any(x and not y for x, y in zip(a["success"], b["success"])):
            reasons.append("lost held-out success")
        if b["unsafe"] > a["unsafe"] or b["unsafe"]:
            reasons.append("physical limit")

    def metric(group):
        return (sum(sum(e["success"]) for e in group), -sum(e["charge"] for e in group))

    if metric(challenger) <= metric(base):
        reasons.append("no strict Safe-SR or cost improvement")
    return metric(challenger), sorted(set(reasons))


def evolve(parent, rows, gate, *, allowed, gate_ids):
    if not rows or not gate_ids or set(allowed) & set(gate_ids):
        raise ValueError("disjoint development evidence required")
    for row in rows:
        if (
            row["case"] not in allowed
            or row["day"] not in allowed[row["case"]]
            or row["day"] >= 5
        ):
            raise ValueError("out-of-split experience")
        if row["parent"] != parent.sha:
            raise ValueError("wrong parent")
    pool, evidence = proposals(parent, rows)
    results = gate([parent] + pool)
    if len(results) != 1 + len(pool) or any(
        [s["case"] for s in g] != list(gate_ids) for g in results
    ):
        raise ValueError("incorrect gate membership")
    records = []
    winners = []
    for p, scored in zip(pool, results[1:]):
        metric, reasons = verdict(results[0], scored)
        if not reasons:
            winners.append((metric, p.sha, p))
        records.append(
            dict(
                program=asdict(p),
                sha=p.sha,
                metric=list(metric),
                results=scored,
                reasons=reasons,
            )
        )
    winner = max(winners)[-1] if winners else parent
    for r in records:
        if not r["reasons"] and r["sha"] != winner.sha:
            r["reasons"].append("lower rank or hash tiebreak")
    return winner, dict(
        parent=parent.sha,
        child=winner.sha,
        promoted=parent != winner,
        evidence=evidence,
        inputs=[digest(r) for r in rows],
        cases=[r["case"] for r in rows],
        gate_ids=gate_ids,
        baseline=results[0],
        candidates=records,
        diff={
            k: [v, asdict(winner)[k]]
            for k, v in asdict(parent).items()
            if asdict(winner)[k] != v
        },
        counterfactual=[
            dict(
                state=r["state"],
                known=r["known"],
                before=parent.decide(r["state"], r["known"]),
                after=winner.decide(r["state"], r["known"]),
            )
            for r in rows
        ],
    )
