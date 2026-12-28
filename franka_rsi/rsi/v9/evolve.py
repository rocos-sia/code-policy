import numpy as np

PARENT = dict(
    near=0.24,
    contact=0.95,
    coupling=0.0,
    history=0.15,
    motion=0.009,
    slope=35.0,
    stiffness=4200,
    switch=0.041,
    load=4.0,
    ticks=104,
    generations=2,
    isolate=0.72,
    replay=0.20,
    tolerance=0.22,
    reuse=0.45,
)
HAND = dict(
    PARENT,
    near=0.9,
    contact=0.1,
    coupling=0.75,
    history=0.8,
    motion=0.006,
    slope=15.0,
    stiffness=2500,
    switch=0.015,
    load=3.0,
    ticks=126,
    isolate=0.28,
    replay=0.65,
    tolerance=0.05,
    reuse=1.0,
)

GATE = 0.10


def metrics(rows):
    streams = [r for r in rows if r["task"] == "stream"]
    matrix = np.mean([r["matrix"] for r in streams], axis=0)
    drop = (matrix.diagonal() - matrix[-1])[:3]
    cold = np.mean([r["cold"] for r in streams], axis=0)
    hard = sum(r["hard_overload"] for r in rows)
    return dict(
        passed=sum(r["strict"] for r in rows),
        n=len(rows),
        steps=sum(r["steps"] for r in rows),
        hard=hard,
        BWT=float(-drop.mean()),
        FWT=float((matrix.diagonal(1) - cold[1:]).mean()),
        worst_drop=float(max(0.0, *drop)),
        eligible=bool(max(drop) <= GATE + 1e-10 and not hard),
    )


def priority(record):
    return record["eligible"], record["passed"], -record["steps"]


def mutate(records, seed):
    """Bootstrap successful search paths and fit empirical diagnostic thresholds."""
    rng = np.random.default_rng(seed)
    signatures = []
    losses = []
    switching = []
    distances = []
    for r in records:
        if r["stage"] != "dev" or r["task"] not in ("stream", "T5"):
            raise ValueError("out-of-split feedback")
        for e in r["events"]:
            if r["task"] == "stream":
                losses.extend(
                    v["loss"] for v in e.get("comparisons", []) if v["loss"] > 0
                )
                if e["failure"] and e["accepted"] and any(e["candidate"]["theta"]):
                    switching.append(e["failure"]["stall_progress"])
            elif e["event"] in ("block", "barrier") and e["progress"] < 0.002:
                signatures.append(e)
            elif e["event"] == "rank" and r["strict"]:
                distances.append(min(e["scores"].values()))
    offspring = {}
    for j in range(3):
        sample = [
            signatures[i] for i in rng.integers(len(signatures), size=len(signatures))
        ]
        slope, stiff, motion = np.percentile(
            [[e["slope"], e["stiffness"], e["progress"]] for e in sample],
            [5, 10, 95],
            axis=0,
        ).diagonal()
        reach = float(np.median(distances)) if distances else 0.15
        trigger = float(np.percentile(switching, 25)) if switching else 0.4
        tolerance = float(np.quantile(losses, 0.3)) if losses else 0.08
        u = rng.uniform
        offspring[f"p{j + 1}"] = dict(
            PARENT,
            near=float(np.clip(u(0.67, 1.0) + (0.15 - reach), 0, 1)),
            contact=u(0.02, 0.52),
            coupling=u(0.18, 1.0),
            history=u(0.25, 0.9),
            slope=float(slope * u(0.55, 0.95)),
            stiffness=float(stiff * u(0.55, 0.95)),
            motion=float(np.clip(motion * u(3.0, 6.0), 0.0025, 0.01)),
            switch=float(np.clip(0.079 * trigger * u(0.3, 0.73), 0.008, 0.035)),
            load=u(2.3, 4.0),
            ticks=int(rng.integers(114, 137)),
            generations=int(rng.integers(1, 4)),
            replay=u(0.27, 0.97),
            isolate=u(0.20, 0.85),
            reuse=u(0.65, 1.0),
            tolerance=float(np.clip(tolerance * u(0.25, 0.90), 0.01, 0.18)),
        )
    return offspring, dict(
        contacts=len(signatures),
        replay_losses=losses,
        transfer_jams=switching,
        successful_ranks=len(distances),
    )
