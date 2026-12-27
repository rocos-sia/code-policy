"""Independent configuration namespaces. Materialize only after verifying the A-only seal."""

import numpy as np

from .protocol import check_splits, digest, read, sha
from .batches import pin
from .improve import verify

LOCK = "f612fb368236f4655834d9fe05a0ea9a64b7bf12f3b1c751811a8bcf3d8d7b8e"
PREREG = dict(
    lineage=LOCK,
    split="disjoint config, layout and sensor seeds, internal pilot",
    configurations=10,
    layouts=3,
    seeds=1,
    bootstrap=10000,
    methods=["P0", "P1", "strong", "history"],
    primary="paired difference of changes in SafeSR, configurations clustered within seed",
    secondary=["strong", "history"],
    gate="80%, +20 pp vs best, zero overloads, no lost core",
    cost="acquisition physics steps, teacher subset, validation included. Charge full cap on unmet threshold.",
    slider="V2 long travel, wider contact cap, 100-200 ms delay. V1 covered by pursuit. All policies fixed.",
    composition="physical stop, one continuous clock, two eight-second action windows",
    exclusions="none; capability refusals fail; no formal endpoint",
    controls="K0 K1 mask-action mask-body, paired bias devices",
)


def design(exp, record):
    verify(record)
    if record["lineage"] != LOCK or exp.stage["improver"] != digest(record):
        raise PermissionError("different development selection")
    from . import coupled_env, lever_env, slider_env

    seed = int(digest([exp.path.name, PREREG])[:16], 16)
    rng = np.random.default_rng(seed)
    groups = {}

    def group(name, n, k=1, family="B"):
        fn = {"A": lever_env, "B": slider_env, "C": coupled_env}[family].make_layout
        cases = []
        for i in range(n):
            conf = int(rng.integers(2300000000, 3000000000))
            for j in range(k):
                layout = int(rng.integers(3000000000, 4000000000))
                case = dict(
                    id=f"{name}-{i}-{j}",
                    family=family,
                    config_seed=conf,
                    layout_seed=layout,
                    layout=fn(conf, layout),
                )
                if family == "C":
                    case["max_steps"] = 3200
                cases.append(case)
        groups[name] = cases

    for name, n, k in [
        ("feasible", 8, 1),
        ("support", 6, 1),
        ("validate", 2, 1),
        ("screen", 8, 1),
        ("release", 10, 3),
        ("restart", 5, 2),
        ("retainB", 4, 1),
        ("transfer", 6, 1),
        ("transferValid", 2, 1),
        ("transferTest", 4, 1),
    ]:
        group(name, n, k)
    for tag, n in [
        ("calibration", 2),
        ("retainA", 4),
        ("nextTrain", 6),
        ("nextVal", 2),
    ]:
        group(tag, n, 1, "A")
    group("coupled", 4, 1, "C")
    # Each independent problem has its own support, validation, and unseen scoring configuration.
    for i in range(PREREG["configurations"]):
        group(f"fit{i}", 6)
        group(f"check{i}", 2)
        group(f"score{i}", 1, 3)
    check_splits(
        groups
        | {f"m1-{s}": exp.cases(s) for s in read(exp.path / "manifest.json")["splits"]}
    )
    for key in ("A", "B"):
        rows = [c for g in groups.values() for c in g if c["family"] == key]
        if len({c["layout"]["sensor_seed"] for c in rows}) < len(rows):
            raise PermissionError("sensor seed reuse")
    for name in ("calibration", "transfer", "transferValid", "transferTest"):
        for c in groups[name]:
            c["layout"]["marker_bias"] = [0.012, -0.008, 0.0]
    contract = dict(
        seed=seed,
        preregistered=PREREG,
        groups=groups,
        meta_lock=sha(exp.path / "meta-lock.json"),
    )
    pin(exp.path / "phase2-design.json", contract)
    return groups
