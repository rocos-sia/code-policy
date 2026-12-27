"""Read-only terminal evaluation. No dependency from proposal code to this module."""

import numpy as np
from .protocol import make_case, Port
from .experiments import adapt_job, knowledge, DEVICES
from .meta_evolve import MetaImprover
from .study import csv_file
from .student import program, constant


def configurations():
    for j, kind in enumerate(("drawer", "cup")):
        for i in range(12):
            seed = 50700 + 100 * j + i
            delay = 3 if i % 2 == 0 else 5
            r = np.random.default_rng(seed)
            if kind == "drawer":
                mass, friction, damping = (
                    r.uniform(0.22, 0.52),
                    r.uniform(0.2, 0.8),
                    r.uniform(2.0, 7.0),
                )
            else:
                mass, friction, damping = (
                    r.uniform(0.12, 0.30),
                    r.uniform(0.12, 0.34),
                    r.uniform(0.01, 0.35),
                )
            yield make_case(
                kind, seed, delay, mass, friction, damping, robot=DEVICES[delay]
            )


def stress(job):
    path, c = job
    port = Port(path, 5, "counterexample", c, "stress")
    for j, h in enumerate([0.0, 0.012, 0.02]):
        port("stress", 40 + j, dict(program(constant(0.0), 0.008), height=h))
    return port.rows, {}


def evaluate(ledger, layers):
    lineage = layers[-1]
    p0, p1, p2 = [MetaImprover(**p) for p in lineage["programs"]]
    if lineage["hashes"] != [p.sha for p in (p0, p1, p2)]:
        raise ValueError("unsealed program")
    cases = list(configurations())
    ledger.log("heldout", cases)
    jobs = []
    for c in cases:
        skill, law = knowledge(c, layers)
        arms = [
            ("prior", None, None, None),
            ("fixed11", None, None, None),
            ("P0", p0, None, None),
            ("frozen", None, skill, law),
            ("P0+L1", p0, skill, None),
            ("P0+K", p0, skill, law),
            ("P1", p1, skill, law),
        ]
        if p2 != p1:
            arms.append(("P2", p2, skill, law))
        for arm, p, l, k in arms:
            jobs.append((ledger.path, 5, "heldout", c, arm, p, l, k))
    output = ledger.execute(adapt_job, jobs)
    table = []
    for rows, d in output:
        for r in rows:
            if r["role"] == "eval":
                table.append(
                    dict(
                        **{
                            k: r[k]
                            for k in (
                                "id",
                                "kind",
                                "case",
                                "index",
                                "arm",
                                "safe_success",
                                "reason",
                                "error_m",
                                "peak_n",
                                "tilt_deg",
                                "steps",
                            )
                        },
                        delay=r["layout"]["delay"],
                        support_validation_steps=d["steps"],
                        charge=d["charge"],
                        met=d["met"],
                        knowledge=d["knowledge"],
                        policy=d["policy"],
                    )
                )
    csv_file(ledger.path / "day5_4arm_comparison.csv", table)
    # Out-of-distribution stress cases are charged separately, never mixed with paired estimates.
    ledger.execute(
        stress,
        [
            (
                ledger.path,
                make_case("cup", 59000 + i, 5, 0.11 + 0.025 * (i % 3), f, 0.05),
            )
            for i, f in enumerate([0.04, 0.08, 0.55, 0.68, 0.8, 0.95, 1.15, 1.4])
        ],
    )
    # These two post-hoc grids replicate the separate tipping investigations.
    # Neither the paired layouts nor any learner receives their observations.
    ledger.execute(
        rim_grid,
        [
            (ledger.path, make_case("cup", base + i, 5, mass, friction, 0.02), heights)
            for base, mass, frictions, heights in [
                (
                    65000,
                    0.09,
                    [0.48, 0.56, 0.64, 0.76, 0.88, 1.0],
                    (0.015, 0.022, 0.028),
                ),
                (66000, 0.048, [1.0, 1.1, 1.25, 1.5, 1.8, 2.0], (0.028, 0.032, 0.036)),
            ]
            for i, friction in enumerate(frictions)
        ],
    )


def rim_grid(job):
    path, c, heights = job
    port = Port(path, 5, "tilt_supplement", c, "stress")
    for j, speed in enumerate((0.001, 0.0015, 0.002, 0.003)):
        for n, height in enumerate(heights):
            port(
                "stress",
                41 + 3 * j + n,
                dict(program(constant(0.0), speed), height=height),
            )
    return port.rows, {}
