"""Chronological study driver. Freeze both developmental decisions before test generation."""

import csv
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean
import mujoco
import numpy as np
from . import experiments as e, student as s, stores, meta_evolve as meta
from .protocol import ROOT, LOG, LIB, PROFILE, dump, make_case, old_skill
from .stores import digest, file_sha
from ..boundary import compute_t0_manifest_hashes

HERE = Path(__file__).resolve().parent


def code():
    return {p.name: file_sha(p) for p in sorted(HERE.glob("*.py"))}


def protect():
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], cwd=ROOT, check=True)
    return compute_t0_manifest_hashes(ROOT)


def csv_file(path, records):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


class Ledger:
    def __init__(self, path, workers):
        self.path = path
        self.workers = workers
        self.rows = []
        self.decisions = []

    def log(self, category, payload):
        d = dict(category=category, after_episode=len(self.rows), data=payload)
        self.decisions.append(d)
        with (self.path / "decisions.jsonl").open("a") as f:
            print(json.dumps(d, sort_keys=True, allow_nan=False), file=f)

    def execute(self, fn, jobs):
        # No shared mutable learner or model cache between experimental batches.
        with mp.Pool(min(self.workers, len(jobs))) as pool:
            results = pool.map(fn, jobs, chunksize=1)
        for rows, decision in results:
            with (self.path / "episodes.jsonl").open("a") as f:
                for row in rows:
                    row["id"] = len(self.rows) + 1
                    self.rows.append(row)
                    print(json.dumps(row, sort_keys=True, allow_nan=False), file=f)
            if decision:
                self.log(fn.__name__, decision)
        print(fn.__name__, len(jobs), "jobs", len(self.rows), "episodes", flush=True)
        return results


def experience(
    c,
    day,
    policy,
    observations,
    diagnosis,
    route,
    known,
    validated,
    gain,
    constant,
    law,
    cost,
    transfer=None,
):
    return dict(
        case=c["case"],
        day=day,
        parent=policy.sha,
        state=s.signature(observations),
        mechanism=diagnosis,
        probe_speeds=[r["speed"] for r in observations],
        sources=[r["source"] for r in observations],
        route=route,
        known=known,
        validated=bool(validated),
        gain=float(gain),
        transfer=transfer,
        constant_mae=float(constant),
        law_mae=float(law),
        steps=cost,
        redundancy=1.0
        - len(set(round(r["speed"], 5) for r in observations)) / len(observations),
    )


def discovery(ledger, layers, policy):
    path = ledger.path
    skills, _, _, experience_store = layers
    nominal = [make_case("slide", 1100 + i, 1, robot=e.DEVICES[1]) for i in range(6)]
    changes = [e.slide(2100 + i, i % 4) for i in range(16)]
    first = ledger.execute(e.acquisition, [(path, 1, c, None, policy) for c in nominal])
    ref = [r for _, f in first for r in f["samples"]]
    pooled = s.fit(e.usable(ref), allow_local=False)
    skill = s.program(pooled, 0.006)
    skills.add(
        dict(
            kind="pure_code",
            preconditions=["planar chord", "accessible rear face"],
            program=skill,
            sources=[r["source"] for r in ref],
        )
    )
    ledger.log("day1_skill", skill)
    ledger.execute(e.acquisition, [(path, 1, c, skill, policy) for c in nominal])
    faults = ledger.execute(
        e.acquisition, [(path, 2, c, skill, policy) for c in changes]
    )
    second = ledger.execute(
        e.acquisition, [(path, 3, c, skill, policy) for c in changes]
    )
    # P0 also runs its own strategy on the same tasks, separate from the
    # paired active/passive experimental interventions.
    initial = ledger.execute(
        e.adapt_job,
        [(path, 3, "development", c, "P0", policy, skill, None) for c in changes],
    )
    table = []
    for i, (c, (rows, f)) in enumerate(zip(nominal + changes, first + second)):
        samples = f["samples"]
        metrics = f["validation"]
        guess = s.diagnose(samples, ref)
        err = f["errors"]
        if f["day"] == 3:
            j = i - len(nominal)
            truth = e.CHANNELS[j % 4]
            # Passive sees only aggregate offsets. Larger required offsets
            # are ambiguous, with the two rival hypotheses unresolved.
            passive = (
                "onset"
                if f["passive_offset"]
                > float(np.median([q["passive_offset"] for _, q in first])) + 0.003
                else "load"
            )
            if f["passive_spread"] > 3 * float(
                np.median([q["passive_spread"] for _, q in first])
            ):
                passive = "coast"
            table.append(
                dict(
                    case=c["case"],
                    truth=truth,
                    diagnosis=guess,
                    passive=passive,
                    basis=json.dumps(f["law"]["powers"]),
                    local=int(bool(f["law"]["radial"])),
                    active_steps=f["support_steps"],
                    passive_steps=f["passive_steps"],
                    predictions=f["tested"],
                    **{k + "_mae_mm": 1000 * v for k, v in err.items()},
                    **{k + "_sr": v for k, v in metrics.items()},
                )
            )
            shock = [r["features"] for r in faults[j][0] if r["arm"] == "frozen"]
            experience_store.add(
                experience(
                    c,
                    2,
                    policy,
                    shock,
                    "unresolved",
                    "frozen",
                    False,
                    all(r["ok"] for r in shock),
                    0,
                    0,
                    0,
                    sum(r["steps"] for r in shock),
                )
            )
            prior_result = initial[j][1]
            support = [r["features"] for r in initial[j][0] if r["role"] == "support"]
            experience_store.add(
                experience(
                    c,
                    3,
                    policy,
                    support,
                    s.diagnose(support, ref),
                    prior_result["details"]["route"],
                    False,
                    prior_result["details"]["validated"],
                    mean(prior_result["success"]) - metrics["prior"],
                    err["constant"],
                    err["active"],
                    prior_result["steps"],
                )
            )
        experience_store.add(
            experience(
                c,
                f["day"],
                policy,
                samples,
                guess if f["day"] == 3 else "reference",
                "local residual" if f["law"]["radial"] else "model identification",
                False,
                metrics["active"] >= 0.75,
                metrics["active"] - metrics["prior"],
                err["constant"],
                err["active"],
                f["support_steps"],
            )
        )
    csv_file(path / "day3_disentanglement.csv", table)
    return list(zip(nominal + changes, first + second)), ref


def consolidate(layers, results):
    l1, l2, l3, _ = layers
    for device in e.DEVICES.values():
        # Pool repeated contact-onset experiments for this exact hardware scope.
        observations = [
            r
            for c, (_, f) in results
            if c["robot"] == device
            for r in f["samples"]
            if r["lag"] is not None
        ]
        lags = [r["lag"] for r in observations]
        lo, hi = np.quantile(lags, [0.1, 0.9])
        l2.add(
            dict(
                robot_id=device,
                actuator_profile=PROFILE,
                tau=float(lo),
                ci=[max(0.0, lo - 0.025), hi + 0.025],
                sources=[r["source"] for r in observations],
                estimator="contact to marker onset q10, q10-q90 plus half a control tick",
            )
        )
    for c, (_, f) in results:
        onset = float(
            np.quantile([r["lag"] for r in f["samples"] if r["lag"] is not None], 0.1)
        )
        for condition, name in [
            ("sliding_contact", "law"),
            ("contact_load", "load_model"),
        ]:
            model = f[name]
            l3.add(
                dict(
                    condition=condition,
                    scope=[c["robot"], PROFILE],
                    onset=onset,
                    model=model,
                    constant=f["constant"],
                    form="sum b_i (v/0.1)^p_i + Gaussian RBFs (width 0.16)",
                    response="m" if name == "law" else "N",
                    sources=f["sources"],
                    verification=f["test_sources"],
                    rmse=model["rmse"],
                    uncertainty=model["cv"],
                    verified=name == "law"
                    and f["validation"]["active"] >= 0.75
                    and float(f["errors"]["active"]) < 0.003,
                )
            )
        if f["day"] == 3:
            l1.add(
                dict(
                    kind="code_plus_residual",
                    preconditions=["planar chord", "local validation required"],
                    program=s.program(f["local"], 0.006),
                    sources=f["sources"],
                    selected=bool(f["law"]["radial"]),
                    validation=f["validation"]["residual"],
                )
            )


def gate(ledger, layers, parent, generation, train):
    phase = f"gate{generation}"
    cases = [
        e.slide(generation * 10000 + 800 + i, i % 4, generation == 2 and i >= 4)
        for i in range(12)
    ]
    # Explicit nominal retention cases at both gates.
    cases.extend(
        make_case("slide", generation * 10000 + 900 + i, 1, robot=e.DEVICES[1])
        for i in range(2)
    )
    ids = [c["case"] for c in cases]

    def evaluate(pool):
        ledger.log(
            "pool", dict(phase=phase, ids=ids, programs=[asdict(p) for p in pool])
        )
        jobs = []
        for p in pool:
            for c in cases:
                skill, law = e.knowledge(c, layers)
                jobs.append(
                    (ledger.path, generation + 2, phase, c, p.sha, p, skill, law)
                )
        out = ledger.execute(e.adapt_job, jobs)
        return [
            [
                {k: d[k] for k in ("case", "success", "steps", "charge", "unsafe")}
                for _, d in out[j : j + len(ids)]
            ]
            for j in range(0, len(out), len(ids))
        ]

    allowed = {c["case"]: ([1, 2, 3] if generation == 1 else [4]) for c in train}
    rows = [
        r
        for r in layers[3].records
        if r["day"] in ([1, 2, 3] if generation == 1 else [4])
    ]
    child, decision = meta.evolve(parent, rows, evaluate, allowed=allowed, gate_ids=ids)
    decision["after_episode"] = len(ledger.rows)
    dump(ledger.path / f"seal-{generation}.json", decision)
    ledger.log(
        "seal", dict(generation=generation, sha=child.sha, record=digest(decision))
    )
    print("gate", generation, decision["promoted"], decision["diff"], flush=True)
    return child, decision


def transfer(ledger, layers, parent, reference):
    tasks = [
        make_case(kind, 4100 + 100 * j + i, delay, robot=e.DEVICES[delay])
        for j, kind in enumerate(("lever", "slide"))
        for i in range(10)
        for delay in [(3, 5)[i % 2]]
    ]
    tasks += [make_case("slide", 4300 + i, 1, robot="other-unit") for i in range(6)]

    def job(c):
        skill, law = e.knowledge(c, layers)
        mem = next(
            (
                r["constant"]
                for r in layers[2].lookup("sliding_contact")
                if r["model"] == law
            ),
            None,
        )
        return ledger.path, c, skill, law, mem

    output = ledger.execute(e.backward, [job(c) for c in tasks])
    table = []
    for c, (rows, d) in zip(tasks, output):
        group = "unrelated" if c["robot"] == "other-unit" else c["kind"]
        for r in rows:
            table.append(
                dict(
                    group=group,
                    scope=c["robot"],
                    hit=d["hit"],
                    delay=c["delay"],
                    **{
                        k: r[k]
                        for k in (
                            "case",
                            "index",
                            "arm",
                            "steps",
                            "safe_success",
                            "reason",
                            "peak_n",
                            "error_m",
                        )
                    },
                )
            )
        before = [r for r in rows if r["arm"] == "frozen"]
        after = [r for r in rows if r["arm"] == "transfer"]
        gain = mean(r["safe_success"] for r in after) - mean(
            r["safe_success"] for r in before
        )
        layers[3].add(
            experience(
                c,
                4,
                parent,
                [r["features"] for r in before],
                "response check",
                "scoped retrieval",
                d["hit"],
                all(r["safe_success"] for r in after),
                gain,
                0.0,
                0.0,
                sum(r["steps"] for r in after),
                transfer=gain,
            )
        )
    csv_file(ledger.path / "day4_backward_transfer.csv", table)
    dev = [e.slide(4500 + i, i % 4, True) for i in range(12)]
    output = ledger.execute(
        e.adapt_job,
        [
            (
                ledger.path,
                4,
                "compound",
                c,
                "incumbent",
                parent,
                *e.knowledge(c, layers),
            )
            for c in dev
        ],
    )
    controls = ledger.execute(
        e.adapt_job,
        [(ledger.path, 4, "compound", c, "prior", None, None, None) for c in dev],
    )
    for c, (rows, d), (_, base) in zip(dev, output, controls):
        samples = [r["features"] for r in rows if r["role"] != "eval"]
        good = e.usable(samples)
        errors = [
            s.fit(good, degree=i, allow_local=False)["cv"] if len(good) > 2 else 0.0
            for i in (0, 2)
        ]
        layers[3].add(
            experience(
                c,
                4,
                parent,
                samples,
                s.diagnose(samples, reference),
                d["details"]["route"],
                e.knowledge(c, layers)[1] is not None,
                d["details"]["validated"],
                mean(d["success"]) - mean(base["success"]),
                *errors,
                d["steps"],
            )
        )
    return tasks + dev


def run(run_id, workers):
    path = LOG / run_id
    lib = LIB / run_id
    if lib.exists():
        raise FileExistsError(lib)
    path.mkdir(parents=True, exist_ok=False)
    (path / "traces").mkdir()
    ledger = Ledger(path, workers)
    trusted = protect()
    spec = dict(
        schema=7,
        run_id=run_id,
        code=code(),
        t0=digest(trusted),
        v6_pivot=digest(old_skill()),
        physics_hz=200,
        control_hz=20,
        force_limit=15.0,
        stable_steps=60,
        budget=meta.BUDGET,
        bootstrap=10000,
        bootstrap_seed=70641,
        configs_per_task=12,
        layouts_per_config=2,
        cpu=sys.executable,
        numpy=np.__version__,
        mujoco=mujoco.__version__,
        gates="retain each success, no overload or tilt, maximize successes then minimize charged steps",
        cost="support+validation when both layouts pass, validation passes and no limit event, else B",
    )
    dump(path / "plan.json", spec)
    layers = (
        stores.ActionSkillStore(),
        stores.BodyKnowledgeStore(),
        stores.PhysicsLawStore(),
        stores.LearningExperienceStore(),
    )
    p0 = meta.MetaImprover()
    results, reference = discovery(ledger, layers, p0)
    p1, g1 = gate(ledger, layers, p0, 1, [c for c, _ in results])
    consolidate(layers, results)
    dev = transfer(ledger, layers, p1, reference)
    p2, g2 = gate(ledger, layers, p1, 2, dev)
    lineage = dict(
        programs=[asdict(p) for p in (p0, p1, p2)],
        hashes=[p.sha for p in (p0, p1, p2)],
        gates=[g1, g2],
        promotions=sum(int(g["promoted"]) for g in (g1, g2)),
    )
    root = stores.publish(path, layers, lineage)
    if stores.publish(lib, layers, lineage) != root:
        raise ValueError("divergent knowledge snapshots")
    ledger.log("freeze", dict(root=root, hashes=lineage["hashes"]))
    if spec["code"] != code() or protect() != trusted:
        raise ValueError("implementation drift")
    # First creation of held-out cases is after publication of both gate records.
    from .heldout import evaluate

    evaluate(ledger, stores.load(lib, root))
    if spec["code"] != code() or protect() != trusted:
        raise ValueError("implementation drift")
    from . import recount

    budget = recount.account(ledger.rows)
    dump(path / "budget.json", budget)
    shutil.copyfile(HERE / "recount.py", path / "recount.py")
    manifest = dict(
        spec,
        root=root,
        files={f.name: file_sha(f) for f in path.iterdir() if f.is_file()},
    )
    dump(path / "manifest.json", manifest)
    results = recount.audit(path)
    dump(path / "results.json", results)
    return dict(
        run_id=run_id,
        knowledge=root,
        steps=budget["steps"],
        promotions=lineage["promotions"],
    )
