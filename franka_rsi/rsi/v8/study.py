"""Registered, fail-closed study. Review and rendering never call the opener."""

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import mujoco
import numpy as np
from ..v7_1.baseline import now, read, write, git, digest, sha
from ..v7_2 import host as frozen_host, protocol as frozen_protocol
from . import evolve, host, learner, recount, teacher, world

LOG = Path("logs/rsi-v8")
LIB = Path("skill_library/v8")
SOURCE = Path(__file__).resolve().parent
BASES = dict(Gate=8810000, Dev=8820000, Promo=8830000, Sealed=8850000)
SPEEDS = (0.003, 0.0038, 0.0043, 0.0052, 0.006, 0.007)


def witness(file, payload):
    with file.open("x") as f:
        json.dump(payload, f, allow_nan=False, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(file.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def inventory(root):
    return {
        f.relative_to(root).as_posix(): sha(f)
        for f in sorted(root.rglob("*"))
        if f.is_file()
    }


def table(file, rows):
    with file.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def baseline():
    if git("rev-parse", "HEAD") != recount.BASELINE:
        raise ValueError("baseline")
    git("diff", "--exit-code", "HEAD")
    t0 = read("logs/rsi-v7/t0.json")
    if len(t0) != 470 or any(sha(k) != v for k, v in t0.items()):
        raise ValueError("T0")
    return digest(t0)


def declare(root):
    write(
        root / "manifest.json",
        dict(
            baseline=recount.BASELINE,
            t0=baseline(),
            registered_at=now(),
            source={p.name: sha(p) for p in SOURCE.glob("*.py")},
            python=sys.version,
            interpreter=sys.executable,
            mujoco=mujoco.__version__,
            numpy=np.__version__,
            env={
                k: os.getenv(k)
                for k in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MUJOCO_GL",
                    "PYTHONNOUSERSITE",
                    "PYTHONDONTWRITEBYTECODE",
                )
            },
            prior=host.KNOWLEDGE,
            prior_sha256=sha(host.HISTORY),
            methods=host.ARMS,
            tasks=world.TASKS,
            base=BASES,
            replications=dict(Gate=4, Dev=3, Promo=3, Sealed=10),
            strata=recount.PERTURBATIONS,
            chains=5,
            formula="base+1000*chain+100*task+10*stratum+rep. layout = 100*config+j. proposal seed = chain base + 800",
            unseen="last family only at independent privileged reference and Sealed",
            devices="unit-46 drift 1 to 3/5 ticks, new device no calibration 1/3/5 ticks",
            reference="8809000..8809019, >=18/20 success, plus early late slow controls on first fixture",
            eligibility="Gate nonlinear_slot fixed_prior and one-pulse parametric and each single-probe speed <60%, best learned strictly better. Check independent Dev as well.",
            sensitivity=SPEEDS,
            physics_hz=200,
            policy_hz=20,
            force_n=15,
            stable_steps=61,
            timeout=1600,
            horizons="650 short release. supervised student stops sampling at preceding tool peak >=8.5 N. support max determined before each rollout. All teacher rollout steps billed. ES 2 x 3 x 1350 max.",
            budgets=[16000, 3200],
            validation=10,
            final=[20, 21],
            strict="validation and BOTH finals successful, all support complete, no overlimit or timeout. Fallback cannot reverse a violation.",
            selection="strict count descending then physical steps and teacher steps ascending, ties U0 compact balanced cautious",
            bootstrap=10000,
            seed=880401,
            stratification="task x perturbation with replacement. Equal-weight chain mean inside configuration.",
            endpoints="U1 minus baseline StrictPass, final Safe-SR, appropriate route and baseline minus U1 total steps and teacher steps. Percentile 95% CI. No multiplicity correction.",
            criteria="Positive lower strict bound for evidence of improved pass rate. A separate savings claim requires its own positive lower bound.",
        ),
    )
    for p in SOURCE.glob("*.py"):
        shutil.copyfile(p, root / "source" / p.name)
    for name in ("recount.py", "negative_controls.py"):
        shutil.copyfile(SOURCE / name, root / name)


def _open(root):
    verify_freeze(root)
    if not (root / "reference.json").is_file():
        raise PermissionError("no independent reference")
    if (
        len(
            [
                r
                for r in read(root / "reference.json")
                if r["mode"] == "normal" and r["reason"] == "success"
            ]
        )
        < 18
    ):
        raise PermissionError("reference incomplete")
    payload = dict(
        run_id=root.name,
        opened_at=now(),
        freeze_sha256=sha(root / "freeze.json"),
        seed=BASES["Sealed"],
        cold=sha(root / "cold.json"),
        old=sha(root / "old_skill_regression.csv"),
    )
    for file in lockpaths(root):
        witness(file, payload)


def _configs(split, chain=0, *, root=None):
    if split == "Sealed":
        if root is None or chain != 0:
            raise PermissionError("exclusive opening required")
        _open(root)
    elif chain not in range(6):
        raise PermissionError("chain")
    base = BASES[split] + 1000 * chain
    n = {"Dev": 3, "Promo": 3, "Gate": 4, "Sealed": 10}[split]
    for i, t in enumerate(world.TASKS if split == "Sealed" else world.TASKS[:3]):
        for s, group in enumerate(recount.PERTURBATIONS):
            for j in range(n):
                yield dict(
                    split=split,
                    chain=chain,
                    config=base + 100 * i + 10 * s + j,
                    task=t,
                    perturbation=group,
                    delay=(1, 3, 5)[j % 3] if s else (3, 5)[j % 2],
                    device="unknown" if s else "unit-46",
                )


def development(split, chain=0):
    if split not in ("Gate", "Dev", "Promo") or (
        chain not in range(1, 6) if split != "Gate" else chain != 0
    ):
        raise PermissionError("not a development split")
    return list(_configs(split, chain))


def reference(root):
    results = []
    for i in range(20):
        c = world.scene(
            dict(task=world.TASKS[-1], config=8809000 + i, delay=(1, 3, 5)[i % 3]), 10
        )
        for mode in ("normal", "early", "late", "slow") if not i else ("normal",):
            ep, trace = teacher.reference(c, mode)
            host.save_trace(root, ep, trace, f"reference-{i}-{mode}")
            results.append(dict(ep, case=c, mode=mode))
    write(root / "reference.json", results)
    if sum(r["reason"] == "success" and r["mode"] == "normal" for r in results) < 18:
        raise RuntimeError("reference solvability gate")


def speed_control(payload):
    root, cfg, v = payload
    ctrl = learner.ActiveShortProbe(host.DEFAULT["travel"], host.DEFAULT["speed"])
    rows = []
    base = None
    for j in (0, 10, 20, 21):
        c = world.scene(cfg, j)
        ep, t = world.roll(
            c, learner.Controller(base) if j else ctrl, limit=1600 if j else 650
        )
        if not j:
            base = learner.parametric_law(
                ctrl.features(), host.prior(cfg["device"])[0], host.KNOWLEDGE
            )
            base.update(speed=v, crawl=min(v, 0.004))
        host.save_trace(root, ep, t, f"sweep-{cfg['config']}-{v}-{j}")
        rows.append(dict(ep, layout=j, case=c))
    return dict(
        config=cfg["config"],
        speed=v,
        base=base,
        episodes=rows,
        strict=int(all(e["reason"] in recount.SUCCESS for e in rows)),
        steps=sum(e["steps"] for e in rows),
    )


def gate(root, workers):
    gate_cases = development("Gate")
    methods = (*recount.ALWAYS, "fixed_prior")
    records = host.batch(root, gate_cases, {k: host.ARMS[k] for k in methods}, workers)
    with ProcessPoolExecutor(workers) as pool:
        controls = list(
            pool.map(
                speed_control,
                [
                    (root, c, v)
                    for c in gate_cases
                    if c["task"] == world.TASKS[2]
                    for v in SPEEDS
                ],
            )
        )
    write(root / "linear_sweep.json", controls)
    rows = []
    for task in world.TASKS[:3]:
        for method in methods:
            group = [r for r in records if r["task"] == task and r["method"] == method]
            rows.append(
                dict(
                    task=task,
                    method=method,
                    n=len(group),
                    strict=sum(r["strict"] for r in group) / len(group),
                    steps=sum(r["steps"] for r in group),
                )
            )
    for v in SPEEDS:
        group = [r for r in controls if r["speed"] == v]
        rows.append(
            dict(
                task=world.TASKS[2],
                method=f"one_pulse_{v}",
                n=len(group),
                strict=sum(r["strict"] for r in group) / len(group),
                steps=sum(r["steps"] for r in group),
            )
        )
    table(root / "stage1_nonceiling_check.csv", rows)
    rates = {r["method"]: r["strict"] for r in rows if r["task"] == world.TASKS[2]}
    print("Gate", rates, flush=True)
    learned = recount.ALWAYS[1:]
    best = max(v for k, v in rates.items() if k not in learned)
    if best >= 0.6 or best >= max(rates[k] for k in learned):
        raise RuntimeError("ceiling or no learned gain")


def pairs(records):
    groups = {}
    for d in records:
        x = groups.setdefault(d["config"], dict(signature=d["signature"], outcomes={}))
        if x["signature"] != d["signature"]:
            raise ValueError("unmatched probe")
        x["outcomes"][d["route"]] = {k: d[k] for k in evolve.METRICS}
    return list(groups.values())


def evolve_chains(root, workers):
    lib = LIB / root.name
    write(lib / "U0.json", host.ARMS["U0"])
    write(lib / "K.json", host.KNOWLEDGE)
    methods = {m: host.ARMS[m] for m in recount.ALWAYS}
    dev = host.batch(
        root, [c for i in range(1, 6) for c in development("Dev", i)], methods, workers
    )
    rates = {}
    for m in methods:
        group = [r for r in dev if r["method"] == m and r["task"] == world.TASKS[2]]
        rates[m] = sum(r["strict"] for r in group) / len(group)
    write(root / "dev_ceiling.json", rates)
    if rates["always_parametric"] >= min(0.6, max(rates.values())):
        raise RuntimeError("Dev ceiling or no learned gain")
    lineage = {}
    diffs = {}
    arms = host.ARMS.copy()
    for i, arm in enumerate(recount.CHAINS, 1):
        records = [d for d in dev if d["chain"] == i]
        examples = pairs(records)
        seed = BASES["Dev"] + 1000 * i + 800
        candidates = evolve.proposals(examples, seed)
        write(lib / f"{arm}-experience.json", examples)
        write(root / f"{arm}-candidates.json", candidates)
        trial = {"U0": host.ARMS["U0"], **candidates}
        promo = host.batch(root, development("Promo", i), trial, workers)
        verdict = evolve.gate(promo)
        winner = verdict["winner"]
        print(arm, winner, flush=True)
        arms[arm] = trial[winner]
        lineage[arm] = dict(seed=seed, **verdict, candidates=candidates)
        diffs[arm] = evolve.compare(promo, winner)
        write(lib / f"{arm}.json", arms[arm])
    write(root / "stage2_5chain_lineage.json", lineage)
    write(root / "stage2_parent_child_diffs.json", diffs)
    return arms, dev


def publish(root, dev):
    """Only Dev artifacts can become reusable skills. Sealed scratch stays in logs."""
    lib = LIB / root.name
    if any(d["split"] != "Dev" for d in dev):
        raise ValueError("not Dev")
    index = {}
    for m in recount.ALWAYS[1:]:
        d = next(
            d
            for d in dev
            if d["method"] == m and d["weights"] and d["task"] == world.TASKS[2]
        )
        w = d["weights"]
        src = root / "weights" / w["weights"]
        if sha(src) != w["sha256"]:
            raise ValueError("modified residual")
        shutil.copyfile(src, lib / w["weights"])
        item = dict(kind="code_plus_residual", base=d["base"], source=d["config"], **w)
        write(lib / f"{d['route']}.json", item)
        index[d["route"]] = item
    write(lib / "index.json", index)
    shutil.copytree(lib, root / "knowledge")


def check_library(root):
    freeze = read(root / "freeze.json")
    lib = LIB / root.name
    if (
        inventory(lib) != freeze["library"]
        or inventory(root / "knowledge") != freeze["library"]
    ):
        raise ValueError("changed skill store")
    return lib


def cold(root, route):
    """Re-use Dev weights read-only in an independent interpreter."""
    lib = check_library(root)
    if route not in evolve.ROUTES[1:]:
        raise ValueError(route)
    data = read(lib / f"{route}.json")
    path = lib / data["weights"]
    if sha(path) != data["sha256"]:
        raise ValueError("weight digest")
    with np.load(path, allow_pickle=False) as src:
        model = {k: np.array(v) for k, v in src.items()}
    # Exact same nonsealed layout. Compare every command and sampled pose.
    row = next(
        r
        for r in recount.stream(root / "episodes.jsonl")
        if r["split"] == "Dev"
        and r["config"] == data["source"]
        and r["method"] == recount.ALWAYS[evolve.ROUTES.index(route)]
        and r["layout"] == 20
    )
    ep, t = world.roll(row["case"], learner.Controller(data["base"], model))
    with np.load(root / row["trace"], allow_pickle=False) as src:
        for k in ("action", "qpos", "forces", "checks"):
            if not np.array_equal(t[k], src[k]):
                raise ValueError("cold mismatch " + k)
    return dict(
        pid=os.getpid(),
        route=route,
        sha256=data["sha256"],
        action=digest([list(a) for a in t["action"]]),
        **ep,
    )


def rollback(root):
    checks = []
    for route in (*evolve.ROUTES[1:], evolve.ROUTES[1]):
        p = root / f"head-{len(checks)}.json"
        witness(p, dict(route=route, previous=checks[-1]["sha256"] if checks else None))
        raw = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "franka_rsi.rsi.v8",
                "cold-check",
                "--run-id",
                root.name,
                "--route",
                read(p)["route"],
            ]
        )
        result = json.loads(raw)
        if result["pid"] == os.getpid():
            raise ValueError("process")
        checks.append(result)
    if checks[0]["action"] != checks[-1]["action"]:
        raise ValueError("rollback")
    write(root / "cold.json", checks)


def regression(root, workers):
    # Dispatch by old registry entry outside the adaptation interface. Every
    # new version retains the same frozen pre-V8 implementation and weights.
    jobs = []
    for i, arm in enumerate(("U0", *recount.CHAINS)):
        check_library(root)
        for j, c in enumerate(frozen_protocol.old_cases()):
            seed = 8840000 + j
            c = dict(c, seed=seed, case=f"{arm}-{seed}")
            jobs.append(
                (root, "legacy", c, arm, dict(mode="learn", policy=host.KNOWLEDGE))
            )
    results = []
    with (
        ProcessPoolExecutor(workers) as pool,
        (root / "old_episodes.jsonl").open("x") as f,
    ):
        for rows, d in pool.map(frozen_host.job, jobs):
            for r in rows:
                f.write(json.dumps(r, allow_nan=False) + "\n")
            r = d["metrics"]
            results.append(
                dict(
                    method=r["arm"],
                    task=r["kind"],
                    config=r["seed"],
                    strict=r["strict"],
                    steps=r["total"],
                    unsafe=r["unsafe"],
                    teacher_steps=0,
                    retained=True,
                )
            )
    table(root / "old_skill_regression.csv", results)
    for j, r in enumerate(results):
        base = results[j % 9]
        if r["strict"] < base["strict"] or r["unsafe"] > base["unsafe"]:
            raise ValueError("old regression")


def verify_sources(root):
    m = read(root / "manifest.json")
    if (
        m["t0"] != baseline()
        or sha(host.HISTORY) != m["prior_sha256"]
        or m["source"] != inventory(root / "source")
        or m["source"] != {p.name: sha(p) for p in SOURCE.glob("*.py")}
    ):
        raise ValueError("registered code changed")


def freeze(root, arms):
    verify_sources(root)
    lib = inventory(LIB / root.name)
    if lib != inventory(root / "knowledge"):
        raise ValueError("knowledge copy")
    pinned = {
        p.name: sha(p) for p in root.glob("*") if p.is_file() and p.suffix != ".jsonl"
    }
    for folder in ("source", "knowledge"):
        pinned.update({f"{folder}/{k}": v for k, v in inventory(root / folder).items()})
    prefix = {
        p.name: dict(size=p.stat().st_size, sha256=sha(p)) for p in root.glob("*.jsonl")
    }
    witness(
        root / "freeze.json",
        dict(frozen_at=now(), arms=arms, library=lib, hashes=pinned, prefix=prefix),
    )


def verify_freeze(root):
    verify_sources(root)
    lib = check_library(root)
    f = read(root / "freeze.json")
    recount.verify_hashes(root.resolve(), f["hashes"])
    for name, entry in f["prefix"].items():
        with (root / name).open("rb") as handle:
            if recount.sha(handle.read(entry["size"])) != entry["sha256"]:
                raise ValueError("pre-seal prefix changed")
    if set(f["arms"]) != set(recount.METHODS):
        raise ValueError("arms")
    for arm in ("U0", *recount.CHAINS):
        if read(lib / f"{arm}.json") != f["arms"][arm]:
            raise ValueError("policy")
    return f["arms"]


def lockpaths(root):
    return [LOG / "SEALED.lock", LIB / "SEALED.lock", root / "sealed_lock.json"]


def sealed(root, workers):
    arms = verify_freeze(root)
    records = host.batch(root, list(_configs("Sealed", root=root)), arms, workers)
    verify_freeze(root)
    diffs = []
    for p in records:
        if p["method"] != "U0":
            continue
        for d in records:
            if d["method"] in recount.CHAINS and d["config"] == p["config"]:
                if d["knowledge"] != p["knowledge"]:
                    raise ValueError("unpaired K")
                fields = (
                    "signature",
                    "first_route",
                    "route",
                    "strict",
                    "steps",
                    "teacher_steps",
                )
                diffs.append(
                    dict(
                        config=p["config"],
                        arm=d["method"],
                        task=p["task"],
                        U0={k: p[k] for k in fields},
                        U1={k: d[k] for k in fields},
                    )
                )
    write(root / "sealed_diffs.json", diffs)
    witness(
        root / "receipt.json",
        dict(
            completed_at=now(),
            lock=sha(root / "sealed_lock.json"),
            sealed=len(records),
            ledgers={p.name: sha(p) for p in root.glob("*.jsonl")},
        ),
    )


def budget(root):
    totals = {}
    for r in recount.stream(root / "episodes.jsonl"):
        group = totals.setdefault(
            r["split"], dict(steps=0, teacher_steps=0, episodes=0)
        )
        group["episodes"] += 1
        for k in ("steps", "teacher_steps"):
            group[k] += r[k]
    write(root / "budget.json", totals)
    extra = {}
    for name, rows in [
        ("reference", read(root / "reference.json")),
        (
            "linear_sweep",
            [e for r in read(root / "linear_sweep.json") for e in r["episodes"]],
        ),
        ("legacy", list(recount.stream(root / "old_episodes.jsonl"))),
        ("cold", read(root / "cold.json")),
    ]:
        extra[name] = dict(
            episodes=len(rows),
            steps=sum(e["steps"] for e in rows),
            teacher_steps=sum(e.get("teacher_steps", 0) for e in rows),
        )
    write(root / "auxiliary_budget.json", extra)


def audit(root):
    arms = verify_freeze(root)
    receipt = read(root / "receipt.json")
    if receipt["lock"] != sha(root / "sealed_lock.json"):
        raise ValueError("lock")
    recount.verify_hashes(root.resolve(), receipt["ledgers"])
    lock = read(root / "sealed_lock.json")
    if lock["old"] != sha(root / "old_skill_regression.csv") or lock["cold"] != sha(
        root / "cold.json"
    ):
        raise ValueError("regression records")
    ds = list(recount.stream(root / "decisions.jsonl"))
    lineage = read(root / "stage2_5chain_lineage.json")
    diffs = read(root / "stage2_parent_child_diffs.json")
    for i, arm in enumerate(recount.CHAINS, 1):
        dev = [d for d in ds if d["split"] == "Dev" and d["chain"] == i]
        promo = [d for d in ds if d["split"] == "Promo" and d["chain"] == i]
        proposed = evolve.proposals(pairs(dev), BASES["Dev"] + 1000 * i + 800)
        result = evolve.gate(promo)
        if lineage[arm]["candidates"] != proposed or any(
            lineage[arm][k] != v for k, v in result.items()
        ):
            raise ValueError("lineage")
        if evolve.compare(promo, result["winner"]) != diffs[arm]:
            raise ValueError("pairing")
        if arms[arm] != {"U0": host.ARMS["U0"], **proposed}[result["winner"]]:
            raise ValueError("promotion")
    for d in ds:
        if d["method"] in evolve.CANDIDATES:
            p = lineage[recount.CHAINS[d["chain"] - 1]]["candidates"][d["method"]]
        else:
            p = arms[d["method"]]
        if (
            digest(p) != d["policy_sha256"]
            or learner.route(p, d["signature"]) != d["first_route"]
        ):
            raise ValueError("selector")
        w = d["weights"]
        if w and sha(root / "weights" / w["weights"]) != w["sha256"]:
            raise ValueError("weight checksum")
    return recount.audit(root)


def run(root, workers, dev_only=False):
    if not dev_only and any(f.exists() for f in lockpaths(root)):
        raise PermissionError("Sealed already consumed")
    root.mkdir(parents=True, exist_ok=False)
    (LIB / root.name).mkdir(parents=True, exist_ok=False)
    for folder in ("source", "traces", "weights"):
        (root / folder).mkdir()
    declare(root)
    if not dev_only:
        reference(root)
    gate(root, workers)
    arms, dev = evolve_chains(root, workers)
    publish(root, dev)
    freeze(root, arms)
    rollback(root)
    regression(root, workers)
    if dev_only:
        return
    sealed(root, workers)
    budget(root)
    recount.generate(root)
    from . import chart

    chart.render(root)
    write(root / "audit.json", audit(root))
    for tool, out in [
        ("recount.py", "independent.json"),
        ("negative_controls.py", "negative_controls.json"),
    ]:
        write(
            root / out,
            json.loads(subprocess.check_output([sys.executable, "-I", root / tool])),
        )
