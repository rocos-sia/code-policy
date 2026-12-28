"""Registered, fail-closed, offline study. V8 assets are read only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import mujoco
import numpy as np
from ..v7_1.baseline import sha, read, write, now, digest
from ..v7_2 import host as frozen_host, protocol as frozen_protocol
from ..v8.host import HISTORY
from ..v8.study import baseline, inventory, table, witness
from . import evolve, host, learner, recount, stats, teacher, world

SOURCE = Path(__file__).resolve().parent
LOG = Path("logs/rsi-v8-1")
LIB = Path("skill_library/v8_1")
BASE = dict(gate=8110000, dev=8120000, promo=8130000, sealed=8150000)
REPS = dict(gate=4, dev=3, promo=3, sealed=10)
GATE = {
    m: evolve.ARMS[m]
    for m in ("always_parametric", "no_switch_adaptive", learner.ES, learner.BC)
}
GATE[learner.SAFE] = evolve.ARMS["always_safe_rl"]


def frozen_v8():
    folders = [
        Path(k) for k in ("franka_rsi/rsi/v8", "skill_library/v8", "logs/rsi-v8")
    ]
    files = [p for folder in folders for p in folder.rglob("*") if p.is_file()]
    files += [
        p
        for p in Path("tests").glob("test_v8_*.py")
        if not p.name.startswith("test_v8_1_")
    ]
    files.append(Path("docs/RSI_V8_REPORT.md"))
    return {str(p): sha(p) for p in sorted(files)}


def declare(root, development_only):
    if (
        any(
            k != "1"
            for k in [
                os.getenv(n)
                for n in (
                    "PYTHONNOUSERSITE",
                    "PYTHONDONTWRITEBYTECODE",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                )
            ]
        )
        or os.getenv("MUJOCO_GL") != "egl"
    ):
        raise ValueError("unregistered runtime")
    frozen = frozen_v8()
    before = LOG / "preflight/v8.before.sha256"
    if (
        before.exists()
        and {line[66:]: line[:64] for line in before.read_text().splitlines()} != frozen
    ):
        raise ValueError("V8 changed")
    write(root / "v8_inventory.json", frozen)
    for path in SOURCE.glob("*.py"):
        shutil.copyfile(path, root / "source" / path.name)
    for name in ("recount.py", "negative_controls.py"):
        shutil.copyfile(SOURCE / name, root / name)
    witness(
        root / "manifest.json",
        dict(
            utc=now(),
            run_id=root.name,
            dev_only=development_only,
            baseline="1f6563d1863fab3ea534a67c1d6a5b4bd5c13d97",
            t0=baseline(),
            v8_sha256=sha(root / "v8_inventory.json"),
            source=inventory(root / "source"),
            prior_sha256=sha(HISTORY),
            K=host.KNOWLEDGE,
            env={
                k: os.getenv(k)
                for k in (
                    "PYTHONNOUSERSITE",
                    "PYTHONDONTWRITEBYTECODE",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MUJOCO_GL",
                )
            },
            python=sys.executable,
            version=sys.version,
            numpy=np.__version__,
            mujoco=mujoco.__version__,
            budget=host.BUDGET,
            base=BASE,
            repetitions=REPS,
            methods=evolve.ARMS,
            gate=GATE,
            chains=5,
            arms=list(stats.METHODS),
            tasks=world.TASKS,
            sampling="base+1000*chain+100*task+10*perturbation+rep. 0-based except chains 1-5. drift 3/5 frames, new 1/3/5. 100*config+layout. 0 probe, 10 validation, 11 retry, 20/21 fixed finals, 30+ordinal support.",
            gate_rule="C strict <55% for parametric and no_switch on gate, parametric and U0 on Dev. 20 matched A/C probe traces identical. Independent D reference >=18/20 on 8109000..19. D excluded from all development.",
            promotion="Each chain paired Dev A/B/C. Three candidate trees per chain, proposal seed dev+1000*chain+800. Max Promo StrictPass then min total steps. Exact tie retains parent.",
            holdout="17 physical arms. hold-i disables parametric to Safe-RL switching in chain-i. Frozen deployments reset after each configuration. No writeback.",
            physics="200 Hz MuJoCo, 20 Hz observations. First sum of contact norms >=15 N vetoes. External timeout 1600 steps. 61 consecutive detached locked samples, abs error <=5 mm, speed <=5 mm/s, stop <=1e-7 N. Probe 650, ES 1350, CEM/BC 1500 maximum support.",
            strict="Probe complete, latest validation and both finals successful. Any timeout, force_limit, forbidden_collision or bounds in any phase vetoes. Controlled releases are charged. Safe-SR mean of two final indicators.",
            rescue="First public validation rejected, route switched and strict pass. Denominator all first public rejections. Report unconditional paired rescue and conditional ratio, NA on zero denominator.",
            bootstrap="10000 paired percentile draws within each task x perturbation cell, seeds reset per scope, sorted configurations, five equal weights before contrasts. Saving = comparator minus child. Other contrasts child minus comparator.",
            bootstrap_seed=stats.BOOTSTRAP_SEED,
            scopes=stats.SCOPES,
            metrics=stats.METRICS,
        ),
    )


def configs(stage, chain=0, *, root=None):
    if stage == "sealed":
        if root is None or chain:
            raise PermissionError("controlled opening only")
        open_once(root)
    elif (stage == "gate" and chain) or (stage != "gate" and chain not in range(1, 6)):
        raise ValueError("invalid split")
    return [
        dict(
            stage=stage,
            chain=chain,
            task=t,
            perturbation=p,
            config=BASE[stage] + 1000 * chain + 100 * i + 10 * s + j,
            device="unknown" if s else "unit-46",
            delay=(1, 3, 5)[j % 3] if s else (3, 5)[j % 2],
        )
        for i, t in enumerate("ABCD" if stage == "sealed" else "ABC")
        for s, p in enumerate(("drift", "new"))
        for j in range(REPS[stage])
    ]


def reference(root):
    records = []
    for i in range(20):
        c = world.scene(dict(task="D", config=8109000 + i, delay=(1, 3, 5)[i % 3]), 10)
        for early in [False, True] if not i else [False]:
            r, t = teacher.solve(c, early)
            path = f"traces/ref-{i}-{int(early)}.npz"
            records.append(
                dict(
                    r,
                    scene=c,
                    early=early,
                    trace=path,
                    trace_sha256=host.save_npz(root / path, t),
                )
            )
    write(root / "reference.json", records)
    require_reference(root)


def require_reference(root):
    ref = read(root / "reference.json")
    positive = [r for r in ref if not r["early"]]
    if (
        len(positive) != 20
        or sum(r["reason"] == "success" for r in positive) < 18
        or any(r["reason"] == "success" for r in ref if r["early"])
    ):
        raise ValueError("independent reference gate failed")


def indistinguishable(root):
    pairs = []
    for j in range(20):
        trials = []
        for task in "AC":
            c = world.scene(
                dict(task=task, config=8107000 + j, delay=(1, 3, 5)[j % 3]), 0
            )
            e, t = world.roll(c, learner.ActiveShortProbe(), limit=650)
            path = f"traces/twin-{j}-{task}.npz"
            trials.append(
                dict(
                    e,
                    scene=c,
                    trace=path,
                    trace_sha256=host.save_npz(root / path, t),
                    max_travel=max(row[0] for row in t["checks"]),
                    public=digest([t["obs"], np.array(t["action"]).tolist()]),
                )
            )
        pairs.extend(trials)
        if trials[0]["public"] != trials[1]["public"] or any(
            r["reason"] != "probe_complete" or r["max_travel"] > 0.022 for r in trials
        ):
            raise ValueError("distinguishable short pulse")
    write(root / "matched_probes.json", pairs)


def gate(root, workers):
    ds = host.batch(root, configs("gate"), GATE, workers)
    rows = []
    for scope in ("A", "B", "C", "BC", "ABC"):
        for method in GATE:
            group = [d for d in ds if d["task"] in scope and d["method"] == method]
            totals = {
                k: sum(d[k] for d in group)
                for k in (
                    "steps",
                    "teacher_steps",
                    "hard_overload",
                    "shield_abort",
                    "warnings",
                    "timeout",
                    "train_hard",
                    "train_abort",
                )
            }
            rows.append(
                dict(
                    scope=scope,
                    method=method,
                    n=len(group),
                    strict=sum(d["strict"] for d in group) / len(group),
                    safe_sr=sum(d["safe_sr"] for d in group) / len(group),
                    **totals,
                )
            )
    table(root / "stage1_safe_rl_ablation.csv", rows)
    if any(
        r["strict"] >= 0.55
        for r in rows
        if r["scope"] == "C"
        and r["method"] in ("always_parametric", "no_switch_adaptive")
    ):
        raise RuntimeError("gate ceiling")


def evolve_chains(root, workers):
    lib = LIB / root.name
    write(lib / "K.json", host.KNOWLEDGE)
    write(lib / "U0.json", evolve.U0)
    dev = host.batch(
        root,
        [c for i in range(1, 6) for c in configs("dev", i)],
        {m: evolve.ARMS[m] for m in ("U0", "always_parametric", "always_safe_rl")},
        workers,
    )
    rates = {
        m: float(
            np.mean([r["strict"] for r in dev if r["method"] == m and r["task"] == "C"])
        )
        for m in ("U0", "always_parametric", "always_safe_rl")
    }
    write(root / "dev_ceiling.json", rates)
    if max(rates["U0"], rates["always_parametric"]) >= 0.55:
        raise RuntimeError("Dev ceiling")
    arms = evolve.ARMS.copy()
    lineage = {}
    diffs = {}
    for i, name in enumerate(stats.CHAINS, 1):
        dev_examples = evolve.examples([r for r in dev if r["chain"] == i])
        write(lib / f"{name}-experience.json", dev_examples)
        seed = BASE["dev"] + i * 1000 + 800
        candidates = evolve.proposals(dev_examples, seed)
        write(root / f"{name}-candidates.json", candidates)
        options = {"U0": evolve.U0, **candidates}
        promo = host.batch(root, configs("promo", i), options, workers)
        verdict = evolve.promote(promo)
        winner = verdict["winner"]
        print(name, winner, verdict["scores"][winner], flush=True)
        arms[name] = options[winner]
        arms[f"hold-{i}"] = dict(arms[name], disable_switch=True)
        lineage[name] = dict(seed=seed, candidates=candidates, **verdict)
        diffs[name] = evolve.differences(promo)
        write(lib / f"{name}.json", arms[name])
    write(root / "stage2_5chain_lineage.json", lineage)
    write(root / "stage2_parent_child_diffs.json", diffs)
    return arms, dev


def publish(root, dev):
    lib = LIB / root.name
    index = {}
    # Fixed selection order independent of success. Two trained skills allow A-B-A rollback.
    for key in ("B", "C"):
        d = next(
            d
            for d in dev
            if d["stage"] == "dev"
            and d["method"] == "always_safe_rl"
            and d["task"] == key
            and d["weights"]
            and any(d["theta"])
        )
        info = d["weights"]
        src = root / info["path"]
        if sha(src) != info["sha256"] or d["teacher_steps"]:
            raise ValueError("Dev weight digest")
        shutil.copyfile(src, lib / src.name)
        item = dict(
            kind="code_plus_residual",
            route=learner.SAFE,
            source=d["config"],
            base=d["base"],
            policy=d["active"],
            weights=src.name,
            sha256=info["sha256"],
        )
        write(lib / f"skill-{key}.json", item)
        index[key] = item
    write(lib / "index.json", index)
    shutil.copytree(lib, root / "knowledge")


def check_library(root):
    lib = LIB / root.name
    pinned = read(root / "freeze.json")["library"]
    if inventory(lib) != pinned or inventory(root / "knowledge") != pinned:
        raise ValueError("skill digest")
    return lib


def cold(root, key):
    data = read(check_library(root) / "index.json")[key]
    path = LIB / root.name / data["weights"]
    if sha(path) != data["sha256"]:
        raise ValueError("model digest")
    with np.load(path, allow_pickle=False) as z:
        weights = {"theta": z["theta"]}
    ep = next(
        r
        for r in recount.stream(root / "episodes.jsonl")
        if r["stage"] == "dev"
        and r["method"] == "always_safe_rl"
        and r["config"] == data["source"]
        and r["layout"] == 20
    )
    controller = learner.Controller(
        data["base"], data["route"], weights, data["policy"]
    )
    result, t = world.roll(ep["scene"], controller)
    with np.load(root / ep["trace"], allow_pickle=False) as old:
        if any(not np.array_equal(old[k], v) for k, v in t.items()):
            raise ValueError("cold replay mismatch")
    return dict(
        pid=os.getpid(),
        skill=key,
        action=digest(np.asarray(t["action"]).tolist()),
        **result,
    )


def rollback(root):
    records = [
        json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "franka_rsi.rsi.v8_1",
                    "cold-check",
                    "--run-id",
                    root.name,
                    "--skill",
                    key,
                ]
            )
        )
        for key in "BCB"
    ]
    if (
        len({r["pid"] for r in records}) != 3
        or records[0]["action"] != records[-1]["action"]
    ):
        raise ValueError("rollback")
    write(root / "cold.json", records)


def regression(root, workers):
    # Dispatch by old registry entry outside the adaptation interface. Every
    # new version retains the same frozen pre-V8 implementation and weights.
    jobs = []
    for i, arm in enumerate(("U0", *recount.CHAINS)):
        check_library(root)
        for j, c in enumerate(frozen_protocol.old_cases()):
            seed = 8140000 + j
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
        or m["prior_sha256"] != sha(HISTORY)
        or m["source"] != inventory(root / "source")
        or m["source"] != {p.name: sha(p) for p in SOURCE.glob("*.py")}
        or sha(root / "v8_inventory.json") != m["v8_sha256"]
        or frozen_v8() != read(root / "v8_inventory.json")
    ):
        raise ValueError("source or baseline drift")


def freeze(root, arms):
    verify_sources(root)
    files = {
        p.name: sha(p) for p in root.iterdir() if p.is_file() and p.suffix != ".jsonl"
    }
    prefix = {
        p.name: dict(size=p.stat().st_size, sha256=sha(p)) for p in root.glob("*.jsonl")
    }
    witness(
        root / "freeze.json",
        dict(
            utc=now(),
            manifest_sha256=sha(root / "manifest.json"),
            arms=arms,
            library=inventory(LIB / root.name),
            hashes=files,
            prefix=prefix,
        ),
    )


def verify_freeze(root):
    verify_sources(root)
    lib = check_library(root)
    f = read(root / "freeze.json")
    recount.verify_hashes(root.resolve(), f["hashes"])
    for name, item in f["prefix"].items():
        with (root / name).open("rb") as file:
            if hashlib.sha256(file.read(item["size"])).hexdigest() != item["sha256"]:
                raise ValueError("pre-opening ledger changed")
    if set(f["arms"]) != set(stats.METHODS):
        raise ValueError("arm set")
    for i, m in enumerate(stats.CHAINS, 1):
        if read(lib / f"{m}.json") != f["arms"][m] or f["arms"][f"hold-{i}"] != dict(
            f["arms"][m], disable_switch=True
        ):
            raise ValueError("policy pairing")
    return f["arms"]


def lockpaths(root):
    return [LOG / "SEALED.lock", LIB / "SEALED.lock", root / "sealed_lock.json"]


def open_once(root):
    if (
        any(p.exists() for p in lockpaths(root))
        or read(root / "manifest.json")["dev_only"]
    ):
        raise PermissionError("Sealed unavailable")
    verify_freeze(root)
    require_reference(root)
    if (
        len(read(root / "cold.json")) != 3
        or len((root / "old_skill_regression.csv").read_text().splitlines()) != 55
    ):
        raise PermissionError("pre-open checks missing")
    payload = dict(
        utc=now(),
        run_id=root.name,
        freeze_sha256=sha(root / "freeze.json"),
        cold=sha(root / "cold.json"),
        old=sha(root / "old_skill_regression.csv"),
    )
    for p in lockpaths(root):
        witness(p, payload)
        p.chmod(0o444)
    print("Exclusive Sealed opening", payload, flush=True)


def budget(root):
    totals = {}

    def add(store, k, r):
        item = store.setdefault(k, dict(episodes=0, steps=0, teacher_steps=0))
        item["episodes"] += 1
        item["steps"] += r["steps"]
        item["teacher_steps"] += r.get("teacher_steps", 0)

    for row in recount.stream(root / "episodes.jsonl"):
        add(totals, row["stage"], row)
    write(root / "budget.json", totals)
    aux = {}
    for key in ("reference", "cold", "matched_probes"):
        if (root / f"{key}.json").is_file():
            for row in read(root / f"{key}.json"):
                add(aux, key, row)
    for row in recount.stream(root / "old_episodes.jsonl"):
        add(aux, "legacy", row)
    write(root / "auxiliary_budget.json", aux)


def seal(root, workers):
    arms = verify_freeze(root)
    records = host.batch(root, configs("sealed", root=root), arms, workers)
    witness(
        root / "receipt.json",
        dict(
            utc=now(),
            lock_sha256=sha(root / "sealed_lock.json"),
            decisions=len(records),
            hashes={p.name: sha(p) for p in root.glob("*.jsonl")},
        ),
    )
    budget(root)
    table(
        root / "stage3_sealed_results.csv",
        [{k: d[k] for k in host.FIELDS} for d in records],
    )
    write(root / "sealed_diffs.json", evolve.differences(records))
    effects = stats.compute(records)
    table(root / "effects.csv", effects)
    table(root / "route_switch_matrix.csv", stats.matrix(records))
    stats.plot(root, records, effects)


def audit(root):
    arms = verify_freeze(root)
    require_reference(root)
    lock = read(root / "sealed_lock.json")
    if (
        any(read(p) != lock for p in lockpaths(root))
        or lock["cold"] != sha(root / "cold.json")
        or lock["old"] != sha(root / "old_skill_regression.csv")
    ):
        raise ValueError("lock chain")
    ds = list(recount.stream(root / "decisions.jsonl"))
    lineage = read(root / "stage2_5chain_lineage.json")
    diffs = read(root / "stage2_parent_child_diffs.json")
    for i, m in enumerate(stats.CHAINS, 1):
        dev = [d for d in ds if d["stage"] == "dev" and d["chain"] == i]
        promo = [d for d in ds if d["stage"] == "promo" and d["chain"] == i]
        seed = BASE["dev"] + 1000 * i + 800
        proposed = evolve.proposals(evolve.examples(dev), seed)
        verdict = evolve.promote(promo)
        if (
            lineage[m] != dict(seed=seed, candidates=proposed, **verdict)
            or arms[m] != {"U0": evolve.U0, **proposed}[verdict["winner"]]
            or diffs[m] != evolve.differences(promo)
        ):
            raise ValueError("promotion")
    for d in ds:
        m = d["method"]
        if d["stage"] == "gate":
            p = GATE[m]
        elif d["stage"] == "promo" and m != "U0":
            p = lineage[f"chain-{d['chain']}"]["candidates"][m]
        else:
            p = arms[m]
        router = evolve.FailureTriggeredRouter(p)
        action = router.failure(d["initial"], d["signature"]) if d["failed"] else "keep"
        if (
            digest(p) != d["policy_sha256"]
            or router.initial(d["probe"]) != d["initial"]
            or action != d["action"]
            or digest([host.KNOWLEDGE, d["prior"]]) != d["knowledge"]
        ):
            raise ValueError("deployment")
        if d["weights"] and sha(root / d["weights"]["path"]) != d["weights"]["sha256"]:
            raise ValueError("residual digest")
    for rows in (
        read(root / "reference.json"),
        read(root / "matched_probes.json"),
        recount.stream(root / "old_episodes.jsonl"),
    ):
        for ep in rows:
            if sha(root / ep["trace"]) != ep["trace_sha256"]:
                raise ValueError("auxiliary trace")
    return recount.audit(root)


def run(root, workers, dev_only=False):
    if not dev_only and any(p.exists() for p in lockpaths(root)):
        raise PermissionError("Sealed already consumed")
    root.mkdir(parents=True, exist_ok=False)
    (LIB / root.name).mkdir(parents=True, exist_ok=False)
    for d in ("traces", "source", "weights"):
        (root / d).mkdir()
    declare(root, dev_only)
    if not dev_only:
        reference(root)
    indistinguishable(root)
    gate(root, workers)
    arms, dev = evolve_chains(root, workers)
    publish(root, dev)
    freeze(root, arms)
    rollback(root)
    regression(root, workers)
    if dev_only:
        budget(root)
        return
    seal(root, workers)
    write(root / "audit.json", audit(root))
    for tool, out in [
        ("recount.py", "independent.json"),
        ("negative_controls.py", "negative_controls.json"),
    ]:
        write(
            root / out,
            json.loads(subprocess.check_output([sys.executable, "-I", root / tool])),
        )
