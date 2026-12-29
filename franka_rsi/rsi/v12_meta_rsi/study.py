"""Trusted experiment host. Only this module constructs new-task scenes."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import time

import mujoco
import numpy as np

from ..v11_autonomous_rsi import plant
from ..v11_autonomous_rsi.policy import checked
from . import learner, retention, recount
from .protocol import (
    B,
    BASELINE,
    DEV,
    F3,
    PER_STRATUM,
    UNSAFE,
    SUPPORT,
    digest,
    sha,
    sources,
    need,
    read,
    rows,
    write,
    check_freeze,
    checksums,
    config_ids,
    blind_ids,
    summary,
    promote,
    prior_hashes,
)
from .statistics_v12 import ARMS, BOOTSTRAP_SEED, RESAMPLES

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[2]
LOG = ROOT / "logs/rsi-v12/local"
LIB = ROOT / "skill_library/v12"
LOCK = LIB / "sealed_lock.json"


def archive_check():
    subprocess.run(["git", "diff", "--exit-code", BASELINE], cwd=ROOT, check=True)


def freeze():
    archive_check()
    if LOCK.exists():
        raise PermissionError("F3 already opened")
    LOG.mkdir(parents=True, exist_ok=False)
    LIB.mkdir(parents=True, exist_ok=True)
    files = sources(SOURCE)
    frozen = digest(files)
    write(
        LOG / "system_freeze.json",
        dict(SYSTEM_FREEZE_SHA256=frozen, sources=files, time_ns=time.time_ns()),
    )
    for name in files:
        dest = LOG / "frozen" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE / name, dest)
    for name in SUPPORT:
        shutil.copyfile(SOURCE / name, LOG / name)
    (LOG / "traces").mkdir()
    write(
        LOG / "manifest.json",
        dict(
            freeze=frozen,
            baseline=BASELINE,
            B=B,
            dev=DEV,
            blind=F3,
            per_stratum=PER_STRATUM,
            arms=ARMS,
            dev_reps=6,
            promo_reps=4,
            numpy=np.__version__,
            mujoco=mujoco.__version__,
            bootstrap=RESAMPLES,
            bootstrap_seed=BOOTSTRAP_SEED,
            primary="U2 vs U0",
            tools=learner.TOOLS,
            K_start=learner.K_START,
            U0=learner.U0,
            hand=learner.HAND,
            gate="higher strict count, or equal strict and cheaper, with no more unsafe cases",
        ),
    )
    print("SYSTEM_FREEZE_SHA256", frozen, flush=True)
    return verify(frozen)


def verify(frozen):
    return check_freeze(LOG, frozen, SOURCE)


def scene_for(family, seed):
    base, *extra = family.split("+")
    scene = plant.fixture(base, seed)
    if extra:
        param = {"lag": "delay", "ripple": "wave", "recoil": "spring"}[extra[0]]
        scene[param] = plant.fixture(extra[0], seed + 500_000)[param]
    return scene


def decision(frozen, stage, arm, u, seed, family):
    before = verify(frozen)
    if stage == "F3":
        need(
            read(LOCK) == read(LOG / LOCK.name) and read(LOCK)["freeze"] == frozen,
            "unsealed",
        )
    started = time.time_ns()
    scene = scene_for(family, seed)
    key = f"{stage}-{arm}-{seed}"
    episodes = []
    steps = 0
    arrays = []

    def evaluate(policy, role, tool, rep=0):
        nonlocal steps
        checked(policy)
        if steps == B or (episodes and episodes[-1]["reason"] in UNSAFE):
            raise StopIteration
        need(role in ("initial", "candidate", "probe", "teacher", "validation"), "role")
        need(
            (role == "validation" and rep in (1, 2))
            or (role != "validation" and rep == 0),
            "rep",
        )
        if role in ("probe", "teacher"):
            need(not any(e["role"] == role for e in episodes), "extra support")
        # rail() varies friction in the cached model. Restore the same value
        # before every IK reset, including resets across matched arms.
        plant.model(json.dumps(scene)).dof_frictionloss[9] = scene["drag"]
        r, t, packet = plant.rail(
            scene,
            policy,
            B - steps,
            rep,
            teacher=role == "teacher",
            probe=role == "probe",
        )
        steps += r["steps"]
        samples = np.asarray(packet["samples"])
        arrays.append(dict(t, public=samples))
        episodes.append(
            dict(
                role=role,
                tool=tool,
                policy=policy,
                rep=rep,
                steps=r["steps"],
                peak_n=float(r["peak_n"]),
                reason=r["reason"],
                goal=packet["goal"],
                retreats=packet["retreats"],
                stage=packet["stage"],
                public_peak=float(samples[:, 4].max()),
                samples=len(samples),
                positions=len(t["qpos"]),
                commands=len(t["action"]),
            )
        )
        return packet, r["reason"] == "success"

    result = learner.search(evaluate, u, learn=arm != "frozen_no_learning")
    unsafe = int(any(e["reason"] in UNSAFE for e in episodes))
    strict = int(result["policy"] is not None and not unsafe)
    trace = f"traces/{key}.npz"
    with (LOG / trace).open("xb") as f:
        np.savez_compressed(
            f, **{k: np.concatenate([t[k] for t in arrays]) for k in arrays[0]}
        )
    first = next((e["tool"] for e in episodes if e["role"] == "candidate"), "none")
    result.update(
        key=key,
        split=stage,
        arm=arm,
        seed=seed,
        family=family,
        scene=scene,
        freeze=before,
        started=started,
        tools=digest(learner.TOOLS),
        knowledge=digest(learner.K_START),
        selector=digest(u),
        budget=B,
        strict=strict,
        charge=steps if strict else B,
        steps=steps,
        unsafe=unsafe,
        teacher_steps=sum(e["steps"] for e in episodes if e["role"] == "teacher"),
        first=first,
        first_hit=int(strict and first == result["winner"]),
        episodes=episodes,
        trace=trace,
        sha256=sha(LOG / trace),
        ended=time.time_ns(),
    )
    result["after"] = verify(frozen)
    recount.verify_decision(result)
    return result


def group(args):
    """Reuse only the compiled MuJoCo model. Each arm resets the physics."""
    frozen, stage, seed, family, arms = args
    return [decision(frozen, stage, a, u, seed, family) for a, u in arms.items()]


def batch(pool, frozen, stage, jobs):
    verify(frozen)
    records = []
    with (LOG / f"{stage}.jsonl").open("x") as f:
        for rr in pool.map(group, ((frozen, stage, *j) for j in jobs)):
            for r in rr:
                print(json.dumps(r, allow_nan=False), file=f)
            records.extend(rr)
            f.flush()
        os.fsync(f.fileno())
    verify(frozen)
    print(stage, summary(records), flush=True)
    return records


def development_only(records, chain):
    return [
        {k: d[k] for k in ("diagnosis", "choices", "strict")}
        for d in records
        if d["arm"] == str(chain)
    ]


def develop(workers):
    frozen = freeze()
    live = {i: learner.U0 for i in range(1, 6)}
    models = {
        "U0": learner.U0,
        "hand_tool_selector": learner.HAND,
        "frozen_no_learning": learner.U0,
    }
    lineage = {}
    with ProcessPoolExecutor(workers) as pool:
        for g in (1, 2):
            stage = f"dev{g}"
            dev = batch(
                pool,
                frozen,
                stage,
                [
                    (s, f, {str(i): u})
                    for i, u in live.items()
                    for s, f in config_ids(stage, i)
                ],
            )
            verify(frozen)
            children = {
                i: learner.update(parent, development_only(dev, i))
                for i, parent in live.items()
            }
            stage = f"promo{g}"
            promo = batch(
                pool,
                frozen,
                stage,
                [
                    (s, f, {f"p{i}": u, f"c{i}": children[i]})
                    for i, u in live.items()
                    for s, f in config_ids(stage, i)
                ],
            )
            for i in live:
                verify(frozen)
                arm = f"U{g}-{i}"
                parent, child = live[i], children[i]
                p, q = [
                    summary([d for d in promo if d["arm"] == f"{role}{i}"])
                    for role in ("p", "c")
                ]
                accepted = promote(p, q)
                models[arm] = live[i] = child if accepted else parent
                models[f"proposal-{arm}"] = child
                lineage[arm] = dict(
                    parent=digest(parent),
                    child=digest(child),
                    dev=summary([d for d in dev if d["arm"] == str(i)]),
                    before=p,
                    proposed=q,
                    promoted=accepted,
                    selector=digest(live[i]),
                )
                print(
                    arm,
                    p["strict"],
                    "->",
                    q["strict"],
                    "promoted",
                    accepted,
                    flush=True,
                )
                verify(frozen)
    write(LOG / "models.json", models)
    write(LOG / "lineage.json", lineage)
    write(LIB / "selectors.json", {a: models[a] for a in ARMS[2:]})
    verify(frozen)
    retention.gate(
        LOG, {a: digest(models[a]) for a in ARMS[2:]}, partial(verify, frozen)
    )
    verify(frozen)
    print("Legacy gate passed", flush=True)
    preflight(frozen)


def preflight(frozen):
    verify(frozen)
    archive_check()
    models = read(LOG / "models.json")
    need(
        read(LIB / "selectors.json") == {a: models[a] for a in ARMS[2:]},
        "deployed models",
    )
    # Rebuild every proposal from the corresponding Dev feedback only.
    for g in (1, 2):
        dev = list(rows(LOG / f"dev{g}.jsonl"))
        for i in range(1, 6):
            parent = models["U0" if g == 1 else f"U1-{i}"]
            need(
                learner.update(parent, development_only(dev, i))
                == models[f"proposal-U{g}-{i}"],
                "development lineage",
            )
    verify(frozen)
    return models


def seal(workers):
    if LOCK.exists():
        raise PermissionError("F3 already opened")
    frozen = read(LOG / "system_freeze.json")["SYSTEM_FREEZE_SHA256"]
    models = preflight(frozen)
    recount.verify_prior(LOG, frozen)
    verify(frozen)
    lock = dict(
        freeze=frozen,
        prior=prior_hashes(LOG),
        selectors=sha(LIB / "selectors.json"),
        time_ns=time.time_ns(),
    )
    write(LOCK, lock)
    write(LOG / LOCK.name, lock)
    verify(frozen)
    # No F3 seed, scene or search exists before both durable exclusive writes.
    draw = dict(nonce=(1 << 95) | secrets.randbits(95), time_ns=time.time_ns())
    write(LOG / "draw.json", draw)
    verify(frozen)
    print("F3 locked, running one paired sample", flush=True)
    arms = {a: models[a] for a in ARMS}
    with ProcessPoolExecutor(workers) as pool:
        sealed = batch(
            pool, frozen, "F3", [(s, f, arms) for s, f in blind_ids(draw["nonce"])]
        )
    verify(frozen)
    recount.export(LOG, sealed)
    with (LOG / "SHA256SUMS").open("x") as f:
        f.write(checksums(LOG))
    verify(frozen)
    audit()


def audit():
    frozen = read(LOG / "system_freeze.json")["SYSTEM_FREEZE_SHA256"]
    verify(frozen)
    preflight(frozen)
    need(
        read(LOCK) == read(LOG / LOCK.name)
        and sha(LIB / "selectors.json") == read(LOCK)["selectors"],
        "global lock",
    )
    recount.audit(LOG)
    archive_check()
    verify(frozen)
