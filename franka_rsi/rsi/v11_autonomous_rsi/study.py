"""Host-owned split, ledger and immutable promotion order."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
import numpy as np
import mujoco
from .recount import digest, read, sha, sources, csvfile, metrics, need, audit
from . import learner, plant
from .policy import checked, BASE
from ..v7_2 import host, protocol
from ..v8.host import KNOWLEDGE

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parents[2]
LIB = ROOT / "skill_library/v11"
LOG = ROOT / "logs/rsi-v11"
DEV = ["crowded", "lag", "ripple", "slot"]
BLIND = ["combined", "double", "recoil"]
CHAINS = [f"chain-{i}" for i in range(1, 6)]


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def current():
    return digest(sources(SOURCE))


def freeze(root):
    files = sources(SOURCE)
    value = digest(files)
    write(
        root / "system_freeze.json",
        dict(SYSTEM_FREEZE_SHA256=value, sources=files, unix_ns=time.time_ns()),
    )
    (root / "frozen").mkdir()
    for name in files:
        shutil.copyfile(SOURCE / name, root / "frozen" / name)
    for name in ("recount.py", "negative_controls.py"):
        shutil.copyfile(SOURCE / name, root / name)
    return value


def job(args):
    root, freeze_id, split, arm, u, seed, family = args
    need(current() == freeze_id, "preflight")
    assembly = split == "F1"
    scene = plant.stress(seed) if assembly else plant.fixture(family, seed)
    key = f"{split}-{arm}-{seed}"
    budget = 96000 if assembly else 18000
    ep = []

    def evaluate(p, role, tool, rep=0):
        checked(p)
        available = budget - sum(x["steps"] for x in ep)
        if available <= 0:
            raise StopIteration
        if assembly:
            if role == "teacher":
                raise StopIteration
            result, t, o = plant.assembly(
                scene, p, available, rep, arm == "ablation", role == "probe"
            )
        else:
            result, t, o = plant.rail(
                scene, p, available, rep, role == "teacher", role == "probe"
            )
        name = f"traces/{key}-{len(ep)}.npz"
        with (root / name).open("xb") as f:
            np.savez_compressed(
                f,
                **{k: t[k] for k in ("qpos", "totals", "checks", "action")},
                public=np.array(o["samples"]),
            )
        ep.append(
            dict(
                key=key,
                freeze=freeze_id,
                role=role,
                rep=rep,
                policy=p,
                tool=tool,
                file=name,
                retreats=o["retreats"],
                reason=result["reason"],
                steps=result["steps"],
                teacher_steps=result["steps"] if role == "teacher" else 0,
                peak_n=float(result["peak_n"]),
            )
        )
        return o, result["reason"] == "success"

    rec = learner.search(
        evaluate, u, seed + 1100, learn=arm not in ("frozen_no_learning", "ablation")
    )
    unsafe = any(
        r["reason"] in ("bounds", "force_limit", "forbidden_collision") for r in ep
    )
    strict = int(rec["policy"] is not None and not unsafe)
    steps = sum(r["steps"] for r in ep)
    first = next((e["tool"] for e in ep if e["role"] == "candidate"), "none")
    rec.update(
        key=key,
        split=split,
        arm=arm,
        seed=seed,
        scene=scene,
        family=family,
        freeze=freeze_id,
        after=current(),
        tools=digest(learner.TOOLS),
        knowledge=digest(learner.K_START),
        selector=digest(u),
        budget=budget,
        steps=steps,
        teacher_steps=sum(e["teacher_steps"] for e in ep),
        strict=strict,
        charge=steps if strict else budget,
        unsafe=int(unsafe),
        first=first,
        first_hit=int(strict and first == rec["winner"]),
        initial=ep[0],
        last=ep[-1],
    )
    need(rec["after"] == freeze_id, "source change")
    return rec, ep


def regression(root, arm):
    records = []
    for k in ("slide", "lever", "drawer", "interlock"):
        for i in range(2):
            if k == "interlock":
                c = plant.env.scene(115900 + i, "nominal", True)
                e, t, o = plant.assembly(c, BASE, 8000)
                strict = int(e["reason"] == "success")
                steps = e["steps"]
                peak = e["peak_n"]
                np.savez_compressed(root / "traces" / f"legacy-{arm}-{k}-{i}.npz", **t)
            else:
                case = dict(
                    list(protocol.old_cases())[i], kind=k, case=f"{arm}-{k}-{i}"
                )
                ep, r = host.job(
                    (root, "old", case, arm, dict(mode="learn", policy=KNOWLEDGE))
                )
                strict = r["metrics"]["strict"]
                steps = r["metrics"]["total"]
                peak = max(row["peak_n"] for row in ep)
            records.append(
                dict(
                    arm=arm,
                    kind=k,
                    index=i,
                    strict=strict,
                    steps=steps,
                    peak_n=float(peak),
                )
            )
    return records


def gate(root):
    old = []
    for arm in ["U0", "F1", *CHAINS]:
        cases = regression(root, arm)
        for j, r in enumerate(cases):
            r["retained"] = int(
                not old or (r["strict"] >= old[j]["strict"] and r["peak_n"] < 15)
            )
        old += cases
    csvfile(root / "old_skill_regression.csv", old)
    need(all(r["retained"] for r in old), "legacy dispatch")
    return sum(r["steps"] for r in old)


def summary(recs):
    return dict(
        strict=sum(r["strict"] for r in recs),
        n=len(recs),
        charge=sum(r["charge"] for r in recs),
        unsafe=sum(r["unsafe"] for r in recs),
    )


def cold(root):
    need(
        current() == read(root / "system_freeze.json")["SYSTEM_FREEZE_SHA256"], "source"
    )
    path = LIB / root.name / "skills.json"
    need(sha(path) == sha(root / "skills.json"), "library")
    results = []
    for v in read(path):
        if v["split"] != "F1":
            continue
        e, t, o = plant.assembly(plant.stress(v["seed"]), checked(v["policy"]), 8000, 3)
        results.append(
            dict(
                key=v["key"],
                reason=e["reason"],
                peak_n=float(e["peak_n"]),
                steps=e["steps"],
            )
        )
    print(
        json.dumps(
            dict(
                pid=os.getpid(),
                library=sha(path),
                trials=results,
                success=sum(r["reason"] == "success" for r in results),
            )
        )
    )


def study(run, workers):
    subprocess.run(["git", "diff", "--exit-code", "d70c640"], check=True, cwd=ROOT)
    root = LOG / run
    lib = LIB / run
    if (LIB / "sealed_lock.json").exists():
        raise PermissionError("F3 already opened")
    root.mkdir(parents=True)
    lib.mkdir(parents=True)
    (root / "traces").mkdir()
    freeze_id = freeze(root)
    print("SYSTEM_FREEZE_SHA256", freeze_id, flush=True)
    write(
        root / "manifest.json",
        dict(
            baseline="d70c640",
            freeze=freeze_id,
            mujoco=mujoco.__version__,
            numpy=np.__version__,
            K_start=learner.K_START,
            tools=learner.TOOLS,
            U0=learner.U0,
            hand=learner.HAND,
            B=18000,
            bootstrap=10000,
            blind_commitment=digest([BLIND, 119000, 60]),
            promo="higher strict then lower charge, no added unsafe",
            teacher_cap=1800,
        ),
    )
    allrows = []
    skills = []
    with (
        ProcessPoolExecutor(workers) as pool,
        (root / "episodes.jsonl").open("x") as ef,
        (root / "decisions.jsonl").open("x") as df,
    ):

        def batch(jobs):
            results = []
            for d, ep in pool.map(job, [(root, freeze_id, *j) for j in jobs]):
                for row in ep:
                    print(json.dumps(row, allow_nan=False), file=ef)
                print(json.dumps(d, allow_nan=False), file=df)
                results.append(d)
            ef.flush()
            df.flush()
            allrows.extend(results)
            need(current() == freeze_id, "freeze")
            print(results[0]["split"], summary(results), flush=True)
            return results

        f1 = batch(
            [
                ("F1", arm, learner.U0, i, "tight_clearance_deadlock")
                for arm in ("ablation", "U0")
                for i in range(32)
            ]
        )
        report = []
        for a, b in zip(f1[:32], f1[32:]):
            r = b["initial"]
            report.append(
                dict(
                    seed=b["seed"],
                    unguarded=a["initial"]["peak_n"],
                    guarded=r["peak_n"],
                    retreats=r["retreats"],
                    before=r["reason"],
                    after=b["last"]["reason"],
                    strict=b["strict"],
                    winner=b["winner"],
                    steps=b["steps"],
                    unsafe=b["unsafe"],
                )
            )
        csvfile(root / "f1_deadlock_discovery.csv", report)
        legacy_steps = gate(root)

        def admit(rr):
            for d in rr:
                if d["strict"] and d["winner"]:
                    skills.append(
                        {
                            k: d[k]
                            for k in (
                                "key",
                                "split",
                                "seed",
                                "diagnosis",
                                "policy",
                                "winner",
                            )
                        }
                    )

        admit(f1)
        write(lib / "recovery.json", skills)
        dev = batch(
            [
                ("dev", chain, learner.U0, 112000 + 100 * j + i, DEV[i % 4])
                for j, chain in enumerate(CHAINS)
                for i in range(24)
            ]
        )
        admit(dev)
        children = {
            a: learner.update([r for r in dev if r["arm"] == a]) for a in CHAINS
        }
        write(
            root / "stage2_parent_child_diffs.json",
            dict(parent=learner.U0, children=children),
        )
        promo = batch(
            [
                ("promo", chain + suffix, u, 114000 + 100 * j + i, DEV[i % 4])
                for j, chain in enumerate(CHAINS)
                for i in range(16)
                for suffix, u in [("-parent", learner.U0), ("-child", children[chain])]
            ]
        )
        lineage = {}
        promoted = {}
        for chain in CHAINS:
            p, q = [
                summary([r for r in promo if r["arm"] == chain + suffix])
                for suffix in ("-parent", "-child")
            ]
            accepted = q["unsafe"] <= p["unsafe"] and (q["strict"], -q["charge"]) > (
                p["strict"],
                -p["charge"],
            )
            promoted[chain] = children[chain] if accepted else learner.U0
            lineage[chain] = dict(
                dev=summary([r for r in dev if r["arm"] == chain]),
                parent=p,
                child=q,
                promoted=accepted,
                selector=digest(promoted[chain]),
            )
            write(lib / (chain + ".json"), promoted[chain])
        write(root / "stage2_5chain_lineage.json", lineage)
        need(current() == freeze_id, "before seal")
        from .recount import verify_decision
        from collections import defaultdict

        logged = defaultdict(list)
        with (root / "episodes.jsonl").open() as f:
            for line in f:
                record = json.loads(line)
                logged[record["key"]].append(record)
        for r in allrows:
            verify_decision(r, logged[r["key"]])
        lock = dict(
            run=run,
            unix_ns=time.time_ns(),
            freeze=freeze_id,
            lineage=digest(lineage),
            prior=sha(root / "decisions.jsonl"),
        )
        write(LIB / "sealed_lock.json", lock)
        write(root / "sealed_lock.json", lock)
        arms = {
            "frozen_no_learning": learner.U0,
            "U0": learner.U0,
            "hand_tool_selector": learner.HAND,
            **promoted,
        }
        sealed = batch(
            [
                ("sealed", a, u, 119000 + i, BLIND[i // 20])
                for i in range(60)
                for a, u in arms.items()
            ]
        )
    admit(sealed)
    write(lib / "skills.json", skills)
    shutil.copyfile(lib / "skills.json", root / "skills.json")
    csvfile(
        root / "stage3_sealed_results.csv",
        [
            {
                k: d[k]
                for k in (
                    "seed",
                    "family",
                    "arm",
                    "strict",
                    "steps",
                    "charge",
                    "teacher_steps",
                    "first",
                    "first_hit",
                    "winner",
                    "unsafe",
                    "budget",
                )
            }
            for d in sealed
        ],
    )
    effects, matrix = metrics(sealed)
    csvfile(root / "effects.csv", effects)
    csvfile(root / "tool_selection_matrix.csv", matrix)
    write(
        root / "budget.json",
        dict(
            physics_steps=sum(r["steps"] for r in allrows),
            teacher_steps=sum(r["teacher_steps"] for r in allrows),
            legacy_steps=legacy_steps,
            B=18000,
            by_split={
                s: summary([r for r in allrows if r["split"] == s])
                for s in ("F1", "dev", "promo", "sealed")
            },
        ),
    )
    result = subprocess.check_output(
        [sys.executable, "-B", "-m", __package__, "cold-check", "--run-id", run],
        cwd=ROOT,
    )
    write(root / "cold.json", json.loads(result))
    need(current() == freeze_id, "post")
    audit(root, False)


def finalize(root):
    need(
        current() == read(root / "system_freeze.json")["SYSTEM_FREEZE_SHA256"], "freeze"
    )
    from .media import render

    render(root)
    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and p.name not in ("SHA256SUMS", "portable.zip")
        and "__pycache__" not in p.parts
    ]
    sums = root / "SHA256SUMS"
    sums.write_text("".join(f"{sha(p)}  {p.relative_to(root)}\n" for p in files))
    audit(root)
    with zipfile.ZipFile(
        root / "portable.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=2
    ) as z:
        for p in files + [sums]:
            z.write(p, str(p.relative_to(root)))
