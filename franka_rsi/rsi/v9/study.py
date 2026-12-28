"""One prospective, stratified study. Opening and result processing are separate."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys

import mujoco
import numpy as np

from . import evolve, host, recount
from .host import BASE, LOG, LIB, sha, batch
from .library import save, read, write_snapshots

HEAD = "cee547724bf3f51db747c210c77a4be62987b381"
SOURCE = Path(__file__).resolve().parent
FROZEN = (
    "composer",
    "continual",
    "evolve",
    "host",
    "interlock_chain_env",
    "library",
    "reference",
    "sealed_vault_env",
    "stream_policy",
    "stream_world",
    "study",
    "recount",
    "negative_controls",
)
ARMS = {name: evolve.HAND for name in recount.SHARED}
ARMS["U0"] = evolve.PARENT


def now():
    return datetime.now(timezone.utc).isoformat()


def sources():
    return {name + ".py": sha(SOURCE / (name + ".py")) for name in FROZEN}


def check_head():
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
        ).strip()
        != HEAD
    ):
        raise RuntimeError("unexpected baseline")
    subprocess.run(["git", "diff", "--exit-code", HEAD], cwd=BASE, check=True)


def draws(stage, start, counts):
    return [
        dict(
            stage=stage,
            config=start + 1000 * i + j,
            task=task,
            perturbation="drift" if j % 2 else "nominal",
        )
        for i, (task, n) in enumerate(counts.items())
        for j in range(n)
    ]


def schedule():
    return dict(
        anchor=draws("anchor", 9100000, dict(stream=1)),
        gate=draws("gate", 9110000, dict(stream=20, T5=40)),
        dev=[draws("dev", 9120000 + 2000 * i, dict(stream=8, T5=12)) for i in range(5)],
        promo=[
            draws("promo", 9130000 + 2000 * i, dict(stream=10, T5=14)) for i in range(5)
        ],
        reference=draws("reference", 9160000, dict(T5=20, T6=20)),
    )


def defaults(k, naive):
    return [
        (
            name,
            0,
            name,
            p,
            naive
            if name == "naive_continual"
            else {}
            if name == "flat_no_library"
            else k,
        )
        for name, p in ARMS.items()
    ]


def split(rows, name):
    return [r for r in rows if r["method"] == name]


def stage1(root, rows):
    summary = []
    checks = {}
    for arm in ARMS:
        data = split(rows, arm)
        scores = evolve.metrics(data)
        comp = [r for r in data if r["task"] == "T5"]
        n = sum(r["strict"] for r in comp)
        streams = [r for r in data if r["task"] == "stream"]
        # A paired bootstrap with the two equally sized stream strata.
        rng = np.random.default_rng(recount.SEED)
        bwt = []
        for pert in ("nominal", "drift"):
            m = np.array([r["matrix"] for r in streams if r["perturbation"] == pert])
            drops = (m[:, -1, :3] - m.diagonal(axis1=1, axis2=2)[:, :3]).mean(1)
            bwt.append(rng.choice(drops, (recount.DRAWS, len(m))).mean(1))
        lo, hi = np.percentile(np.mean(bwt, axis=0), [2.5, 97.5])
        checks[arm] = dict(BWT_upper=hi, rate=n / len(comp), **scores)
        summary.append(
            dict(
                method=arm,
                stream_n=len(streams),
                stream_pass=scores["passed"] - n,
                T5_n=len(comp),
                T5_pass=n,
                T5_rate=n / len(comp),
                BWT_low=lo,
                BWT_high=hi,
                **scores,
            )
        )
    (root / "stage1_forgetting_and_nonceiling.csv").write_bytes(
        recount.table_bytes(summary)
    )
    hand = checks["hand_continual_composer"]
    if not (
        checks["naive_continual"]["BWT_upper"] < 0
        and hand["eligible"]
        and hand["FWT"] > 0
        and all(
            checks[name]["rate"] < 0.55
            for name in ("flat_no_library", "fixed_order_baseline")
        )
    ):
        raise ValueError("stage 1 failed")


def compare(rows, policies):
    return {name: evolve.metrics(split(rows, name)) for name in policies}


def contrasts(rows):
    def brief(r):
        return dict(
            strict=r["strict"],
            steps=r["steps"],
            hard=r["hard_overload"],
            events=[
                [e.get("event", e.get("action")), e.get("mech")] for e in r["events"]
            ],
        )

    return [
        dict(
            config=i,
            task=next(r["task"] for r in rows if r["config"] == i),
            variants={r["method"]: brief(r) for r in rows if r["config"] == i},
        )
        for i in sorted({r["config"] for r in rows})
    ]


def evolve_chains(root, pool, sch, k):
    lineage = []
    diffs = []
    winners = {}
    for chain in recount.CHAINS:
        dev = sch["dev"][chain - 1]
        promo = sch["promo"][chain - 1]
        dev_rows = batch(
            pool,
            root,
            dev,
            [
                ("U0", chain, "U0", evolve.PARENT, k),
                (
                    "hand_continual_composer",
                    chain,
                    "hand_continual_composer",
                    evolve.HAND,
                    k,
                ),
            ],
        )
        candidates, feedback = evolve.mutate(dev_rows, 901 + chain)
        policies = {"U0": evolve.PARENT, **candidates}
        paired = batch(
            pool,
            root,
            promo,
            [
                (name, chain, "U0" if name == "U0" else "U1", p, k)
                for name, p in policies.items()
            ],
        )
        scores = compare(paired, policies)
        eligible = [name for name, r in scores.items() if r["eligible"]]
        chosen = (
            max(eligible, key=lambda name: evolve.priority(scores[name]))
            if eligible
            else "U0"
        )
        winners[f"chain-{chain}"] = policies[chosen]
        lineage.append(
            dict(
                chain=chain,
                parent="U0",
                proposals=policies,
                feedback=feedback,
                promo=scores,
                chosen=chosen,
                promoted=chosen != "U0",
                dev=compare(dev_rows, ["U0", "hand_continual_composer"]),
            )
        )
        diffs.append(dict(chain=chain, chosen=chosen, paired=contrasts(paired)))
        print("chain", chain, chosen, scores[chosen], flush=True)
    save(root / "stage2_5chain_lineage.json", lineage)
    save(root / "stage2_parent_child_diffs.json", diffs)
    return winners


def unopened():
    if (LOG / "SEALED.lock").exists() or (LIB / "SEALED.lock").exists():
        raise FileExistsError("global V9 seal already spent")


def prepare(root, workers):
    check_head()
    unopened()
    root.mkdir(parents=True, exist_ok=False)
    (root / "traces").mkdir()
    sch = schedule()
    save(
        root / "manifest.json",
        dict(
            created=now(),
            head=HEAD,
            run=root.name,
            versions=dict(
                python=sys.version, numpy=np.__version__, mujoco=mujoco.__version__
            ),
            sources=sources(),
            development=sch,
            shared=ARMS,
            arms=recount.ARMS,
            opening="80 unique integers sampled without replacement in [10000000,100000000) after exclusive lock",
            per_stratum=recount.PER_STRATUM,
            strata=["nominal", "drift"],
            bootstrap=dict(
                draws=recount.DRAWS,
                seed=recount.SEED,
                unit="paired configuration within task x perturbation",
                chain_average="within configuration",
                interval="percentile 95%",
            ),
            selection=dict(
                max_old_drop=evolve.GATE,
                hard=0,
                priority=["eligible", "passed", "-steps", "parent"],
            ),
            strict="no overload / timeout / forbidden contact / bounds at any phase. stream: diagonal and K4. composition: first 61-sample release and rest incl. vault detent",
            discovery="physical release order of all causal handles cleared at terminal, regardless of distractor. skip and steps via 200 Hz finger contacts",
            effects=dict(
                strict="U1 minus baseline",
                steps="baseline minus U1",
                BWT="K4 - diagonals, T1:T3",
                FWT="K(i-1) - K0 before first training, T2:T4",
                retention="K4 average",
                drop="max(0, diagonal - K4)",
            ),
            hz=[200, 20],
            force_veto=15,
            teacher_steps=0,
            combo_budget=host.env.LIMIT,
            stream_episode_limits=dict(probe=750, train=1500, other=1600),
            preliminary=dict(reference_min=0.9, ceiling=0.55, naive_BWT_upper=0),
        ),
    )
    with ProcessPoolExecutor(workers) as pool:
        anchor = batch(
            pool,
            root,
            sch["anchor"],
            [
                (
                    "hand_continual_composer",
                    0,
                    "hand_continual_composer",
                    evolve.HAND,
                    {},
                ),
                ("naive_continual", 0, "naive_continual", evolve.HAND, {}),
            ],
        )
        k, naive = [r["knowledge"] for r in anchor]
        if not any(k["theta"]):
            raise ValueError("no transferred residual")
        stage1(root, batch(pool, root, sch["gate"], defaults(k, naive)))
        winners = evolve_chains(root, pool, sch, k)
    if sources() != read(root / "manifest.json")["sources"]:
        raise ValueError("source changed during development")
    snapshots = write_snapshots(root, k, dict(U0=evolve.PARENT, **winners))
    artifacts = [
        "manifest.json",
        "stage1_forgetting_and_nonceiling.csv",
        "stage2_5chain_lineage.json",
        "stage2_parent_child_diffs.json",
    ]
    save(
        root / "freeze.json",
        dict(
            at=now(),
            snapshots=snapshots,
            knowledge=k,
            naive=naive,
            winners=winners,
            shared=ARMS,
            sources=sources(),
            artifacts={f: sha(root / f) for f in artifacts},
        ),
    )
    print("Methods frozen", sha(root / "freeze.json"), flush=True)


def frozen(root):
    f = read(root / "freeze.json")
    if f["sources"] != sources() or f["shared"] != ARMS:
        raise ValueError("method changed")
    for folder, key in [(root, "artifacts"), (LIB / root.name, "snapshots")]:
        if any(sha(folder / name) != h for name, h in f[key].items()):
            raise ValueError("frozen artifact mismatch")
    return f


def reference(root, workers):
    check_head()
    unopened()
    frozen(root)
    with ProcessPoolExecutor(workers) as pool:
        rows = batch(
            pool, root, schedule()["reference"], [("reference", 0, "reference", {}, {})]
        )
    scores = {
        task: sum(r["strict"] for r in rows if r["task"] == task) / 20
        for task in ("T5", "T6")
    }
    save(
        root / "reference.json",
        dict(at=now(), freeze_sha256=sha(root / "freeze.json"), rates=scores),
    )
    print("Independent controls", scores, flush=True)
    if min(scores.values()) < 0.9:
        raise ValueError("infeasible")


def reserve(root, paths, receipt):
    # Exclusive create, flush and close BEFORE constructing any held-out scene.
    for path in [*paths, root / "sealed_lock.json"]:
        save(path, receipt)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def open_once(root, workers):
    check_head()
    unopened()
    f = frozen(root)
    ref = read(root / "reference.json")
    if min(ref["rates"].values()) < 0.9 or ref["freeze_sha256"] != sha(
        root / "freeze.json"
    ):
        raise ValueError("infeasible or stale control")
    reserve(
        root,
        [LOG / "SEALED.lock", LIB / "SEALED.lock"],
        dict(
            run=root.name,
            at=now(),
            freeze_sha256=sha(root / "freeze.json"),
            control=sha(root / "reference.json"),
            state="spent",
        ),
    )
    ids = iter(secrets.SystemRandom().sample(range(10000000, 100000000), 80))
    configs = [
        dict(stage="sealed", config=next(ids), task=task, perturbation=p)
        for task, n in recount.PER_STRATUM.items()
        for p in ("nominal", "drift")
        for _ in range(n)
    ]
    save(root / "sealed_configurations.json", configs)
    (root / "claims").mkdir()
    arms = defaults(f["knowledge"], f["naive"])
    for method in ("U1", recount.BLIND):
        arms.extend(
            (method, i, method, f["winners"][f"chain-{i}"], f["knowledge"])
            for i in recount.CHAINS
        )
    with ProcessPoolExecutor(workers) as pool:
        rows = batch(pool, root, configs, arms)
    if len(rows) != 1200:
        raise ValueError("partial sealed execution")
    save(
        root / "receipt.json",
        dict(
            at=now(),
            methods=len(arms),
            configs=len(configs),
            ledger={
                p: sha(root / p)
                for p in (
                    "episodes.jsonl",
                    "decisions.jsonl",
                    "sealed_configurations.json",
                    "sealed_lock.json",
                    "freeze.json",
                )
            },
        ),
    )
    for name in ("episodes.jsonl", "decisions.jsonl"):
        (root / name).chmod(0o444)


def cold_process(root):
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "franka_rsi.rsi.v9",
            "cold-check",
            "--run-id",
            root.name,
        ],
        cwd=BASE,
        text=True,
    )
    save(root / "cold.json", json.loads(out))
