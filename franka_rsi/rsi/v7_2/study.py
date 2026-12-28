"""Precommit tools, then Dev data, then proposals, promotion and single-use evaluation."""

from pathlib import Path
import json
import shutil
import sys
import subprocess
import importlib.metadata as meta
from ..v7_1.baseline import read, write, now, digest, sha
from ..v7_1.host import append, csv_out
from . import cam_detent_env, protocol, learner, evolve, storage
from .effects import effects
from .host import batch, archive
from .protocol import SEEDS, CHAINS, KINDS, LIB, LOG, SOURCE, B, BOOT


def learn(p):
    return dict(mode="learn", policy=p)


def registered():
    grid = {
        f"grid-{j}": dict(mode="fixed", program=learner.fixed(speed, margin))
        for j, (speed, margin) in enumerate(
            (s, m) for s in [0.0043, 0.0052, 0.0062] for m in [0.006, 0.008, 0.010]
        )
    }
    return dict(
        **SEEDS,
        grid_specs=grid,
        parent=learner.PARENT,
        hand=learner.HAND,
        budget=B,
        max_steps=1600,
        probe_cap=650,
        release_dwell_s=0.35,
        bootstrap=10000,
        bootstrap_seed=BOOT,
        sealed_strata=protocol.STRATA,
        kinds=KINDS,
        physical_ranges=protocol.RANGES,
        strokes=protocol.STROKES,
        requests=protocol.SPEEDS,
        devices=protocol.DEVICES,
        proposal_offset=800,
        config_counts=dict(grid=18, dev=135, promo=135, old=9, sealed=96),
        legal="learner sees time-zero distance, calibration and public pulse packets only; no marker timestamp",
        layout="base + kind*100 + stratum*10 + replicate, pose=100*seed+j; supports 0,1; common validation 10 and final 20,21",
        diag="V7.1 published sensitivity only. Pilot seeds 7210000,7211000 excluded. Cam fixture outside all selection sets.",
        fixed_gate="max strict count, min total steps, then first in grid order",
        promotion="reject additional unsafe count; maximize strict passes, then minimize all steps, keep parent on tie; candidate order refit cautious rapid",
        primary="all 96 strict pooled U1 minus U0. Secondary latch, cam, other tasks, steps and baselines. No multiplicity correction.",
        full="common validation and both finals successful; all episodes safe; safe support timeout allowed",
        strict="full and no support timeout; charge B on strict failure else all physical steps including finals",
        claim="positive pooled lower 95% bounds on strict and saved steps, no extra unsafe per task per chain, no loss or extra unsafe per old task. Separate new-task claims require positive task-specific strict lower bounds.",
        sample="eligible signed travel and positive measured speed with clean detachment and fitted model; at least one update per case",
        control_hz=20,
        physics_hz=200,
        force_n=15,
        tilt_deg=12,
    )


def inventory():
    hashes = read(Path("logs/rsi-v7/t0.json"))
    if len(hashes) != 470 or any(sha(k) != v for k, v in hashes.items()):
        raise ValueError("changed historical inputs")
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True)
    return dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        t0=digest(hashes),
        diag=sha(Path("logs/rsi-v7-1/v71-20261227-2353/sensitivity.json")),
        tracked={
            f: sha(f)
            for f in subprocess.check_output(
                ["git", "ls-files"], text=True
            ).splitlines()
        },
        prior=storage.hashes(Path("skill_library/v7/v7-20261227-231709")),
        engine={
            str(f): sha(f)
            for package in ("v6", "v7", "v7_1")
            for f in Path(f"franka_rsi/rsi/{package}").glob("*.py")
        },
    )


def fixture(path):
    measurements = {}
    with (path / "episodes.jsonl").open("x") as f:
        for mode in ("success", "early", "late", "slow"):
            layout, result = cam_detent_env.demo(mode)
            tags = dict(
                split="fixture",
                kind="cam_detent",
                case=digest(layout),
                seed=layout["seed"],
                stratum="independent",
                arm=mode,
                role="reference",
                index=layout["index"],
            )
            peak_stop = max(result["mechanics"]["stop_forces_n"])
            r = archive(path, tags, layout, {}, result)
            append(f, r)
            measurements[mode] = dict(
                stop_n=peak_stop,
                **{
                    k: r[k]
                    for k in (
                        "reason",
                        "peak_n",
                        "error_m",
                        "first_crossing",
                        "stable_steps",
                        "steps",
                        "id",
                    )
                },
            )
    a, b, c, d = measurements.values()
    if not (
        a["reason"] == "success"
        and a["stable_steps"] >= 61
        and b["error_m"] < -0.05
        and c["reason"] == "force_limit"
        and c["first_crossing"]
        and c["stop_n"] > 15
        and d["reason"] == "timeout"
        and d["steps"] == 1600
    ):
        raise ValueError("fixture unsolved")
    write(path / "reference.json", measurements)


def compare(d1, d2):
    if any(d1[k] != d2[k] for k in ("inputs", "knowledge", "case")):
        raise ValueError("unpaired or unequal knowledge")

    def brief(d):
        return dict(
            first=d["decision"]["first"],
            updates=d["decision"]["updates"],
            final=d["final"],
            episode_ids=d["episode_ids"],
        )

    a, b = brief(d1), brief(d2)
    return dict(
        case=d1["case"],
        inputs=d1["inputs"],
        U0=a,
        U1=b,
        changed=a["first"] != b["first"],
    )


def probe_report(path, dev):
    data = []
    for rows, d in dev:
        for r in rows[:-3]:
            f = r["feedback"]
            data.append(
                dict(
                    split=d["split"],
                    case=d["case"],
                    kind=d["kind"],
                    index=r["index"],
                    id=r["id"],
                    steps=r["steps"],
                    reason=r["reason"],
                    peak_n=r["peak_n"],
                    all_contacts_margin_n=15 - r["peak_n"],
                    **{
                        k: f.get(k)
                        for k in (
                            "valid",
                            "post_release_disp",
                            "raw_disp",
                            "release_speed",
                            "stop_lag_est",
                            "lag_s",
                            "safety_margin_n",
                        )
                    },
                    profile=json.dumps(f.get("contact_force_profile"), sort_keys=True),
                )
            )
    csv_out(path / "stage1_probe_validation.csv", data)
    if (
        any(r["reason"] == "timeout" for r in data)
        or sum(r["valid"] for r in data) < len(data) * 0.8
    ):
        raise ValueError("pause: Dev probe validation")


def prepare(path, workers):
    path.mkdir(exist_ok=False, parents=True)
    store = LIB / path.name
    store.mkdir(exist_ok=False, parents=True)
    for folder in ["source", "traces"]:
        (path / folder).mkdir()
    for f in SOURCE.glob("*.py"):
        shutil.copyfile(f, path / "source" / f.name)
    shutil.copyfile(SOURCE / "recount.py", path / "recount.py")
    plan = registered()
    write(
        path / "manifest.json",
        dict(
            time=now(),
            plan=plan,
            baseline=inventory(),
            source=storage.hashes(path / "source"),
            env={k: meta.version(k) for k in ("mujoco", "numpy", "scipy")},
            python=sys.version,
        ),
    )
    fixture(path)
    grid = plan["grid_specs"]
    g = batch(
        path,
        [
            ("grid", c, arm, spec)
            for c in protocol.cases(SEEDS["grid"], 2)
            for arm, spec in grid.items()
        ],
        workers,
    )
    scores = {
        arm: evolve.score([d["metrics"] for _, d in g if d["arm"] == arm])
        for arm in grid
    }
    fixed = max(scores, key=scores.get)
    write(path / "grid.json", dict(scores=scores, winner=fixed))
    parent = learner.PARENT
    write(store / "U0.json", parent)
    dev = batch(
        path,
        [
            ("dev/" + a, c, "U0", learn(parent))
            for a in CHAINS
            for c in protocol.cases(SEEDS["dev"][a], 3)
        ],
        workers,
    )
    probe_report(path, dev)
    jobs = []
    lineage = {}
    diffs = {}
    arms = dict(fixed=grid[fixed], hand=dict(mode="hand"), U0=learn(parent))
    for a in CHAINS:
        folder = store / a
        folder.mkdir()
        subset = [(r, d) for r, d in dev if d["split"] == "dev/" + a]
        exp = [evolve.experience(r, d) for r, d in subset]
        with (folder / "experience.jsonl").open("x") as f:
            for x in exp:
                append(f, x)
        seed = SEEDS["dev"][a] + 800
        evidence, candidates = evolve.proposals(exp, seed)
        proposal = dict(
            parent=digest(parent),
            chain=a,
            time=now(),
            seed=seed,
            dev=[d["case"] for r, d in subset],
            experience=sha(folder / "experience.jsonl"),
            evidence=evidence,
            candidates=candidates,
        )
        write(path / f"{a}-proposal.json", proposal)
        lineage[a] = proposal
        jobs.extend(
            [
                ("promo/" + a, c, name, learn(p))
                for c in protocol.cases(SEEDS["promo"][a], 3)
                for name, p in {"U0": parent, **candidates}.items()
            ]
        )
    promo = batch(path, jobs, workers)
    csv_out(path / "promo.csv", [d["metrics"] for _, d in promo])
    for a, entry in lineage.items():
        policies = {"U0": parent, **entry["candidates"]}
        groups = {
            name: [
                d for _, d in promo if d["split"] == "promo/" + a and d["arm"] == name
            ]
            for name in policies
        }
        verdict = evolve.gate(
            {name: [d["metrics"] for d in rows] for name, rows in groups.items()}
        )
        chosen = verdict["winner"]
        arms[a] = learn(policies[chosen])
        entry.update(
            **verdict,
            promo=[d["case"] for d in groups["U0"]],
            selected=policies[chosen],
            selected_at=now(),
        )
        diffs[a] = [
            compare(x, y) for x, y in zip(groups["U0"], groups[chosen], strict=True)
        ]
        write(store / a / "U1.json", entry["selected"])
        print(a, chosen, verdict, flush=True)
    write(path / "stage2_5chain_lineage.json", lineage)
    write(path / "stage2_parent_child_diffs.json", diffs)
    shutil.copytree(store, path / "knowledge")
    write(
        path / "freeze.json",
        dict(
            time=now(),
            arms=arms,
            fixed_name=fixed,
            manifest_sha=sha(path / "manifest.json"),
            lineage_sha=sha(path / "stage2_5chain_lineage.json"),
            diffs_sha=sha(path / "stage2_parent_child_diffs.json"),
            library=storage.hashes(store),
        ),
    )
    old = batch(
        path,
        [("old", c, a, arms[a]) for c in protocol.old_cases() for a in ["U0"] + CHAINS],
        workers,
    )
    csv_out(path / "old_skill_regression.csv", [d["metrics"] for r, d in old])
    storage.demonstrate(path)
    write(
        path / "preflight.json",
        dict(
            time=now(),
            freeze_sha=sha(path / "freeze.json"),
            episodes=sha(path / "episodes.jsonl"),
            decisions=sha(path / "decisions.jsonl"),
            cold=sha(path / "cold.json"),
        ),
    )


def verify(path, *, audit_only=False):
    m = read(path / "manifest.json")
    freeze = read(path / "freeze.json")
    current = inventory()
    if audit_only and current["head"] != m["baseline"]["head"]:
        # Portable evidence may be inspected from another checkout. Check every
        # original tracked byte against the pinned archive regardless of Git refs.
        for key in ("head", "tracked"):
            current[key] = m["baseline"][key]
        if any(sha(k) != h for k, h in current["tracked"].items()):
            raise ValueError("changed archive file")
    if m["baseline"] != current or digest(m["plan"]) != digest(registered()):
        raise ValueError("changed inputs")
    if m["source"] != storage.hashes(path / "source") or any(
        sha(SOURCE / name) != h for name, h in m["source"].items()
    ):
        raise ValueError("changed source")
    if (
        freeze["manifest_sha"] != sha(path / "manifest.json")
        or freeze["lineage_sha"] != sha(path / "stage2_5chain_lineage.json")
        or freeze["diffs_sha"] != sha(path / "stage2_parent_child_diffs.json")
    ):
        raise ValueError("binding mismatch")
    for a in ["U0"] + CHAINS:
        storage.load(path, a)
    if sha(path / "recount.py") != m["source"]["recount.py"]:
        raise ValueError("audit code")
    return freeze


def finish(path, workers):
    freeze = verify(path)
    pre = read(path / "preflight.json")
    if any(
        sha(path / f"{k}.{ext}") != pre[key]
        for k, ext, key in [
            ("freeze", "json", "freeze_sha"),
            ("episodes", "jsonl", "episodes"),
            ("decisions", "jsonl", "decisions"),
            ("cold", "json", "cold"),
        ]
    ):
        raise ValueError("preflight mismatch")
    seed = SEEDS["sealed"]
    sealed = list(protocol.unseal(path, sha(path / "freeze.json")))
    if len({c["case"] for c in sealed}) != 96:
        raise ValueError("paired frame")
    out = batch(
        path,
        [
            ("sealed", c, a, armspec)
            for c in sealed
            for a, armspec in freeze["arms"].items()
        ],
        workers,
    )
    records = [d["metrics"] for r, d in out]
    csv_out(path / "stage3_sealed_results.csv", records)
    csv_out(path / "effects.csv", effects(records))
    decisions = {(d["case"], d["arm"]): d for r, d in out}
    write(
        path / "sealed_diffs.json",
        {
            a: [
                compare(decisions[c["case"], "U0"], decisions[c["case"], a])
                for c in sealed
            ]
            for a in CHAINS
        },
    )
    verify(path)
    counts = {}
    with (path / "episodes.jsonl").open() as f:
        for r in map(json.loads, f):
            split = counts.setdefault(r["split"], dict(episodes=0, steps=0))
            split["steps"] += r["steps"]
            split["episodes"] += 1
    write(
        path / "budget.json",
        dict(
            by_split=counts,
            steps=sum(x["steps"] for x in counts.values()),
            episodes=sum(x["episodes"] for x in counts.values()),
        ),
    )
    write(
        path / "receipt.json",
        dict(
            time=now(),
            mirrors=[sha(root / f"opened-{seed}.json") for root in (LOG, LIB)],
            episodes_sha=sha(path / "episodes.jsonl"),
            decisions_sha=sha(path / "decisions.jsonl"),
            budget_sha=sha(path / "budget.json"),
        ),
    )
