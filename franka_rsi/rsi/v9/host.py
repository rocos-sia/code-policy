"""Trusted scoring and evidence writer. Deployment copies have no persistence."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import continual, interlock_chain_env as env
from .composer import Composer
from .reference import Survey

BASE = Path(__file__).resolve().parents[3]
LOG = BASE / "logs/rsi-v9"
LIB = BASE / "skill_library/v9"


def _numeric(value):
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def encode(x):
    return json.dumps(
        x,
        default=_numeric,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def digest(x):
    return sha256(encode(x).encode()).hexdigest()


def sha(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def score_order(scene, trace, events):
    """Credit committed strokes which physically clear the actual shoulder."""
    keys = sorted(set(scene["pos"]) - {"target"})
    decoy = next(k for k in keys if k not in scene["bolts"])
    touch = int((trace["contacts"] == 1 + keys.index(decoy)).sum())
    moves = [e["mech"] for e in events if e["event"] == "release" and e["mech"] in keys]
    ordered = [k for k in moves if k != decoy]
    cleared = [
        k
        for k, v in zip(keys, trace["qpos"][-1, -len(keys) :])
        if k in scene["clearance"] and v > scene["clearance"][k]
    ]
    return dict(
        order_correct=int(
            ordered == scene["bolts"][::-1] and set(ordered) <= set(cleared)
        ),
        committed=moves,
        cleared=cleared,
        distractor_skip=int(touch == 0),
        distractor_steps=touch,
    )


def compose(seed, perturbation, task, policy, k, arm):
    spec = env.scene(seed, perturbation, task == "T6")
    agent = Survey() if arm == "reference" else Composer(policy, deepcopy(k), arm)
    ep, t = env.roll(spec, agent)
    events = getattr(agent, "events", [])
    d = dict(
        strict=int(ep["reason"] == "success"),
        steps=ep["steps"],
        teacher_steps=0,
        hard_overload=int(ep["reason"] == "force_limit"),
        timeout=int(ep["reason"] == "timeout"),
        shield_abort=ep["shield_abort"],
        peak_n=ep["peak_n"],
        reason=ep["reason"],
        events=events,
        scene=spec,
        knowledge_sha256=digest(k),
        trials=getattr(agent, "trials", []),
        **score_order(spec, t, events),
    )
    return d, [dict(ep, task=task)], t


def deploy(job):
    root, cfg, arms = job
    if cfg["stage"] == "sealed":
        from .library import read, save

        lock = read(LOG / "SEALED.lock")
        if (
            lock["run"] != root.name
            or lock != read(LIB / "SEALED.lock")
            or lock != read(root / "sealed_lock.json")
            or lock["freeze_sha256"] != sha(root / "freeze.json")
            or cfg not in read(root / "sealed_configurations.json")
        ):
            raise ValueError("invalid deployment")
        save(root / "claims" / f"{cfg['config']}.json", cfg)
    elif cfg["config"] >= 10000000 or (
        cfg["task"] == "T6"
        and (cfg["stage"] != "reference" or any(a[2] != "reference" for a in arms))
    ):
        raise ValueError("out of bounds")
    result = []
    for name, chain, method, policy, k in arms:
        tags = dict(cfg, method=name, chain=chain)
        seed, pert, suite = cfg["config"], cfg["perturbation"], cfg["task"]
        if suite == "stream":
            d = continual.run_stream(seed, pert, policy.copy(), method)
            episodes = d.pop("episodes")
        else:
            if suite == "T6" and cfg["stage"] not in ("reference", "sealed"):
                raise ValueError("held out")
            d, episodes, t = compose(seed, pert, suite, policy.copy(), k, method)
            if cfg["stage"] in ("sealed", "reference"):
                path = f"traces/{seed}-{name}-{chain}.npz"
                with (root / path).open("xb") as out:
                    if any(v.dtype.hasobject for v in t.values()):
                        raise ValueError("object array")
                    np.savez_compressed(out, **t)
                d.update(trace=path, trace_sha256=sha(root / path))
        if d["teacher_steps"] or any(e["teacher_steps"] for e in episodes):
            raise ValueError("teacher use")
        result.append(
            (
                dict(
                    d, **tags, policy_sha256=digest(policy), episode_count=len(episodes)
                ),
                [{**tags, "suite": suite, **ep} for ep in episodes],
            )
        )
    return result


def batch(pool, root, configs, arms):
    rows = []
    with (
        (root / "episodes.jsonl").open("a") as ef,
        (root / "decisions.jsonl").open("a") as df,
    ):
        for pairs in pool.map(deploy, [(root, cfg, arms) for cfg in configs]):
            for d, episodes in pairs:
                ef.writelines(encode(ep) + "\n" for ep in episodes)
                df.write(encode(d) + "\n")
                rows.append(d)
    print(
        configs[0]["stage"],
        len(rows),
        "deployments",
        sum(d["steps"] for d in rows),
        "steps",
        flush=True,
    )
    return rows
