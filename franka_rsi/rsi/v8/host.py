"""One fresh adaptation per arm and configuration. Never write into deployment K."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from ..v7_1.baseline import sha, digest, read, now
from ..v7_1.host import prior
from . import learner, teacher, world, evolve
from .recount import ALWAYS, BUDGET, TEACHER_BUDGET, SUCCESS

HISTORY = Path("skill_library/v7_2/v72-20261228-0036/chain-1/U1.json")
KNOWLEDGE = read(HISTORY)
DEFAULT = dict(
    travel=0.020,
    speed=0.004,
    bc_steps=1400,
    dagger_steps=1300,
    dagger_rounds=2,
    fallback="keep",
)
ARMS = {m: dict(DEFAULT, always=r) for m, r in zip(ALWAYS, evolve.ROUTES)}
ARMS.update(
    fixed_prior=dict(DEFAULT, always="fixed_prior"),
    hand_adaptive=dict(DEFAULT, rule="hand", fallback="residual_bc"),
    U0=dict(DEFAULT, rule="parent", fallback="residual_dagger"),
)


def save_trace(path, ep, trace, name):
    file = path / "traces" / f"{name}.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, **trace)
    ep.update(trace=str(file.relative_to(path)), trace_sha256=sha(file))


def save_weights(path, model):
    if model is None:
        return None
    with path.open("xb") as f:
        np.savez(f, **model)
    return dict(weights=path.name, sha256=sha(path))


def job(args):
    path, cfg, method, policy = args
    tags = {k: cfg[k] for k in ("split", "chain", "config", "task", "perturbation")}
    tags["method"] = method
    key = f"{tags['config']}-{method}"
    rows = []
    steps = expert = 0
    update = []

    def play(stage, j, ctrl, limit=1600, role=None):
        nonlocal steps, expert
        if limit % 10 or steps + limit > BUDGET:
            raise ValueError("invalid rollout horizon")
        supervise = role in ("teacher", "student")
        c = world.scene(cfg, j)
        result, trace = world.roll(
            c,
            ctrl,
            limit=limit,
            training=stage == "train",
            teacher=teacher.label if supervise else None,
            execute=role == "teacher",
        )
        steps += result["steps"]
        expert += result["teacher_steps"]
        if expert > TEACHER_BUDGET:
            raise ValueError("teacher overdraft")
        record = dict(
            tags, **result, stage=stage, layout=j, case=c, limit=limit, role=role
        )
        if supervise:
            trace["x"] = np.array([x for x, _ in ctrl.samples])
            trace["delta"] = np.array([y for _, y in ctrl.samples])
        save_trace(path, record, trace, f"{key}-{j}")
        rows.append(record)
        return trace

    def support(weights, length, role):
        # Always keep room for the common evaluation, including after rescue.
        used = sum(r["stage"] == "train" for r in rows)
        reserve = 3200 if any(r["stage"] == "validation" for r in rows) else 4800
        remaining = BUDGET - steps - reserve
        if role != "search":
            remaining = min(remaining, TEACHER_BUDGET - expert)
        limit = min(length, remaining // 10 * 10)
        if limit < 900:
            return None
        ctrl = learner.Controller(base, weights)
        trace = play("train", 30 + used, ctrl, limit, role)
        if role == "search":
            return learner.reward(trace["obs"])
        return ctrl.samples

    prior_info = prior(cfg["device"])[0]
    if policy.get("always") == "fixed_prior":
        base = learner.legacy.fixed(0.0052, 0.008)
        initial = "fixed_prior"
        sig = s = None
        weights = None
    else:
        probe = learner.ActiveShortProbe(policy["travel"], policy["speed"])
        play("probe", 0, probe, 650)
        s = probe.features()
        s["valid"] = bool(s["valid"] and rows[-1]["reason"] == "probe_complete")
        sig = probe.signature()
        base = learner.parametric_law(s, prior_info, KNOWLEDGE)
        initial = learner.route(policy, sig)
        weights, log = learner.train(initial, policy, support)
        update.append(dict(route=initial, fit=log))
    route = initial
    val = learner.Controller(base, weights)
    validation = learner.confirmed(play("validation", 10, val)["obs"])
    fallback = policy["fallback"]
    # Only the host evaluates the validation predicate. The controller never
    # receives a reason, task label, scored state or deployment ID.
    if not validation and fallback not in ("keep", initial):
        alternative, log = learner.train(fallback, policy, support)
        if alternative is not None or fallback == "parametric_law":
            route, weights = fallback, alternative
        update.append(dict(route=fallback, fit=log, adopted=route == fallback))
    ref = save_weights(path / "weights" / f"{key}.npz", weights)
    for j in (20, 21):
        play("final", j, learner.Controller(base, weights))
    d = dict(
        tags,
        route=route,
        first_route=initial,
        confirmed=validation,
        signature=sig,
        probe=s,
        base=base,
        weights=ref,
        knowledge=digest([KNOWLEDGE, prior_info]),
        prior=prior_info,
        policy_sha256=digest(policy),
        update=update,
        strict=int(all(r["reason"] in SUCCESS for r in rows)),
        safe_sr=sum(r["reason"] == "success" for r in rows[-2:]) / 2,
        steps=steps,
        teacher_steps=expert,
        **{k: policy[k] for k in DEFAULT},
    )
    return rows, d


def batch(path, configs, arms, workers):
    out = []
    jobs = [(path, c, m, p) for c in configs for m, p in arms.items()]
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (path / "decisions.jsonl").open("a") as f,
        (path / "episodes.jsonl").open("a") as g,
    ):
        for rows, d in pool.map(job, jobs):
            for ep in rows:
                g.write(json.dumps(ep, allow_nan=False) + "\n")
            f.write(json.dumps(d, allow_nan=False) + "\n")
            out.append(d)
    print(
        now(),
        configs[0]["split"],
        len(out),
        sum(d["steps"] for d in out),
        "steps",
        flush=True,
    )
    return out
