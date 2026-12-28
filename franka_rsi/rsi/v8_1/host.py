"""Trusted host, never passes scenes, tags, success labels or costs to policies."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from ..v7_1.baseline import sha, digest, now
from ..v7_1.host import prior
from ..v8.host import KNOWLEDGE
from . import evolve, learner as L, teacher, world

BUDGET = 18000
FIELDS = "stage chain config task perturbation method initial final strict safe_sr steps teacher_steps shield_abort hard_overload timeout failed switched rescued train_hard train_abort warnings action".split()


def save_npz(path, arrays):
    with path.open("xb") as f:
        if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
            raise TypeError("non-numeric trace")
        np.savez_compressed(f, **arrays)
    return sha(path)


def job(args):
    root, cfg, method, policy = args
    tags = {k: cfg[k] for k in FIELDS[:5]}
    tags["method"] = method
    run = f"{cfg['config']}-{method}"
    rows = []
    fit = []
    active = policy.copy()
    steps = 0
    router = evolve.FailureTriggeredRouter(policy)

    def play(phase, j, route, ctrl, limit=1600, demo=False):
        nonlocal steps
        if steps + limit > BUDGET or limit % 10 or (demo and method != L.BC):
            raise ValueError("protocol violation")
        c = world.scene(cfg, j)
        ep, t = world.roll(
            c,
            ctrl,
            limit=limit,
            training=phase == "train",
            teacher=teacher.label if demo else None,
            execute=demo,
        )
        steps += ep["steps"]
        trace = f"traces/{run}-{j}.npz"
        if demo:
            t.update(x=[x for x, _ in ctrl.samples], delta=[y for _, y in ctrl.samples])
        row = dict(
            tags,
            phase=phase,
            route=route,
            layout=j,
            scene=c,
            limit=limit,
            event=ctrl.shield.event,
            **ep,
            trace=trace,
        )
        if root is not None:
            row["trace_sha256"] = save_npz(root / trace, t)
        rows.append(row)
        return t["obs"]

    pulse = L.ActiveShortProbe()
    play("probe", 0, "probe", pulse, 650)
    s = pulse.measure()
    calibration = prior(cfg["device"])[0]
    base = L.parametric_law(s, calibration, KNOWLEDGE)
    initial = route = router.initial(s)
    weights = None

    def support(w, length, role):
        # Reserve validation, a possible retry, and both terminal trials.
        reserve = 4800 if any(r["phase"] == "validate" for r in rows) else 6400
        limit = min(length, (BUDGET - steps - reserve) // 10 * 10)
        if limit < 1000:
            return None
        j = 30 + sum(r["phase"] == "train" for r in rows)
        demo = role == "teacher"
        ctrl = L.Controller(base, "demonstrator" if demo else route, w, active)
        obs = play("train", j, route, ctrl, limit, demo)
        if demo:
            return ctrl.samples
        if route == L.ES:
            return L.v8.reward(obs)
        return obs, ctrl.shield.event

    def search(warm=None, incumbent=None):
        if route == L.SAFE:
            return L.SafeResidualRL(active).fit(support, warm, incumbent)
        if route == L.ES:
            return L.v8.train("residual_es_rl", {}, support)
        if route == L.BC:
            batch = support(None, 1500, "teacher")
            return (L.v8.fit(*zip(*batch)) if batch else None), [
                dict(labels=len(batch))
            ]
        return None, []

    weights, history = search()
    fit.extend(history)
    ctrl = L.Controller(base, route, weights, active)
    obs = play("validate", 10, route, ctrl)
    sig = L.signature(obs, ctrl.shield.event, s)
    failed = int(ctrl.shield.event is not None or not L.confirmed(obs))
    action = router.failure(route, sig) if failed else "keep"
    if action != "keep":
        if action == "retry_parametric":
            base = dict(base, speed=base["speed"] * 0.78, crawl=base["crawl"] * 0.85)
        elif action in ("switch_to_safe_rl_warmstart", "tighten_shield_and_explore"):
            route = L.SAFE
            if action == "tighten_shield_and_explore":
                active.update(
                    warn=max(8.5, policy["warn"] - 0.35),
                    abort=max(12.0, policy["abort"] - 0.22),
                    sigma=0.95 * policy["sigma"],
                )
            weights, history = search(sig, weights)
            fit.extend(history)
        elif action != "rollback_best_safe":
            raise ValueError(action)
        play("retry", 11, route, L.Controller(base, route, weights, active))
    ref = None
    if root is not None and weights is not None:
        name = f"weights/{run}.npz"
        ref = dict(path=name, sha256=save_npz(root / name, weights))
    for j in (20, 21):
        play("final", j, route, L.Controller(base, route, weights, active))
    hard = {"timeout", "force_limit", "forbidden_collision", "bounds"}
    strict = int(
        rows[0]["reason"] == "probe_complete"
        and not any(r["reason"] in hard for r in rows)
        and all(r["reason"] == "success" for r in rows[-3:])
    )

    def count(reason, training=False):
        return sum(
            r["reason"] == reason and (not training or r["phase"] == "train")
            for r in rows
        )

    switched = int(initial != route)
    return rows, dict(
        tags,
        initial=initial,
        final=route,
        strict=strict,
        steps=steps,
        teacher_steps=sum(r["teacher_steps"] for r in rows),
        safe_sr=sum(r["reason"] == "success" for r in rows[-2:]) / 2,
        failed=failed,
        switched=switched,
        rescued=int(failed and switched and strict),
        hard_overload=count("force_limit"),
        timeout=count("timeout"),
        shield_abort=count("shield_abort"),
        train_hard=count("force_limit", True),
        train_abort=count("shield_abort", True),
        warnings=sum(r["warnings"] for r in rows),
        action=action,
        signature=sig,
        probe=s,
        base=base,
        prior=calibration,
        knowledge=digest([KNOWLEDGE, calibration]),
        policy_sha256=digest(policy),
        active=active,
        fit=fit,
        weights=ref,
        theta=weights["theta"].tolist() if route == L.SAFE else None,
    )


def batch(path, configs, arms, workers):
    jobs = [(path, c, m, p) for c in configs for m, p in arms.items()]
    result = []
    with (
        ProcessPoolExecutor(workers) as pool,
        (path / "episodes.jsonl").open("a") as ef,
        (path / "decisions.jsonl").open("a") as df,
    ):
        for episodes, d in pool.map(job, jobs):
            for r in episodes:
                ef.write(json.dumps(r, allow_nan=False) + "\n")
            df.write(json.dumps(d, allow_nan=False) + "\n")
            result.append(d)
    print(
        now(),
        configs[0]["stage"],
        len(result),
        sum(r["steps"] for r in result),
        flush=True,
    )
    return result
