"""Search and meta-learning. No imports of the host, layout or test generator."""

import numpy as np
from .policy import BASE, checked, features, propose_llm

TOOLS = (
    "modify_code_policy",
    "identify_physics_params",
    "search_recovery_action",
    "train_safe_residual_rl",
    "request_sim_teacher_bc_dagger",
)
U0 = dict(
    rules={}, default=dict(order=[1, 2, 0, 3, 4], quota=[2, 2, 7, 4, 1], margin=0.0)
)
HAND = dict(hand=True, **U0)
K_START = dict(policy=BASE, physics=dict(step_mm=8.0, hz=20, force_limit=15.0))


def diagnose(o):
    data = np.asarray(o["samples"])
    x, f = data[:, 3], data[:, 4]
    active = np.flatnonzero(f > 0.15)
    moving = np.flatnonzero(x > 0.00065)
    lag = (
        int(np.clip(moving[0] - active[0], 0, 11)) if len(moving) and len(active) else 0
    )
    progress = float(x.max() / o["goal"])
    direction = data[f.argmax(), 5:8]
    # Contact in the most recent continuous segment, not an earlier probe.
    if o["retreats"] and len(active):
        direction = data[active[-1], 5:8]
    n = np.linalg.norm(direction)
    sustained = int((f > 1).sum())
    dim = int(np.linalg.matrix_rank(data[active, 5:8], tol=0.05)) if len(active) else 0
    mode = (
        "blocked"
        if progress < 0.08
        else "overshoot"
        if x[-1] > o["goal"] + 0.002
        else "distributed"
        if sustained >= 5
        else "short"
    )
    return dict(
        signature=mode,
        progress=progress,
        retreats=o["retreats"],
        low_progress_retreat=bool(o["retreats"] > 1 and progress < 0.08),
        normal=(direction / max(n, 1.0e-9)).tolist(),
        point=data[-1, :3].tolist(),
        stage=o["stage"],
        lag=lag,
        drag=float(np.median(f[active])) if len(active) else 0.0,
        peak=float(f.max()),
        contact_rank=dim,
        continuous=bool(dim >= 2 and sustained >= 10),
        error_mm=float((x[-1] - o["goal"]) * 1000),
    )


def modify_code_policy(o, p, j, rng, backend="offline", enabled=False):
    if backend != "offline":
        return propose_llm(o, backend, enabled=enabled)
    d = diagnose(o)
    # Mutate a primitive and its termination parameters, within the same DSL as the model.
    change = dict(
        speed=float(rng.uniform(2.0, 4.6)),
        warn=float(rng.uniform(4, 10)),
        retry=int(rng.integers(1, 5)),
        back=float(rng.uniform(4, 11)),
    )
    if d["progress"] < 0.08:
        change.update(
            stage=d["stage"],
            height=float(rng.uniform(32, 57)),
            offset=rng.uniform(-12, 12, 3).tolist(),
        )
    else:
        change.update(
            stop=float(
                np.clip(p["stop"] + d["error_mm"] * rng.uniform(0.45, 1.1), -2, 16)
            ),
            lead=float(rng.uniform(0, 2)),
        )
    return checked(dict(p, **change))


def identify_physics_params(o, probe, p, j):
    d = diagnose(probe)
    initial = diagnose(o)
    delay = max(initial["lag"], d["lag"])
    resistance = max(d["drag"], initial["drag"])
    return checked(
        dict(
            p,
            lead=float(min(11, delay + j)),
            warn=float(np.clip(3 + 2 * resistance, 4, 10)),
            speed=float(np.clip(2.8 + 0.2 * resistance, 2, 4)),
        )
    )


def search_recovery_action(o, p, j, rng, knowledge):
    d = diagnose(o)
    n = np.array(d["normal"])
    # Polar basis in the public local frame. Try both signs of each axis and
    # the separating normal, then spherical exploration about the incumbent.
    basis = np.eye(3)
    dirs = [basis[0], -basis[0], basis[1], -basis[1], basis[2], -n, -basis[2]]
    v = dirs[j] if j < len(dirs) else rng.normal(size=3)
    v = v / max(np.linalg.norm(v), 1.0e-8)
    radius = knowledge["step_mm"] * (1 + 0.25 * min(d["retreats"], 4))
    delta = v * radius * (0.5 if j < 2 else 1)
    return checked(
        dict(
            p,
            offset=np.clip(delta, -24, 24).tolist(),
            stage=d["stage"],
            back=float(np.clip(radius * 0.5, 3, 12)),
        )
    )


def train_safe_residual_rl(p, j, rng):
    # (1+1) evolution strategy, accepted against episode return by search().
    sigma = 1.7 / np.sqrt(1 + j * 0.25)
    theta = np.clip(np.array(p["weights"]) + rng.normal(0, sigma, 4), -4, 4)
    return checked(dict(p, weights=theta.tolist(), warn=9.5))


def request_sim_teacher_bc_dagger(p, demo, student):
    # Aggregate state labels from a reference rollout and the learner's own states.
    x = []
    y = []
    for record in (demo, student):
        for row in record["samples"]:
            if row[4] > 0.15:
                x.append(features(row[4], row[3] / record["goal"]))
                y.append(1.5 + 0.45 * row[4] - p["speed"])
    theta = np.linalg.solve(np.array(x).T @ x + 0.1 * np.eye(4), np.array(x).T @ y)
    return checked(dict(p, weights=np.clip(theta, -4, 4).tolist(), warn=9.5))


def rule(u, d):
    if u.get("hand"):
        first = 2 if d["progress"] < 0.1 else 1 if d["error_mm"] > 0 else 3
        return dict(
            order=list(dict.fromkeys([first, 1, 3, 2, 0, 4])),
            quota=[2, 2, 7, 4, 1],
            margin=0.0,
        )
    return u["rules"].get(d["signature"], u["default"])


def score(d):
    return -abs(d["error_mm"]) - 0.05 * d["peak"] - 0.1 * d["retreats"]


def search(evaluate, u, seed, knowledge=K_START, learn=True):
    rng = np.random.default_rng(seed)
    p = knowledge["policy"]
    o, ok = evaluate(p, "initial", None)
    first = diagnose(o)
    log = dict(
        diagnosis=first, choices=[], winner=None, policy=None, validation_failures=0
    )

    def verify(candidate, tool, margin):
        for rep in (1, 2):
            packet, valid = evaluate(candidate, "validation", tool, rep)
            if (
                not valid
                or diagnose(packet)["peak"]
                >= knowledge["physics"]["force_limit"] - margin
            ):
                log["validation_failures"] += 1
                return False
        log.update(winner=tool, policy=candidate)
        return True

    try:
        if ok and verify(p, None, 0.0):
            return log
        if not learn:
            return log
        plan = rule(u, first)
        best = score(first)
        for idx in plan["order"]:
            name = TOOLS[idx]
            if idx == 4 and (
                not diagnose(o)["continuous"]
                or len(set(c["tool"] for c in log["choices"])) < 4
            ):
                continue
            for j in range(plan["quota"][idx]):
                if idx == 0:
                    q = modify_code_policy(o, p, j, rng)
                elif idx == 1:
                    if not j:
                        probe, _ = evaluate(p, "probe", name)
                    q = identify_physics_params(o, probe, p, j)
                elif idx == 2:
                    q = search_recovery_action(o, p, j, rng, knowledge["physics"])
                elif idx == 3:
                    q = train_safe_residual_rl(p, j, rng)
                else:
                    demo, _ = evaluate(p, "teacher", name)
                    q = request_sim_teacher_bc_dagger(p, demo, o)
                packet, ok = evaluate(q, "candidate", name)
                d = diagnose(packet)
                value = score(d)
                log["choices"].append(
                    dict(tool=name, return_value=value, ok=ok, signature=d["signature"])
                )
                if ok and verify(q, name, plan["margin"]):
                    return log
                if value > best and (
                    d["progress"] > 0.08 or d["progress"] - first["progress"] > 0.03
                ):
                    p, o, best = q, packet, value
    except StopIteration:
        pass
    return log


def update(records):
    rules = {}
    for sig in sorted(set(r["diagnosis"]["signature"] for r in records)):
        group = [
            r for r in records if r["diagnosis"]["signature"] == sig and r["choices"]
        ]
        if not group:
            continue
        reward = []
        quota = []
        for i, name in enumerate(TOOLS):
            counts = [sum(c["tool"] == name for c in r["choices"]) for r in group]
            wins = [
                n for n, r in zip(counts, group) if r["winner"] == name and r["strict"]
            ]
            reward.append(
                (sum(1 / n for n in wins) + 0.1) / (sum(n > 0 for n in counts) + 1)
            )
            quota.append(
                min(9, max(wins) + 2)
                if wins
                else (1 if any(counts) else U0["default"]["quota"][i])
            )
        order = sorted(range(4), key=lambda i: -reward[i]) + [4]
        quota[4] = 1
        rules[sig] = dict(
            order=order,
            quota=quota,
            margin=min(3.0, sum(r["validation_failures"] for r in group) / len(group)),
            utility=reward,
        )
    return dict(default=U0["default"], rules=rules)
