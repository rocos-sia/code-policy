"""Contextual tool and parameter selection over public observations only."""

import numpy as np
from ..v11_autonomous_rsi import learner as primitives
from ..v11_autonomous_rsi.policy import checked

TOOLS = primitives.TOOLS
K_START = primitives.K_START
U0 = {"memory": []}
HAND = {"memory": [], "hand": True}
ORDER = (1, 2, 0, 3, 4)
QUOTA = (2, 3, 7, 4, 2)
FLOOR = (2, 3, 3, 3, 2)
FEATURES = (
    "progress",
    "lag",
    "drag",
    "peak",
    "retreats",
    "contact_rank",
    "error_mm",
    "overshoot",
    "sustained",
)
# Physical bandwidths in fraction, ticks, N, N, counts, rank, mm, mm, ticks.
WIDTH = np.array([0.30, 3, 2.5, 4, 2, 2, 25, 5, 18])


def context(o):
    if set(o) != {"samples", "goal", "stage", "retreats"}:
        raise ValueError("public observation schema")
    x = np.asarray(o["samples"], dtype=float)
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all() or o["goal"] <= 0:
        raise ValueError("telemetry")
    d = primitives.diagnose(o)
    d["overshoot"] = float(max(0, (x[:, 3].max() - o["goal"]) * 1000))
    d["sustained"] = int((x[:, 4] > 1).sum())
    return {k: d[k] for k in FEATURES}


def vector(d):
    return np.array([d[k] for k in FEATURES], dtype=float)


def update(parent, trajectories):
    """Store kernel regression data without scenes, names, seeds or policies.

    Credit positive changes on the retained incumbent path to a strict win.
    Skip rejected proposals when tracing the next tool on that path. Each
    attempt contributes one denominator, including failures.
    """
    memory = parent["memory"].copy()
    for record in trajectories:
        if set(record) != {"diagnosis", "choices", "strict"}:
            raise ValueError("development feedback schema")
        choices = record["choices"]
        if not choices:
            continue
        trials = []
        next_tool = None
        for j in reversed(range(len(choices))):
            c = choices[j]
            i = TOOLS.index(c["tool"])
            win = int(record["strict"] and j == len(choices) - 1)
            unlock = 0.0
            transition = None
            if record["strict"] and c["gain"] > 0 and next_tool not in (None, i):
                unlock = float(min(1, c["gain"] / 10))
                transition = next_tool
            trials.append(
                dict(
                    tool=i,
                    variant=c["variant"],
                    scale=c["scale"],
                    advance=min(1.0, c["gain"] / 25) * (1 - c["risk"]),
                    win=win,
                    unlock=unlock,
                    to=transition,
                    risk=c["risk"],
                )
            )
            if win or c["gain"] > 0:
                next_tool = i
        memory.append(dict(x=vector(record["diagnosis"]).tolist(), trials=trials[::-1]))
    return {"memory": memory}


def kernel(x, y):
    z = (x - y) / WIDTH
    return float(np.exp(-0.5 * (z @ z)))


def plan(u, initial, current, previous=None):
    """Shrink local per-attempt rates toward neutral Beta prior means."""
    order = list(ORDER)
    variants = [list(range(q)) for q in QUOTA]
    if u.get("hand"):
        first = 2 if initial["progress"] < 0.1 else 1 if initial["error_mm"] > 0 else 3
        order = list(dict.fromkeys([first, 1, 3, 2, 0, 4]))
    if not u["memory"]:
        return dict(
            order=order, quota=list(QUOTA), variants=variants, margin=0.0, sigma=1.7
        )
    # The original context determines allocations. After progress, a second
    # kernel retrieves examples that resemble the new physical state.
    a, b = vector(initial), vector(current)
    n = np.zeros(5)
    wins = np.zeros(5)
    unlock = np.zeros(5)
    risk = np.zeros(5)
    pairs = np.zeros((5, 5))
    attempts = np.zeros((5, max(FLOOR) + sum(QUOTA) - sum(FLOOR)))
    rewards = attempts.copy()
    local_risk = local_n = sigma_sum = sigma_n = 0.0
    for row in u["memory"]:
        x = np.array(row["x"])
        w0 = kernel(a, x)
        w = w0 if previous is None else 0.3 * w0 + 0.7 * kernel(b, x)
        for t in row["trials"]:
            i, v = t["tool"], t["variant"]
            n[i] += w
            wins[i] += w * t["win"]
            unlock[i] += w * t["unlock"]
            risk[i] += w * t["risk"]
            if t["to"] is not None:
                pairs[i, t["to"]] += w0 * t["unlock"]
            if w0 >= 0.5:
                local_risk += t["risk"]
                local_n += 1
            reward = t["win"] + 0.8 * t["unlock"]
            # Share some parameter evidence across nearby and distant contexts.
            v_weight = 0.15 + 0.85 * w
            attempts[i, v] += v_weight
            # Safe progress can guide a parameter prior even on a censored
            # trial. It never counts as a solve or an unlock.
            rewards[i, v] += v_weight * (reward + 0.4 * t["advance"] - t["risk"])
            if i == 3:
                sigma_sum += v_weight * reward * t["scale"]
                sigma_n += v_weight * reward
    utility = (0.4 + wins + 0.8 * unlock - risk) / (4 + n)
    # The learned first parameter can outperform the historical average
    # across the tool's entire grid. Shrink this optimistic term strongly.
    utility += 0.4 * (rewards / (4 + attempts)).max(axis=1)
    if previous is not None:
        utility += 0.5 * pairs[previous] / (2 + pairs[previous].sum())
    # Allocate surplus by largest remainders. Teacher uses one shared demo.
    extra = np.maximum(0.02, utility[:4])
    extra *= (sum(QUOTA) - sum(FLOOR)) / extra.sum()
    quota = list(FLOOR)
    for i in range(4):
        quota[i] += int(extra[i])
    for i in sorted(range(4), key=lambda i: -(extra[i] % 1))[: sum(QUOTA) - sum(quota)]:
        quota[i] += 1
    for i in (1, 2):
        variants[i].sort(key=lambda v: -(rewards[i, v] / (1 + attempts[i, v])))
    return dict(
        order=sorted(ORDER[:-1], key=lambda i: -utility[i]) + [4],
        quota=quota,
        variants=variants,
        margin=min(1.0, local_risk / (2 + local_n)),
        sigma=(3 * 1.7 + sigma_sum) / (3 + sigma_n),
        direct=((wins + 0.4) / (4 + n)).tolist(),
        unlock=(unlock / (4 + n)).tolist(),
        transitions=pairs.tolist(),
    )


def search(evaluate, u, *, learn=True):
    """The bounded evaluator returns public telemetry and one acceptance bit."""
    p = K_START["policy"]
    o, ok = evaluate(p, "initial", None)
    first = current = context(o)
    result = dict(diagnosis=first, choices=[], winner=None, policy=None)
    # Common tool streams across matched arms, independent of host seeds.
    streams = [np.random.default_rng(29311 + i) for i in range(5)]

    def validate(q, name, margin):
        for rep in (1, 2):
            sample, valid = evaluate(q, "validation", name, rep)
            if not valid or context(sample)["peak"] >= 15 - margin:
                return False
        result.update(winner=name, policy=q)
        return True

    try:
        if ok and validate(p, None, 0):
            return result
        if not learn:
            return result
        rule = plan(u, first, current)
        result["plan"] = rule
        remaining = rule["quota"].copy()
        used = [set() for _ in TOOLS]
        last_score = [None] * len(TOOLS)
        best = primitives.score(first)
        probe = demo = None
        while any(remaining):
            # Reserve a retry for a changed incumbent before spending the
            # final quota on the same plateau. Use the same rule for U0.
            available = [i for i in rule["order"] if remaining[i]]
            i = next(
                (
                    i
                    for i in available
                    if i != 4 and (remaining[i] > 1 or last_score[i] != best)
                ),
                available[0],
            )
            name = TOOLS[i]
            if i == 4 and (current["contact_rank"] < 2 or current["sustained"] < 10):
                break
            j = len(used[i])
            v = next((v for v in rule["variants"][i] if v not in used[i]), j)
            remaining[i] -= 1
            last_score[i] = best
            used[i].add(v)
            scale = 1.0
            rng = streams[i]
            if i == 0:
                q = primitives.modify_code_policy(o, p, j, rng)
            elif i == 1:
                if probe is None:
                    probe, _ = evaluate(p, "probe", name)
                q = primitives.identify_physics_params(o, probe, p, v)
            elif i == 2:
                scale = K_START["physics"]["step_mm"] * (
                    1 + 0.25 * min(current["retreats"], 4)
                )
                q = primitives.search_recovery_action(o, p, v, rng, K_START["physics"])
            elif i == 3:
                scale = float(rule["sigma"] / np.sqrt(1 + 0.25 * j))
                theta = np.clip(np.array(p["weights"]) + rng.normal(0, scale, 4), -4, 4)
                q = checked(dict(p, weights=theta.tolist(), warn=9.5))
            else:
                if demo is None:
                    demo, _ = evaluate(p, "teacher", name)
                q = primitives.request_sim_teacher_bc_dagger(p, demo, o)
                if j:
                    q = checked(
                        dict(
                            q,
                            weights=np.mean(
                                [q["weights"], p["weights"]], axis=0
                            ).tolist(),
                        )
                    )
            packet, ok = evaluate(q, "candidate", name)
            d = context(packet)
            value = primitives.score(d)
            gain = max(0.0, value - best) if d["progress"] > 0.08 else 0.0
            choice = dict(
                tool=name,
                variant=v,
                scale=scale,
                value=value,
                gain=gain,
                risk=int(d["peak"] >= 15),
                ok=ok,
                margin=rule["margin"],
            )
            result["choices"].append(choice)
            if ok and validate(q, name, rule["margin"]):
                return result
            if gain > 0:
                p, o, best, current = q, packet, value, d
                rule = plan(u, first, current, i)
    except StopIteration:
        pass
    return result
