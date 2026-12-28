"""One chain's Dev fit, independent paired Promo gate and decision audit.

An example is one public probe and four measured deployment outcomes.
No per-configuration examples or identifiers enter a deployable policy.
"""

import numpy as np


ROUTES = ("parametric_law", "residual_bc", "residual_dagger", "residual_es_rl")
FEATURES = ("disp", "lag", "nonlinear", "jitter", "margin", "load", "side")
CANDIDATES = ("compact", "balanced", "cautious")
METRICS = ("strict", "steps", "teacher_steps")


def _features(signature):
    if set(signature) != set(FEATURES):
        raise ValueError("expected only public probe features")
    x = np.asarray([signature[k] for k in FEATURES], dtype=float)
    if x.shape != (len(FEATURES),) or not np.isfinite(x).all():
        raise ValueError("invalid probe measurement")
    return x


def _utility(row):
    """Lexicographic benefit. Costs include *all* deployments, even failures."""
    passed, steps, teacher = (row[k] for k in METRICS)
    if not (
        passed in (0, 1)
        and isinstance(steps, (int, np.integer))
        and isinstance(teacher, (int, np.integer))
        and 0 < steps <= 16000
        and 0 <= teacher <= min(3200, steps)
    ):
        raise ValueError("invalid outcome")
    return int(passed), -int(steps), -int(teacher)


def _training_data(examples):
    x, y = [], []
    for row in examples:
        if set(row) != {"signature", "outcomes"} or set(row["outcomes"]) != set(ROUTES):
            raise ValueError("expected paired Dev outcomes for all four methods")
        x.append(_features(row["signature"]))
        outcomes = [row["outcomes"][r] for r in ROUTES]
        if any(set(o) != set(METRICS) for o in outcomes):
            raise ValueError("expected only success and measured costs")
        y.append([_utility(o) for o in outcomes])
    if not x:
        raise ValueError("empty Dev chain")
    return np.array(x), np.array(y, dtype=np.int64)


def _best(totals):
    # Tuples keep strict successes ahead of both costs without scale factors.
    index = max(range(len(ROUTES)), key=lambda j: tuple(totals[j]))
    return index, totals[index]


def _tree(x, y, depth, min_leaf):
    """Greedily split on the gain in paired utility from choosing two routes."""
    n = len(x)
    totals = y.sum(axis=0)
    route, base = _best(totals)
    leaf = dict(route=ROUTES[route], n=n)
    if not depth or n < 2 * min_leaf:
        return leaf
    best = tuple(base)
    split = None
    for j, feature in enumerate(FEATURES):
        order = x[:, j].argsort()
        values = x[order, j]
        prefix = y[order].cumsum(axis=0)
        for k in range(min_leaf, n - min_leaf + 1):
            if values[k - 1] == values[k]:
                continue
            _, left = _best(prefix[k - 1])
            _, right = _best(totals - prefix[k - 1])
            score = tuple(left + right)
            if score > best:
                best = score
                split = feature, float((values[k - 1] + values[k]) / 2), order, k
    if split is None:
        return leaf
    feature, threshold, order, k = split
    lo, hi = order[:k], order[k:]
    return dict(
        feature=feature,
        threshold=threshold,
        left=_tree(x[lo], y[lo], depth - 1, min_leaf),
        right=_tree(x[hi], y[hi], depth - 1, min_leaf),
    )


def _route(tree, x):
    while "route" not in tree:
        value = x[FEATURES.index(tree["feature"])]
        tree = tree["left" if value <= tree["threshold"] else "right"]
    return tree["route"]


def select(policy, signature):
    """Deploy the frozen policy using only the current public probe."""
    return _route(policy["tree"], _features(signature))


def proposals(examples, seed):
    """Fit three bounded trees from one chain. No promotion feedback.

    Add a bootstrap draw to unit weights so that every configuration is
    represented. One weight applies jointly to its four paired outcomes.
    """
    x, y = _training_data(examples)
    rng = np.random.default_rng(seed)
    n = len(x)
    f = dict(zip(FEATURES, x.T))
    clearance = np.clip(f["margin"], 0, 1) / (
        1 + abs(f["jitter"]) + abs(f["side"]) + abs(f["nonlinear"])
    )
    policies = {}
    for depth, name in enumerate(CANDIDATES, 1):
        weights = 1 + rng.multinomial(n, np.full(n, 1 / n))
        weighted = y * weights[:, None, None]
        tree = _tree(x, weighted, depth, min_leaf=max(2, (n + 7) // 8))
        chosen = [ROUTES.index(_route(tree, row)) for row in x]
        misses = y[np.arange(n), chosen, 0] == 0
        # Use strict misses as a proxy for validation failure. A retry must
        # have rescued at least one such case in the paired Dev measurements.
        retry, rescue = _best(weighted[misses].sum(axis=0))
        fallback = ROUTES[retry] if rescue[0] else "keep"

        # More cautious proposals use lower clearance quantiles, slower
        # pulses and a higher reserve for supervision. The pulse is set
        # before observing any target measurements.
        reserve = depth / 4 + float(rng.uniform(-0.075, 0.075))
        room = float(np.quantile(clearance, 1 - reserve))
        speed = 0.0037 + 0.0003 * (room * 0.70 + (1 - reserve) * 0.30)
        travel = 0.016 + 0.008 * room * (0.55 + 0.45 * reserve)

        def pressure(route, cap):
            # Reserve additional teacher time for frequent misses and for
            # methods that used much of their available budget on Dev.
            j = ROUTES.index(route)
            success, _, cost = weighted[:, j].sum(axis=0) / weights.sum()
            usage = min(1.0, -cost / cap)
            return float((1 - success) + success * reserve * usage)

        bc = pressure("residual_bc", 1500)
        dagger = pressure("residual_dagger", 3200)
        rounds = 3 if dagger >= 0.5 else 2
        # The host executes ten physical steps per control period.
        extra_ticks = min(140, 320 // rounds) - 100
        policies[name] = dict(
            tree=tree,
            travel=travel,
            speed=speed,
            bc_steps=1000 + 10 * round(50 * bc),
            dagger_rounds=rounds,
            dagger_steps=1000 + 10 * round(extra_ticks * dagger),
            fallback=fallback,
            fit=dict(
                n=n,
                misses=int(misses.sum()),
                rescued=int(y[misses, retry, 0].sum()),
                clearance_quantile=room,
                reserve=reserve,
                bc_pressure=bc,
                dagger_pressure=dagger,
            ),
        )
    return policies


def _paired(records):
    groups = {arm: {} for arm in ("U0", *CANDIDATES)}
    for row in records:
        arm, config = row["method"], row["config"]
        if arm not in groups or config in groups[arm]:
            raise ValueError("unexpected or duplicate Promo arm")
        groups[arm][config] = row
    if not groups["U0"] or any(
        g.keys() != groups["U0"].keys() for g in groups.values()
    ):
        raise ValueError("expected complete paired Promo records")
    return groups


def _reason(score, reference, winner):
    for metric, a, b in zip(METRICS, score, reference):
        if a != b:
            higher = a > b if metric == "strict" else a < b
            return ("higher_" if higher else "lower_") + metric
    return "tie_keep_parent" if winner == "U0" else "tie_candidate_order"


def gate(records):
    """Maximize passes, then minimize physical steps, then teacher steps.

    A tie retains U0, otherwise the earliest predeclared candidate wins.
    """
    groups = _paired(records)
    scores = {}
    for arm, rows in groups.items():
        scores[arm] = tuple(map(sum, zip(*map(_utility, rows.values()))))
    winner = max(scores, key=scores.get)
    verdicts = {}
    for arm, score in scores.items():
        reference = "U0" if arm == winner else winner
        if arm == winner == "U0":
            reference = max(CANDIDATES, key=scores.get)
        verdicts[arm] = dict(
            strict=score[0],
            steps=-score[1],
            teacher_steps=-score[2],
            beats_parent=score > scores["U0"],
            selected=arm == winner,
            compared_with=reference,
            reason=_reason(score, scores[reference], winner),
        )
    return dict(
        n=len(groups["U0"]), winner=winner, promoted=winner != "U0", verdicts=verdicts
    )


def compare(records, winner):
    """Keep paired decisions for rejected candidates as well as the winner."""
    groups = _paired(records)
    if winner not in groups:
        raise ValueError("unknown Promo winner")
    decisions = (
        "route",
        "first_route",
        "fallback",
        "travel",
        "speed",
        "bc_steps",
        "dagger_rounds",
        "dagger_steps",
    )

    def brief(row):
        return {k: row[k] for k in (*decisions, "signature", *METRICS) if k in row}

    pairs = []
    for config, base in groups["U0"].items():
        for candidate in CANDIDATES:
            child = groups[candidate][config]
            changes = [k for k in decisions if base.get(k) != child.get(k)]
            pairs.append(
                dict(
                    config=config,
                    candidate=candidate,
                    selected=candidate == winner,
                    changed=bool(changes),
                    changes=changes,
                    U0=brief(base),
                    child=brief(child),
                    delta_steps=child["steps"] - base["steps"],
                    delta_teacher_steps=child["teacher_steps"] - base["teacher_steps"],
                    delta_strict=child["strict"] - base["strict"],
                )
            )
    return pairs
