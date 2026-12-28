"""Read-only V8.1 archive audit. Run python -I recount.py [archive].

Only the standard library and NumPy are needed. No simulation, policy code,
saved models or reported confidence intervals are used to score episodes.
"""

from collections import Counter, defaultdict
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


TASKS = "ABCD"
PERTURBATIONS = ("drift", "new")
CHAINS = tuple(f"chain-{n}" for n in range(1, 6))
HOLDS = tuple(f"hold-{n}" for n in range(1, 6))
BASELINES = (
    "always_parametric",
    "unshielded_es_rl",
    "always_safe_rl",
    "no_switch_adaptive",
    "hand_adaptive_router",
    "U0",
    "oracle_bc_ref",
)
METHODS = BASELINES + CHAINS + HOLDS
POOLS = {"pooled": CHAINS, "matched_hold": HOLDS}
ROUTES = ("parametric_law", "safe_residual_rl", "unshielded_es_rl", "oracle_bc_ref")
FIXED = {
    "always_parametric": "parametric_law",
    "always_safe_rl": "safe_residual_rl",
    "safe_residual_rl": "safe_residual_rl",
    "unshielded_es_rl": "unshielded_es_rl",
    "oracle_bc_ref": "oracle_bc_ref",
}
TAGS = ("stage", "chain", "config", "task", "perturbation", "method")
METRICS = (
    "strict",
    "safe_sr",
    "steps",
    "teacher_steps",
    "failed",
    "switched",
    "rescued",
    "shield_abort",
    "hard_overload",
    "timeout",
)
PERCENT = {"strict", "safe_sr", "failed", "switched", "rescued"}
DRAWS = 10_000
SEED = 810401
KINDS = ("drawer_v81", "slot_visible_v81", "deceptive_barrier", "deceptive_ratchet")
HARD = {"force_limit", "timeout", "bounds", "forbidden_collision"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def obj(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def stream(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line, object_pairs_hook=unique_object)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def local(root, name):
    path = Path(name)
    need(
        not path.is_absolute()
        and ".." not in path.parts
        and (root / path).resolve().is_relative_to(root),
        "nonlocal artifact",
    )
    return root / path


def verify_hashes(root, hashes):
    for name, digest in hashes.items():
        actual = hashlib.sha256()
        with local(root, name).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                actual.update(block)
        need(actual.hexdigest() == digest, f"artifact digest {name}")


def verify_order(*records):
    dates = [datetime.fromisoformat(r["utc"].replace("Z", "+00:00")) for r in records]
    need(all(d.tzinfo for d in dates) and sorted(dates) == dates, "opening order")


def integrity(root):
    names = ("manifest.json", "freeze.json", "sealed_lock.json", "receipt.json")
    records = [obj(local(root, name)) for name in names]
    verify_order(*records)
    for name, record, field in zip(
        names, records[1:], ("manifest_sha256", "freeze_sha256", "lock_sha256")
    ):
        verify_hashes(root, {name: record[field]})
    need(list(root.glob("sealed_lock*")) == [root / names[2]], "multiple locks")
    required = {"episodes.jsonl", "decisions.jsonl"}
    hashes = records[-1]["hashes"]
    need(required <= hashes.keys(), "missing ledger hash")
    verify_hashes(root, hashes)
    inventory = root / "SHA256SUMS"
    if inventory.exists():
        sums = {}
        for line in inventory.read_text(encoding="utf-8").splitlines():
            digest, filename = line.split(maxsplit=1)
            filename = filename.removeprefix("*").removeprefix("./")
            need(filename not in sums, "duplicate checksum")
            sums[filename] = digest
        need(
            required.union(names, {"effects.csv", "budget.json"}) <= sums.keys(),
            "incomplete checksum inventory",
        )
        verify_hashes(root, sums)
    return records[2]["utc"]


def key(row):
    need(type(row["chain"]) is int and type(row["config"]) is int, "seed identity")
    return tuple(row[field] for field in TAGS)


def sampling_frame():
    """Enumerate the registered cells, including all nonpromoted candidates."""
    frame = set()
    gate = (
        "always_parametric",
        "no_switch_adaptive",
        "safe_residual_rl",
        "unshielded_es_rl",
        "oracle_bc_ref",
    )
    dev = ("U0", "always_safe_rl", "always_parametric")
    for stage, base, reps, methods in (
        ("gate", 8110000, 4, gate),
        ("dev", 8120000, 3, dev),
        ("promo", 8130000, 3, ("U0", "p1", "p2", "p3")),
        ("sealed", 8150000, 10, METHODS),
    ):
        for chain in range(1, 6) if stage in ("dev", "promo") else (0,):
            for i, task in enumerate(TASKS if stage == "sealed" else TASKS[:3]):
                for j, perturbation in enumerate(PERTURBATIONS):
                    for r in range(reps):
                        config = base + 1000 * chain + 100 * i + 10 * j + r
                        for method in methods:
                            frame.add(
                                (stage, chain, config, task, perturbation, method)
                            )
    return frame


def verify_physics(row, data):
    """Infer the first force veto and 61-step rest event from the 200 Hz samples."""
    n, reason, scene = row["steps"], row["reason"], row["scene"]
    forces, checks = data["forces"], data["checks"]
    need(
        forces.shape == (n,) and checks.shape == (n, 8) and np.isfinite(checks).all(),
        "physical samples",
    )
    need(
        np.all(forces >= 0) and np.isclose(forces.max(), row["peak_n"], rtol=1e-7),
        "physical peak",
    )
    need(
        not np.any(forces[:-1] >= 15)
        and (forces[-1] >= 15) == (reason == "force_limit"),
        "force veto",
    )
    q, velocity, speed, impact, pin, bump, touch, locked = checks.T
    need(
        np.all(speed >= np.abs(velocity))
        and np.all(checks[:, 3:6] >= 0)
        and np.all((touch == 0) | (touch == 1)),
        "physical magnitudes",
    )
    error = q - scene["distance"]
    crossed = []
    expected = np.ones(n, dtype=bool)
    if row["task"] != "A":
        first = (q > scene["first"]) & (bump > 0)
        rear = (error > -scene["crest"]) & (pin > 0)
        expected = np.logical_or.accumulate(first) & rear
        for events in (first, rear):
            crossed.append(int(np.argmax(events)) + 1 if events.any() else None)
    need(np.array_equal(locked, expected), "engagement")
    need(row["crossing"] == (crossed or [None, None]), "crossing")
    need(np.isclose(row["error_m"], error[-1], atol=1e-8), "terminal error")
    good = (
        (touch == 0)
        & (impact <= 1e-7)
        & expected
        & (np.abs(error) <= 0.005)
        & (speed <= 0.005)
    )
    # A veto is decided before updating the stability counter on that sample.
    if reason in ("force_limit", "forbidden_collision"):
        good = good[:-1]
    steps = np.arange(1, len(good) + 1)
    runs = steps - np.maximum.accumulate(np.where(good, 0, steps))
    stable = runs[-1] if runs.size else 0
    need(
        not np.any(runs[:-1] >= 61)
        and (stable == 61) == (reason == "success")
        and stable == row["stable_steps"],
        "stable verdict",
    )


def public_failure(obs, event):
    """The first validation uses only public packets, not the terminal judge."""
    if event is not None or len(obs) < 4:
        return 1
    gap = obs[-2:, 6] - obs[-2:, 3]
    return int(
        np.max(obs[-3:, 9]) >= 0.04
        or abs(np.mean(gap)) >= 0.006
        or abs(obs[-1, 3] - obs[-2, 3]) >= 0.003
    )


def verify_trace(root, row):
    scene = row["scene"]
    need(
        scene["seed"] == row["config"]
        and scene["index"] == row["config"] * 100 + row["layout"]
        and scene["kind"] == KINDS[TASKS.index(row["task"])],
        "layout identity",
    )
    raw = local(root, row["trace"]).read_bytes()
    need(sha(raw) == row["trace_sha256"], "trace digest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        fields = {"forces", "checks", "action", "obs", "tool", "qpos"}
        if row["teacher_steps"]:
            fields.update(("x", "delta"))
        need(set(archive.files) == fields, "unexpected trace fields or teacher labels")
        data = {k: archive[k] for k in fields}
        if row["teacher_steps"]:
            need(
                len(data["x"]) == len(data["delta"])
                and np.isfinite(data["x"]).all()
                and np.isfinite(data["delta"]).all(),
                "teacher labels",
            )
        verify_physics(row, data)
        n = row["steps"]
        commands = (n + 9) // 10
        action, obs, tool, qpos = (data[k] for k in ("action", "obs", "tool", "qpos"))
        need(
            action.shape == (commands, 3)
            and obs.shape == (commands, 13)
            and tool.shape == (n, 4)
            and len(qpos) == commands + 1
            and all(np.isfinite(a).all() for a in (action, obs, tool, qpos)),
            "command samples",
        )
        need(np.all(np.linalg.norm(action, axis=1) <= 0.008000001), "action bound")
        indices = np.minimum(np.arange(1, commands + 1) * 10, n) - 1
        need(
            np.allclose(qpos[1:, 9], data["checks"][indices, 0], atol=1e-8),
            "position samples",
        )
        # Each controller packet sees the peak tool force of the previous window.
        peaks = tool[: (commands - 1) * 10, 0].reshape(-1, 10).max(axis=1)
        need(
            obs[0, 9] == 0
            and np.allclose(obs[1:, 9], peaks)
            and np.all(tool[:, 0] >= 0)
            and np.all(tool[:, 0] <= data["forces"] + 1e-8),
            "tool observation",
        )
        event = row["event"]
        if event is not None:
            tick = round(event["t"] * 20)
            need(
                0 <= tick < commands
                and tick / 20 == event["t"]
                and np.allclose(event["tcp"], obs[tick, :3])
                and np.isclose(
                    event["force"], max(obs[tick, 9], np.linalg.norm(obs[tick, 10:]))
                ),
                "shield event",
            )
        if row["phase"] == "validate":
            return public_failure(obs, event)


def check_episode(row):
    phase, reason, route = row["phase"], row["reason"], row["route"]
    n, teacher, peak = row["steps"], row["teacher_steps"], row["peak_n"]
    need(phase in ("probe", "train", "validate", "retry", "final"), "unknown phase")
    need(route == "probe" if phase == "probe" else route in ROUTES, "route")
    need(type(n) is int and 0 < n <= 1600, "episode length")
    need(type(row["warnings"]) is int and row["warnings"] >= 0, "warning counter")
    need(
        type(teacher) is int
        and teacher
        == (n if row["method"] == "oracle_bc_ref" and phase == "train" else 0),
        "teacher billing",
    )
    if phase != "probe":
        expected = FIXED.get(row["method"])
        need(route == expected if expected else route in ROUTES[:2], "method route")
    need(
        np.isfinite(peak) and peak >= 0 and (peak >= 15) == (reason == "force_limit"),
        "force verdict",
    )
    need(n < 1600 or reason in HARD or reason == "success", "hidden timeout")
    limit = row["limit"]
    need(
        type(limit) is int and n <= limit <= 1600 and limit % 10 == 0, "episode horizon"
    )
    if phase != "train":
        need(limit == (650 if phase == "probe" else 1600), "evaluation horizon")
    if reason in ("timeout", "support_complete"):
        need(n == limit, "premature stop")
    allowed = {"success", "shield_abort", "stall", *HARD}
    if phase == "probe":
        allowed.add("probe_complete")
    if phase == "train":
        allowed.add("support_complete")
    need(reason in allowed, "phase verdict")
    need(reason != "shield_abort" or row["abort_requested"], "missing abort request")
    if reason in ("shield_abort", "stall"):
        need(row["event"] is not None, "missing shield event")


def score(rows, failed):
    for row in rows:
        check_episode(row)
    external = [(r["phase"], r["layout"]) for r in rows if r["phase"] != "train"]
    expected = [("probe", 0), ("validate", 10)]
    if ("retry", 11) in external:
        expected.append(("retry", 11))
    expected.extend([("final", 20), ("final", 21)])
    train = [r for r in rows if r["phase"] == "train"]
    need(
        external == expected
        and rows[0]["phase"] == "probe"
        and rows[-3]["phase"] in ("validate", "retry")
        and all(r["phase"] == "final" for r in rows[-2:])
        and all(r["layout"] == 30 + i for i, r in enumerate(train)),
        "evaluation protocol",
    )
    steps = sum(r["steps"] for r in rows)
    need(steps <= 18000, "configuration budget")
    validation = next(r for r in rows if r["phase"] == "validate")
    initial, final = validation["route"], rows[-3]["route"]
    need(all(r["route"] == final for r in rows[-2:]), "final route")
    reasons = Counter(r["reason"] for r in rows)
    strict = int(
        rows[0]["reason"] == "probe_complete"
        and all(r["reason"] == "success" for r in rows[-3:])
        and HARD.isdisjoint(reasons)
    )
    switched = int(initial != final)
    return dict(
        initial=initial,
        final=final,
        strict=strict,
        safe_sr=sum(r["reason"] == "success" for r in rows[-2:]) / 2,
        steps=steps,
        teacher_steps=sum(r["teacher_steps"] for r in rows),
        hard_overload=reasons["force_limit"],
        timeout=reasons["timeout"],
        shield_abort=reasons["shield_abort"],
        failed=failed,
        switched=switched,
        rescued=int(failed and switched and strict),
        train_hard=sum(r["reason"] == "force_limit" for r in train),
        train_abort=sum(r["reason"] == "shield_abort" for r in train),
        warnings=sum(r["warnings"] for r in rows),
    )


def check_decision(decision, rows, failed):
    need(rows and all(key(row) == key(decision) for row in rows), "crossed episodes")
    recounted = score(rows, failed)
    for field, value in recounted.items():
        need(value == decision[field], f"recounted {field}")
    action = decision["action"]
    retried = rows[-3]["phase"] == "retry"
    need((action != "keep") == retried and (failed or not retried), "retry trigger")
    if retried:
        transitions = {
            ("parametric_law", "parametric_law"): ("retry_parametric",),
            ("parametric_law", "safe_residual_rl"): (
                "switch_to_safe_rl_warmstart",
                "tighten_shield_and_explore",
            ),
            ("safe_residual_rl", "safe_residual_rl"): (
                "rollback_best_safe",
                "tighten_shield_and_explore",
            ),
        }
        pair = recounted["initial"], recounted["final"]
        need(action in transitions.get(pair, ()), "retry action")
    return dict(zip(TAGS, key(decision)), **recounted, action=action)


def ledgers(root):
    frame = sampling_frame()
    episodes, scenes, budget, failed = defaultdict(list), {}, {}, {}
    for row in stream(root / "episodes.jsonl"):
        tags = key(row)
        need(tags in frame, "unregistered episode")
        check_episode(row)
        rejected = verify_trace(root, row)
        if rejected is not None:
            failed[tags] = rejected
        identity = row["config"], row["layout"]
        need(
            scenes.setdefault(identity, row["scene"]) == row["scene"],
            "unpaired layouts",
        )
        episodes[tags].append(row)
        costs = budget.setdefault(
            row["stage"], dict(episodes=0, steps=0, teacher_steps=0)
        )
        costs["episodes"] += 1
        costs["steps"] += row["steps"]
        costs["teacher_steps"] += row["teacher_steps"]
    need(budget == obj(root / "budget.json"), "stage budgets")
    sealed = []
    for decision in stream(root / "decisions.jsonl"):
        tags = key(decision)
        need(tags in frame, "unregistered or duplicate decision")
        frame.remove(tags)
        recounted = check_decision(decision, episodes.pop(tags, []), failed.get(tags))
        if decision["stage"] == "sealed":
            sealed.append(recounted)
    need(not frame and not episodes, "missing decision")
    return sealed, budget


def verify_table(path, expected, fields):
    """Reject duplicate or missing keys and compare all recomputed columns."""

    def index(row):
        return tuple(str(row[field]) for field in fields)

    lookup = {index(row): row for row in expected}
    need(len(lookup) == len(expected) > 0, f"duplicate expected {path.name}")
    with path.open(newline="", encoding="utf-8") as handle:
        table = csv.DictReader(handle)
        columns = table.fieldnames or []
        need(
            len(columns) == len(set(columns)) and set(columns) == expected[0].keys(),
            f"header {path.name}",
        )
        for actual in table:
            want = lookup.pop(index(actual), None)
            need(want is not None, f"unexpected or duplicate {path.name}")
            need(
                None not in actual and want.keys() <= actual.keys(),
                f"columns {path.name}",
            )
            for name, value in want.items():
                if isinstance(value, (int, float)):
                    ok = abs(float(actual[name]) - value) <= 1e-8
                else:
                    ok = actual[name] == str(value)
                need(ok, f"changed {path.name} {name}")
    need(not lookup, f"incomplete {path.name}")


def route_matrix(rows, scope, configs):
    counts = defaultdict(Counter)
    for row in rows:
        method = row["method"]
        pair = row["initial"], row["final"]
        labels = [method, *(name for name, arms in POOLS.items() if method in arms)]
        for label in labels:
            result = counts[(label, *pair)]
            result["count"] += 1
            for metric in ("failed", "switched", "rescued", "strict"):
                result[metric] += row[metric]
    for (method, initial, final), count in counts.items():
        denom = len(POOLS[method]) if method in POOLS else 1
        yield dict(
            scope=scope,
            method=method,
            initial=initial,
            final=final,
            configs=configs,
            fraction=count["count"] / denom / configs,
            **{k: v / denom for k, v in count.items()},
        )


def metrics(draws, count):
    values = {
        name: draws[:, j] / count * (100 if name in PERCENT else 1)
        for j, name in enumerate(METRICS)
    }
    failed, rescued = (
        draws[:, METRICS.index("failed")],
        draws[:, METRICS.index("rescued")],
    )
    values["rescue_rate"] = np.divide(
        100 * rescued, failed, out=np.full_like(failed, np.nan), where=failed > 0
    )
    return values


def check_hold(chain, hold):
    need(
        hold["initial"] == chain["initial"] and hold["failed"] == chain["failed"],
        "unmatched hold",
    )
    need(
        hold["final"] == hold["initial"]
        and hold["switched"] == 0
        and hold["rescued"] == 0,
        "hold switched",
    )


def statistics(rows):
    """Sample entire configurations, preserving pairing across outcomes and chains."""
    cells = defaultdict(dict)
    for row in rows:
        config, method = row["config"], row["method"]
        group = cells[row["task"], row["perturbation"]].setdefault(config, {})
        need(method not in group, "duplicate sealed arm")
        group[method] = row
    need(set(cells) == {(t, p) for t in TASKS for p in PERTURBATIONS}, "sealed strata")
    need(
        all(
            len(cell) == 10
            and all(group.keys() == set(METHODS) for group in cell.values())
            for cell in cells.values()
        ),
        "incomplete pairing",
    )
    for cell in cells.values():
        for group in cell.values():
            for chain, hold in zip(CHAINS, HOLDS):
                check_hold(group[chain], group[hold])
    effects, matrix = [], []
    for scope in ("all", "CD", "D", "A", "B", "C"):
        rng = np.random.default_rng(SEED)
        totals = np.zeros((DRAWS + 1, len(METHODS), len(METRICS)))
        configs = 0
        included = []
        for (task, _), cell in sorted(cells.items()):
            if scope != "all" and task not in scope:
                continue
            n = len(cell)
            configs += n
            records = [cell[c][m] for c in sorted(cell) for m in METHODS]
            included.extend(records)
            data = np.array([[r[k] for k in METRICS] for r in records], dtype=float)
            block = data.reshape(n, len(METHODS), len(METRICS))
            totals[0] += block.sum(axis=0)
            selected = rng.integers(n, size=(DRAWS, n))
            # Count how often each configuration was selected in each draw.
            selected += np.arange(DRAWS)[:, None] * n
            weights = np.bincount(selected.ravel(), minlength=DRAWS * n).reshape(
                DRAWS, n
            )
            totals[1:] += (weights @ block.reshape(n, -1)).reshape(totals[1:].shape)
        matrix.extend(route_matrix(included, scope, configs))
        values = {m: metrics(totals[:, i], configs) for i, m in enumerate(METHODS)}
        for name, arms in POOLS.items():
            indices = [METHODS.index(m) for m in arms]
            values[name] = metrics(totals[:, indices].mean(axis=1), configs)
        for method in ("pooled", *CHAINS):
            controls = (
                (*BASELINES, "matched_hold")
                if method == "pooled"
                else ("U0", HOLDS[CHAINS.index(method)])
            )
            for baseline in controls:
                for metric, a in values[method].items():
                    b = values[baseline][metric]
                    diff = b - a if metric in ("steps", "teacher_steps") else a - b
                    valid = diff[1:][np.isfinite(diff[1:])]
                    low, high = (
                        np.percentile(valid, (2.5, 97.5))
                        if len(valid)
                        else ("NA", "NA")
                    )
                    effects.append(
                        dict(
                            scope=scope,
                            method=method,
                            baseline=baseline,
                            metric=metric,
                            configs=configs,
                            value=a[0] if np.isfinite(a[0]) else "NA",
                            base_value=b[0] if np.isfinite(b[0]) else "NA",
                            estimate=diff[0] if np.isfinite(diff[0]) else "NA",
                            low=low,
                            high=high,
                            valid_draws=len(valid),
                        )
                    )
    return effects, matrix


def audit(root):
    root = Path(root).resolve()
    opened_at = integrity(root)
    sealed, budget = ledgers(root)
    verify_table(root / "stage3_sealed_results.csv", sealed, TAGS)
    effects, matrix = statistics(sealed)
    verify_table(
        root / "effects.csv", effects, ("scope", "method", "baseline", "metric")
    )
    verify_table(
        root / "route_switch_matrix.csv",
        matrix,
        ("scope", "method", "initial", "final"),
    )
    return dict(
        verified=True,
        opened_at=opened_at,
        sealed_configurations=len({r["config"] for r in sealed}),
        methods=len(METHODS),
        budget=budget,
        bootstrap=DRAWS,
        paired_effects=len(effects),
        pooled_vs_U0={
            r["metric"]: [r[k] for k in ("estimate", "low", "high")]
            for r in effects
            if r["scope"] == "all" and r["method"] == "pooled" and r["baseline"] == "U0"
        },
    )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(audit(path), indent=2, allow_nan=False))
