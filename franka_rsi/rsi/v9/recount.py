"""Read-only V9 verification with Python and NumPy. Run python -I recount.py [run].

The study writer calls produce(root). The CLI always verifies existing results.
Bootstrap intervals condition on the frozen chains. Counts and costs are means
per configuration. Rates and rate differences are fractions, not percentages.
"""

from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


DRAWS = 10_000
COMBO_LIMIT = 6600
SEED = 910401
PER_STRATUM = {"stream": 20, "T5": 10, "T6": 10}
SCOPES = {
    "all": ("stream", "T5", "T6"),
    "stream": ("stream",),
    "T5": ("T5",),
    "T6": ("T6",),
    "combo": ("T5", "T6"),
}
BLIND = "matched_blind_order"
SHARED = (
    "fixed_order_baseline",
    "naive_continual",
    "flat_no_library",
    "hand_continual_composer",
    "U0",
)
CHAINS = (1, 2, 3, 4, 5)
ARMS = [(m, 0) for m in SHARED] + [(m, c) for m in ("U1", BLIND) for c in CHAINS]
POOLS = [("U1", "mean"), (BLIND, "mean")]
COMMON = (
    "strict",
    "steps",
    "teacher_steps",
    "hard_overload",
    "timeout",
    "shield_abort",
    "episode_count",
)
COMPOSITION = ("order_correct", "distractor_skip", "distractor_steps")
RETENTION = ("BWT", "FWT", "mean_retention", "worst_drop", "mean_worst_drop")
STREAM_TASKS = ("T1", "T2", "T3", "T4")
COSTS = {"steps", "teacher_steps", "distractor_steps"}
HARD = {"timeout", "force_limit", "forbidden_collision", "bounds"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate JSON field")
    return dict(pairs)


def sealed(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line, object_pairs_hook=unique_object)
            if row["stage"] == "sealed":
                yield row


def binary(values):
    return all(type(x) is int and x in (0, 1) for x in values)


def paired(rows):
    """The configuration seed is shared by exactly the 15 prescribed arms."""
    frame = {
        (task, p): defaultdict(dict)
        for task in PER_STRATUM
        for p in ("nominal", "drift")
    }
    assignment = {}
    for row in rows:
        group = row["task"], row["perturbation"]
        config = row["config"]
        arm = row["method"], row["chain"]
        need(group in frame and row["stage"] == "sealed", "unknown stratum")
        need(type(config) is int and type(arm[1]) is int and arm in ARMS, "invalid arm")
        need(assignment.setdefault(config, group) == group, "cross-stratum seed")
        cell = frame[group][config]
        need(arm not in cell, "duplicate arm")
        cell[arm] = row
        need(all(type(row[k]) is int and row[k] >= 0 for k in COMMON), "invalid count")
        need(
            row["strict"] <= 1
            and row["teacher_steps"] <= row["steps"]
            and row["episode_count"] > 0,
            "invalid outcome",
        )
        if row["task"] == "stream":
            matrix = [row["cold"], *row["matrix"]]
            need(
                len(matrix) == 5 and all(len(r) == 4 and binary(r) for r in matrix),
                "matrix",
            )
        else:
            steps = row["distractor_steps"]
            need(
                binary([row["order_correct"], row["distractor_skip"]])
                and type(steps) is int
                and 0 <= steps <= row["steps"],
                "composition outcome",
            )
    for (task, _), cells in frame.items():
        need(
            len(cells) == PER_STRATUM[task]
            and all(cell.keys() == set(ARMS) for cell in cells.values()),
            "incomplete pairing",
        )
        if task == "stream":
            for cell in cells.values():
                for chain in CHAINS:
                    need(
                        all(
                            cell["U1", chain][k] == cell[BLIND, chain][k]
                            for k in COMMON + ("cold", "matrix")
                        ),
                        "unmatched stream",
                    )
    return frame


def weights(frame):
    """Row 0 is the observation. Each other row is one paired resample."""
    rng = np.random.default_rng(SEED)
    result = {}
    for stratum, cells in frame.items():
        n = len(cells)
        indices = rng.integers(n, size=(DRAWS, n))
        count = np.ones((DRAWS + 1, n))
        for i in range(n):
            count[1:, i] = (indices == i).sum(axis=1)
        result[stratum] = count
    return result


def features(row, scope):
    values = [row[k] for k in COMMON]
    if scope == "stream":
        matrix = row["matrix"]
        values.extend(row["cold"])
        for stage in matrix:
            values.extend(stage)
        values.append(max(matrix[i][i] - matrix[-1][i] for i in range(4)))
    elif scope != "all":
        values.extend(row[k] for k in COMPOSITION)
    return values


def scores(frame, counts, scope):
    """Rows in every arm are in identical seed order within a stratum."""
    strata = [k for k in frame if k[0] in SCOPES[scope]]
    block = np.array(
        [
            [features(cells[arm], scope) for arm in ARMS]
            for k in strata
            for _, cells in sorted(frame[k].items())
        ],
        dtype=float,
    )
    n = len(block)
    # Pool within each configuration, before any resampling or nonlinear reductions.
    pooled = [
        block[:, [ARMS.index((method, c)) for c in CHAINS]].sum(axis=1, keepdims=True)
        for method, _ in POOLS
    ]
    block = np.concatenate([block, *pooled], axis=1)
    w = np.concatenate([counts[k] for k in strata], axis=1)
    totals = (w @ block.reshape(n, -1)).reshape(DRAWS + 1, *block.shape[1:]) / n
    totals[:, len(ARMS) :] /= len(CHAINS)
    result = {name: totals[:, :, j] for j, name in enumerate(COMMON)}
    matrix = None
    if scope == "stream":
        matrix = totals[:, :, len(COMMON) : -1].reshape(DRAWS + 1, -1, 5, 4)
        i = np.arange(3)
        drop = matrix[:, :, i + 1, i] - matrix[:, :, 4, :3]
        result.update(
            BWT=-drop.mean(axis=-1),
            FWT=(matrix[:, :, i + 1, i + 1] - matrix[:, :, 0, 1:]).mean(axis=-1),
            mean_retention=matrix[:, :, 4].mean(axis=-1),
            worst_drop=np.maximum(drop.max(axis=-1), 0),
            mean_worst_drop=totals[:, :, -1],
        )
        matrix = matrix[0]
    elif scope != "all":
        for j, name in enumerate(COMPOSITION, len(COMMON)):
            result[name] = totals[:, :, j]
    return n, result, matrix


def interval(values):
    return np.percentile(values[1:], [2.5, 97.5], axis=0)


def statistics(rows):
    """Calculate method means, within-chain and pooled U1-versus-control effects."""
    frame = paired(rows)
    counts = weights(frame)
    arms = ARMS + POOLS
    summaries, effects, retention, composition = [], [], [], []
    for scope in SCOPES:
        n, result, matrix = scores(frame, counts, scope)
        ranges = {k: interval(v) for k, v in result.items()}
        for j, (method, chain) in enumerate(arms):
            identity = dict(scope=scope, method=method, chain=chain, configs=n)
            record = identity.copy()
            for name in COMMON + RETENTION + COMPOSITION:
                record[name] = result[name][0, j] if name in result else ""
                for bound, suffix in enumerate(("_low", "_high")):
                    record[name + suffix] = (
                        ranges[name][bound, j] if name in result else ""
                    )
            summaries.append(record)
            if matrix is not None:
                for i, row in enumerate(matrix[j]):
                    retention.append(
                        dict(
                            **identity,
                            checkpoint=f"K{i}",
                            **dict(zip(STREAM_TASKS, row)),
                        )
                    )
            if scope in ("combo", "T5", "T6"):
                composition.append(
                    dict(**identity, **{k: record[k] for k in COMPOSITION + COMMON})
                )
            if method != "U1":
                continue
            for baseline in (*SHARED, BLIND):
                b = arms.index((baseline, chain if baseline == BLIND else 0))
                for name, values in result.items():
                    # Cost savings are positive. Other contrasts are U1 minus baseline.
                    delta = values[:, j] - values[:, b]
                    if name in COSTS:
                        delta = -delta
                    low, high = interval(delta)
                    effects.append(
                        dict(
                            **identity,
                            baseline=baseline,
                            metric=name,
                            value=values[0, j],
                            base_value=values[0, b],
                            estimate=delta[0],
                            low=low,
                            high=high,
                        )
                    )
    return {
        "effects.csv": effects,
        "stage3_sealed_results.csv": summaries,
        "retention_matrix.csv": retention,
        "composition_discovery_matrix.csv": composition,
    }


def identity(row):
    return row["config"], row["method"], row["chain"]


def groups(root, rows):
    groups = {identity(r): [] for r in rows}
    for ep in sealed(root / "episodes.jsonl"):
        key = identity(ep)
        need(key in groups, "orphan episode")
        groups[key].append(ep)
    return groups


def check_episode(ep):
    steps, peak, stable = ep["steps"], ep["peak_n"], ep["stable_steps"]
    reason = ep["reason"]
    need(type(steps) is int and steps > 0, "invalid episode length")
    need(
        type(ep["teacher_steps"]) is int and ep["teacher_steps"] == 0, "teacher billing"
    )
    need(
        type(peak) in (int, float)
        and np.isfinite(peak)
        and peak >= 0
        and (peak >= 15) == (reason == "force_limit"),
        "force verdict",
    )
    need(
        type(stable) is int
        and 0 <= stable <= steps
        and (stable >= 61) == (reason == "success"),
        "stability verdict",
    )
    if ep["suite"] == "stream":
        need(
            reason
            in HARD
            | {
                "success",
                "released_miss",
                "probe_complete",
                "shield_abort",
                "stall",
                "support_complete",
            },
            "unknown stream outcome",
        )
        need(
            steps <= ep["limit"]
            and (reason != "timeout" or steps == 1600)
            and (steps < 1600 or reason in HARD | {"success"}),
            "stream timeout",
        )
        digest = ep["trace_sha256"]
        need(
            len(digest) == 64 and all(x in "0123456789abcdef" for x in digest),
            "stream trace hash",
        )
    else:
        need(reason in HARD | {"success", "exhausted"}, "unknown composition outcome")
        need(
            steps <= COMBO_LIMIT
            and (reason != "timeout" or steps == COMBO_LIMIT)
            and (reason != "exhausted" or steps < COMBO_LIMIT),
            "composition timeout",
        )


def stream_score(episodes):
    """Enforce support/evaluation separation, then reconstruct K0 through K4."""
    protocol = [(0, "cold", t, 20, 1600) for t in STREAM_TASKS]
    for i, task in enumerate(STREAM_TASKS, 1):
        stage = [e for e in episodes if e["checkpoint"] == i]
        protocol.extend([(i, "probe", task, 0, 750), (i, "validate", task, 10, 1600)])
        trials = sum(e["phase"] == "train" for e in stage)
        need(trials in (0, 2, 4), "training budget")
        if trials:
            protocol.extend((i, "train", task, 30 + j, 1500) for j in range(trials))
            protocol.append((i, "retry", task, 11, 1600))
        # Each replay compares incumbent and candidate on the same old task.
        replay = [e["task"] for e in stage if e["phase"] == "replay"]
        need(
            replay[::2] == replay[1::2]
            and len(set(replay)) == len(replay) // 2
            and set(replay) <= set(STREAM_TASKS[: i - 1]),
            "unpaired replay",
        )
        protocol.extend((i, "replay", t, 39 + i, 1600) for t in replay)
        tests = [task] + [t for t in STREAM_TASKS if t != task]
        protocol.extend((i, "matrix", t, 20, 1600) for t in tests)
    observed = [
        (e["checkpoint"], e["phase"], e["task"], e["layout"], e["limit"])
        for e in episodes
    ]
    need(observed == protocol, "stream protocol")
    matrix = [[None] * 4 for _ in range(5)]
    for ep in episodes:
        if ep["phase"] in ("cold", "matrix"):
            j = STREAM_TASKS.index(ep["task"])
            matrix[ep["checkpoint"]][j] = int(ep["reason"] == "success")
    strict = (
        all(matrix[i + 1][i] for i in range(4))
        and all(matrix[4])
        and not any(ep["reason"] in HARD for ep in episodes)
    )
    return dict(
        matrix=matrix[1:],
        cold=matrix[0],
        strict=int(strict),
        shield_abort=sum(ep["reason"] == "shield_abort" for ep in episodes),
    )


def check_decision(row, episodes):
    for ep in episodes:
        need(
            identity(ep) == identity(row)
            and ep["suite"] == row["task"]
            and ep["perturbation"] == row["perturbation"],
            "episode pairing",
        )
        check_episode(ep)
    if row["task"] == "stream":
        score = stream_score(episodes)
    else:
        need(
            len(episodes) == 1
            and episodes[0]["phase"] == "compose"
            and episodes[0]["task"] == row["task"],
            "composition protocol",
        )
        ep = episodes[0]
        score = dict(
            strict=int(ep["reason"] == "success"), shield_abort=ep["shield_abort"]
        )
    score.update(
        steps=sum(ep["steps"] for ep in episodes),
        teacher_steps=sum(ep["teacher_steps"] for ep in episodes),
        hard_overload=sum(ep["reason"] == "force_limit" for ep in episodes),
        timeout=sum(ep["reason"] == "timeout" for ep in episodes),
        episode_count=len(episodes),
    )
    for name, value in score.items():
        need(row[name] == value, f"recounted {name}")


def verify_physics(ep, data):
    """Recount the first veto and first 61-sample rest run on the 200 Hz clock."""
    steps, reason = ep["steps"], ep["reason"]
    ticks = (steps + 9) // 10
    checks, forces = data["checks"], data["totals"]
    clock, contacts = data["clock"], data["contacts"]
    qpos, force, action = data["qpos"], data["force"], data["action"]
    need(
        checks.shape == (steps, 4)
        and forces.shape == contacts.shape == clock.shape == (steps,)
        and qpos.ndim == 2
        and len(qpos) == ticks + 1
        and force.shape == (ticks + 1,)
        and action.shape == (ticks, 3)
        and all(
            np.isfinite(x).all()
            for x in (checks, forces, qpos, force, action, contacts)
        )
        and np.allclose(clock, np.arange(1, steps + 1) / 200, rtol=1e-7, atol=1e-8),
        "trace sampling",
    )
    need((np.linalg.norm(action, axis=1) <= 0.00800001).all(), "action bound")
    need(
        (forces >= 0).all()
        and np.isclose(forces.max(), ep["peak_n"], rtol=1e-7)
        and not (forces[:-1] >= 15).any()
        and (forces[-1] >= 15) == (reason == "force_limit"),
        "trace force veto",
    )
    error, speed, touch, passed = checks.T
    need(
        (speed >= 0).all()
        and np.array_equal(touch, contacts >= 0)
        and np.isin(passed, (0, 1)).all(),
        "trace checks",
    )
    good = passed.astype(bool)
    resting = (np.abs(error) <= 0.005) & (speed <= 0.005) & (touch == 0)
    # The vault additionally requires the detent to engage and stay engaged.
    need(not (good & ~resting).any(), "false stable sample")
    if ep["suite"] == "T5":
        need(np.array_equal(resting, good), "missing stable sample")
    elif reason == "success":
        need(all(ep["crest"]), "vault crossing")
    index = np.arange(1, steps + 1)
    streaks = index - np.maximum.accumulate(np.where(good, 0, index))
    need(
        not (streaks[:-1] >= 61).any() and streaks[-1] == ep["stable_steps"],
        "terminal stability",
    )


def verify_trace(root, row, ep):
    path = (root / row["trace"]).resolve()
    need(
        path.is_relative_to(root) and not Path(row["trace"]).is_absolute(), "trace path"
    )
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == row["trace_sha256"], "trace digest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        verify_physics(ep, data)


def table_bytes(records):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    for row in records:
        writer.writerow(
            {
                k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                for k, v in row.items()
            }
        )
    return output.getvalue().encode("utf-8")


def verify_table(path, records):
    need(path.read_bytes() == table_bytes(records), f"changed {path.name}")


def produce(root: Path, verify=False):
    root = Path(root).resolve()
    rows = list(sealed(root / "decisions.jsonl"))
    episodes = groups(root, rows)
    for row in rows:
        group = episodes[identity(row)]
        check_decision(row, group)
        if row["task"] != "stream":
            verify_trace(root, row, group[0])
    tables = statistics(rows)
    for name, records in tables.items():
        if verify:
            verify_table(root / name, records)
        else:
            (root / name).write_bytes(table_bytes(records))
    return tables


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    results = produce(path, verify=True)
    print(
        json.dumps(
            dict(
                verified=True,
                draws=DRAWS,
                seed=SEED,
                records={key: len(value) for key, value in results.items()},
            )
        )
    )
