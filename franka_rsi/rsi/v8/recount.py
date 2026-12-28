"""Offline V8 recount. Run python -I recount.py [archive] with just NumPy installed.

No learner, simulator or archived Python source is loaded. The CSVs are derived
views. Only the study writer calls generate(), the CLI never writes a file.
"""

from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


TASKS = ("drawer_v8", "latch_v8", "nonlinear_slot", "ratchet_peg")
PERTURBATIONS = ("drift", "unknown")
SCOPES = {
    "all": TASKS,
    "parametric": TASKS[:2],
    "nonlinear": TASKS[2:],
    "unseen_D": TASKS[3:],
    **{task: (task,) for task in TASKS},
}
CHAINS = tuple(f"chain-{i}" for i in range(1, 6))
BASELINES = (
    "U0",
    "always_parametric",
    "always_bc",
    "always_dagger",
    "always_es_rl",
    "hand_adaptive",
    "fixed_prior",
)
METHODS = CHAINS + BASELINES
ROUTES = (
    "parametric_law",
    "residual_bc",
    "residual_dagger",
    "residual_es_rl",
    "fixed_prior",
)
METRICS = ("strict", "safe_sr", "steps", "teacher_steps", "appropriate")
BOOTSTRAP_SEED = 880401
DRAWS = 10_000
BUDGET = 16_000
TEACHER_BUDGET = 3_200


def need(condition, label):
    if not condition:
        raise ValueError(label)


def unique_object(pairs):
    need(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def obj(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def stream(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line, object_pairs_hook=unique_object)


def appropriate(task, route):
    expected = ROUTES[:1] if task in TASKS[:2] else ROUTES[1:4]
    return int(route in expected)


def paired(rows):
    """Pair by configuration across every arm before any averaging or resampling."""
    cells = defaultdict(dict)
    registered = {}
    for row in rows:
        task, group = row["task"], row["perturbation"]
        config, method = row["config"], row["method"]
        need(row["split"] == "Sealed" and row["chain"] == 0, "wrong evaluation split")
        need(
            type(config) is int
            and registered.setdefault(config, (task, group)) == (task, group),
            "cross-stratum pairing",
        )
        cell = cells[task, group].setdefault(config, {})
        need(method not in cell, "duplicate configuration x method")
        need(row["route"] in ROUTES, "unknown route")
        need(
            row["strict"] in (0, 1) and row["safe_sr"] in (0, 0.5, 1), "invalid outcome"
        )
        need(
            0 < row["steps"] <= BUDGET and 0 <= row["teacher_steps"] <= TEACHER_BUDGET,
            "budget",
        )
        record = {
            key: row[key]
            for key in (
                "split",
                "chain",
                "task",
                "perturbation",
                "config",
                "method",
                "route",
                *METRICS[:-1],
            )
        }
        record["appropriate"] = appropriate(task, row["route"])
        cell[method] = record

    need(set(cells) == {(t, p) for t in TASKS for p in PERTURBATIONS}, "sealed strata")
    for cell in cells.values():
        need(
            len(cell) == 10
            and all(group.keys() == set(METHODS) for group in cell.values()),
            "incomplete pairing",
        )
    return cells


def statistics(rows):
    """Pointwise paired intervals conditional on the five frozen policies.

    Reuse each draw across methods, endpoints and denominators. Each of the ten
    configurations per task x perturbation retains its entire vector of results.
    """
    cells = paired(rows)
    summary, matrix, effects, results = [], [], [], []
    blocks = {}
    for key in sorted(cells):
        group = cells[key]
        records = [group[i][method] for i in sorted(group) for method in METHODS]
        results.extend(records)
        values = [
            [r[k] for k in METRICS] + [int(r["route"] == c) for c in ROUTES]
            for r in records
        ]
        blocks[key] = np.asarray(values, dtype=float).reshape(
            len(group), len(METHODS), -1
        )

    for scope, tasks in SCOPES.items():
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        totals = np.zeros((DRAWS + 1, len(METHODS), len(METRICS)))
        counts = np.zeros((len(METHODS), len(ROUTES)))
        n = 0
        for (task, _), block in blocks.items():
            if task not in tasks:
                continue
            n += len(block)
            counts += block[:, :, len(METRICS) :].sum(axis=0)
            raw = block[:, :, : len(METRICS)]
            totals[0] += raw.sum(axis=0)
            draws = rng.integers(len(block), size=(DRAWS, len(block)))
            # A row of weights is the configuration multiplicity in one draw.
            weights = np.column_stack(
                [(draws == i).sum(axis=1) for i in range(len(block))]
            )
            totals[1:] += (weights @ raw.reshape(len(block), -1)).reshape(
                totals[1:].shape
            )

        for j, method in enumerate((*METHODS, "pooled")):
            arms = slice(0, len(CHAINS)) if method == "pooled" else slice(j, j + 1)
            scores = totals[:, arms].mean(axis=1)
            selection = counts[arms].mean(axis=0) / n
            tags = dict(scope=scope, method=method, configs=n)
            means = dict(zip(METRICS, (scores[0] / n).tolist()))
            summary.append(dict(tags, **means))
            matrix.append(
                dict(
                    tags,
                    **dict(zip(ROUTES, selection.tolist())),
                    appropriate=means["appropriate"],
                )
            )
            if method in BASELINES:
                continue
            for base in BASELINES:
                delta = (scores - totals[:, METHODS.index(base)]) / n
                delta[:, 2:4] *= -1  # Positive values always favour the descendant.
                lo, hi = np.percentile(delta[1:], (2.5, 97.5), axis=0)
                for k, metric in enumerate(METRICS):
                    effects.append(
                        dict(
                            **tags,
                            baseline=base,
                            metric=metric,
                            estimate=float(delta[0, k]),
                            low=float(lo[k]),
                            high=float(hi[k]),
                        )
                    )
    return {
        "stage3_sealed_results.csv": results,
        "summary.csv": summary,
        "method_selection_matrix.csv": matrix,
        "effects.csv": effects,
    }


def generate(root):
    tables = statistics(
        r for r in stream(root / "decisions.jsonl") if r["split"] == "Sealed"
    )
    for name, rows in tables.items():
        with (root / name).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return tables


BASELINE = "1f6563d1863fab3ea534a67c1d6a5b4bd5c13d97"
TAGS = ("split", "chain", "config", "task", "perturbation", "method")
SUCCESS = ("success", "support_complete", "probe_complete")
FAILURES = ("timeout", "force_limit", "forbidden_collision", "bounds")
ALWAYS = BASELINES[1:5]
CANDIDATES = ("compact", "balanced", "cautious")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def local(root, name):
    file = root / name
    need(
        not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and file.resolve().is_relative_to(root),
        "nonlocal artifact",
    )
    return file


def verify_hashes(root, hashes):
    need(hashes, "empty hash inventory")
    for name, expected in hashes.items():
        file = local(root, name)
        need(sha(file.read_bytes()) == expected, f"artifact digest {name}")


def verify_lock(manifest, freeze, lock, digest):
    need(
        manifest["seed"] == BOOTSTRAP_SEED and manifest["baseline"] == BASELINE,
        "registration",
    )
    need(lock["freeze_sha256"] == digest, "freeze digest")
    dates = [
        datetime.fromisoformat(v.replace("Z", "+00:00"))
        for v in (manifest["registered_at"], freeze["frozen_at"], lock["opened_at"])
    ]
    need(
        all(d.tzinfo for d in dates) and dates[0] <= dates[1] <= dates[2],
        "opening order",
    )


def integrity(root):
    manifest, freeze, lock = [
        obj(root / f"{name}.json") for name in ("manifest", "freeze", "sealed_lock")
    ]
    verify_lock(manifest, freeze, lock, sha((root / "freeze.json").read_bytes()))
    verify_hashes(root, freeze["hashes"])
    need(
        list(root.glob("sealed_lock*")) == [root / "sealed_lock.json"],
        "multiple lock records",
    )
    if root.parent.name == "rsi-v8" and root.parent.parent.name == "logs":
        mirrors = (root.parent, root.parents[2] / "skill_library" / "v8")
        for directory in mirrors:
            need(
                (directory / "SEALED.lock").read_bytes()
                == (root / "sealed_lock.json").read_bytes(),
                "global lock",
            )
    inventory = root / "SHA256SUMS"
    if inventory.exists():
        checksums = {}
        for line in inventory.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.removeprefix("*").removeprefix("./")
            need(name not in checksums, "duplicate checksum")
            checksums[name] = digest
        need(
            {
                "manifest.json",
                "freeze.json",
                "sealed_lock.json",
                "decisions.jsonl",
                "episodes.jsonl",
                "budget.json",
                "effects.csv",
            }.issubset(checksums),
            "incomplete checksum inventory",
        )
        verify_hashes(root, checksums)
    return lock["opened_at"]


def sampling_frame():
    """Expected keys, including all rejected Promo candidates. No scenes are created."""
    frame = set()

    def add(split, chain, base, repetitions, methods):
        tasks = TASKS if split == "Sealed" else TASKS[:3]
        for i, task in enumerate(tasks):
            for j, perturbation in enumerate(PERTURBATIONS):
                for k in range(repetitions):
                    config = base + 100 * i + 10 * j + k
                    for method in methods:
                        frame.add((split, chain, config, task, perturbation, method))

    add("Gate", 0, 8810000, 4, (*ALWAYS, "fixed_prior"))
    for chain in range(1, 6):
        add("Dev", chain, 8820000 + 1000 * chain, 3, ALWAYS)
        add("Promo", chain, 8830000 + 1000 * chain, 3, ("U0", *CANDIDATES))
    add("Sealed", 0, 8850000, 10, METHODS)
    return frame


def key(row):
    return tuple(row[k] for k in TAGS)


def check_episode(row):
    n, teacher = row["steps"], row["teacher_steps"]
    stage, reason = row["stage"], row["reason"]
    need(
        stage in ("probe", "train", "validation", "final")
        and reason in (*SUCCESS, *FAILURES),
        "episode tags",
    )
    need(
        type(n) is int and 0 < n <= (650 if stage == "probe" else 1600),
        "episode length",
    )
    need(
        type(teacher) is int and (teacher == 0 or (stage == "train" and teacher == n)),
        "teacher billing",
    )
    peak = row["peak_n"]
    need(
        np.isfinite(peak) and peak >= 0 and (peak > 15) == (reason == "force_limit"),
        "force verdict",
    )
    need(reason != "probe_complete" or stage == "probe", "probe verdict")
    need(
        reason != "support_complete" or (stage == "train" and n < 1600),
        "training verdict",
    )


def verify_physics(row, data):
    """Reconstruct the success event and the 15 N veto from the 200 Hz records."""
    n, c, reason = row["steps"], row["case"], row["reason"]
    forces, checks = data["forces"], data["checks"]
    need(
        forces.shape == (n,) and checks.shape == (n, 8) and np.isfinite(checks).all(),
        "physical step count",
    )
    need(
        np.all(forces >= 0)
        and np.isclose(forces.max(), row["peak_n"], rtol=1e-7)
        and not np.any(forces[:-1] > 15),
        "physical force peak",
    )
    need((forces[-1] > 15) == (reason == "force_limit"), "force veto")
    pos, velocity, speed, stop, pin, bump, touch, locked = checks.T
    error = pos - c["distance"]
    need(
        np.all(speed >= np.abs(velocity)) and np.all(checks[:, 3:6] >= 0),
        "physical magnitudes",
    )
    expected = np.ones(n, dtype=bool)
    if row["task"] != TASKS[0]:
        rear = (error > -c["crest"]) & (pin > 0)
        expected = rear
        if row["task"] in TASKS[2:]:
            expected = expected & np.logical_or.accumulate(
                (pos > c["first"]) & (bump > 0)
            )
    need(np.array_equal(expected, locked), "engagement")
    good = (
        (touch == 0)
        & (stop == 0)
        & expected
        & (np.abs(error) <= 0.005)
        & (speed <= 0.005)
    )
    good &= forces <= 15
    if reason == "forbidden_collision":
        good[-1] = False
    failed = np.flatnonzero(~good)
    stable = n - (failed[-1] + 1 if len(failed) else 0)
    need(stable <= 61 and (stable == 61) == (reason == "success"), "stable verdict")
    if "stable_steps" in row and reason not in ("force_limit", "forbidden_collision"):
        need(stable == row["stable_steps"], "stable duration")
    if "error_m" in row:
        need(np.isclose(row["error_m"], error[-1], atol=1e-8), "terminal error")


def verify_trace(root, row):
    c, config, layout = row["case"], row["config"], row["layout"]
    kind = {"drawer_v8": "drawer", "latch_v8": "latch"}.get(row["task"], row["task"])
    need(
        c["kind"] == kind
        and c["seed"] == config
        and c["index"] == 100 * config + layout,
        "layout identity",
    )
    raw = local(root, row["trace"]).read_bytes()
    need(sha(raw) == row["trace_sha256"], "trace checksum")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        verify_physics(row, data)


def score(rows):
    """Charge every physical episode, including failed probes and rescue attempts."""
    for r in rows:
        check_episode(r)
    external = [
        (r["stage"], r["layout"]) for r in rows if r["stage"] in ("validation", "final")
    ]
    need(
        external == [("validation", 10), ("final", 20), ("final", 21)]
        and all(r["stage"] == "final" for r in rows[-2:]),
        "evaluation protocol",
    )
    physical = sum(r["steps"] for r in rows)
    teacher = sum(r["teacher_steps"] for r in rows)
    need(physical <= BUDGET and teacher <= TEACHER_BUDGET, "configuration budget")
    return dict(
        strict=int(all(r["reason"] in SUCCESS for r in rows)),
        safe_sr=sum(r["reason"] == "success" for r in rows[-2:]) / 2,
        steps=physical,
        teacher_steps=teacher,
    )


def check_decision(decision, rows):
    need(rows and all(key(r) == key(decision) for r in rows), "crossed episodes")
    need(decision["route"] in ROUTES, "invalid selection")
    for field, value in score(rows).items():
        need(decision[field] == value, f"recounted {field}")


def ledgers(root):
    frame = sampling_frame()
    grouped, cases, budget = defaultdict(list), {}, {}
    for r in stream(root / "episodes.jsonl"):
        tags = key(r)
        need(tags in frame, "unexpected episode")
        check_episode(r)
        verify_trace(root, r)
        need(
            cases.setdefault((r["config"], r["layout"]), r["case"]) == r["case"],
            "unpaired layouts",
        )
        grouped[tags].append(r)
        totals = budget.setdefault(
            r["split"], dict(steps=0, teacher_steps=0, episodes=0)
        )
        totals["episodes"] += 1
        for field in ("steps", "teacher_steps"):
            totals[field] += r[field]
    need(budget == obj(root / "budget.json"), "split budget")
    sealed = []
    for d in stream(root / "decisions.jsonl"):
        tags = key(d)
        need(tags in frame, "unregistered or duplicate decision")
        frame.remove(tags)
        check_decision(d, grouped.pop(tags, ()))
        if d["split"] == "Sealed":
            sealed.append(d)
    need(not grouped and not frame, "incomplete registration")
    return sealed, budget


def verify_table(actual, expected, name):
    need(len(actual) == len(expected), f"row count {name}")
    for a, e in zip(actual, expected):
        need(a.keys() == e.keys(), f"columns {name}")
        for k, value in e.items():
            if type(value) is float:
                match = abs(float(a[k]) - value) <= 1e-10
            else:
                match = a[k] == str(value)
            need(match, f"changed {name} {k}")


def audit(root):
    root = Path(root).resolve()
    opened_at = integrity(root)
    sealed, budget = ledgers(root)
    tables = statistics(sealed)
    for name, expected in tables.items():
        with (root / name).open(newline="", encoding="utf-8") as handle:
            verify_table(list(csv.DictReader(handle)), expected, name)
    effects = tables["effects.csv"]
    contrasts = {
        r["metric"]: [r[k] for k in ("estimate", "low", "high")]
        for r in effects
        if r["scope"] == "all" and r["method"] == "pooled" and r["baseline"] == "U0"
    }
    return dict(
        verified=True,
        opened_at=opened_at,
        sealed_configurations=len({r["config"] for r in sealed}),
        methods=len(METHODS),
        budget=budget,
        bootstrap=DRAWS,
        paired_intervals=len(effects),
        pooled_vs_U0=contrasts,
    )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(audit(path), allow_nan=False, indent=2))
