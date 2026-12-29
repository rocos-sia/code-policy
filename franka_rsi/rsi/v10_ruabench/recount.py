"""Independent recount. Requires NumPy and the run directory only."""

import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

LABEL = "mujoco_equiv_non_leaderboard"
METHODS = (
    "brain_only_sync",
    "brain_plus_static_cerebellum",
    "brain_plus_evolved_cerebellum",
    "cerebellum_autonomous_no_online_brain",
)
OFF = "evolved_without_descent_guard"
STEPS = dict(offline=0, slow=50, medium=100, realtime=400)
TASKS = ("M1", "M2", "M3", "M4", "M5")
METRICS = ("SR", "Score", "AT_Score", "hard")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def load(root):
    return [
        json.loads(line) for line in (root / "episodes.jsonl").read_text().splitlines()
    ]


def checked(rows, root, physical=True):
    expected = set(itertools.product(METHODS, STEPS, TASKS, range(12))) | set(
        itertools.product([OFF], STEPS, ["M5"], range(12))
    )
    layouts = {}
    data = {}
    for r in rows:
        key = tuple(r[k] for k in ("method", "mode", "task", "layout"))
        method, mode, task, i = key
        require(key in expected and r["backend"] == LABEL, "identity")
        expected.remove(key)
        layout = (r["seed"], r["config"])
        require(layouts.setdefault((task, i), layout) == layout, "unpaired")
        delay = 0 if method == METHODS[-1] else STEPS[mode]
        require(
            r["think_steps"] == delay
            and len(r["plans"]) == r["brain_calls"]
            and all(10 * (b - a) == delay for a, b, *_ in r["plans"]),
            "clock",
        )
        require((method == METHODS[-1]) == (not r["plans"]), "brain calls")
        limit = dict(M1=1600, M2=1600, M3=1300, M4=1300, M5=8000)[task]
        require(0 < r["steps"] <= limit == r["budget"], "budget")
        events = r["events"]
        require(events[0] == [0, 0] and events[-1][0] <= r["steps"], "timestamps")
        points = (
            [0, 35, 60, 75, 90, 100]
            if task in ("M1", "M2")
            else [0, 20, 40, 65, 85, 100]
            if task in ("M3", "M4")
            else [0, 25, 50, 75, 90, 100]
        )
        require(all(v in points for _, v in events), "milestone")
        area = 0
        for (t, v), (u, w) in zip(events, events[1:] + [[limit, 101]]):
            require(t <= u and v < w, "order")
            area += v * (u - t)
        score = events[-1][1]
        require(
            score == r["Score"]
            and (score == 100) == (r["reason"] == "success")
            and r["SR"] == 100 * (score == 100),
            "verdict",
        )
        require(abs(area / limit - r["AT_Score"]) < 1e-9, "integral")
        require(
            np.isfinite(r["peak_n"])
            and (r["peak_n"] >= 15) == (r["reason"] == "force_limit")
            and r["hard"] == int(r["peak_n"] >= 15),
            "hard limit",
        )
        if physical:
            require(
                r["trace"] == f"traces/{task}-{i}-{method}-{mode}.npz", "trace name"
            )
            p = root / r["trace"]
            require(hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], "hash")
            with np.load(p, allow_pickle=False) as t:
                force = t["totals"]
                require(
                    str(t["backend"]) == LABEL
                    and len(force) == r["steps"]
                    and np.max(force) == r["peak_n"]
                    and np.all(force[:-1] < 15),
                    "force trace",
                )
                require(
                    len(t["action"]) == (len(force) + 9) // 10
                    and len(t["qpos"]) == len(t["action"]) + 1,
                    "rates",
                )
                if task == "M5":
                    require(
                        np.allclose(t["clock"], np.arange(1, len(force) + 1) / 200),
                        "physical clock",
                    )
                    require(
                        (score == 100)
                        == (len(force) >= 61 and bool(t["checks"][-61:, 3].all())),
                        "latch",
                    )
        data[key] = r
    require(
        not expected
        and all(len({layouts[t, i][0] for i in range(12)}) == 12 for t in TASKS),
        "coverage",
    )
    return data


def tables(data):
    rng = np.random.default_rng(1010)
    # Index tensor shared across all methods, metrics and speeds. Resample layouts within task.
    idx = rng.integers(12, size=(10000, 5, 12))
    weights = (idx[:, :, :, None] == np.arange(12)).sum(2).reshape(10000, 60) / 60
    effects = []
    summary = []
    per = []
    guard = []

    def mean_ci(x):
        lo, hi = np.percentile(weights @ x, [2.5, 97.5])
        return x.mean(), lo, hi

    def effect(method, ref, mode, metric, x):
        m, l, h = mean_ci(x)
        effects.append(
            dict(
                method=method,
                reference=ref,
                mode=mode,
                metric=metric,
                difference=m,
                lo=l,
                hi=h,
            )
        )

    def vector(m, s, k):
        return np.array([data[m, s, t, i][k] for t in TASKS for i in range(12)], float)

    for mode in STEPS:
        for m in METHODS:
            row = dict(method=m, mode=mode, n=60)
            for k in METRICS:
                x = vector(m, mode, k)
                row[k], row[k + "_lo"], row[k + "_hi"] = mean_ci(x)
                if m != METHODS[2]:
                    effect(METHODS[2], m, mode, k, vector(METHODS[2], mode, k) - x)
                if mode == "realtime":
                    effect(
                        m, "same_method_offline", mode, k, x - vector(m, "offline", k)
                    )
            summary.append(row)
            for task in TASKS:
                group = [data[m, mode, task, i] for i in range(12)]
                per.append(
                    dict(
                        method=m,
                        mode=mode,
                        task=task,
                        n=12,
                        peak_n=max(r["peak_n"] for r in group),
                        **{k: np.mean([r[k] for r in group]) for k in METRICS},
                    )
                )
        for m in [OFF, METHODS[2]]:
            group = [data[m, mode, "M5", i] for i in range(12)]
            guard.append(
                dict(
                    method=m if m == OFF else "evolved_with_descent_guard",
                    mode=mode,
                    n=12,
                    hard=sum(r["hard"] for r in group),
                    wrong_handle=sum(bool(r["adjacent"]) for r in group),
                    clearance_changes=sum(r["reroutes"] for r in group),
                    retreats=sum(r["retreats"] for r in group),
                    peak_n=max(r["peak_n"] for r in group),
                    successes=sum(r["SR"] == 100 for r in group),
                )
            )
    for k in METRICS[:3]:
        a, b = [vector(m, "realtime", k) for m in METHODS[2:]]
        vals = (weights @ b) / (weights @ a) * 100
        l, h = np.percentile(vals, [2.5, 97.5])
        effects.append(
            dict(
                method=METHODS[3],
                reference="retention_percent",
                mode="realtime",
                metric=k,
                difference=b.mean() / a.mean() * 100,
                lo=l,
                hi=h,
            )
        )
    for k in METRICS:
        paired = np.array(
            [
                np.mean(
                    [
                        data[METHODS[2], s, "M5", i][k] - data[OFF, s, "M5", i][k]
                        for s in STEPS
                    ]
                )
                for i in range(12)
            ]
        )
        l, h = np.percentile(paired[idx[:, 4]].mean(1), [2.5, 97.5])
        effects.append(
            dict(
                method="evolved_with_descent_guard",
                reference=OFF,
                mode="paired_12_layouts",
                metric=k,
                difference=paired.mean(),
                lo=l,
                hi=h,
            )
        )
    return dict(
        four_mode_summary=summary,
        per_task_summary=per,
        descent_guard_ablation=guard,
        effects=effects,
    )


def recount(root, write=False):
    rows = load(root)
    manifest = json.loads((root / "manifest.json").read_text())
    require(
        manifest["backend"] == LABEL
        and manifest["main"] == 960
        and manifest["additional"] == 48
        and manifest["physical_steps"] == sum(r["steps"] for r in rows),
        "manifest",
    )
    for name, values in tables(checked(rows, root)).items():
        path = root / (name + ".csv")
        records = [
            dict(
                backend=LABEL,
                **{
                    k: (f"{v:.8f}" if isinstance(v, float) else str(v))
                    for k, v in r.items()
                },
            )
            for r in values
        ]
        if write:
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
        else:
            with path.open() as f:
                require(list(csv.DictReader(f)) == records, name)
    print(LABEL, "960 + 48, trace, pairing, timing, integral and bootstrap verified")


if __name__ == "__main__":
    recount(Path(__file__).resolve().parent)
