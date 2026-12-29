"""Local-only benchmark. backend=mujoco_equiv_non_leaderboard."""

import json
import hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from . import METHODS, MODES, TASKS, ABLATION, BACKEND, ROOT, LIB
from . import parcels, insert, vault


def dump(x):
    return json.dumps(x, default=lambda v: v.tolist(), sort_keys=True, allow_nan=False)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def episode(task, i, method, mode):
    if method not in METHODS and not (task == "M5" and method == ABLATION):
        raise ValueError(method)
    ticks = round(2 * 20 * MODES[mode])
    if task == "M5":
        row, t, c = vault.run(i, method, ticks)
    elif task in ("M1", "M2"):
        row, t, c = parcels.run(task, i, method, ticks)
    elif task in ("M3", "M4"):
        row, t, c = insert.run(task, i, method, ticks)
    else:
        raise ValueError(task)
    score = row["events"][-1][1]
    budget = row["budget"]
    at = (
        sum(
            (b - a) * (budget - step)
            for (_, a), (step, b) in zip(row["events"], row["events"][1:])
        )
        / budget
    )
    if not all(np.isfinite(v).all() for v in t.values()):
        raise ArithmeticError("nonfinite state")
    row.update(
        backend=BACKEND,
        task=task,
        layout=i,
        method=method,
        mode=mode,
        think_steps=ticks * 10 if method != METHODS[3] else 0,
        SR=100 * int(row["reason"] == "success"),
        Score=score,
        AT_Score=at,
        hard=int(row["reason"] == "force_limit"),
        config=c,
    )
    return row, t


def run(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "traces").mkdir(exist_ok=True)
    n = steps = 0
    with (root / "episodes.jsonl").open("x") as f:
        for task in TASKS:
            for i in range(12):
                for method in (*METHODS, ABLATION) if task == "M5" else METHODS:
                    for mode in MODES:
                        row, t = episode(task, i, method, mode)
                        path = root / "traces" / f"{task}-{i}-{method}-{mode}.npz"
                        np.savez_compressed(path, **t, backend=np.array(BACKEND))
                        row.update(trace=str(path.relative_to(root)), sha256=sha(path))
                        f.write(dump(row) + "\n")
                        n += 1
                        steps += row["steps"]
                f.flush()
            print(BACKEND, task, n, steps, flush=True)
    (root / "manifest.json").write_text(
        dump(
            dict(
                backend=BACKEND,
                baseline="d70c640",
                mujoco=mj.__version__,
                physics_hz=200,
                control_hz=20,
                think_wall_s=2.0,
                clock="discrete_event",
                modes=MODES,
                layouts=12,
                methods=METHODS,
                main=960,
                additional=n - 960,
                physical_steps=steps,
                bootstrap=10000,
                seed=1010,
                teacher_steps=0,
                known_regression=159170875,
                library={
                    str(p.relative_to(ROOT)): sha(p)
                    for p in [
                        LIB / "chain-1.json",
                        LIB / "U0.json",
                        ROOT / "skill_library/v10/program.json",
                    ]
                },
            )
        )
    )
