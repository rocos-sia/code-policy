"""Pin the curriculum, execution environment, decision rules and starting bytes."""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import re

import cv2
import numpy
import PIL
import scipy

from ..v14_autonomous_acquisition import freeze as v14
from ..v14_autonomous_acquisition.registry import (
    ROOT,
    canonical,
    digest,
    load_registry,
    module_file,
    write_json,
)
from ..v14_autonomous_acquisition.sandbox import worker_versions
from . import brain
from .snapshot import require_snapshot

ENGINE = Path(__file__).resolve().parent

DEFAULT_BUDGET = {
    "dev_seeds": [0, 1, 5],
    "val_seeds": [6, 7],
    "sealed_seeds": [8, 9, 10],
    "max_candidates_per_task": 4,
    "max_total_candidates": 16,
    "max_sim_episodes_per_task": 40,
    "max_total_sim_episodes": 220,
    "max_candidate_wall_s": 1200,
    "max_task_wall_s": 28800,
    "max_batch_wall_s": 28800,
    "max_consecutive_infra_failures": 3,
    "max_tokens_per_candidate": 12000000,
    "max_tokens_per_task": 48000000,
    "max_total_tokens": 120000000,
    "post_hoc_accounted": True,
    "max_mean_cpu_ms": 15.0,
    "promotion_val_min_full": 2,
    "sample_interval_s": 2.0,
    "top_k": 3,
}

FREEZE_SPEC = {
    "runtime": [
        "__init__",
        "__main__",
        "sandbox",
        "_worker",
        "brain",
        "remote_runner",
        "_remote_host",
        "local_runner",
        "evaluator",
        "router",
        "server",
        "spec",
        "http_contract",
        "audit",
        "registry",
        "freeze",
    ],
    "shared": v14.FREEZE_SPEC["shared"],
    "token_accounting": {
        name: {"post_hoc_accounted": DEFAULT_BUDGET["post_hoc_accounted"]}
        for name in (
            "max_tokens_per_candidate",
            "max_tokens_per_task",
            "max_total_tokens",
        )
    },
    "difficulty": "realtime",
    "legacy_tasks": ["W-U12", "C-TR-01"],
    "legacy_seeds": [0],
    "final_legacy_seeds": [0, 1],
    "promotion": {
        "dev_zero_parent_min_mean": 50,
        "dev_zero_parent_min_full": 1,
        "dev_final_best_fallback": True,
        "require_non_decreasing_dev_mean": True,
        "strict_validation_order": ["full", "mean"],
        "val_min_full": 1,
        "early_stop_budget_key": "promotion_val_min_full",
        "max_rejected": 0,
        "max_out_of_limit": 0,
        "max_new_legacy_failures": 0,
        "sealed_min_full": 2,
        "refine_min_net_successes": 1,
    },
}


def validate_budget(budget):
    if set(budget) != set(DEFAULT_BUDGET):
        raise ValueError("Incomplete or unknown budget fields")
    used = {2, 3, 4}
    for name in ("dev_seeds", "val_seeds", "sealed_seeds"):
        split = budget[name]
        if (
            not isinstance(split, list)
            or not split
            or any(type(n) is not int or n < 0 for n in split)
            or len(set(split)) != len(split)
            or used.intersection(split)
        ):
            raise ValueError(f"Invalid or overlapping split: {name}")
        used.update(split)
    for name, default in DEFAULT_BUDGET.items():
        value = budget[name]
        if name.startswith("max_"):
            numeric = (int, float) if name.endswith(("_s", "_ms")) else (int,)
            if (
                type(value) not in numeric
                or not math.isfinite(value)
                or not 0 < value <= default
            ):
                raise ValueError(f"Invalid resource limit: {name}")
        elif canonical(value) != canonical(default):
            raise ValueError(f"Frozen setting changed: {name}")


def _tasks(tasks):
    if isinstance(tasks, str):
        tasks = tasks.split(",")
    tasks = [s.strip() for s in tasks]
    if not tasks or any(
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", s) for s in tasks
    ):
        raise ValueError("Invalid curriculum task ID")
    return list(dict.fromkeys(tasks))


def _inputs(directory, tasks, budget):
    validate_budget(budget)
    directory = Path(directory).resolve()
    snapshot = require_snapshot(directory)
    sources = {p.relative_to(ROOT).as_posix(): p for p in ENGINE.rglob("*.py")}
    for name in FREEZE_SPEC["runtime"]:
        p = v14.ENGINE / f"{name}.py"
        sources[p.relative_to(ROOT).as_posix()] = p
    sources.update({name: ROOT / name for name in FREEZE_SPEC["shared"]})
    for row in load_registry(directory / "registry.json")["skills"]:
        if row["origin"] == "k0_seed":
            p = module_file(row)
            sources[p.relative_to(ROOT).as_posix()] = p
    for p in directory.rglob("*"):
        if p.is_file():
            sources["start/" + p.relative_to(directory).as_posix()] = p
    return dict(
        start_snapshot_dir=str(directory),
        snapshot_sha256=snapshot["snapshot_sha256"],
        curriculum_tasks=_tasks(tasks),
        budget=budget,
        spec=FREEZE_SPEC,
        model=brain.MODEL_CONFIG,
        prompt_template_acquire_sha256=digest(brain.PROMPT_TEMPLATE_ACQUIRE.encode()),
        prompt_template_refine_sha256=digest(brain.PROMPT_TEMPLATE_REFINE.encode()),
        files={name: digest(p.read_bytes()) for name, p in sources.items()},
        worker_dependencies=worker_versions(),
        dependencies=dict(
            python=platform.python_version(),
            numpy=numpy.__version__,
            cv2=cv2.__version__,
            PIL=PIL.__version__,
            scipy=scipy.__version__,
        ),
    )


def create_freeze_manifest(
    start_snapshot_dir, curriculum_tasks, out_path, *, budget=None
):
    out = Path(out_path)
    if out.exists() or out.resolve().is_relative_to(Path(start_snapshot_dir).resolve()):
        raise ValueError("Use a new manifest path outside the immutable snapshot")
    frozen = _inputs(
        start_snapshot_dir,
        curriculum_tasks,
        DEFAULT_BUDGET if budget is None else {**DEFAULT_BUDGET, **budget},
    )
    frozen["freeze_sha256"] = digest(canonical(frozen))
    write_json(out, frozen)
    return json.loads(canonical(frozen))


def verify_freeze_manifest(manifest_path):
    try:
        raw = Path(manifest_path).read_bytes()
        frozen = json.loads(raw)
        diffs = []
        if raw != canonical(frozen) + b"\n":
            diffs.append("manifest serialization")
        pinned = frozen.pop("freeze_sha256")
        if digest(canonical(frozen)) != pinned:
            diffs.append("manifest digest")
        current = _inputs(
            frozen["start_snapshot_dir"], frozen["curriculum_tasks"], frozen["budget"]
        )
        sha = digest(canonical(current))
        for key in current.keys() | frozen.keys():
            if key == "files":
                diffs.extend(
                    k
                    for k in current[key].keys() | frozen[key].keys()
                    if current[key].get(k) != frozen[key].get(k)
                )
            elif frozen.get(key) != current.get(key):
                diffs.append(key)
        return not diffs and pinned == sha, sorted(diffs), sha
    except (
        ValueError,
        TypeError,
        OSError,
        KeyError,
        AttributeError,
        OverflowError,
    ) as exc:
        return False, [str(exc)], ""


def require_freeze(path, pinned=None):
    raw = Path(path).read_bytes()
    ok, diffs, current = verify_freeze_manifest(path)
    if not ok or (pinned and pinned != current) or raw != Path(path).read_bytes():
        raise ValueError(
            f"Freeze integrity failure: {diffs or ['pinned SHA-256 changed']}"
        )
    return json.loads(raw)
