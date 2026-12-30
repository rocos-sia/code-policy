"""Pin executable inputs, the baseline, retrieval material and decision thresholds."""

from __future__ import annotations

import json
from pathlib import Path
import platform

import cv2
import numpy
import PIL
import scipy

from . import brain
from .sandbox import worker_versions
from .registry import (
    ROOT,
    SEEDS,
    canonical,
    digest,
    load_registry,
    module_file,
    write_json,
)

ENGINE = Path(__file__).resolve().parent
BUDGET = dict(
    max_candidates=4,
    probe_episodes=1,
    dev_seeds=[0, 1],
    sealed_seeds=[2, 3, 4],
    promotion_min_score=100,
    max_mean_cpu_ms=15.0,
    max_candidate_wall_s=1200,
    sample_interval_s=2.0,
    top_k=3,
    max_frames=32,
    max_tokens_per_candidate=12000000,
)
FREEZE_SPEC = {
    "engine": "**/*.py",
    "shared": [
        "franka_rsi/rsi/v13_ruabench_multitask/" + n + ".py"
        for n in (
            "camera",
            "kinematics",
            "motion",
            "http_contract",
            "__init__",
            "skills/__init__",
        )
    ]
    + [
        "franka_rsi/__init__.py",
        "franka_rsi/rsi/__init__.py",
        "franka_rsi/rsi/toolbox.py",
        "franka_rsi/rsi/contracts.py",
        "franka_rsi/cerebellum/__init__.py",
        "franka_rsi/cerebellum/protocol.py",
        "franka_rsi/core/__init__.py",
        "franka_rsi/core/frames.py",
        "franka_rsi/rsi/v10_ruabench/__init__.py",
        "franka_rsi/rsi/v10_ruabench/visual_servo.py",
        "franka_rsi/rsi/v12_ruabench_live/__init__.py",
        "franka_rsi/rsi/v12_ruabench_live/kinematics.py",
        "franka_rsi/rsi/v12_ruabench_live/perception.py",
    ],
    "permissions": {
        "imports": "positive list",
        "candidate": "seccomp",
        "cold": "readonly",
    },
    "promotion": {
        "both_dev_full": True,
        "max_rejected": 0,
        "max_out_of_limit": 0,
        "legacy": ["W-U12", "C-TR-01"],
        "difficulty": "realtime",
    },
}


def _snapshot(k0_dir):
    k0 = Path(k0_dir).resolve() / "registry.json"
    registry = load_registry(k0)
    rows = registry["skills"]
    if len(rows) != len(SEEDS) or any(
        r["origin"] != "k0_seed" or r.get("quarantined") or not r.get("enabled", True)
        for r in rows
    ):
        raise ValueError("K0 must contain all and only the atomic seeds")
    sources = {
        str(p.relative_to(ENGINE.parent)): p for p in ENGINE.glob(FREEZE_SPEC["engine"])
    }
    sources.update({name: ROOT / name for name in FREEZE_SPEC["shared"]})
    sources["K0/registry.json"] = k0
    for entry in rows:
        path = module_file(entry)
        if digest(path.read_bytes()) != entry["module_sha256"]:
            raise ValueError(f"Seed digest changed: {path.name}")
        sources[str(path.relative_to(ROOT))] = path
    return dict(
        k0_dir=str(k0.parent),
        files={name: digest(p.read_bytes()) for name, p in sources.items()},
        experience_cards_sha256=digest(canonical([r["experience_card"] for r in rows])),
        prompt_template_sha256=digest(brain.PROMPT_TEMPLATE.encode()),
        worker_dependencies=worker_versions(),
        model=brain.MODEL_CONFIG,
        budget=BUDGET,
        spec=FREEZE_SPEC,
        dependencies=dict(
            python=platform.python_version(),
            numpy=numpy.__version__,
            cv2=cv2.__version__,
            PIL=PIL.__version__,
            scipy=scipy.__version__,
        ),
    )


def create_freeze_manifest(k0_dir, out_path):
    manifest = _snapshot(k0_dir)
    manifest["freeze_sha256"] = digest(canonical(manifest))
    write_json(out_path, manifest)
    return manifest


def verify_freeze_manifest(manifest_path):
    try:
        raw = Path(manifest_path).read_bytes()
        frozen = json.loads(raw)
        diffs = []
        if raw != canonical(frozen) + b"\n":
            diffs.append("manifest serialization changed")
        expected = frozen.pop("freeze_sha256")
        if digest(canonical(frozen)) != expected:
            diffs.append("manifest digest mismatch")
        actual = _snapshot(frozen["k0_dir"])
        current = digest(canonical(actual))
        for key in set(frozen) | set(actual):
            if key == "files":
                for name in frozen[key].keys() | actual[key].keys():
                    if frozen[key].get(name) != actual[key].get(name):
                        diffs.append(name)
            elif actual.get(key) != frozen.get(key):
                diffs.append(key)
        return not diffs and current == expected, sorted(diffs), current
    except (ValueError, TypeError, OSError, KeyError, AttributeError) as e:
        return False, [str(e)], ""


def require_freeze(path, pinned=None):
    raw = Path(path).read_bytes()
    ok, diffs, current = verify_freeze_manifest(path)
    if (
        not ok
        or (pinned is not None and current != pinned)
        or raw != Path(path).read_bytes()
    ):
        raise ValueError(
            f"Freeze integrity failure: {diffs or ['independent digest changed']}"
        )
    return json.loads(raw)
