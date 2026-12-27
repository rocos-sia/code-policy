"""Host-owned physical memory and a paired conveyor-to-insertion transfer test."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from enum import Enum
import json
import math
from pathlib import Path
from statistics import mean
from sys import float_info

import numpy as np

from franka_rsi.sim.peg_in_hole_env import FORCE_LIMIT, PegHoleSpec, PegInHoleEnv

from . import dynamic_tools as dyn
from .boundary import BoundaryEnforcer, assert_write_allowed
from .contracts import EvolutionTier, _Message, _count, _number, _text
from .peg_in_hole_tools import geometric_action
from .toolbox import _unique_object


class KnowledgeScope(str, Enum):
    BODY = "body"
    PHYSICS = "physics"
    SKILL = "skill"
    TASK = "task"


@dataclass(frozen=True, slots=True)
class RobotBodyModel(_Message):
    """Camera estimate minus physical position, and delay beyond nominal closure."""

    camera_bias_xy_m: tuple[float, float] = (0.0, 0.0)
    gripper_delay_s: float = 0.0
    contact_force_limit_n: float = FORCE_LIMIT
    confidence: float = 0.0
    provenance: str = "factory"

    def __post_init__(self):
        xy = self.camera_bias_xy_m
        if type(xy) not in (tuple, list) or len(xy) != 2:
            raise ValueError("Expected a planar camera offset")
        object.__setattr__(self, "camera_bias_xy_m", tuple(_number(x, -1, 1) for x in xy))
        _number(self.gripper_delay_s, 0, 2)
        if not _number(self.contact_force_limit_n, 0, float_info.max):
            raise ValueError("Expected a positive contact force limit")
        _number(self.confidence)
        _text(self.provenance, 1024)

    def dynamic_params(self) -> dict[str, float]:
        x, y = self.camera_bias_xy_m
        return dict(correction_x_m=-x, correction_y_m=-y, lead_s=self.gripper_delay_s)

    def correct_peg_obs(self, obs: dict) -> dict:
        """Shift tip-minus-camera into tip-minus-corrected-axis coordinates."""
        x, y = self.camera_bias_xy_m
        result = dict(obs, rx=obs["rx"] + x, ry=obs["ry"] + y)
        if "history" in obs:
            result["history"] = np.array(obs["history"], dtype=float, copy=True)
            result["history"][:, :2] += (x, y)
        return result


@dataclass(frozen=True, slots=True)
class _Revision(_Message):
    scope: KnowledgeScope
    key: str
    version: int
    value: RobotBodyModel | float | str
    restored_from: int | None

    def __post_init__(self):
        self._field("scope", KnowledgeScope)
        _text(self.key)
        if not _count(self.version):
            raise ValueError("Versions start at one")
        if self.restored_from is not None and not 0 < _count(self.restored_from) < self.version:
            raise ValueError("Expected an earlier revision")
        if self.scope is KnowledgeScope.BODY:
            self._field("value", RobotBodyModel)
        elif type(self.value) is str:
            _text(self.value, 2048)
        else:
            _number(self.value, -float_info.max, float_info.max)


class ScopedMemoryStore:
    """Per-(scope, key) histories. Rollback appends a copy and preserves all revisions."""

    __slots__ = ("_boundary", "_history")

    def __init__(self, boundary: BoundaryEnforcer = BoundaryEnforcer(), *, blind_test_frozen=False):
        if type(boundary) is not BoundaryEnforcer or type(blind_test_frozen) is not bool:
            raise ValueError("Expected a host boundary and a boolean freeze flag")
        self._boundary = boundary
        self._history: dict[tuple[KnowledgeScope, str], list[_Revision]] = {}
        if blind_test_frozen:
            self.freeze()

    @property
    def blind_test_frozen(self) -> bool:
        return self._boundary.blind_test_frozen

    def freeze(self) -> ScopedMemoryStore:
        self._boundary = replace(self._boundary, blind_test_frozen=True)
        return self

    def _check_mutable(self):
        if self.blind_test_frozen:
            raise PermissionError("Memory writes are frozen during blind testing")

    def read(self, scope, key, version=None) -> RobotBodyModel | float | str:
        history = self._history[KnowledgeScope(scope), _text(key)]
        if version is None:
            return history[-1].value
        if not 1 <= _count(version) <= len(history):
            raise ValueError("Unknown memory version")
        return history[version - 1].value

    def append(self, scope, key, value) -> int:
        self._check_mutable()
        index = KnowledgeScope(scope), _text(key)
        revision = _Revision(*index, len(self._history.get(index, ())) + 1, value, None)
        self._history.setdefault(index, []).append(revision)
        return revision.version

    def rollback(self, scope, key, version: int) -> int:
        self._check_mutable()
        value = self.read(scope, key, _count(version))
        history = self._history[scope, key]
        history.append(_Revision(scope, key, len(history) + 1, value, version))
        return len(history)

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "blind_test_frozen": self.blind_test_frozen,
            "entries": [r.to_dict() for history in self._history.values() for r in history],
        }

    @classmethod
    def from_dict(cls, data, boundary=BoundaryEnforcer(), *, blind_test_frozen=False):
        if (
            type(data) is not dict
            or data.keys() != {"schema_version", "blind_test_frozen", "entries"}
            or _count(data["schema_version"]) != 1
            or type(data["blind_test_frozen"]) is not bool
            or type(data["entries"]) is not list
        ):
            raise ValueError("Invalid memory snapshot")
        store = cls(boundary, blind_test_frozen=blind_test_frozen)
        if data["blind_test_frozen"]:
            store.freeze()
        for raw in data["entries"]:
            r = _Revision.from_dict(raw)
            history = store._history.setdefault((r.scope, r.key), [])
            if r.version != len(history) + 1:
                raise ValueError("Non-contiguous memory history")
            if r.restored_from is not None and history[r.restored_from - 1].value != r.value:
                raise ValueError("Rollback does not match its source")
            history.append(r)
        return store

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, allow_nan=False, ensure_ascii=False)

    @classmethod
    def from_json(cls, data, boundary=BoundaryEnforcer(), *, blind_test_frozen=False):
        if type(data) is not str:
            raise ValueError("Expected a JSON string")
        snapshot = json.loads(data, object_pairs_hook=_unique_object)
        return cls.from_dict(snapshot, boundary, blind_test_frozen=blind_test_frozen)

    def save(self, rel_path: str | Path) -> None:
        self._boundary.assert_write_allowed(EvolutionTier.LEVEL1, rel_path)
        path = self._boundary.repo_root / rel_path
        if path.suffix != ".json":
            raise ValueError("Expected a JSON path")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, rel_path: str | Path, boundary=BoundaryEnforcer(), *, blind_test_frozen=False):
        # Validate paths and links even for a read. Frozen hosts may read snapshots.
        assert_write_allowed(EvolutionTier.LEVEL1, rel_path, repo_root=boundary.repo_root)
        path = boundary.repo_root / rel_path
        if path.suffix != ".json":
            raise ValueError("Expected a JSON path")
        data = path.read_text(encoding="utf-8")
        return cls.from_json(data, boundary, blind_test_frozen=blind_test_frozen)


def _measure_body(fault: dyn.DynamicFault, seed: int):
    # Only detached measurements reach the estimators. The fault is a scene input.
    probes = [dyn.dynamic_probe(fault, speed, seed=seed) for speed in dyn.PROBE_SPEEDS_M_S]
    params = dyn.identify_timing_model(probes, dyn.calibrate_spatial_bias(probes[0]))
    x, y = -params["correction_x_m"], -params["correction_y_m"]
    delay = params["lead_s"]
    residual = math.sqrt(mean(
        (p.error_x_m - x) ** 2 + (p.error_y_m - y + p.velocity_m_s * delay) ** 2
        for p in probes
    ))
    # Confidence measures consistency of the fit at a 1 mm scale.
    model = RobotBodyModel(
        (x, y), delay, confidence=1 / (1 + residual / 0.001),
        provenance=f"dynamic_grasp closure probes, seed={seed}",
    )
    return model, {
        "source_task": "dynamic_grasp",
        "steps": sum(p.steps for p in probes),
        "rmse_m": residual,
        "probes": [asdict(p) for p in probes],
    }


def estimate_body(fault: dyn.DynamicFault, *, seed: int = 0) -> tuple[RobotBodyModel, int]:
    model, calibration = _measure_body(fault, _count(seed))
    return model, calibration["steps"]


def _test_insertions(layouts, model, seed, limit):
    trials = []
    for i, spec in enumerate(layouts):
        env = PegInHoleEnv(spec, seed=seed + i)
        obs = env.student_obs()
        while not env.done:
            obs = env.step(geometric_action(model.correct_peg_obs(obs)))
        trials.append(dict(layout_id=spec.layout_id, **asdict(env.result())))
    # Both arms use the same host-selected threshold, independent of memory.
    return {
        "n_trials": len(trials),
        "sr": mean(float(t["success"]) for t in trials),
        "safe_sr": mean(float(t["success"] and t["peak_force_n"] <= limit) for t in trials),
        "overload_rate": mean(float(t["peak_force_n"] > limit) for t in trials),
        "steps": sum(t["steps"] for t in trials),
        "mean_peak_force_n": mean(t["peak_force_n"] for t in trials),
        "peak_force_n": max(t["peak_force_n"] for t in trials),
        "trials": trials,
    }


def run_backward_transfer(*, seed=0, trials=6, contact_force_limit_n=FORCE_LIMIT) -> dict:
    """Replay P0 on identical scenes, changing only the frozen observation transform."""
    if not _count(trials):
        raise ValueError("Expected at least one insertion pair")
    rng = np.random.default_rng(_count(seed))
    baseline = RobotBodyModel(contact_force_limit_n=contact_force_limit_n)
    store = ScopedMemoryStore()
    store.append(KnowledgeScope.BODY, "panda", baseline)
    # Shared extrinsic offset is private to the two scene constructors.
    offset = (0.004, -0.003)
    measured, calibration = _measure_body(dyn.DynamicFault(offset), seed)
    calibrated = replace(measured, contact_force_limit_n=contact_force_limit_n)
    store.append(KnowledgeScope.BODY, "panda", calibrated)
    store.freeze()
    layouts = [
        PegHoleSpec(
            f"peg-{seed}-{i}", (rng.uniform(0.43, 0.50), rng.uniform(-0.08, 0.08)), offset,
            rng.uniform(0.001, 0.0015), rng.uniform(0.3, 0.8), rng.uniform(-0.005, 0.005), 0.015,
        )
        for i in range(trials)
    ]
    old = store.read(KnowledgeScope.BODY, "panda", 1)
    model = store.read(KnowledgeScope.BODY, "panda")
    before = _test_insertions(layouts, old, seed, contact_force_limit_n)
    after = _test_insertions(layouts, model, seed, contact_force_limit_n)
    return {
        "seed": seed,
        "target_task": "peg_in_hole",
        "contact_force_limit_n": contact_force_limit_n,
        "target_training_steps": 0,
        "teacher_calls": 0,
        "model": model.to_dict(),
        "memory": store.to_dict(),
        "calibration": calibration,
        "before": before,
        "after": after,
        "sr_gain": after["sr"] - before["sr"],
        "safe_sr_gain": after["safe_sr"] - before["safe_sr"],
        "total_steps": calibration["steps"] + before["steps"] + after["steps"],
    }
