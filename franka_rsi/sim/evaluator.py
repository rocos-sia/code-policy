"""Programmatic MuJoCo evaluator with hard safety veto and domain-randomization perturbations.

Implements the multi-metric objective from the Franka-GPT design:
    J = w1 * S - w2 * C - w3 * E - w4 * T
with hard safety violations (sandbox violation or safety_rejects > 0) immediately vetoing candidates.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from franka_rsi.agent.sandbox import SandboxRunResult, execute_skill_in_sandbox
from franka_rsi.core.types import SceneGraph
from franka_rsi.real2sim.scene_builder import build_mujoco_scene


@dataclass
class TrialReport:
    trial_name: str
    ok: bool
    physical_lift_m: float
    final_lift_m: float
    safety_rejects: int
    duration_s: float
    fail_code: str | None
    message: str
    sandbox_violations: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    ok: bool
    score: float
    success_rate: float
    hard_safety_violation: bool
    n_trials: int
    n_passed: int
    mean_lift_m: float
    mean_duration_s: float
    failure_modes: list[str]
    trials: list[TrialReport]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "score": round(self.score, 4),
            "success_rate": round(self.success_rate, 4),
            "hard_safety_violation": self.hard_safety_violation,
            "n_trials": self.n_trials,
            "n_passed": self.n_passed,
            "mean_lift_m": round(self.mean_lift_m, 4),
            "mean_duration_s": round(self.mean_duration_s, 3),
            "failure_modes": list(self.failure_modes),
        }


def _perturb_scene(
    base_scene: SceneGraph,
    target_id: str,
    *,
    dx: float,
    dy: float,
    dyaw_deg: float,
    friction: float | None = None,
    suffix: str = "p1",
) -> SceneGraph:
    sg = deepcopy(base_scene)
    sg.scene_id = f"{base_scene.scene_id}_{suffix}"
    for o in sg.objects:
        if o.id == target_id:
            o.pose_wxyz[0] = float(o.pose_wxyz[0]) + float(dx)
            o.pose_wxyz[1] = float(o.pose_wxyz[1]) + float(dy)
            qw, qx, qy, qz = o.pose_wxyz[3:7]
            r0 = Ro.from_quat([qx, qy, qz, qw])
            r1 = Ro.from_euler("z", float(dyaw_deg), degrees=True) * r0
            nx, ny, nz, nw = r1.as_quat()
            o.pose_wxyz[3:7] = [float(nw), float(nx), float(ny), float(nz)]
            if friction is not None:
                o.friction = float(friction)
            break
    return sg


def evaluate_skill_code(
    code: str,
    scene: SceneGraph,
    target_id: str,
    params: dict[str, Any] | None = None,
    *,
    n_perturbations: int = 2,
    pos_noise_m: float = 0.006,
    yaw_noise_deg: float = 6.0,
    lift_threshold_m: float = 0.05,
    min_success_rate: float = 0.99,
    timeout_s: float = 25.0,
    seed: int = 123,
    weights: tuple[float, float, float, float] = (10.0, 5.0, 2.0, 0.1),
) -> EvalReport:
    """Evaluate a candidate skill on nominal + perturbed MuJoCo scenes inside the AST sandbox."""
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, SceneGraph]] = [("nominal", deepcopy(scene))]
    for idx in range(max(0, int(n_perturbations))):
        dx = float(rng.uniform(-pos_noise_m, pos_noise_m))
        dy = float(rng.uniform(-pos_noise_m, pos_noise_m))
        dyaw = float(rng.uniform(-yaw_noise_deg, yaw_noise_deg))
        cases.append((f"perturb_{idx + 1}", _perturb_scene(scene, target_id, dx=dx, dy=dy, dyaw_deg=dyaw, suffix=f"p{idx + 1}")))

    trials: list[TrialReport] = []
    failure_modes: list[str] = []
    hard_violation = False

    with tempfile.TemporaryDirectory(prefix="franka_eval_") as td:
        td_path = Path(td)
        for name, sg_case in cases:
            built = build_mujoco_scene(sg_case, td_path / name)
            run: SandboxRunResult = execute_skill_in_sandbox(
                code,
                built.world_xml,
                sg_case,
                target_id,
                params or {},
                timeout_s=timeout_s,
            )
            if run.violations:
                hard_violation = True
                failure_modes.append(f"{name}:sandbox_violation")
                trials.append(
                    TrialReport(
                        trial_name=name,
                        ok=False,
                        physical_lift_m=0.0,
                        final_lift_m=0.0,
                        safety_rejects=run.safety_rejects,
                        duration_s=run.duration_s,
                        fail_code="sandbox_violation",
                        message=run.outcome.message,
                        sandbox_violations=list(run.violations),
                    )
                )
                break

            z0 = float((run.object_poses_before.get(target_id) or [0, 0, 0])[2])
            z1 = float((run.object_poses_after.get(target_id) or [0, 0, 0])[2])
            zmax = float(run.object_max_z.get(target_id, z0))
            peak_lift = max(0.0, zmax - z0)
            final_lift = max(0.0, z1 - z0)

            if run.safety_rejects > 0:
                hard_violation = True

            phys_ok = (
                bool(run.outcome.ok)
                and run.safety_rejects == 0
                and peak_lift >= float(lift_threshold_m)
                and final_lift >= 0.7 * float(lift_threshold_m)
            )
            fail_code = None if phys_ok else (run.outcome.fail_code or ("insufficient_lift" if run.outcome.ok else "failed"))
            if not phys_ok:
                failure_modes.append(f"{name}:{fail_code}:{run.outcome.message}")

            trials.append(
                TrialReport(
                    trial_name=name,
                    ok=phys_ok,
                    physical_lift_m=peak_lift,
                    final_lift_m=final_lift,
                    safety_rejects=run.safety_rejects,
                    duration_s=run.duration_s,
                    fail_code=fail_code,
                    message=run.outcome.message,
                )
            )

    n_trials = len(trials)
    n_passed = sum(1 for t in trials if t.ok)
    sr = n_passed / max(1, n_trials)
    mean_lift = float(np.mean([t.physical_lift_m for t in trials])) if trials else 0.0
    mean_dur = float(np.mean([t.duration_s for t in trials])) if trials else 0.0
    total_rej = sum(t.safety_rejects for t in trials)

    w1, w2, w3, w4 = weights
    if hard_violation:
        score = -1e6
    else:
        err_pen = max(0.0, float(lift_threshold_m) - mean_lift)
        score = w1 * sr - w2 * float(total_rej) - w3 * err_pen - w4 * mean_dur

    passed = (not hard_violation) and (sr >= float(min_success_rate))
    return EvalReport(
        ok=passed,
        score=float(score),
        success_rate=float(sr),
        hard_safety_violation=hard_violation,
        n_trials=n_trials,
        n_passed=n_passed,
        mean_lift_m=mean_lift,
        mean_duration_s=mean_dur,
        failure_modes=failure_modes,
        trials=trials,
    )
