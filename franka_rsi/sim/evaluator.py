"""Programmatic MuJoCo evaluator with TaskSpec multi-task verification, hard safety veto,
and observation-vs-ground-truth perturbation separation.

Fixes P1-07, P1-08, P2-04:
  - Supports explicit `TaskSpec` (`grasp` | `push` | `place`) so pushing is verified by planar
    displacement rather than lift, and placing checks release + target proximity + held precondition.
  - Perturbs `world_true` in MuJoCo while passing nominal unperturbed `scene` observation to the
    policy (no longer leaking perturbation ground truth to the skill under test).
  - Scores efficiency using simulation time (`sim_duration_s`) rather than subprocess spawn overhead.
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
class TaskSpec:
    """Explicit task verification contract separating grasp, push, and place objectives."""

    task_type: str = "grasp"  # "grasp" | "push" | "place"
    lift_threshold_m: float = 0.05
    push_min_disp_m: float = 0.04
    push_direction_xy: tuple[float, float] | None = None
    place_target_xy: tuple[float, float] | None = None
    place_tol_m: float = 0.06


def infer_task_spec(task_description: str, params: dict[str, Any] | None = None) -> TaskSpec:
    """Infer a `TaskSpec` from natural language task text and optional params."""
    t = str(task_description or "").lower()
    p = params or {}
    if any(k in t for k in ("push", "slide", "nudge", "推", "拨开", "移开")):
        d = p.get("direction_xy")
        dir_xy = (float(d[0]), float(d[1])) if d is not None and len(d) >= 2 else None
        return TaskSpec(
            task_type="push",
            push_min_disp_m=float(p.get("push_min_disp_m", 0.04)),
            push_direction_xy=dir_xy,
        )
    if any(k in t for k in ("place", "put down", "放下", "放置")):
        pxy = p.get("place_xy")
        tgt_xy = (float(pxy[0]), float(pxy[1])) if pxy is not None and len(pxy) >= 2 else None
        return TaskSpec(
            task_type="place",
            place_target_xy=tgt_xy,
            place_tol_m=float(p.get("place_tol_m", 0.06)),
        )
    return TaskSpec(task_type="grasp")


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
    planar_disp_m: float = 0.0
    hand_commands: list[list[float]] = field(default_factory=list)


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
    task_type: str = "grasp"

    def summary_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "task_type": self.task_type,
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
    task_spec: TaskSpec | None = None,
    n_perturbations: int = 2,
    pos_noise_m: float = 0.005,
    yaw_noise_deg: float = 5.0,
    lift_threshold_m: float = 0.05,
    min_success_rate: float = 0.99,
    timeout_s: float = 25.0,
    seed: int = 123,
    weights: tuple[float, float, float, float] = (10.0, 5.0, 2.0, 0.1),
    safety_cell: dict | None = None,
    reveal_perturbation_to_policy: bool = False,
) -> EvalReport:
    """Evaluate a candidate skill on nominal + perturbed MuJoCo scenes inside the AST sandbox."""
    spec = (
        task_spec
        if task_spec is not None
        else TaskSpec(task_type="grasp", lift_threshold_m=float(lift_threshold_m))
    )
    rng = np.random.default_rng(seed)
    cases: list[tuple[str, SceneGraph]] = [("nominal", deepcopy(scene))]
    for idx in range(max(0, int(n_perturbations))):
        dx = float(rng.uniform(-pos_noise_m, pos_noise_m))
        dy = float(rng.uniform(-pos_noise_m, pos_noise_m))
        dyaw = float(rng.uniform(-yaw_noise_deg, yaw_noise_deg))
        cases.append(
            (
                f"perturb_{idx + 1}",
                _perturb_scene(scene, target_id, dx=dx, dy=dy, dyaw_deg=dyaw, suffix=f"p{idx + 1}"),
            )
        )

    trials: list[TrialReport] = []
    failure_modes: list[str] = []
    hard_violation = False

    with tempfile.TemporaryDirectory(prefix="franka_eval_") as td:
        td_path = Path(td)
        for name, sg_true in cases:
            built = build_mujoco_scene(sg_true, td_path / name)
            # P1-08: Pass nominal observation `scene` to policy unless explicitly revealed
            sg_obs = sg_true if reveal_perturbation_to_policy else deepcopy(scene)
            run: SandboxRunResult = execute_skill_in_sandbox(
                code,
                built.world_xml,
                sg_obs,
                target_id,
                params or {},
                timeout_s=timeout_s,
                true_scene=sg_true,
                safety_cell=safety_cell,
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
                        duration_s=run.sim_duration_s or run.duration_s,
                        fail_code="sandbox_violation",
                        message=run.outcome.message,
                        sandbox_violations=list(run.violations),
                    )
                )
                break

            p0 = np.asarray((run.object_poses_before.get(target_id) or [0.0, 0.0, 0.0])[:3], dtype=float)
            p1 = np.asarray((run.object_poses_after.get(target_id) or [0.0, 0.0, 0.0])[:3], dtype=float)
            zmax = float(run.object_max_z.get(target_id, p0[2]))
            peak_lift = max(0.0, zmax - float(p0[2]))
            final_lift = max(0.0, float(p1[2]) - float(p0[2]))
            disp_xy_vec = p1[:2] - p0[:2]
            planar_disp = float(np.linalg.norm(disp_xy_vec))

            if run.safety_rejects > 0:
                hard_violation = True

            if spec.task_type == "push":
                dir_ok = True
                if spec.push_direction_xy is not None:
                    d_req = np.asarray(spec.push_direction_xy, dtype=float)
                    dn = float(np.linalg.norm(d_req))
                    if dn > 1e-6:
                        proj = float(np.dot(disp_xy_vec, d_req / dn))
                        dir_ok = proj >= float(spec.push_min_disp_m)
                phys_ok = (
                    bool(run.outcome.ok)
                    and run.safety_rejects == 0
                    and planar_disp >= float(spec.push_min_disp_m)
                    and dir_ok
                    and peak_lift < 0.06
                )
                default_fail = (
                    "insufficient_push"
                    if (planar_disp < float(spec.push_min_disp_m) or not dir_ok)
                    else "unwanted_lift"
                )
            elif spec.task_type == "place":
                released = run.final_gripper_width_m is not None and run.final_gripper_width_m >= 0.035
                pos_ok = False
                if spec.place_target_xy is not None:
                    tgt = np.asarray(spec.place_target_xy, dtype=float)
                    pos_ok = float(np.linalg.norm(p1[:2] - tgt)) <= float(spec.place_tol_m)
                phys_ok = (
                    run.outcome.ok
                    and run.safety_rejects == 0
                    and released
                    and pos_ok
                    and run.initially_held_target
                    and run.stable_release
                    and planar_disp > 0.005
                    and not run.final_gripper_is_grasped
                )
                default_fail = "place_failed"
            else:
                phys_ok = (
                    bool(run.outcome.ok)
                    and run.safety_rejects == 0
                    and peak_lift >= float(spec.lift_threshold_m)
                    and final_lift >= 0.7 * float(spec.lift_threshold_m)
                )
                default_fail = "insufficient_lift"

            fail_code = (
                None if phys_ok else (run.outcome.fail_code or (default_fail if run.outcome.ok else "failed"))
            )
            if not phys_ok:
                failure_modes.append(f"{name}:{fail_code}:{run.outcome.message}")

            eff_dur = float(run.sim_duration_s) if run.sim_duration_s > 0.0 else float(run.duration_s)
            trials.append(
                TrialReport(
                    trial_name=name,
                    ok=phys_ok,
                    physical_lift_m=peak_lift,
                    final_lift_m=final_lift,
                    safety_rejects=run.safety_rejects,
                    duration_s=eff_dur,
                    fail_code=fail_code,
                    message=run.outcome.message,
                    planar_disp_m=planar_disp,
                    hand_commands=run.hand_commands,
                )
            )

    n_trials = len(trials)
    n_passed = sum(1 for t in trials if t.ok)
    sr = n_passed / max(1, n_trials)
    mean_lift = float(np.mean([t.physical_lift_m for t in trials])) if trials else 0.0
    mean_disp = float(np.mean([t.planar_disp_m for t in trials])) if trials else 0.0
    mean_dur = float(np.mean([t.duration_s for t in trials])) if trials else 0.0
    total_rej = sum(t.safety_rejects for t in trials)

    w1, w2, w3, w4 = weights
    if hard_violation:
        score = -1e6
    else:
        if spec.task_type == "push":
            err_pen = max(0.0, float(spec.push_min_disp_m) - mean_disp)
        elif spec.task_type == "grasp":
            err_pen = max(0.0, float(spec.lift_threshold_m) - mean_lift)
        else:
            err_pen = 0.0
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
        task_type=spec.task_type,
    )
