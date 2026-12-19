"""P3 Episode telemetry recorder and dual-gate (MuJoCo + Shadow + Real) deployment pipeline.

Hardening guarantees (P0/P1):
  - P0-05: Never calls bare `exec()` inside the deployment host process; executes policy code
    in a separate spawned subprocess communicating over a structured RPC pipe (`execute_skill_isolated_rpc`).
  - P0-07: Accepts explicit `cell_path` and validates real-robot workstation configs before motion.
  - P0-08: Enforces mandatory Shadow rehearsal (0 safety rejects) prior to real-robot execution.
  - P0-03: Calls `adapter.stop()` on abnormal exit and persists partial telemetry before closing.
  - P1-09 / P1-11: Persists continuous tick-level telemetry (`joint_states`, `tcp_poses`,
    `gripper_states`, `external_torques`, `gripper_events`, `cmd_stream` with event types & forces)
    and explicitly separates `execution_mode`, `safety_ok`, and `task_ok` in `result.json`.
"""

from __future__ import annotations

import csv
from copy import deepcopy
import threading
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from franka_rsi.adapters.ultra_lavira_env import (
    DEFAULT_CELL_PATH,
    UltraLaViRAEnvAdapter,
    validate_real_cell_config,
)
from franka_rsi.agent.sandbox import execute_skill_isolated_rpc, validate_skill_code
from franka_rsi.core.types import SceneGraph, SkillOutcome
from franka_rsi.sim.evaluator import EvalReport, TaskSpec, evaluate_skill_code, infer_task_spec


@dataclass
class DeploymentReport:
    ok: bool
    gate_failed: str | None
    episode_dir: Path | None
    mujoco_eval: EvalReport | None
    outcome: SkillOutcome | None
    safety_rejects: int = 0
    execution_mode: str = "shadow"


def save_episode(
    out_dir: str | Path,
    *,
    scene: SceneGraph,
    skill_name: str,
    skill_version: str,
    target_id: str,
    cmd_stream: list[dict[str, Any]],
    joint_states: list[dict[str, Any]],
    tcp_poses: list[dict[str, Any]],
    gripper_states: list[dict[str, Any]],
    external_torques: list[dict[str, Any]],
    action_log: list[dict[str, Any]],
    event_log: list[str],
    outcome: SkillOutcome,
    real_object_pos_after: dict[str, list[float]] | None = None,
    extra_meta: dict[str, Any] | None = None,
    execution_mode: str = "shadow",
    safety_ok: bool = True,
    gripper_events: list[dict[str, Any]] | None = None,
) -> Path:
    """Persist a standardized P3/P4 episode directory ready for deterministic MuJoCo replay."""
    ep_dir = Path(out_dir).resolve()
    obs_dir = ep_dir / "observation"
    robot_dir = ep_dir / "robot"
    exec_dir = ep_dir / "execution"
    for d in (ep_dir, obs_dir, robot_dir, exec_dir):
        d.mkdir(parents=True, exist_ok=True)

    (ep_dir / "scene_graph.json").write_text(scene.to_json(indent=2), encoding="utf-8")

    # 1. cmd_stream.csv (exact accepted control command stream used by P4 replay)
    with (robot_dir / "cmd_stream.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "t",
                "q1",
                "q2",
                "q3",
                "q4",
                "q5",
                "q6",
                "q7",
                "gripper_width_m",
                "gripper_force_n",
                "event",
                *[f"v{i}" for i in range(1, 8)],
            ]
        )
        for row in cmd_stream:
            q = row["q_cmd"]
            w.writerow(
                [
                    row["t"],
                    *q,
                    row["gripper_width_m"],
                    row.get("gripper_force_n", 30.0),
                    row.get("event", "joint"),
                    *(row.get("velocity") or [""] * 7),
                ]
            )

    # 2. joint_states.csv
    with (robot_dir / "joint_states.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "q1", "q2", "q3", "q4", "q5", "q6", "q7"])
        for row in joint_states:
            w.writerow([row["t"], *row["q"]])

    # 3. tcp_pose.csv
    with (robot_dir / "tcp_pose.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "z", "qw", "qx", "qy", "qz"])
        for row in tcp_poses:
            w.writerow([row["t"], *row["pose_wxyz"]])

    # 4. gripper_state.csv
    with (robot_dir / "gripper_state.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "width_m", "is_grasped"])
        for row in gripper_states:
            w.writerow([row["t"], row["width_m"], int(bool(row["is_grasped"]))])

    # 5. external_torque.csv (explicit validity flag distinguishes missing sensor from zero torque)
    with (robot_dir / "external_torque.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7", "valid"])
        for row in external_torques:
            vals = ["" if v is None else v for v in row["tau_ext"]]
            w.writerow([row["t"], *vals, int(bool(row.get("valid", True)))])

    # Do not retain a previous run's hand evidence when reusing an episode directory.
    (robot_dir / "gripper_events.json").write_text(
        json.dumps(gripper_events or [], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    (exec_dir / "action_log.json").write_text(
        json.dumps(action_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (exec_dir / "event_log.json").write_text(json.dumps(event_log, indent=2, ensure_ascii=False), encoding="utf-8")

    result = {
        "skill_name": skill_name,
        "skill_version": skill_version,
        "target_id": target_id,
        "execution_mode": str(execution_mode),
        "timeline": "recorded" if execution_mode == "real" else "synthetic",
        "safety_ok": bool(safety_ok),
        "task_ok": bool(outcome.ok),
        "ok": bool(outcome.ok),
        "fail_code": outcome.fail_code,
        "message": outcome.message,
        "metrics": outcome.metrics,
        "artifacts": outcome.artifacts,
        "real_object_pos_after": real_object_pos_after or {},
        "extra": extra_meta or {},
    }
    (ep_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return ep_dir


RPC_FAILURES = {
    "timeout",
    "runtime_exception",
    "sandbox_crash",
    "cancelled",
    "action_budget_exceeded",
    "sandbox_violation",
    "aborted",
}


def _driver_fault(adapter):
    return (
        getattr(adapter, "driver_fault", None) is not None
        or getattr(getattr(adapter, "_arm_hw", None), "error", None) is not None
        or getattr(getattr(adapter, "_grip_hw", None), "error", None) is not None
    )


def _target_rot2d(target) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in target.pose_wxyz[3:7]]
    q_arr = np.array([qx, qy, qz, qw], dtype=float)
    if not np.isfinite(q_arr).all() or float(np.linalg.norm(q_arr)) < 1e-6:
        return np.eye(2, dtype=float)
    return Ro.from_quat(q_arr).as_matrix()[:2, :2]


def _oriented_half_extents(target, direction_xy: np.ndarray) -> tuple[float, float]:
    """Exact projected half-extents `(half_along, half_lateral)` along unit `direction_xy`."""
    dx, dy = float(target.dimensions[0]), float(target.dimensions[1])
    if getattr(target, "geometry", "box") in ("cylinder", "hollow_cylinder"):
        r = 0.5 * max(dx, dy)
        return r, r
    R2 = _target_rot2d(target)
    u_loc = R2.T @ direction_xy
    v_loc = R2.T @ np.array([-direction_xy[1], direction_xy[0]], dtype=float)
    half_along = 0.5 * (dx * abs(float(u_loc[0])) + dy * abs(float(u_loc[1])))
    half_lat = 0.5 * (dx * abs(float(v_loc[0])) + dy * abs(float(v_loc[1])))
    return half_along, half_lat


def _segment_shape_interval_local(q0: np.ndarray, q1: np.ndarray, target, pad_m: float = 0.0) -> tuple[float, float] | None:
    """Return `(t_enter, t_exit)` in `[0, 1]` where local-frame segment `q0 -> q1` enters the strict interior
    of the 2D target footprint (excluding colinear boundary slides and single-point tangents)."""
    dx, dy = float(target.dimensions[0]), float(target.dimensions[1])
    seg = q1 - q0
    eps = 1e-6
    if getattr(target, "geometry", "box") in ("cylinder", "hollow_cylinder"):
        r = 0.5 * max(dx, dy) + pad_m
        a = float(np.dot(seg, seg))
        if a < 1e-12:
            return (0.0, 0.0) if float(np.dot(q0, q0)) < (r - eps) ** 2 else None
        b = 2.0 * float(np.dot(q0, seg))
        c = float(np.dot(q0, q0)) - r * r
        disc = b * b - 4.0 * a * c
        if disc <= 1e-12:
            return None
        sq = float(np.sqrt(disc))
        t0, t1 = (-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)
        lo, hi = max(0.0, t0), min(1.0, t1)
        return (lo, hi) if hi > lo + 1e-9 else None

    hx, hy = 0.5 * dx + pad_m, 0.5 * dy + pad_m
    t_min, t_max = 0.0, 1.0
    for p, d, lim in ((float(q0[0]), float(seg[0]), hx), (float(q0[1]), float(seg[1]), hy)):
        if abs(d) < 1e-12:
            # Strict interior: reject colinear slides along x = ±hx or y = ±hy
            if p <= -lim + eps or p >= lim - eps:
                return None
        else:
            t1 = (-lim - p) / d
            t2 = (lim - p) / d
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min >= t_max - 1e-9:
                return None
    # Verify segment midpoint of the intersection interval lies strictly inside the open box
    t_mid = 0.5 * (t_min + t_max)
    q_mid = q0 + t_mid * seg
    if abs(float(q_mid[0])) >= hx - eps or abs(float(q_mid[1])) >= hy - eps:
        return None
    return t_min, t_max


def _segment_enters_shape_local(q0: np.ndarray, q1: np.ndarray, target, pad_m: float = 0.0) -> float | None:
    iv = _segment_shape_interval_local(q0, q1, target, pad_m=pad_m)
    return None if iv is None else iv[0]


def _point_inside_shape_local(q: np.ndarray, target, pad_m: float = 0.0) -> bool:
    dx, dy = float(target.dimensions[0]), float(target.dimensions[1])
    if getattr(target, "geometry", "box") in ("cylinder", "hollow_cylinder"):
        r = 0.5 * max(dx, dy) + pad_m
        return float(np.dot(q, q)) <= r * r
    return abs(float(q[0])) <= 0.5 * dx + pad_m and abs(float(q[1])) <= 0.5 * dy + pad_m


def _push_path(xyz, target, spec):
    """Require one continuous, low, direction-aligned stroke that strictly enters the true unpadded
    2D target footprint (`pad_m=0.0`) and advances past the true first-contact point by at least
    `max(0.03, push_min_disp_m)` without lateral departure or grazing tangent touches."""
    direction = np.asarray(spec.push_direction_xy, float)
    norm = np.linalg.norm(direction)
    if direction.shape != (2,) or not np.isfinite(norm) or norm < 1e-6 or not np.isfinite(spec.push_min_disp_m):
        return False
    direction = direction / norm
    lateral_vec = np.array([-direction[1], direction[0]], dtype=float)
    centre = np.asarray(target.pose_wxyz[:2], float)
    dimensions = np.asarray(target.dimensions[:3], float)
    half_along, _half_lat = _oriented_half_extents(target, direction)
    max_radius = 0.5 * max(float(dimensions[0]), float(dimensions[1]))
    height = float(dimensions[2])
    delta = xyz[:, :2] - centre
    along = delta @ direction
    low = (
        (xyz[:, 2] >= 0.026)
        & (xyz[:, 2] <= min(height, max(0.028, height * 0.45) + 0.012))
    )
    indices = np.flatnonzero(low)
    if len(indices) < 2:
        return False
    start, end = int(indices[0]), int(indices[-1])
    if not bool(np.all(low[start : end + 1])):
        return False

    # Transform low-stroke XY polyline into object-local 2D coordinates (strict pad_m=0.0)
    R2 = _target_rot2d(target)
    stroke_xy = xyz[start : end + 1, :2]
    local_xy = (stroke_xy - centre) @ R2
    if _point_inside_shape_local(local_xy[0], target, pad_m=0.0):
        return False

    first_contact_xy: np.ndarray | None = None
    first_hit_seg: int | None = None
    contact_along: float | None = None
    max_inside_along = -float("inf")
    for i in range(len(local_xy) - 1):
        iv = _segment_shape_interval_local(local_xy[i], local_xy[i + 1], target, pad_m=0.0)
        if iv is None:
            continue
        t_enter, t_exit = iv
        step_world = stroke_xy[i + 1] - stroke_xy[i]
        p_enter = stroke_xy[i] + t_enter * step_world
        p_exit = stroke_xy[i] + t_exit * step_world
        a_enter = float((p_enter - centre) @ direction)
        a_exit = float((p_exit - centre) @ direction)
        if first_contact_xy is None:
            if a_exit <= a_enter + 1e-6:
                continue
            first_contact_xy = p_enter
            first_hit_seg = i
            contact_along = a_enter
        max_inside_along = max(max_inside_along, a_enter, a_exit)

    if first_contact_xy is None or first_hit_seg is None or contact_along is None:
        return False
    # Net forward penetration depth strictly inside the target footprint (immune to back-and-forth oscillation!)
    min_inside_fwd = min(0.010, 0.40 * min(float(dimensions[0]), float(dimensions[1])))
    if (max_inside_along - contact_along) < min_inside_fwd - 1e-6:
        return False

    # Post-contact stroke must remain tightly aligned with push direction (no lateral departure into empty space)
    post_pts = stroke_xy[first_hit_seg + 1 :]
    if len(post_pts) > 0:
        max_lat_drift = float(np.max(np.abs((post_pts - first_contact_xy) @ lateral_vec)))
        if max_lat_drift > 0.008 + 1e-6:
            return False

    safe_z = height + 0.03
    stroke_along = along[start : end + 1]
    advance_from_contact = float((stroke_xy[-1] - first_contact_xy) @ direction)
    min_start = -max(half_along + 0.06, max_radius + 0.04)
    return bool(
        np.any(xyz[:start, 2] >= safe_z)
        and min_start <= stroke_along[0] <= contact_along - 0.002
        and advance_from_contact >= max(0.03, float(spec.push_min_disp_m))
        and np.all(np.diff(stroke_along) >= -0.002)
        and xyz[-1, 2] >= safe_z
        and np.linalg.norm(xyz[-1, :2] - xyz[end, :2]) <= 0.03
    )


def _shadow_passed(adapter, outcome, spec, scene, target_id):
    """Use only host-recorded samples and the same target and TaskSpec as MuJoCo."""
    if adapter.estop_latched or adapter.safety.n_reject or _driver_fault(adapter):
        return False
    success = outcome.ok and not outcome.fail_code
    if not success and not (spec.task_type == "grasp" and not outcome.ok and outcome.fail_code == "grasp_slip"):
        return False
    target = next((obj for obj in scene.objects if obj.id == target_id), None)
    moves = [r for r in adapter.cmd_stream if r.get("event") == "joint"]
    grips = [r for r in adapter.cmd_stream if r.get("event") == "gripper"]
    if (
        target is None
        or not moves
        or not grips
        or not all(np.shape(r.get("q_cmd")) == (7,) and np.isfinite(r["q_cmd"]).all() for r in moves)
    ):
        return False
    events = adapter.telemetry["gripper_events"]
    if len(events) != len(grips) or any(
        event["t"] != cmd["t"]
        or event["requested_width_m"] != cmd["gripper_width_m"]
        or event["requested_force_n"] != cmd["gripper_force_n"]
        for cmd, event in zip(grips, events)
    ):
        return False
    poses = adapter.telemetry["tcp_poses"]
    states = adapter.telemetry["gripper_states"]
    if not poses or len(poses) != len(states) or any(p["t"] != g["t"] for p, g in zip(poses, states)):
        return False
    times = np.array([p["t"] for p in poses])
    xyz = np.array([p["pose_wxyz"][:3] for p in poses], float)
    xyz[:, 2] -= scene.table_height_m
    centre = np.asarray(target.pose_wxyz[:2], float)
    dims = np.asarray(target.dimensions[:3], float)
    event = events[-1]
    k = int(np.searchsorted(times, event["t"]))
    if (
        not 0 < k < len(times) - 1
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(xyz).all()
        or not np.isfinite(centre).all()
        or not np.all(dims > 0)
        or not np.isfinite(dims).all()
        or not event["t"] < moves[-1]["t"]
        or not 0 <= event["measured_width_m"] <= 0.08
        or abs(event["measured_width_m"] - states[k]["width_m"]) > 0.001
    ):
        return False
    if spec.task_type == "place":
        if (
            np.shape(spec.place_target_xy) != (2,)
            or not np.isfinite(spec.place_target_xy).all()
            or not np.isfinite(spec.place_tol_m)
            or spec.place_tol_m <= 0
            or not moves[0]["t"] < event["t"]
        ):
            return False
        distance = np.linalg.norm(xyz[:, :2] - np.asarray(spec.place_target_xy), axis=1)
        return bool(
            all(g["is_grasped"] and 0.00035 < g["width_m"] < 0.08 for g in states[:k])
            and np.linalg.norm(xyz[k, :2] - xyz[0, :2]) > 0.005
            and distance[k] <= spec.place_tol_m
            and 0.026 <= xyz[k, 2] <= dims[2] + 0.03
            and np.any((distance[:k] <= spec.place_tol_m) & (xyz[:k, 2] >= xyz[k, 2] + 0.04))
            and event["requested_width_m"] >= 0.035
            and event["measured_width_m"] >= max(0.035, states[k - 1]["width_m"] + 0.005)
            and all(not g["is_grasped"] and g["width_m"] >= 0.035 for g in states[k:])
            and xyz[-1, 2] >= xyz[k, 2] + 0.04
        )
    if event["requested_width_m"] >= 0.015 or any(g["width_m"] >= 0.015 for g in states[k:]):
        return False
    if spec.task_type == "push":
        return (
            event["requested_force_n"] == 1.0
            and event["measured_width_m"] <= 0.006
            and _push_path(xyz[k:], target, spec)
        )
    if spec.task_type != "grasp" or not np.isfinite(spec.lift_threshold_m) or event["requested_force_n"] <= 1.0:
        return False
    near = np.linalg.norm(xyz[:, :2] - centre, axis=1) <= max(dims[:2]) / 2 + 0.01
    return bool(
        moves[0]["t"] < event["t"]
        and near[k]
        and np.any(near[:k] & (xyz[:k, 2] >= dims[2] + 0.035))
        and 0.024 <= xyz[k, 2] <= dims[2] + 0.005
        and states[k - 1]["width_m"] >= event["measured_width_m"] + 0.01
        and xyz[-1, 2] - xyz[k, 2] >= max(0.03, spec.lift_threshold_m)
    )


def deploy_with_dual_gate(
    code: str,
    scene: SceneGraph,
    target_id: str,
    episode_out_dir: str | Path,
    *,
    skill_name: str = "policy",
    skill_version: str = "1.0",
    params: dict[str, Any] | None = None,
    shadow: bool = True,
    no_robot: bool = True,
    cell_path: str | Path = DEFAULT_CELL_PATH,
    n_sim_perturbations: int = 1,
    lift_threshold_m: float = 0.05,
    timeout_s: float = 60.0,
    task_spec: TaskSpec | None = None,
    cancel_event: threading.Event | None = None,
) -> DeploymentReport:
    """Enforce Gate 0 (AST) -> Gate 1 (MuJoCo + unified safety floor) -> Gate 2a (Shadow rehearsal)
    -> Gate 2b (Optional Real FCI) using process-isolated RPC execution & continuous telemetry.
    """
    is_real = (not shadow) and (not no_robot)
    exec_mode = "real" if is_real else "shadow"

    scene, params = deepcopy(scene), deepcopy(params or {})
    spec = deepcopy(task_spec) if task_spec else infer_task_spec(skill_name, params)
    if task_spec is None:
        spec.lift_threshold_m = lift_threshold_m
    if spec.task_type == "push" and spec.push_direction_xy is None:
        spec.push_direction_xy = tuple(params.get("direction_xy", (-1.0, 0.0)))
    cell_dict = None

    # Gate 0: Static AST safety check
    violations = validate_skill_code(code)
    if violations:
        return DeploymentReport(
            ok=False,
            gate_failed="ast_sandbox",
            episode_dir=None,
            mujoco_eval=None,
            outcome=SkillOutcome(ok=False, fail_code="sandbox_violation", message="; ".join(violations)),
            execution_mode=exec_mode,
        )

    # Preflight cell validation BEFORE running MuJoCo or touching hardware in real mode
    if is_real:
        from franka_rsi.adapters.ultra_lavira_env import _ensure_ultra_on_path

        _ensure_ultra_on_path()
        from ultra_lavira.franka import robot_spec as RS

        try:
            cell_dict = RS.load_cell(str(cell_path))
            validate_real_cell_config(cell_path, cell_dict)
            if not np.isclose(scene.table_height_m, cell_dict["table_z_in_base"], atol=1e-6, rtol=0):
                raise ValueError("Scene table height conflicts with workstation")
            if (
                scene.frame != "panda_link0"
                or scene.robot_type != "franka_panda"
                or len(scene.joint_positions) != 7
                or not np.isfinite(scene.joint_positions).all()
                or not 0 <= scene.gripper_width_m <= 0.08
                or any(
                    type(v) not in (int, float)
                    for v in (*scene.joint_positions, scene.gripper_width_m, scene.table_height_m)
                )
                or scene.robot_state_source != "fci"
            ):
                raise ValueError("Missing, assumed or invalid initial robot state")
        except Exception as exc:  # noqa: BLE001
            return DeploymentReport(
                ok=False,
                gate_failed="cell_preflight",
                episode_dir=None,
                mujoco_eval=None,
                outcome=SkillOutcome(ok=False, fail_code="invalid_real_cell", message=str(exc)),
                execution_mode=exec_mode,
            )

    # Gate 1: MuJoCo physics + perturbation verification (using unified 28 mm SafetyLayer clearance)
    mj_eval = evaluate_skill_code(
        code,
        scene,
        target_id,
        params or {},
        task_spec=spec,
        safety_cell=cell_dict,
        n_perturbations=n_sim_perturbations,
        lift_threshold_m=lift_threshold_m,
    )
    if not mj_eval.ok:
        return DeploymentReport(
            ok=False,
            gate_failed="mujoco_gate",
            episode_dir=None,
            mujoco_eval=mj_eval,
            outcome=SkillOutcome(
                ok=False,
                fail_code="mujoco_gate_failed",
                message="; ".join(mj_eval.failure_modes),
            ),
            execution_mode=exec_mode,
        )

    q_init = np.asarray(scene.joint_positions, float) if len(scene.joint_positions) == 7 else None

    # Gate 2a: Mandatory Shadow rehearsal before Real hardware execution
    if is_real:
        shadow_adapter = UltraLaViRAEnvAdapter(
            expected_cell=cell_dict,
            cell_path=cell_path,
            shadow=True,
            no_robot=True,
            **({} if q_init is None else {"q_init": q_init}),
        )
        try:
            shadow_adapter.record_telemetry_snapshot("start")
            sh_out = execute_skill_isolated_rpc(
                code, shadow_adapter, scene, target_id, params, timeout_s=timeout_s, cancel_event=cancel_event
            )
            sh_rej = int(shadow_adapter.safety.n_reject)
            shadow_hand = [
                [event["requested_width_m"], event["requested_force_n"]]
                for event in shadow_adapter.telemetry["gripper_events"]
            ]
            if (
                not _shadow_passed(shadow_adapter, sh_out, spec, scene, target_id)
                or not mj_eval.trials
                or not mj_eval.trials[0].ok
                or shadow_hand != mj_eval.trials[0].hand_commands
            ):
                shadow_adapter.stop()
                return DeploymentReport(
                    ok=False,
                    gate_failed="shadow_rehearsal_gate",
                    episode_dir=None,
                    mujoco_eval=mj_eval,
                    outcome=sh_out,
                    safety_rejects=sh_rej,
                    execution_mode=exec_mode,
                )
        except BaseException:
            shadow_adapter.stop()
            raise
        finally:
            shadow_adapter.close()

    if cancel_event is not None and cancel_event.is_set():
        return DeploymentReport(
            False, "cancelled", None, mj_eval, SkillOutcome(False, "cancelled"), execution_mode=exec_mode
        )

    # Gate 2b: Shadow / Real Franka execution via UltraLaViRAEnvAdapter + isolated RPC worker
    adapter = UltraLaViRAEnvAdapter(
        expected_cell=cell_dict,
        scene_table_height_m=scene.table_height_m,
        expected_width_m=scene.gripper_width_m,
        cell_path=cell_path,
        shadow=shadow,
        no_robot=no_robot,
        **({} if q_init is None else {"q_init": q_init}),
    )
    event_log: list[str] = []
    out: SkillOutcome = SkillOutcome(ok=False, fail_code="aborted", message="Execution did not finish")
    crashed = False

    try:
        adapter.record_telemetry_snapshot("start")
        out = execute_skill_isolated_rpc(
            code,
            adapter,
            scene,
            target_id,
            params or {},
            timeout_s=timeout_s,
            cancel_event=cancel_event,
        )
        crashed = out.fail_code in RPC_FAILURES or _driver_fault(adapter)
        if is_real and out.ok and not adapter.cmd_stream:
            crashed = True
            out = SkillOutcome(False, "no_commands", "No confirmed commands")
        if crashed or adapter.estop_latched or adapter.safety.n_reject:
            adapter.stop()
        elif is_real:
            adapter.finish_stream()
        adapter.record_telemetry_snapshot("end")
    except BaseException as exc:
        crashed = True
        event_log.append(f"exception:{type(exc).__name__}:{exc}")
        out = SkillOutcome(ok=False, fail_code="runtime_exception", message=f"{type(exc).__name__}: {exc}")
        adapter.stop()
        raise
    finally:
        try:
            n_rej = int(adapter.safety.n_reject)
            if n_rej > 0:
                event_log.append(f"safety_rejects:{n_rej}")
            if adapter.estop_latched:
                event_log.append("estop_latched")

            event_log.extend(adapter.shutdown_faults)
            safety_ok = (
                (n_rej == 0) and (not adapter.estop_latched) and (not crashed) and not _driver_fault(adapter)
            )
            ep_dir = save_episode(
                episode_out_dir,
                scene=scene,
                skill_name=skill_name,
                skill_version=skill_version,
                target_id=target_id,
                cmd_stream=adapter.cmd_stream,
                joint_states=adapter.telemetry["joint_states"],
                tcp_poses=adapter.telemetry["tcp_poses"],
                gripper_states=adapter.telemetry["gripper_states"],
                external_torques=adapter.telemetry["external_torques"],
                action_log=adapter.telemetry["action_log"],
                event_log=event_log,
                outcome=out,
                execution_mode=exec_mode,
                safety_ok=safety_ok,
                gripper_events=adapter.telemetry["gripper_events"],
                extra_meta={
                    "task_type": spec.task_type,
                    "driver_fault": _driver_fault(adapter),
                    "shutdown_confirmed": adapter.shutdown_confirmed if is_real else None,
                    "shutdown_faults": adapter.shutdown_faults,
                    "shadow": shadow,
                    "no_robot": no_robot,
                    "execution_mode": exec_mode,
                    "cell_path": str(cell_path),
                    "safety_rejects": n_rej,
                },
            )
            gate_ok = safety_ok and (out.ok if is_real else _shadow_passed(adapter, out, spec, scene, target_id))
        except BaseException:
            if not crashed:
                adapter.stop()
            raise
        finally:
            adapter.close()

    return DeploymentReport(
        ok=gate_ok,
        gate_failed=None if gate_ok else ("safety_gate" if not safety_ok else "execution_failed"),
        episode_dir=ep_dir,
        mujoco_eval=mj_eval,
        outcome=out,
        safety_rejects=n_rej,
        execution_mode=exec_mode,
    )
