"""P3 Episode telemetry recorder and dual-gate (MuJoCo + Shadow) deployment pipeline."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from franka_rsi.adapters.ultra_lavira_env import UltraLaViRAEnvAdapter
from franka_rsi.agent.sandbox import validate_skill_code
from franka_rsi.core.frames import T_to_pose_wxyz
from franka_rsi.core.robot_env import RobotAPI
from franka_rsi.core.types import SceneGraph, SkillOutcome
from franka_rsi.sim.evaluator import EvalReport, evaluate_skill_code


@dataclass
class DeploymentReport:
    ok: bool
    gate_failed: str | None
    episode_dir: Path | None
    mujoco_eval: EvalReport | None
    outcome: SkillOutcome | None
    safety_rejects: int = 0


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
) -> Path:
    """Persist a standardized P3/P4 episode directory ready for deterministic MuJoCo replay."""
    ep_dir = Path(out_dir).resolve()
    obs_dir = ep_dir / "observation"
    robot_dir = ep_dir / "robot"
    exec_dir = ep_dir / "execution"
    for d in (ep_dir, obs_dir, robot_dir, exec_dir):
        d.mkdir(parents=True, exist_ok=True)

    (ep_dir / "scene_graph.json").write_text(scene.to_json(indent=2), encoding="utf-8")

    # 1. cmd_stream.csv (exact control command stream used by P4 replay)
    with (robot_dir / "cmd_stream.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "gripper_width_m"])
        for row in cmd_stream:
            q = row["q_cmd"]
            w.writerow([row["t"], *q, row["gripper_width_m"]])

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

    # 5. external_torque.csv
    with (robot_dir / "external_torque.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "tau1", "tau2", "tau3", "tau4", "tau5", "tau6", "tau7"])
        for row in external_torques:
            w.writerow([row["t"], *row["tau_ext"]])

    (exec_dir / "action_log.json").write_text(json.dumps(action_log, indent=2, ensure_ascii=False), encoding="utf-8")
    (exec_dir / "event_log.json").write_text(json.dumps(event_log, indent=2, ensure_ascii=False), encoding="utf-8")

    result = {
        "skill_name": skill_name,
        "skill_version": skill_version,
        "target_id": target_id,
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
    n_sim_perturbations: int = 1,
    lift_threshold_m: float = 0.05,
) -> DeploymentReport:
    """Enforce Gate 1 (AST + MuJoCo perturbation) -> Gate 2 (Shadow 0-reject) -> Real/Shadow execute & record."""
    # Gate 0: Static AST safety check
    violations = validate_skill_code(code)
    if violations:
        return DeploymentReport(
            ok=False,
            gate_failed="ast_sandbox",
            episode_dir=None,
            mujoco_eval=None,
            outcome=SkillOutcome(ok=False, fail_code="sandbox_violation", message="; ".join(violations)),
        )

    # Gate 1: MuJoCo physics + perturbation verification
    mj_eval = evaluate_skill_code(
        code,
        scene,
        target_id,
        params or {},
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
        )

    # Gate 2: Shadow / Real Franka execution via UltraLaViRAEnvAdapter + SafetyLayer
    q_init = np.asarray(scene.joint_positions, float) if len(scene.joint_positions) == 7 else None
    adapter = UltraLaViRAEnvAdapter(
        shadow=shadow,
        no_robot=no_robot,
        **({} if q_init is None else {"q_init": q_init}),
    )
    joint_states: list[dict[str, Any]] = []
    tcp_poses: list[dict[str, Any]] = []
    gripper_states: list[dict[str, Any]] = []
    ext_torques: list[dict[str, Any]] = []
    action_log: list[dict[str, Any]] = []
    event_log: list[str] = []

    def _snapshot(tag: str) -> None:
        st = adapter.get_state()
        joint_states.append({"t": round(st.timestamp, 5), "q": [round(float(v), 6) for v in st.q]})
        tcp_poses.append({"t": round(st.timestamp, 5), "pose_wxyz": [round(float(v), 6) for v in T_to_pose_wxyz(st.tcp_pose_base)]})
        gripper_states.append({"t": round(st.timestamp, 5), "width_m": round(st.gripper_width_m, 5), "is_grasped": st.gripper_is_grasped})
        tau = np.zeros(7) if st.tau_ext is None else st.tau_ext
        ext_torques.append({"t": round(st.timestamp, 5), "tau_ext": [round(float(v), 4) for v in tau]})
        action_log.append({"t": round(st.timestamp, 5), "tag": tag})

    try:
        ns: dict[str, Any] = {}
        exec(compile(code, f"<{skill_name}>", "exec"), ns, ns)  # noqa: S102
        _snapshot("start")
        out: SkillOutcome = ns["execute"](RobotAPI(adapter), scene, target_id, dict(params or {}))
        _snapshot("end")

        n_rej = int(adapter.safety.n_reject)
        if n_rej > 0:
            event_log.append(f"safety_rejects:{n_rej}")

        # In offline shadow mode FakeGripper has no physical object resistance, so accept if motions & safety passed
        gate_ok = (n_rej == 0) and (out.ok or (shadow and out.fail_code == "grasp_slip"))
        ep_dir = save_episode(
            episode_out_dir,
            scene=scene,
            skill_name=skill_name,
            skill_version=skill_version,
            target_id=target_id,
            cmd_stream=adapter.cmd_stream,
            joint_states=joint_states,
            tcp_poses=tcp_poses,
            gripper_states=gripper_states,
            external_torques=ext_torques,
            action_log=action_log,
            event_log=event_log,
            outcome=out,
            extra_meta={"shadow": shadow, "no_robot": no_robot, "safety_rejects": n_rej},
        )
        return DeploymentReport(
            ok=gate_ok,
            gate_failed=None if gate_ok else ("safety_gate" if n_rej > 0 else "execution_failed"),
            episode_dir=ep_dir,
            mujoco_eval=mj_eval,
            outcome=out,
            safety_rejects=n_rej,
        )
    finally:
        adapter.close()
