"""P3 & P4 End-to-End Verification:
- P3: Dual-gate deployment (MuJoCo + Shadow 0-reject) + standardized Episode directory recording.
- P4: Deterministic command-stream replay in MuJoCo, Discrepancy Matrix (`model_error` vs `policy_error`),
      automatic MuJoCo physical parameter sweep calibration, closed-loop RSI evolution, and
      Anti-Regression Gating (`accept_update` vs `branch_new_skill` vs `reject`).
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from franka_rsi.agent.evolution_loop import SelfEvolutionEngine
from franka_rsi.agent.llm_client import MockLLMBackend
from franka_rsi.core.types import ObjectNode, SceneGraph, SkillOutcome
from franka_rsi.evolution.discrepancy_gate import diagnose_and_calibrate_episode
from franka_rsi.evolution.episode_manager import deploy_with_dual_gate, save_episode
from franka_rsi.evolution.regression_gate import RegressionCase, evaluate_regression_gate
from franka_rsi.evolution.version_manager import DEFAULT_SKILL_LIB_DIR, SkillRegistry
from franka_rsi.sim.replay import load_cmd_stream_csv, replay_episode_in_mujoco


def _block_scene(scene_id: str = "block_scene", y: float = 0.0) -> SceneGraph:
    return SceneGraph(
        scene_id=scene_id,
        table_height_m=0.0,
        objects=[
            ObjectNode(
                id="block_01",
                type="block",
                pose_wxyz=[0.46, y, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
            )
        ],
    )


def test_p3_dual_gate_deployment_and_deterministic_replay(tmp_path: Path):
    registry = SkillRegistry(
        shutil.copytree(DEFAULT_SKILL_LIB_DIR, tmp_path / "skill_library", ignore=shutil.ignore_patterns("*.db*"))
    )
    sk = registry.get_skill("grasp_top")
    assert sk is not None
    sg = _block_scene("p3_deploy")

    ep_out = tmp_path / "episodes" / "episode_0001"
    rep = deploy_with_dual_gate(
        sk.read_code(),
        sg,
        "block_01",
        ep_out,
        skill_name=sk.skill_name,
        skill_version=sk.version,
        shadow=True,
        no_robot=True,
        n_sim_perturbations=1,
    )
    assert rep.ok, f"Dual-gate deployment failed at {rep.gate_failed}: {rep.outcome}"
    assert rep.safety_rejects == 0
    assert rep.episode_dir is not None

    # Verify standardized Episode directory layout
    for rel in (
        "scene_graph.json",
        "result.json",
        "robot/cmd_stream.csv",
        "robot/joint_states.csv",
        "robot/tcp_pose.csv",
        "robot/gripper_state.csv",
        "robot/external_torque.csv",
        "execution/action_log.json",
        "execution/event_log.json",
    ):
        assert (ep_out / rel).is_file(), f"Missing episode artifact: {rel}"

    cmds = load_cmd_stream_csv(ep_out / "robot" / "cmd_stream.csv")
    assert len(cmds) > 20

    # Deterministic MuJoCo replay of the recorded Shadow command stream must physically lift the block!
    replay = replay_episode_in_mujoco(ep_out)
    assert replay.sim_ok, f"Expected MuJoCo replay to lift block, got {replay}"
    assert replay.final_lift_m > 0.05


def test_p4_model_error_calibration_and_closed_loop_rsi_evolution(tmp_path: Path, recorded_fixture):
    """V1 Core Acceptance Test:
    1. Real execution of `grasp_top` fails due to an unmodeled slippery/heavy block (`real_ok=False`).
    2. Nominal MuJoCo replay succeeds (`sim_ok=True`) -> Discrepancy Matrix diagnoses `model_error`.
    3. Structured MuJoCo parameter sweep automatically discovers low-friction/heavier physics that
       reproduces the slip failure (`calibrated_replay.sim_ok == False`).
    4. SelfEvolutionEngine evolves a high-force grasp against the calibrated simulator and lifts it!
    """
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    registry = SkillRegistry(lib_copy)
    sk_top = registry.get_skill("grasp_top")
    assert sk_top is not None
    sg = _block_scene("p4_slippery_real")

    # Record a real-like command stream via P3 shadow deploy, then mark the real outcome as Failed (slip)
    ep_tmp = tmp_path / "ep_seed"
    dep = deploy_with_dual_gate(
        sk_top.read_code(),
        sg,
        "block_01",
        ep_tmp,
        skill_name="grasp_top",
        skill_version="1.0",
        shadow=True,
        no_robot=True,
        n_sim_perturbations=0,
    )
    assert dep.ok

    ep_fail = tmp_path / "episode_real_fail"
    save_episode(
        ep_fail,
        scene=sg,
        skill_name="grasp_top",
        skill_version="1.0",
        target_id="block_01",
        **recorded_fixture(ep_tmp),
        external_torques=[],
        action_log=[],
        event_log=["real_grasp_slip"],
        outcome=SkillOutcome(
            ok=False, fail_code="grasp_slip", message="Object slipped out of fingers on real Franka"
        ),
        real_object_pos_after={"block_01": [0.46, 0.0, 0.040]},
        execution_mode="real",
        extra_meta={"shadow": False, "no_robot": False, "execution_mode": "real"},
    )

    # Step 1: Replay & Discrepancy Diagnosis -> must detect model_error and calibrate physics
    diag = diagnose_and_calibrate_episode(
        ep_fail,
        friction_grid=(0.25, 0.12, 0.06),
        mass_grid=(0.45, 0.80),
        grip_force_grid=(30.0, 15.0),
    )
    assert diag.diagnosis == "model_error", f"Expected model_error, got {diag}"
    assert diag.nominal_replay.sim_ok is True
    assert diag.calibrated_replay is not None and diag.calibrated_replay.sim_ok is False
    assert diag.calibrated_scene is not None
    assert diag.sweep_trials >= 1

    # Step 2: Evolve a stronger high-force deeper grasp against the calibrated slippery scene
    high_force_code = """from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next((o for o in scene.objects if o.id == target_id), None)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target missing")
    cx, cy, _ = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    top_z = float(scene.table_height_m) + dz
    p_pre = top_down_tcp_pose([cx, cy, top_z + 0.09], 0.0)
    p_grasp = top_down_tcp_pose([cx, cy, max(0.028, top_z - 0.040)], 0.0)
    p_lift = top_down_tcp_pose([cx, cy, top_z + 0.11], 0.0)

    robot.set_gripper(min(0.08, min(dx, dy) + 0.03))
    if not robot.move_tcp(p_pre, mode="line", speed_scale=0.8).ok:
        return SkillOutcome(ok=False, fail_code="ik_fail", message="pre failed")
    if not robot.move_tcp(p_grasp, mode="line", speed_scale=0.45).ok:
        return SkillOutcome(ok=False, fail_code="ik_fail", message="descend failed")
    # Apply maximum safe gripping force + slower lift to overcome low friction / heavy mass
    robot.set_gripper(0.0, force_n=70.0)
    if not robot.move_tcp(p_lift, mode="line", speed_scale=0.35).ok:
        return SkillOutcome(ok=False, fail_code="stall", message="lift failed")
    st = robot.get_state()
    ok = st.gripper_width_m > 0.004
    return SkillOutcome(ok=ok, fail_code=None if ok else "grasp_slip", message="High-force firm grasp succeeded")
"""

    llm = MockLLMBackend(
        lambda _s, _u: json.dumps(
            {
                "candidates": [
                    {
                        "skill_name": "grasp_top_firm",
                        "category": "primitive",
                        "hypothesis": "increase_clamping_force_and_bite_depth_for_slippery_heavy_object",
                        "description": "High-force deeper top-down grasp with slow lift for heavy or low-friction objects",
                        "preconditions": {"max_min_width_m": 0.068, "hollow": False},
                        "code": high_force_code,
                    }
                ]
            }
        )
    )
    # Use the calibrated scene directly from Discrepancy Diagnosis (no manual override!)
    # where standard 30N grasp_top slips and fails, while evolved 70N firm grasp succeeds!
    cal_sg = diag.calibrated_scene
    engine = SelfEvolutionEngine(registry, llm, max_rounds=2, n_branches=1, n_perturbations=1)
    evo = engine.run("Recover from slip on heavy slippery block_01", cal_sg, "block_01")
    assert evo.ok and evo.evolved, (
        f"Expected RSI evolution to solve slippery heavy block: {[c.eval_report.summary_dict() for c in evo.archive]}"
    )
    assert evo.selected_skill_name == "grasp_top_firm"


def test_p4_regression_gate_accept_update_vs_branch_vs_reject(tmp_path: Path):
    registry = SkillRegistry(
        shutil.copytree(DEFAULT_SKILL_LIB_DIR, tmp_path / "skill_library", ignore=shutil.ignore_patterns("*.db*"))
    )
    sk_top = registry.get_skill("grasp_top")
    assert sk_top is not None

    case_cur = RegressionCase("block_center", _block_scene("reg_center", y=0.0), "block_01")
    case_hist = RegressionCase("block_side", _block_scene("reg_side", y=0.10), "block_01")

    # 1) General skill passes current + historical -> accept_update
    d_accept = evaluate_regression_gate(sk_top.read_code(), case_cur, [case_hist], n_perturbations=0)
    assert d_accept.decision == "accept_update"
    assert d_accept.regressed_cases == []

    # 2) Over-specialized skill that hardcodes y=0.0 passes current but regresses on y=0.10 -> branch_new_skill
    overfit_code = """from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    # Overfit to y=0.0: works on block_center, misses block_side at y=0.10!
    robot.set_gripper(0.08)
    robot.move_tcp(top_down_tcp_pose([0.46, 0.0, 0.18], 0.0), mode="line", speed_scale=0.8)
    robot.move_tcp(top_down_tcp_pose([0.46, 0.0, 0.055], 0.0), mode="line", speed_scale=0.5)
    robot.set_gripper(0.0, force_n=35.0)
    robot.move_tcp(top_down_tcp_pose([0.46, 0.0, 0.18], 0.0), mode="line", speed_scale=0.6)
    ok = robot.get_state().gripper_width_m > 0.004
    return SkillOutcome(ok=ok, fail_code=None if ok else "grasp_slip", message="done")
"""
    d_branch = evaluate_regression_gate(overfit_code, case_cur, [case_hist], n_perturbations=0)
    assert d_branch.decision == "branch_new_skill"
    assert d_branch.regressed_cases == ["block_side"]

    # 3) Unsafe code -> reject
    d_reject = evaluate_regression_gate(
        "import os\ndef execute(robot, scene, target_id, params): pass", case_cur, [case_hist], n_perturbations=0
    )
    assert d_reject.decision == "reject"
