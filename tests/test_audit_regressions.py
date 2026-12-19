"""Original 18 audit regressions and follow-up acceptance/fault-injection tests.

Covers every P0, P1, and P2 critical finding verified across Stages 1-3:
  1.  test_motion_without_feedback_must_fail (P0-02)
  2.  test_driver_dropped_command_not_logged_as_sent (P0-02)
  3.  test_estop_during_evolution_is_latched (P0-06)
  4.  test_estop_during_joint_interpolation (P0-03)
  5.  test_real_requires_validated_cell (P0-07)
  6.  test_gripper_force_contract (P0-04)
  7.  test_nonzero_table_height_roundtrip (P1-01)
  8.  test_disconnected_camera_frame_rejected (P1-02)
  9.  test_box_not_misclassified_as_cylinder (P1-03)
  10. test_gripper_empty_close_physical_limits (P1-06)
  11. test_push_success_without_lift (P1-07)
  12. test_empty_gripper_place_rejected (P1-07)
  13. test_shadow_episode_not_used_for_calibration (P1-11)
  14. test_empty_replay_is_invalid (P1-10 / P1-11)
  15. test_unresolved_model_error_blocks_promotion (P1-12)
  16. test_regression_gate_required_before_registration (P1-13)
  17. test_scene_generation_change_cancels_worker (P1-14)
  18. test_registry_restart_preserves_active_version (P2-02)
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from franka_rsi.adapters.perception_adapter import DEFAULT_CELL_PATH, perceive_to_scene_graph
from franka_rsi.adapters.realsense_camera import RealSenseD435Manager, load_extrinsic_matrix
from franka_rsi.adapters.ultra_lavira_env import UltraLaViRAEnvAdapter
from franka_rsi.agent.evolution_loop import SelfEvolutionEngine
from franka_rsi.agent.llm_client import MockLLMBackend
from franka_rsi.agent.sandbox import execute_skill_isolated_rpc
from franka_rsi.core.frames import Q_READY
from franka_rsi.core.types import ObjectNode, SceneGraph, SkillOutcome
from franka_rsi.evolution.discrepancy_gate import diagnose_and_calibrate_episode
from franka_rsi.evolution.episode_manager import deploy_with_dual_gate, save_episode
from franka_rsi.evolution.regression_gate import RegressionCase
from franka_rsi.evolution.version_manager import DEFAULT_SKILL_LIB_DIR, SkillRegistry
from franka_rsi.real2sim.scene_builder import build_mujoco_scene
from franka_rsi.sim.evaluator import TaskSpec, evaluate_skill_code
from franka_rsi.sim.mujoco_env import MuJoCoEnv
from franka_rsi.sim.replay import replay_episode_in_mujoco
from franka_rsi.web.controller import FrankaStudioController, _offline_demo_llm

REPO_ROOT = Path(__file__).resolve().parents[1]
ULTRA_ROOT = REPO_ROOT / "third_party" / "ultra-lavira-code"
if str(ULTRA_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRA_ROOT))


def _simple_block_scene(scene_id: str = "audit_block", *, y: float = 0.0) -> SceneGraph:
    return SceneGraph(
        scene_id=scene_id,
        table_height_m=0.0,
        joint_positions=Q_READY.tolist(),
        gripper_width_m=0.08,
        objects=[
            ObjectNode(
                id="block_01",
                type="orange_block",
                pose_wxyz=[0.46, y, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
            )
        ],
    )


# ---------------- P0 Regression Tests (1-6) ----------------


def test_motion_without_feedback_must_fail():
    """P0-02: If arm driver ignores commands and joint feedback does not move, move_joints MUST fail."""
    adapter = UltraLaViRAEnvAdapter(shadow=True, no_robot=True, settle_timeout_s=0.02)
    try:
        # Replace send_q with a no-op stub that never updates joint feedback
        adapter._arm_hw.send_q = lambda _q: True
        q_target = Q_READY.copy()
        q_target[0] += 0.30
        res = adapter.move_joints(q_target, speed_scale=0.6)
        assert not res.ok, f"Expected tracking_error when robot does not move, got {res}"
        assert res.reason == "tracking_error"
        assert res.final_tcp_err_m > 0.05
    finally:
        adapter.close()


def test_driver_dropped_command_not_logged_as_sent():
    """P0-02: Commands rejected/dropped/throttled by the driver MUST NOT be recorded in cmd_stream."""
    adapter = UltraLaViRAEnvAdapter(shadow=True, no_robot=True)
    try:
        # Case 1: Driver returns False (dropped command)
        adapter._arm_hw.send_q = lambda _q: False
        q_target = Q_READY.copy()
        q_target[0] += 0.10
        res = adapter.move_joints(q_target, speed_scale=0.5)
        assert not res.ok
        assert res.reason == "driver_dropped"
        assert len(adapter.cmd_stream) == 0, f"Dropped command was logged: {adapter.cmd_stream}"

        # Case 2: Driver throttles send_q (leaves _last_send unchanged)
        adapter._arm_hw._last_send = (time.time(), Q_READY.copy())
        adapter._arm_hw.send_q = lambda _q: None
        res2 = adapter.move_joints(q_target, speed_scale=0.5)
        assert not res2.ok
        assert res2.reason == "driver_dropped"
        assert len(adapter.cmd_stream) == 0
    finally:
        adapter.close()


def test_estop_during_evolution_is_latched(tmp_path: Path):
    """P0-06: Triggering Web E-STOP during evolution MUST stay latched and execute 0 post-ESTOP commands."""
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    ctrl = FrankaStudioController(
        skill_lib_dir=lib_copy,
        initial_preset="wall_blocked",
        auto_connect_realsense=False,
        capture_root=tmp_path / "caps",
    )
    try:
        entered_llm = threading.Event()
        release_llm = threading.Event()

        ctrl.registry.register_evolved_skill = Mock(wraps=ctrl.registry.register_evolved_skill)
        ctrl._execute_code_live_in_studio = Mock(wraps=ctrl._execute_code_live_in_studio)

        def _slow_llm(_sys: str, _usr: str) -> str:
            entered_llm.set()
            release_llm.wait(timeout=5.0)
            return _offline_demo_llm().complete("test", "side_wall").text

        ctrl._make_llm_backend = lambda *_a, **_kw: MockLLMBackend(_slow_llm)  # type: ignore[method-assign]

        # Clear any pre-existing cmd_stream count
        assert ctrl.env is not None
        ctrl.env.cmd_stream.clear()

        sub = ctrl.submit_command("抓起靠墙的橙色方块", backend="mock")
        assert sub["ok"] is True
        assert entered_llm.wait(timeout=15.0), "Worker did not reach evolution LLM phase"

        # Trigger E-STOP while evolution is active
        ctrl.estop()
        release_llm.set()

        deadline = time.time() + 10.0
        while time.time() < deadline and ctrl._busy:
            time.sleep(0.05)
        assert not ctrl._busy
        ctrl.registry.register_evolved_skill.assert_not_called()
        ctrl._execute_code_live_in_studio.assert_not_called()

        assert ctrl._estop_latched is True
        assert ctrl.status_phase == "estop"
        assert ctrl.env.estop_latched is True
        assert len(ctrl.env.cmd_stream) == 0, f"Post-ESTOP commands executed: {len(ctrl.env.cmd_stream)}"
        # Submitting another command while latched must be rejected
        rej = ctrl.submit_command("抓起橙色方块", backend="mock")
        assert rej["ok"] is False
    finally:
        ctrl.close()


def test_estop_during_joint_interpolation():
    """P0-03: Triggering stop() mid-interpolation MUST abort move_joints immediately."""
    adapter = UltraLaViRAEnvAdapter(shadow=True, no_robot=True)
    try:
        orig_send = adapter._arm_hw.send_q
        calls = {"n": 0}

        def _send_and_estop(q):
            calls["n"] += 1
            orig_send(q)
            if calls["n"] == 2:
                adapter.stop()

        adapter._arm_hw.send_q = _send_and_estop
        q_target = Q_READY.copy()
        q_target[0] += 0.45  # requires > 10 interpolation steps
        res = adapter.move_joints(q_target, speed_scale=0.5)
        assert not res.ok
        assert res.reason == "estop"
        assert calls["n"] == 2, f"Expected immediate halt after tick 2, got {calls['n']} ticks"
    finally:
        adapter.close()


def test_real_requires_validated_cell(tmp_path: Path):
    """P0-07: Real-robot deployment MUST reject default/example cell configs and placeholder IPs."""
    sg = _simple_block_scene()
    sk_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "grasp_top" / "policy.py").read_text(encoding="utf-8")

    # 1) Default example cell via deploy_with_dual_gate(shadow=False, no_robot=False)
    rep = deploy_with_dual_gate(
        sk_code,
        sg,
        "block_01",
        tmp_path / "ep_real_bad",
        shadow=False,
        no_robot=False,
        n_sim_perturbations=0,
    )
    assert not rep.ok
    assert rep.gate_failed == "cell_preflight"
    assert rep.outcome is not None and rep.outcome.fail_code == "invalid_real_cell"

    # 2) Direct UltraLaViRAEnvAdapter with placeholder IP in a custom-named file
    bad_cell = json.loads(DEFAULT_CELL_PATH.read_text(encoding="utf-8"))
    custom_path = tmp_path / "franka_cell_prod.json"
    custom_path.write_text(json.dumps(bad_cell), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid or placeholder Franka FCI IP"):
        UltraLaViRAEnvAdapter(cell_path=custom_path, shadow=False, no_robot=False)


def test_gripper_force_contract():
    """P0-04: Requested force_n MUST propagate to force-capable actuators and reject out-of-range forces."""
    adapter = UltraLaViRAEnvAdapter(shadow=True, no_robot=True)
    try:
        recorded: list[tuple[float, float]] = []

        adapter._grip_hw = _hand(recorded)

        # Valid force requests propagate accurately
        assert adapter.set_gripper(0.0, force_n=18.5) is True
        assert adapter.set_gripper(0.0, force_n=65.0) is True
        assert recorded == [(0.0, 18.5), (0.0, 65.0)]
        assert len(adapter.cmd_stream) == 2
        assert adapter.cmd_stream[-1]["event"] == "gripper"
        assert adapter.cmd_stream[-1]["gripper_force_n"] == 65.0

        # Out-of-range / NaN forces must fail explicitly
        assert adapter.set_gripper(0.0, force_n=150.0) is False
        assert adapter.set_gripper(0.0, force_n=-5.0) is False
        assert adapter.set_gripper(0.0, force_n=float("nan")) is False
    finally:
        adapter.close()


# ---------------- P1 Regression Tests (7-17) ----------------


def test_nonzero_table_height_roundtrip(tmp_path):
    """P1-01: Non-zero table_z_in_base (e.g. +30 mm) MUST keep reconstructed object bottoms flush on tabletop."""
    from ultra_lavira.franka import robot_spec as RS
    from tests.test_offline import _synth_tabletop_rgbd

    tz = 0.030  # 30 mm elevated tabletop
    cell = dict(RS.load_cell(str(DEFAULT_CELL_PATH)))
    cell["table_z_in_base"] = tz
    rgb, depth, K, T_w_usd = _synth_tabletop_rgbd(
        cell,
        [
            ((0.437, -0.023, tz), (0.483, 0.023, tz + 0.085), (240, 125, 30)),
        ],
    )
    obs = {
        "vision": {"cam_head": {"color": rgb, "depth": depth, "intrinsic_matrix": K, "extrinsic_matrix": T_w_usd}},
        "state": {
            "right_arm_joint_state": Q_READY.copy(),
            "left_arm_joint_state": Q_READY.copy(),
            "right_ee_joint_state": np.array([1.0]),
        },
    }
    sg, _raw = perceive_to_scene_graph(obs, scene_id="nonzero_tz", table_z_in_base=tz)
    assert abs(sg.table_height_m - tz) < 1e-4
    assert abs(sg.table_pose_wxyz[2] - tz) < 1e-4
    assert len(sg.objects) == 1
    obj = sg.objects[0]
    bottom_z = obj.pose_wxyz[2] - 0.5 * obj.dimensions[2]
    assert abs(bottom_z - tz) < 0.002, f"Object bottom {bottom_z:.4f} m drifted from table_z={tz:.4f} m"
    assert abs(obj.dimensions[2] - 0.085) < 0.008
    from franka_rsi.adapters.perception_adapter import scene_graph_from_npz

    np.savez(
        tmp_path / "frame.npz",
        cam_head__color=rgb,
        cam_head__depth=depth,
        cam_head__intrinsic_matrix=K,
        cam_head__extrinsic_matrix=T_w_usd,
        table_z_in_base=[tz],
        robot_state_source=["sim_assumption"],
    )
    rebuilt, _ = scene_graph_from_npz(tmp_path / "frame.npz")
    assert rebuilt.robot_state_source == "sim_assumption"
    sim = MuJoCoEnv(xml_path=build_mujoco_scene(rebuilt, tmp_path / "sim").world_xml, table_z_in_base=tz)
    try:
        sim.step_sim(100)
        block = rebuilt.objects[0]
        assert abs(sim.get_object_pos(block.id)[2] - 0.5 * block.dimensions[2] - tz) < 0.002
    finally:
        sim.close()


def test_disconnected_camera_frame_rejected(tmp_path, monkeypatch):
    """P1-02: After disconnect(), stale historical frames MUST be cleared/rejected, and template extrinsics flagged."""
    mgr = RealSenseD435Manager()
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    depth = np.full((120, 160), 0.8, dtype=np.float32)
    K = np.array([[300.0, 0.0, 80.0], [0.0, 300.0, 60.0], [0.0, 0.0, 1.0]])

    mgr.inject_frame(rgb, depth, K, serial="TEST-001")
    obs, _fr = mgr.build_perception_obs()
    assert obs["vision"]["cam_head"]["color"].shape == (120, 160, 3)

    mgr.disconnect()
    assert mgr.connected is False
    assert mgr.get_latest_frame() is None
    with pytest.raises(RuntimeError):
        mgr.build_perception_obs()

    # Explicitly passing the example template path MUST still report is_template=True
    tpl_path = REPO_ROOT / "third_party" / "ultra-lavira-code" / "config" / "T_base_cam.example.txt"
    _mat, _rp, is_tpl = load_extrinsic_matrix(tpl_path)
    assert is_tpl is True
    with pytest.raises(FileNotFoundError):
        load_extrinsic_matrix(tmp_path / "absent.txt")
    mgr.inject_frame(rgb, depth, K)
    mgr._latest_frame.timestamp -= 10.0
    with pytest.raises(RuntimeError):
        mgr.build_perception_obs(max_frame_age_s=5.0)
    mgr._injected_mode = False
    mgr._stop_evt.clear()
    pipe = Mock()
    pipe.wait_for_frames.side_effect = RuntimeError("offline")
    mgr._pipe = pipe
    with monkeypatch.context() as patch:
        patch.setattr(time, "sleep", lambda *_: None)
        mgr._capture_loop(pipe, None, 1.0, K, "test", "D435")
    assert not mgr.connected and mgr.get_latest_frame() is None
    mgr.inject_frame(rgb, depth, K, serial="RECONNECTED")
    assert mgr.build_perception_obs()[1].serial == "RECONNECTED"


def test_box_not_misclassified_as_cylinder():
    """P1-03: Solid square tabletop blocks MUST be classified as `box` with accurate XY dimensions."""
    from ultra_lavira.franka import robot_spec as RS
    from tests.test_offline import _synth_tabletop_rgbd

    cell = RS.load_cell(str(DEFAULT_CELL_PATH))
    rgb, depth, K, T_w_usd = _synth_tabletop_rgbd(
        cell,
        [
            ((0.437, -0.023, 0.0), (0.483, 0.023, 0.085), (240, 125, 30)),
            ((0.519, 0.099, 0.0), (0.561, 0.141, 0.075), (40, 180, 95)),
        ],
    )
    obs = {
        "vision": {"cam_head": {"color": rgb, "depth": depth, "intrinsic_matrix": K, "extrinsic_matrix": T_w_usd}},
        "state": {
            "right_arm_joint_state": Q_READY.copy(),
            "left_arm_joint_state": Q_READY.copy(),
            "right_ee_joint_state": np.array([1.0]),
        },
    }
    sg, _raw = perceive_to_scene_graph(obs, scene_id="box_cls_check")
    assert len(sg.objects) == 2
    by_height = sorted(sg.objects, key=lambda o: o.dimensions[2], reverse=True)
    # Tall block: true 46 x 46 x 85 mm; Short block: true 42 x 42 x 75 mm (allow <= 5 mm erosion error)
    for obj, true_xy, true_h in ((by_height[0], 0.046, 0.085), (by_height[1], 0.042, 0.075)):
        assert obj.geometry == "box", f"Expected 'box', got {obj.geometry!r} (dims={obj.dimensions})"
        assert abs(obj.dimensions[0] - true_xy) <= 0.005, (
            f"X width error too large: {obj.dimensions[0]} vs {true_xy}"
        )
        assert abs(obj.dimensions[1] - true_xy) <= 0.005, (
            f"Y width error too large: {obj.dimensions[1]} vs {true_xy}"
        )
        assert abs(obj.dimensions[2] - true_h) <= 0.005, f"Height error too large: {obj.dimensions[2]} vs {true_h}"


def test_gripper_empty_close_physical_limits(tmp_path: Path):
    """P1-06: Empty MuJoCo gripper closing at 0/15/30/70 N MUST stay strictly within [0.0, 0.08] m."""
    built = build_mujoco_scene(_simple_block_scene(), tmp_path / "grip_lim")
    env = MuJoCoEnv(xml_path=built.world_xml)
    try:
        step = env._physics_step

        def inspect_each_step():
            step()
            fingers = env.data.qpos[env.finger_qpos_ids]
            assert np.all((0 <= fingers) & (fingers <= 0.04))

        env._physics_step = inspect_each_step
        for force_n in (0.0, 15.0, 30.0, 70.0):
            env.reset(Q_READY, gripper_width_m=0.08, clear_estop=True)
            assert env.set_gripper(0.0, force_n=force_n) is True
            w = env.get_state().gripper_width_m
            assert 0.0 <= w <= 0.08, f"Non-physical gripper width {w * 1000:.2f} mm at force={force_n} N"
    finally:
        env.close()


def test_push_success_without_lift():
    """P1-07: Planar push skill MUST pass TaskSpec(task_type='push') based on XY displacement without lifting."""
    sg = _simple_block_scene("push_eval")
    push_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "push" / "policy.py").read_text(encoding="utf-8")
    rep = evaluate_skill_code(
        push_code,
        sg,
        "block_01",
        {"direction_xy": [0.0, -1.0], "push_distance_m": 0.08},
        task_spec=TaskSpec(task_type="push", push_min_disp_m=0.04, push_direction_xy=(0.0, -1.0)),
        n_perturbations=0,
    )
    assert rep.ok, f"Expected push task to pass without lift, got {rep}"
    assert rep.trials[0].planar_disp_m >= 0.04
    assert rep.trials[0].physical_lift_m < 0.06
    for minimum, direction in [(0.04, (0.0, 1.0)), (0.5, (0.0, -1.0))]:
        wrong = evaluate_skill_code(
            push_code,
            sg,
            "block_01",
            {"direction_xy": [0.0, -1.0], "push_distance_m": 0.08},
            task_spec=TaskSpec("push", push_min_disp_m=minimum, push_direction_xy=direction),
            n_perturbations=0,
        )
        assert not wrong.ok and wrong.trials[0].fail_code == "insufficient_push"
    grasp = (DEFAULT_SKILL_LIB_DIR / "primitives/grasp_top/policy.py").read_text()
    lifted = evaluate_skill_code(
        grasp, sg, "block_01", task_spec=TaskSpec("push", push_min_disp_m=0.0), n_perturbations=0
    )
    assert not lifted.ok and lifted.trials[0].physical_lift_m > 0.06


def test_empty_gripper_place_rejected(tmp_path: Path):
    """P1-07: Calling `place` with an empty open gripper MUST return ok=False (`not_holding_object`)."""
    sg = _simple_block_scene("place_empty")
    built = build_mujoco_scene(sg, tmp_path / "place_empty")
    env = MuJoCoEnv(xml_path=built.world_xml)
    try:
        place_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "place" / "policy.py").read_text(encoding="utf-8")
        out = execute_skill_isolated_rpc(place_code, env, sg, "block_01", {"place_xy": [0.46, -0.18]})
        assert out.ok is False
        assert out.fail_code == "not_holding_object"
    finally:
        env.close()


def test_shadow_episode_not_used_for_calibration(tmp_path: Path):
    """P1-11: Shadow/no_robot dry-run episodes MUST be rejected from physical parameter calibration."""
    sg = _simple_block_scene("shadow_calib")
    grasp_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "grasp_top" / "policy.py").read_text(encoding="utf-8")
    ep_dir = tmp_path / "ep_shadow"
    dep = deploy_with_dual_gate(
        grasp_code, sg, "block_01", ep_dir, shadow=True, no_robot=True, n_sim_perturbations=0
    )
    assert dep.ok is True
    diag = diagnose_and_calibrate_episode(ep_dir)
    assert diag.diagnosis == "invalid_shadow_episode"
    assert diag.calibrated_scene is None
    assert diag.allow_evolution is False


def test_empty_replay_is_invalid(tmp_path: Path):
    """P1-10/P1-11: Empty cmd_stream replay MUST be marked invalid (NEVER classified as policy_error)."""
    sg = _simple_block_scene("empty_replay")
    ep_dir = tmp_path / "ep_empty"
    save_episode(
        ep_dir,
        scene=sg,
        skill_name="grasp_top",
        skill_version="1.0",
        target_id="block_01",
        cmd_stream=[],
        joint_states=[],
        tcp_poses=[],
        gripper_states=[],
        external_torques=[],
        action_log=[],
        event_log=[],
        outcome=SkillOutcome(ok=False, fail_code="grasp_slip", message="empty"),
        execution_mode="real",
        extra_meta={"shadow": False, "no_robot": False},
    )
    rep = replay_episode_in_mujoco(ep_dir)
    assert rep.replay_valid is False
    assert rep.fail_code == "invalid_empty_replay"

    diag = diagnose_and_calibrate_episode(ep_dir)
    assert diag.diagnosis == "invalid_episode"
    assert diag.allow_evolution is False


def test_unresolved_model_error_blocks_promotion(tmp_path: Path, recorded_fixture, monkeypatch):
    """P1-12: Unresolved model discrepancy MUST set calibrated_scene=None and allow_evolution=False."""
    sg = _simple_block_scene("unresolved_model")
    grasp_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "grasp_top" / "policy.py").read_text(encoding="utf-8")
    ep_seed = tmp_path / "ep_seed"
    dep = deploy_with_dual_gate(
        grasp_code, sg, "block_01", ep_seed, shadow=True, no_robot=True, n_sim_perturbations=0
    )
    assert dep.ok

    # Convert recorded command stream into a real-failure episode, then sweep only high-friction/light params
    # so simulation keeps lifting -> unresolved_model_error

    ep_real = tmp_path / "ep_unresolved"
    save_episode(
        ep_real,
        scene=sg,
        skill_name="grasp_top",
        skill_version="1.0",
        target_id="block_01",
        **recorded_fixture(ep_seed),
        external_torques=[],
        action_log=[],
        event_log=["real_unknown_fail"],
        outcome=SkillOutcome(ok=False, fail_code="grasp_slip", message="Failed on real"),
        execution_mode="real",
        extra_meta={"shadow": False, "no_robot": False},
    )
    diag = diagnose_and_calibrate_episode(
        ep_real,
        friction_grid=(0.95,),
        mass_grid=(0.10,),
        grip_force_grid=(50.0,),
    )
    from franka_rsi import main

    monkeypatch.setattr(main, "diagnose_and_calibrate_episode", lambda _: diag)
    registry = Mock()
    monkeypatch.setattr(main, "SkillRegistry", registry)
    assert main.main(["replay-evolve", "--episode", str(ep_real)]) == 1
    registry.assert_not_called()
    assert diag.diagnosis == "unresolved_model_error"
    assert diag.calibrated_scene is None
    assert diag.allow_evolution is False


@pytest.mark.parametrize("use_default", [True, False])
def test_regression_gate_required_before_registration(tmp_path: Path, use_default):
    """P1-13: SelfEvolutionEngine MUST run regression_gate and branch (not overwrite general skill) on regression."""
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    registry = SkillRegistry(lib_copy)

    # Current scene: wall-blocked block; Historical regression case: open tabletop block
    wall_scene = SceneGraph(
        scene_id="wall_case",
        table_height_m=0.0,
        joint_positions=Q_READY.tolist(),
        gripper_width_m=0.08,
        objects=[
            ObjectNode(
                id="block_01",
                type="orange_block",
                pose_wxyz=[0.46, 0.0, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
            )
        ],
        obstacles=[
            ObjectNode(
                id="side_wall",
                type="wall",
                pose_wxyz=[0.46, 0.088, 0.06, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.24, 0.036, 0.12],
            )
        ],
    )
    hist_scene = _simple_block_scene("hist_open_block", y=0.05)

    # Candidate tries to overwrite `grasp_top`, works on wall_scene (y=0.0) ONLY, hardcodes fail on hist_scene!
    narrow_code = """import math
from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    if scene.scene_id.startswith("hist_"):
        return SkillOutcome(ok=False, fail_code="regressed", message="Breaks historical open block")
    obj = next(o for o in scene.objects if o.id == target_id)
    cx, cy, _ = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    top_z = float(scene.table_height_m) + dz
    yaw = math.pi / 2.0
    robot.set_gripper(min(0.075, min(dx, dy) + 0.028))
    for pose in [
        top_down_tcp_pose([cx, cy, top_z + 0.10], yaw),
        top_down_tcp_pose([cx, cy, max(0.030, top_z - 0.028)], yaw),
    ]:
        if not robot.move_tcp(pose, mode="line", speed_scale=0.6).ok:
            return SkillOutcome(ok=False, fail_code="ik_fail")
    robot.set_gripper(0.0, force_n=35.0)
    if not robot.move_tcp(top_down_tcp_pose([cx, cy, top_z + 0.12], yaw), mode="line", speed_scale=0.6).ok:
        return SkillOutcome(ok=False, fail_code="lift_fail")
    return SkillOutcome(ok=robot.get_state().gripper_width_m > 0.004)
"""
    llm = MockLLMBackend(
        lambda _s, _u: json.dumps(
            {
                "candidates": [
                    {
                        "skill_name": "grasp_top",
                        "category": "primitive",
                        "hypothesis": "Attempts to overwrite grasp_top with narrow wall-only policy",
                        "description": "Narrow wall grasp",
                        "preconditions": {"near_obstacle": True},
                        "code": narrow_code,
                    }
                ]
            }
        )
    )
    engine = SelfEvolutionEngine(registry, llm, max_rounds=1, n_branches=1, n_perturbations=0)
    res = engine.run(
        "Pick up block_01 near side wall",
        wall_scene,
        "block_01",
        **({} if use_default else {"regression_cases": [RegressionCase("hist_open", hist_scene, "block_01")]}),
        auto_register=True,
    )
    assert res.ok is True
    assert res.regression_report is not None
    assert res.regression_report.decision == "branch_new_skill"
    # General parent skill `grasp_top` MUST remain at untouched v1.0!
    parent = registry.get_skill("grasp_top")
    assert parent is not None and parent.version == "1.0"
    assert res.selected_skill_name != "grasp_top"
    assert res.registered_record.preconditions["specialized_for"] == wall_scene.scene_id
    wall_scene.scene_id = "different"
    assert res.registered_record not in registry.retrieve_for_grasp(wall_scene, "block_01")


def test_scene_generation_change_cancels_worker(tmp_path: Path):
    """P1-14: Switching scene preset while worker is running MUST cancel the stale worker cleanly."""
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    ctrl = FrankaStudioController(
        skill_lib_dir=lib_copy,
        initial_preset="wall_blocked",
        auto_connect_realsense=False,
        capture_root=tmp_path / "caps",
    )
    try:
        entered = threading.Event()
        release = threading.Event()

        ctrl.registry.register_evolved_skill = Mock(wraps=ctrl.registry.register_evolved_skill)
        ctrl._execute_code_live_in_studio = Mock(wraps=ctrl._execute_code_live_in_studio)

        def _slow_llm(_s: str, _u: str) -> str:
            entered.set()
            release.wait(timeout=5.0)
            return _offline_demo_llm().complete("test", "side_wall").text

        ctrl._make_llm_backend = lambda *_a, **_kw: MockLLMBackend(_slow_llm)  # type: ignore[method-assign]
        sub = ctrl.submit_command("抓起靠墙的橙色方块", backend="mock")
        assert sub["ok"] is True
        assert entered.wait(timeout=15.0)

        # Switch scene mid-evolution -> bumps scene_generation and cancels worker
        gen_before = ctrl._scene_generation
        ctrl.load_preset("tabletop_mixed")
        assert ctrl._scene_generation == gen_before + 1
        release.set()

        deadline = time.time() + 10.0
        while time.time() < deadline and ctrl._busy:
            time.sleep(0.05)
        assert not ctrl._busy
        ctrl.registry.register_evolved_skill.assert_not_called()
        ctrl._execute_code_live_in_studio.assert_not_called()
        assert ctrl.preset == "tabletop_mixed"
        assert ctrl.env is not None and len(ctrl.env.cmd_stream) == 0
    finally:
        ctrl.close()


# ---------------- P2 Regression Test (18) ----------------


def test_registry_restart_preserves_active_version(tmp_path: Path):
    """P2-02: Restarting SkillRegistry MUST preserve the highest numeric version (e.g. 10.0 > 9.0 > 2.0)."""
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    reg1 = SkillRegistry(lib_copy)
    sample_code = (DEFAULT_SKILL_LIB_DIR / "primitives" / "grasp_top" / "policy.py").read_text(encoding="utf-8")

    for ver in ("2.0", "9.0", "10.0"):
        reg1.register_evolved_skill(
            skill_name="grasp_top",
            version=ver,
            category="primitive",
            description=f"Version {ver}",
            code=sample_code,
            preconditions={"max_min_width_m": 0.068},
            postconditions=["object_lifted"],
            sim_success_rate=1.0,
            total_trials=5,
            parent_version="1.0",
        )
    assert reg1.get_skill("grasp_top").version == "10.0"

    # Restart registry from disk (triggers sync_from_disk across lexicographically sorted folders)
    reg2 = SkillRegistry(lib_copy)
    active = reg2.get_skill("grasp_top")
    assert active is not None
    assert active.version == "10.0", f"Expected active version '10.0' after restart, got {active.version!r}"
    assert reg2.next_version("grasp_top") == "11.0"


def _hand(recorded, success=True):
    from unittest.mock import patch
    from franka_rsi.adapters.ultra_lavira_env import _make_hand

    transport = SimpleNamespace(width=0.08, is_grasped=False, stop=Mock())

    def grasp(w, speed, force, eps_in, eps_out):
        recorded.append((w, force))
        transport.width = 0.04
        transport.is_grasped = success and w - eps_in < transport.width < w + eps_out
        return transport.is_grasped

    def move(w, speed):
        recorded.append((w, None))
        transport.width, transport.is_grasped = w, False
        return True

    transport.move, transport.grasp = move, grasp
    with patch.dict(sys.modules, franky=SimpleNamespace(Gripper=lambda ip: transport)):
        return _make_hand("isolated", {})


@pytest.fixture
def adapter():
    env = UltraLaViRAEnvAdapter(settle_timeout_s=0.03)
    try:
        yield env
    finally:
        env.close()


def test_franky_actual_throttle_not_accepted(adapter):
    from ultra_lavira.franka.hw import FrankyArm

    arm = FrankyArm.__new__(FrankyArm)
    arm.control = True
    arm.read_q = lambda: Q_READY.copy()
    arm.min_period = 60
    arm._last_send = (time.time(), Q_READY.copy())
    adapter._arm_hw = arm
    result = adapter.move_joints(Q_READY + np.eye(7)[0] * 0.01)
    assert not result.ok and result.reason == "driver_dropped"
    assert not adapter.cmd_stream and not getattr(arm, "error", None)


def test_small_motion_without_fresh_feedback_fails(adapter):
    adapter._arm_hw.send_q = lambda q: True
    assert not adapter.move_joints(Q_READY + np.eye(7)[0] * 0.01).ok
    assert not adapter.cmd_stream


def test_franka_hand_false_grasp_propagates(adapter):
    calls = []
    adapter._grip_hw = _hand(calls, False)
    assert adapter.set_gripper(0.0, 31.0) is False
    assert not adapter.get_state().gripper_is_grasped
    assert not adapter.cmd_stream and not adapter.telemetry["gripper_events"]
    assert calls == [(0.0, 31.0)]


def test_gripper_open_close_open(adapter):
    calls = []
    adapter._grip_hw = _hand(calls)
    assert adapter.set_gripper(0.08)
    assert adapter.set_gripper(0.0, 31.0)
    assert adapter.get_state().gripper_is_grasped
    assert adapter.set_gripper(0.08)
    assert calls == [(0.08, None), (0.0, 31.0), (0.08, None)]
    assert adapter._grip_hw._last_target == 0.08
    assert adapter.get_state().gripper_width_m == 0.08


def test_step_sim_preserves_finger_limits():
    env = MuJoCoEnv()
    try:
        env._grip_force_n = 15.0
        env._step_control(Q_READY, 0.0, substeps=90)
        for _ in range(100):
            env.step_sim(1)
            fingers = env.data.qpos[env.finger_qpos_ids]
            assert np.all((0 <= fingers) & (fingers <= 0.04))
        env.cmd_stream.clear()
        env.on_step_callback = lambda e: e.stop()
        assert not env.move_joints(Q_READY).ok
        assert len(env.cmd_stream) == 1
        t = env.data.time
        env.step_sim(50)
        assert env.data.time == t
    finally:
        env.close()


def test_empty_half_open_place_rejected():
    env = MuJoCoEnv()
    try:
        env.reset(Q_READY, 0.04)
        code = (DEFAULT_SKILL_LIB_DIR / "primitives/place/policy.py").read_text()
        out = execute_skill_isolated_rpc(code, env, _simple_block_scene(), "block_01")
        assert not out.ok and out.fail_code == "not_holding_object"
        assert not env.cmd_stream
    finally:
        env.close()


@pytest.fixture
def cell_path(tmp_path):
    cell = json.loads(DEFAULT_CELL_PATH.read_text())
    cell["robot"]["ip"] = "192.168.10.21"
    matrix = np.eye(4)
    matrix[2, 3] = 0.7
    np.savetxt(tmp_path / "head.txt", matrix)
    cell["cameras"] = {"cam_head": {"serial": "12345678", "extrinsic_path": str(tmp_path / "head.txt")}}
    path = tmp_path / "cell.json"
    path.write_text(json.dumps(cell))
    return path


@pytest.mark.parametrize("mode", ["velocity", "position"])
@pytest.mark.parametrize("fault", [None, "throttle", "frozen"])
def test_real_env_has_single_command_writer(cell_path, isolated_sdk, mode, fault):
    robot, hand = isolated_sdk

    cell = json.loads(cell_path.read_text())
    cell["stream"]["control"] = mode
    cell_path.write_text(json.dumps(cell))
    writers = []
    joint = robot.current_joint_state

    def move(command, asynchronous):
        writers.append(threading.current_thread())
        if fault == "frozen":
            return
        joint.position = joint.position + 0.005 * command if mode == "velocity" else command.copy()

    robot.move.side_effect = move
    env = UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False, time_scale=1.0)
    try:
        arm = env._arm_hw
        arm.min_period = 0.003
        if fault == "throttle":
            arm._last_send = (time.time(), Q_READY.copy())
            arm._last_v = time.time()
            arm.min_period = 60.0
        goal = Q_READY + 0.015 * np.eye(7)[0]
        result = env.move_joints(goal)
        if fault is not None:
            assert not result.ok and not env.cmd_stream and env.estop_latched
            assert bool(writers) == (fault == "frozen")
            return
        assert result.ok and env.cmd_stream and writers
        assert set(writers) == {env._env._thr}
        assert np.allclose(env._env.q_goal["right"], goal)
        assert any(np.array_equal(row["q_cmd"], goal) for row in env.cmd_stream)
        assert not hand.grasp.called and not hand.move.called
        assert (env.cmd_stream[0]["velocity"] is not None) == (mode == "velocity")
    finally:
        env.stop()
        env.close()


@pytest.fixture
def deployment(monkeypatch, adapter, tmp_path):
    from franka_rsi.evolution import episode_manager as em

    events = []
    monkeypatch.setattr(em, "evaluate_skill_code", lambda *a, **kw: SimpleNamespace(ok=True))
    monkeypatch.setattr(em, "UltraLaViRAEnvAdapter", lambda **kw: adapter)
    monkeypatch.setattr(adapter, "stop", Mock(side_effect=lambda: events.append("stop")))
    monkeypatch.setattr(adapter, "close", Mock(side_effect=lambda: events.append("close")))

    def save(*a, **kw):
        events.append(("save", kw["safety_ok"]))
        return tmp_path

    monkeypatch.setattr(em, "save_episode", save)

    def run(fail_code, **kw):
        monkeypatch.setattr(em, "execute_skill_isolated_rpc", lambda *a, **k: SkillOutcome(False, fail_code))
        scene = _simple_block_scene()
        scene.robot_state_source = "fci"
        return deploy_with_dual_gate(
            "def execute(robot, scene, target_id, params): pass", scene, "block_01", tmp_path, **kw
        )

    return em, events, run


@pytest.mark.parametrize("fault", ["timeout", "sandbox_crash", "runtime_exception", "cancelled"])
def test_rpc_failure_stops_before_episode_save(deployment, fault):
    _, events, run = deployment
    assert not run(fault).ok
    assert events == ["stop", ("save", False), "close"]


def test_save_failure_still_closes_adapter(deployment, monkeypatch):
    em, events, run = deployment

    def fail(*a, **kw):
        events.append("disk")
        raise OSError("full")

    monkeypatch.setattr(em, "save_episode", fail)
    with pytest.raises(OSError, match="full"):
        run("timeout")
    assert events == ["stop", "disk", "close"]


@pytest.mark.parametrize("case", ["estop", "empty", "driver", "open_only", "no_lift"])
def test_estopped_shadow_cannot_construct_real_adapter(deployment, monkeypatch, adapter, cell_path, case):
    em, _, run = deployment
    if case != "empty":
        assert adapter.set_gripper(0.08)
    if case == "estop":
        adapter._estop_latched = True
    if case == "driver":
        adapter._arm_hw.error = "fault"
    if case == "no_lift":
        assert adapter.move_joints(Q_READY + 0.01 * np.eye(7)[0]).ok
        assert adapter.set_gripper(0.0)
    calls = []

    def construct(**kw):
        calls.append(kw["shadow"])
        assert kw["shadow"]
        return adapter

    monkeypatch.setattr(em, "UltraLaViRAEnvAdapter", construct)
    report = run("grasp_slip", shadow=False, no_robot=False, cell_path=cell_path)
    assert report.gate_failed == "shadow_rehearsal_gate"
    assert calls == [True]


def _timed_episode(path, times):
    rows = [
        dict(
            t=t,
            q_cmd=Q_READY.tolist(),
            gripper_width_m=0.08,
            gripper_force_n=30.0,
            event="gripper" if i == 1 else "joint",
        )
        for i, t in enumerate(times)
    ]
    for row in rows[1:]:
        row["gripper_width_m"] = 0.0
    rows[0]["q_cmd"][0] += 0.01
    save_episode(
        path,
        scene=_simple_block_scene(),
        skill_name="grasp_top",
        skill_version="1.0",
        target_id="block_01",
        cmd_stream=rows,
        execution_mode="real",
        joint_states=[dict(t=r["t"], q=r["q_cmd"]) for r in rows],
        gripper_states=[dict(t=t, width_m=0.08, is_grasped=False) for t in times],
        tcp_poses=[dict(t=t, pose_wxyz=[0.4, 0, 0.15 + 0.01 * i, 1, 0, 0, 0]) for i, t in enumerate(times)],
        external_torques=[],
        action_log=[],
        event_log=[],
        outcome=SkillOutcome(False, "grasp_slip"),
    )


@pytest.mark.parametrize("bad", [0.0, -0.1, float("inf"), float("nan")])
def test_replay_rejects_nonmonotonic_timestamps(tmp_path, bad):
    _timed_episode(tmp_path, [0.0, bad, 0.2])
    rep = replay_episode_in_mujoco(tmp_path)
    assert not rep.replay_valid and not rep.sim_ok


def test_recorded_clock_rounds_cumulatively(tmp_path):
    _timed_episode(tmp_path, [0.0, 0.001, 0.006, 0.007, 0.609])
    rep = replay_episode_in_mujoco(tmp_path)
    assert rep.replay_valid and rep.timeline == "recorded"
    assert abs(rep.replay_duration_s - 0.609) <= 0.00101


@pytest.mark.parametrize(
    "key,value",
    [
        ("execution_mode", None),
        ("execution_mode", "REAL"),
        ("safety_ok", False),
        ("safety_ok", 1),
        ("fail_code", "timeout"),
        ("fail_code", "driver_error"),
        ("fail_code", "communication_lost"),
        ("fail_code", "estop"),
        ("fail_code", "cancelled"),
        ("timeline", "synthetic"),
    ],
)
def test_invalid_real_episode_cannot_evolve(tmp_path, key, value):
    _timed_episode(tmp_path, [0.0, 0.05])
    path = tmp_path / "result.json"
    meta = json.loads(path.read_text())
    if value is None:
        del meta[key]
    else:
        meta[key] = value
    path.write_text(json.dumps(meta))
    result = diagnose_and_calibrate_episode(tmp_path)
    assert not result.allow_evolution and result.calibrated_scene is None and result.sweep_trials == 0


def _register(registry, version=None, **kw):
    return registry.register_evolved_skill(
        skill_name="branch",
        version=version,
        category="primitive",
        description="test",
        code="verified",
        preconditions=kw,
        postconditions=[],
        sim_success_rate=1.0,
        total_trials=1,
    )


def test_registry_atomic_publication(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    registry = SkillRegistry(tmp_path)
    first = _register(registry, "1.0")
    before = Path(first.manifest_path).read_bytes()
    with pytest.raises(FileExistsError):
        _register(registry, "1.0", override=True)
    assert Path(first.manifest_path).read_bytes() == before
    with monkeypatch.context() as mp:
        mp.setattr(registry, "_upsert_manifest", Mock(side_effect=OSError("storage")))
        with pytest.raises(OSError):
            _register(registry, "2.0")
    assert not (tmp_path / "primitives/branch_v2_0").exists()
    assert SkillRegistry(tmp_path).get_skill("branch", "2.0") is None
    with ThreadPoolExecutor(4) as pool:
        assert {r.version for r in pool.map(lambda _: _register(registry), range(4))} == {
            "2.0",
            "3.0",
            "4.0",
            "5.0",
        }


def test_specialized_for_limits_retrieval(tmp_path):
    registry = SkillRegistry(tmp_path)
    _register(registry, "1.0", specialized_for="wall")
    assert registry.retrieve_for_grasp(_simple_block_scene("wall"), "block_01")
    assert not registry.retrieve_for_grasp(_simple_block_scene("open"), "block_01")


def test_default_registration_requires_history_gate(tmp_path, monkeypatch):
    from franka_rsi import main
    from franka_rsi.agent import evolution_loop
    from franka_rsi.sim.evaluator import EvalReport

    sg = _simple_block_scene()
    source = tmp_path / "scene.json"
    source.write_text(sg.to_json())
    registry = SkillRegistry(tmp_path / "skills")
    monkeypatch.setattr(main, "SkillRegistry", lambda: registry)
    monkeypatch.setattr(main, "create_llm_backend", lambda *a, **kw: _offline_demo_llm())
    success = EvalReport(True, 9.0, 1.0, False, 1, 1, 0.12, 1.0, [], [])
    monkeypatch.setattr(evolution_loop, "evaluate_skill_code", lambda *a, **kw: success)
    gate = Mock(return_value=SimpleNamespace(decision="reject"))
    monkeypatch.setattr(evolution_loop, "evaluate_regression_gate", gate)
    rc = main.main(
        ["evolve", "--scene-graph", str(source), "--target", "block_01", "--task", "grasp", "--max-rounds", "1"]
    )
    assert rc == 1 and gate.call_count == 1 and gate.call_args.kwargs["historical_cases"]
    assert not registry.list_skills(active_only=False)
    pending = SelfEvolutionEngine(registry, _offline_demo_llm()).run("grasp", sg, "block_01", regression_cases=[])
    assert pending.registered_record.status == "pending_review"
    assert not SkillRegistry(registry.library_dir).list_skills()
    parent = "a" * 60
    branch = evolution_loop._branch_name(parent, "same_prefix /一")
    assert len(branch) <= 60 and branch != parent
    assert branch != evolution_loop._branch_name(parent, "same_prefix /二")


def test_estop_with_valid_winning_candidate(tmp_path, monkeypatch):
    """Cancel after the candidate passes real evaluation and immediately before publication."""
    from franka_rsi.agent import evolution_loop

    ctrl = FrankaStudioController(
        skill_lib_dir=tmp_path / "lib",
        initial_preset="wall_blocked",
        auto_connect_realsense=False,
        capture_root=tmp_path / "frames",
    )
    entered, release = threading.Event(), threading.Event()
    original = evolution_loop.evaluate_regression_gate

    def paused_gate(*a, **kw):
        result = original(*a, **kw)
        assert result.decision == "accept_update"
        entered.set()
        release.wait(10.0)
        return result

    monkeypatch.setattr(evolution_loop, "evaluate_regression_gate", paused_gate)
    ctrl._execute_code_live_in_studio = Mock()
    ctrl.registry.register_evolved_skill = Mock(wraps=ctrl.registry.register_evolved_skill)
    try:
        assert ctrl.submit_command("抓起靠墙的橙色方块", backend="mock")["accepted"]
        assert entered.wait(30.0)
        ctrl.estop()
        release.set()
        ctrl._worker_thr.join(10.0)
        assert not ctrl._busy and not ctrl.env.cmd_stream
        ctrl.registry.register_evolved_skill.assert_not_called()
        ctrl._execute_code_live_in_studio.assert_not_called()
        ctrl.load_preset("tabletop_mixed")
        assert ctrl._estop_latched and ctrl.env.estop_latched
        assert not ctrl.submit_command("reset")["ok"]
    finally:
        release.set()
        ctrl.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("tcp_offset", None),
        ("tcp_offset", float("nan")),
        ("ip", "127.0.0.1"),
        ("ip", "127.0.0.2"),
        ("ip", "localhost"),
        ("ip", "<IP>"),
        ("table_z_in_base", float("inf")),
    ],
)
def test_cell_preflight_rejects_unsafe_fields(cell_path, field, value):
    from franka_rsi.adapters.ultra_lavira_env import validate_real_cell_config

    cell = json.loads(cell_path.read_text())
    if value is None:
        del cell[field]
    elif field == "ip":
        cell["robot"]["ip"] = value
    else:
        cell[field] = value
    with pytest.raises(ValueError):
        validate_real_cell_config(cell_path, cell)


def test_real_cell_final_consistency(cell_path, monkeypatch):
    from ultra_lavira.franka import hw, robot_spec
    from franka_rsi.adapters.ultra_lavira_env import validate_real_cell_config

    cell = json.loads(cell_path.read_text())
    cam = cell["cameras"]["cam_head"]
    cam["extrinsic_fallback"] = cam["extrinsic_path"]
    cam["extrinsic_path"] = "missing.txt"
    with pytest.raises(ValueError):
        validate_real_cell_config(cell_path, cell)
    arm = Mock(return_value=SimpleNamespace(read_q=lambda **kw: np.full(7, np.nan)))
    monkeypatch.setattr(hw, "FrankyArm", arm)
    hand = _hand([])
    monkeypatch.setattr(hw, "FrankaHand", lambda *a, **kw: hand)
    with pytest.raises(ValueError, match="table heights"):
        UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False, scene_table_height_m=0.03)
    with monkeypatch.context() as patch:
        patch.setattr(robot_spec, "spec_from_cell", lambda _: SimpleNamespace(tcp_offset=0.0934))
        with pytest.raises(ValueError, match="tcp_offset"):
            UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False)
    arm.assert_not_called()
    with pytest.raises(RuntimeError, match="Nonfinite"):
        UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False)


def test_rpc_byte_protocol_and_dimensions():
    from franka_rsi.agent.sandbox import _recv_json, _send_json, _validate_rpc, MAX_MESSAGE_BYTES

    conn = Mock(spec=["send_bytes", "recv_bytes"])
    _send_json(conn, {"kind": "rpc"})
    assert conn.send_bytes.call_args.args == (b'{"kind":"rpc"}',)
    for raw in [b'{"x":NaN}', b'{"x":1e999}', b'{"x":1,"x":2}', b"[]", b"\x80\x04"]:
        conn.recv_bytes.return_value = raw
        with pytest.raises(ValueError):
            _recv_json(conn)
        conn.recv_bytes.assert_called_with(MAX_MESSAGE_BYTES)
    with pytest.raises(ValueError):
        _send_json(conn, {"message": "x" * MAX_MESSAGE_BYTES})
    for joints in [[0.0] * 8, [[0.0] * 7], ["0"] * 7, [False] * 7, [float("inf")] * 7]:
        with pytest.raises(ValueError):
            _validate_rpc(dict(kind="rpc", op="move_joints", args=dict(q_target=joints, speed_scale=0.5)))


def test_rpc_watchdog_interrupts_blocked_driver():
    stopped = threading.Event()
    entered = threading.Event()

    def blocked(**kw):
        entered.set()
        assert stopped.wait(4.0)
        return False

    env = SimpleNamespace(stop=stopped.set, set_gripper=blocked)
    code = "def execute(robot, scene, target_id, params): return robot.set_gripper(0.04)"
    out = execute_skill_isolated_rpc(code, env, _simple_block_scene(), "block_01", timeout_s=2.0)
    assert entered.is_set() and stopped.is_set() and out.fail_code == "timeout"


def test_deploy_push_task_spec(tmp_path):
    push = (DEFAULT_SKILL_LIB_DIR / "primitives/push/policy.py").read_text()
    report = deploy_with_dual_gate(
        push,
        _simple_block_scene(),
        "block_01",
        tmp_path,
        task_spec=TaskSpec("push", push_direction_xy=(0.0, -1.0)),
        params={"direction_xy": [0.0, -1.0], "push_distance_m": 0.08},
        n_sim_perturbations=0,
    )
    assert report.mujoco_eval.task_type == "push" and report.ok


def test_registry_cancel_during_transaction(tmp_path, monkeypatch):
    registry = SkillRegistry(tmp_path)
    token = threading.Event()
    insert = registry._upsert_manifest

    def racing_insert(*args, **kw):
        insert(*args, **kw)
        token.set()

    monkeypatch.setattr(registry, "_upsert_manifest", racing_insert)
    with pytest.raises(InterruptedError):
        registry.register_evolved_skill(
            skill_name="late",
            category="primitive",
            description="",
            code="late",
            preconditions={},
            postconditions=[],
            sim_success_rate=1.0,
            total_trials=1,
            cancel_event=token,
            publish_lock=threading.Lock(),
        )
    assert not SkillRegistry(tmp_path).list_skills(active_only=False)
    assert not (tmp_path / "primitives/late").exists()


def test_replay_settle_checks_both_fingers(tmp_path, monkeypatch):
    _timed_episode(tmp_path, [0.0, 0.01, 0.5])
    step = MuJoCoEnv._physics_step
    checks = []

    def inspect(self):
        step(self)
        fingers = self.data.qpos[self.finger_qpos_ids]
        assert np.all((0 <= fingers) & (fingers <= 0.04))
        checks.append(self.data.time)

    monkeypatch.setattr(MuJoCoEnv, "_physics_step", inspect)
    rep = replay_episode_in_mujoco(tmp_path)
    assert rep.replay_valid and len(checks) > 50
    assert checks[-1] == pytest.approx(rep.replay_duration_s + rep.settle_duration_s)


def test_rpc_runtime_error_and_invalid_action_stop(adapter):
    code = "def execute(robot, scene, target_id, params): raise ValueError('failure')"
    result = execute_skill_isolated_rpc(code, adapter, _simple_block_scene(), "block_01")
    assert result.fail_code == "runtime_exception" and adapter.estop_latched
    adapter.clear_estop()
    code = "def execute(robot, scene, target_id, params): robot.set_gripper(.04, force_n=71)"
    result = execute_skill_isolated_rpc(code, adapter, _simple_block_scene(), "block_01")
    assert not result.ok and adapter.estop_latched and not adapter.cmd_stream


def test_workstation_safety_reaches_sim_worker(cell_path):
    cell = json.loads(cell_path.read_text())
    cell["safety"]["min_tip_clear"] = 0.20
    code = (DEFAULT_SKILL_LIB_DIR / "primitives/grasp_top/policy.py").read_text()
    result = evaluate_skill_code(code, _simple_block_scene(), "block_01", safety_cell=cell, n_perturbations=0)
    assert not result.ok and result.trials[0].fail_code == "ik_unreachable"


@pytest.mark.parametrize("fail_at", [1, 2])
def test_grasp_primitive_aborts_on_hand_failure(adapter, fail_at):
    command = adapter.set_gripper
    calls = []

    def reject(width_m, force_n):
        calls.append(width_m)
        return len(calls) != fail_at and command(width_m, force_n)

    adapter.set_gripper = reject
    code = (DEFAULT_SKILL_LIB_DIR / "primitives/grasp_top/policy.py").read_text()
    out = execute_skill_isolated_rpc(code, adapter, _simple_block_scene(), "block_01")
    assert out.fail_code == "gripper_failed" and len(calls) == fail_at
    if fail_at == 1:
        assert not adapter.cmd_stream
    else:
        assert adapter.get_state().tcp_pose_base[2, 3] < 0.08


def test_missing_feedback_never_enters_calibration(tmp_path):
    _timed_episode(tmp_path, [0.0, 0.1, 0.3])
    (tmp_path / "robot/joint_states.csv").write_text("t,q1,q2,q3,q4,q5,q6,q7\n")
    diag = diagnose_and_calibrate_episode(tmp_path)
    assert not diag.allow_evolution and diag.diagnosis == "invalid_episode"


def test_successful_rpc_disk_failure_stops_and_closes(deployment, monkeypatch):
    em, events, _ = deployment

    def fail(*a, **kw):
        events.append("disk")
        raise OSError("full")

    monkeypatch.setattr(em, "save_episode", fail)
    monkeypatch.setattr(em, "execute_skill_isolated_rpc", lambda *a, **kw: SkillOutcome(True))
    with pytest.raises(OSError):
        deploy_with_dual_gate(
            "def execute(robot, scene, target_id, params): pass", _simple_block_scene(), "block_01", "unused"
        )
    assert events == ["disk", "stop", "close"]


@pytest.fixture
def isolated_sdk(monkeypatch):
    """Only replace the transport. Keep upstream constructors, throttling and thread."""
    joint = SimpleNamespace(position=Q_READY.copy())
    robot = SimpleNamespace(
        current_joint_state=joint,
        has_errors=False,
        recover_from_errors=Mock(),
        set_collision_behavior=Mock(),
        stop=Mock(),
        move=Mock(),
    )
    hand = SimpleNamespace(width=0.08, is_grasped=False, stop=Mock())

    def grasp(width, speed, force, inner, outer):
        hand.width = 0.04
        hand.is_grasped = width - inner < hand.width < width + outer
        return hand.is_grasped

    def move(width, speed):
        hand.width, hand.is_grasped = width, False
        return True

    hand.grasp, hand.move = Mock(side_effect=grasp), Mock(side_effect=move)
    sdk = SimpleNamespace(
        Robot=lambda ip: robot,
        Gripper=lambda ip: hand,
        JointState=lambda q: q,
        JointMotion=lambda q, **kw: q,
        JointVelocityMotion=lambda v, *args: v,
        Duration=int,
    )
    monkeypatch.setitem(sys.modules, "franky", sdk)
    return robot, hand


@pytest.fixture
def stream_adapter(cell_path, isolated_sdk, request):
    cell = json.loads(cell_path.read_text())
    cell["stream"].update(control=getattr(request, "param", "position"), lookahead_s=0.0)
    cell_path.write_text(json.dumps(cell))
    env = UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False, time_scale=2.0)
    try:
        yield env
    finally:
        env.close()


def test_initial_feedback_before_control_side_effects(cell_path, isolated_sdk):
    robot, _ = isolated_sdk
    robot.current_joint_state.position[0] = np.nan
    with pytest.raises(RuntimeError, match="Nonfinite"):
        UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False)
    robot.recover_from_errors.assert_not_called()
    robot.set_collision_behavior.assert_not_called()
    assert not hasattr(robot, "relative_dynamics_factor")


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("stream", "duration_ms", 0.5),
        ("stream", "n_stages", 1.2),
        ("stream", "adapt_period", "false"),
        ("stream", "legacy", 0),
        ("cam_head", "serial", True),
        ("safety", "box_lo_world", [False, -1, 0]),
    ],
)
def test_cell_field_types(cell_path, section, key, value):
    from franka_rsi.adapters.ultra_lavira_env import validate_real_cell_config

    cell = json.loads(cell_path.read_text())
    (cell["cameras"] if section == "cam_head" else cell)[section][key] = value
    with pytest.raises(ValueError):
        validate_real_cell_config(cell_path, cell)


def test_hand_move_and_grasp_contract(stream_adapter, isolated_sdk):
    _, hand = isolated_sdk
    assert stream_adapter.set_gripper(0.0, 1.0)
    hand.move.assert_called_once()
    hand.grasp.assert_not_called()
    assert stream_adapter.set_gripper(0.08)
    assert stream_adapter.set_gripper(0.0, 30.0)
    assert hand.grasp.call_args.args[-1] == 0.08 and hand.width == 0.04
    assert stream_adapter.set_gripper(0.08)


def test_partial_throttle_never_confirms_final_goal(stream_adapter, isolated_sdk):
    robot, _ = isolated_sdk
    goal = Q_READY + np.eye(7)[0] * 0.015
    send = stream_adapter._arm_hw.send_q

    def partial(q):
        if q[0] >= 0.008:
            send(q)

    def accept_once(q, asynchronous):
        robot.current_joint_state.position = q.copy()
        stream_adapter._arm_hw.min_period = 60

    stream_adapter._arm_hw.send_q = partial
    robot.move.side_effect = accept_once
    result = stream_adapter.move_joints(goal)
    assert robot.move.call_count == 1 and 0.0075 < robot.current_joint_state.position[0] < goal[0]
    assert not result.ok and stream_adapter.estop_latched


def _race_stop(env, transport, operation):
    entered, release, returned = threading.Event(), threading.Event(), threading.Event()
    sent = []

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        sent.append(returned.is_set())
        return True

    transport.side_effect = paused
    worker = threading.Thread(target=operation)
    stopper = threading.Thread(target=lambda: (env.stop(), returned.set()))
    worker.start()
    assert entered.wait(2)
    stopper.start()
    try:
        interrupt = env._arm_hw.robot.stop if transport is env._arm_hw.robot.move else env._grip_hw.g.stop
        assert _wait_for_stop(interrupt)
        assert not returned.wait(0.03)
    finally:
        release.set()
        worker.join(3)
        stopper.join(3)
    assert returned.is_set() and not worker.is_alive() and sent == [False]
    env.clear_estop()
    assert not env.set_gripper(0.08) and not env.move_joints(Q_READY).ok
    assert sent == [False]


def _wait_for_stop(stop):
    deadline = time.monotonic() + 2
    while not stop.called and time.monotonic() < deadline:
        time.sleep(0.005)
    return stop.called


@pytest.mark.parametrize("stream_adapter", ["position", "velocity"], indirect=True)
def test_no_arm_send_after_stop_returns(stream_adapter, isolated_sdk):
    robot, _ = isolated_sdk
    _race_stop(stream_adapter, robot.move, lambda: stream_adapter.move_joints(Q_READY + 0.015 * np.eye(7)[0]))
    assert "inflight_arm" in stream_adapter.shutdown_faults
    assert any("q_cmd" in row for row in stream_adapter.telemetry["action_log"])


def test_no_gripper_send_after_stop_returns(stream_adapter, isolated_sdk):
    _, hand = isolated_sdk
    _race_stop(stream_adapter, hand.grasp, lambda: stream_adapter.set_gripper(0.0))


def test_stop_timeout_reports_unconfirmed_shutdown(stream_adapter):
    entered, release = threading.Event(), threading.Event()
    stream_adapter._tick = lambda t: (entered.set(), release.wait(4))
    assert entered.wait(1)
    try:
        stream_adapter.stop()
        assert stream_adapter._env._thr.is_alive()
        assert stream_adapter.shutdown_confirmed is False
        assert "control_thread_timeout" in stream_adapter.shutdown_faults
    finally:
        release.set()
        stream_adapter._env._thr.join(2)


def test_inflight_command_is_accounted_for(stream_adapter, isolated_sdk):
    _, hand = isolated_sdk
    _race_stop(stream_adapter, hand.move, lambda: stream_adapter.set_gripper(0.06))
    assert "inflight_gripper" in stream_adapter.shutdown_faults
    assert any(row.get("requested_width_m") == 0.06 for row in stream_adapter.telemetry["action_log"])


def test_hardware_stop_failure_is_recorded(stream_adapter, isolated_sdk):
    robot, hand = isolated_sdk
    robot.stop.side_effect = RuntimeError("offline")
    hand.stop.return_value = False
    stream_adapter.stop()
    assert not stream_adapter.shutdown_confirmed
    assert {"arm_stop_failed", "gripper_stop_failed"} <= set(stream_adapter.shutdown_faults)


@pytest.mark.parametrize("task", ["push", "place"])
def test_irrelevant_shadow_motion_never_constructs_real(task, monkeypatch, adapter, cell_path, tmp_path):
    from franka_rsi.evolution import episode_manager as em

    scene = _simple_block_scene()
    scene.robot_state_source = "fci"
    factory = Mock(return_value=adapter)
    monkeypatch.setattr(em, "UltraLaViRAEnvAdapter", factory)
    code = """from franka_rsi.core.types import SkillOutcome
def execute(robot, scene, target_id, params):
    q = robot.get_state().q.copy()
    q[0] += 0.001
    robot.move_joints(q)
    return SkillOutcome(ok=True)
"""
    if task == "push":
        # MuJoCo supplies external torque, Shadow lacks it. The same policy
        # performs a real simulated push but takes a vacuous rehearsal branch.
        policy = (DEFAULT_SKILL_LIB_DIR / "primitives/push/policy.py").read_text()
        branch = """    if robot.get_state().tau_ext is None:
        q = robot.get_state().q.copy()
        q[0] += 0.001
        robot.move_joints(q)
        return SkillOutcome(ok=True)
"""
        code = policy.replace("    obj = _find_obj", branch + "    obj = _find_obj")
    else:
        monkeypatch.setattr(em, "evaluate_skill_code", lambda *a, **kw: SimpleNamespace(ok=True))
    result = deploy_with_dual_gate(
        code,
        scene,
        "block_01",
        tmp_path,
        shadow=False,
        no_robot=False,
        cell_path=cell_path,
        params={"direction_xy": [0.0, -1.0]},
        task_spec=TaskSpec(task, push_direction_xy=(0, -1), place_target_xy=(0.46, -0.22)),
    )
    assert result.mujoco_eval.ok and result.outcome.ok
    assert len(adapter.cmd_stream) == 1 and adapter.cmd_stream[0]["q_cmd"][0] == pytest.approx(0.001)
    assert result.gate_failed == "shadow_rehearsal_gate"
    assert [c.kwargs["shadow"] for c in factory.call_args_list] == [True]


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "constant",
        "wrong_time",
        "wrong_width",
        "wrong_force",
        "malformed",
        "no_hold",
        "still_held",
        "static_tcp",
    ],
)
def test_unverified_close_cannot_evolve(tmp_path, case):
    _timed_episode(tmp_path, [0.0, 0.05, 0.55])
    robot = tmp_path / "robot"
    if case != "constant":
        (robot / "gripper_state.csv").write_text("t,width_m,is_grasped\n0,0.08,0\n0.06,0.04,1\n0.55,0,0\n")
    event = dict(
        t=0.05, requested_width_m=0.0, requested_force_n=30.0, measured_width_m=0.04, accepted_force_n=30.0
    )
    if case == "no_hold":
        (robot / "gripper_state.csv").write_text("t,width_m,is_grasped\n0,0.08,0\n0.06,0.04,0\n0.55,0,0\n")
    if case == "still_held":
        (robot / "gripper_state.csv").write_text("t,width_m,is_grasped\n0,0.08,0\n0.06,0.04,1\n0.55,0.04,1\n")
    if case == "static_tcp":
        (robot / "tcp_pose.csv").write_text("t,x,y,z,qw,qx,qy,qz\n0,.4,0,.15,1,0,0,0\n.55,.4,0,.15,1,0,0,0\n")
    if case == "wrong_time":
        event["t"] = 0.3
    if case == "wrong_width":
        event["measured_width_m"] = 0.02
    if case == "wrong_force":
        event["requested_force_n"] = 1.0
    if case == "missing":
        (robot / "gripper_events.json").unlink(missing_ok=True)
    else:
        (robot / "gripper_events.json").write_text(json.dumps([None if case == "malformed" else event]))
    result = diagnose_and_calibrate_episode(tmp_path)
    assert result.diagnosis == "invalid_episode" and not result.allow_evolution and result.sweep_trials == 0


@pytest.mark.parametrize("task", ["grasp", "push", "place"])
def test_task_contract_and_specialization(tmp_path, task):
    registry = SkillRegistry(tmp_path)
    _register(registry, task_type=task, specialized_for="wall")
    for other in ("grasp", "push", "place"):
        assert bool(registry.retrieve_for_task(_simple_block_scene("wall"), "block_01", other)) == (task == other)
    assert not registry.retrieve_for_task(_simple_block_scene("open"), "block_01", task)
    with pytest.raises(ValueError, match="task"):
        _register(registry, task_type="grasp" if task == "push" else "push")
    assert registry.get_skill("branch").version == "1.0"


def test_grasp_candidate_named_push_cannot_replace_active_push(tmp_path):
    # Only seed push so the grasp candidate runs through the real default history gate.
    shutil.copytree(DEFAULT_SKILL_LIB_DIR / "primitives/push", tmp_path / "primitives/push")
    registry = SkillRegistry(tmp_path)
    original = registry.get_skill("push")
    code = (DEFAULT_SKILL_LIB_DIR / "primitives/grasp_top/policy.py").read_text()
    llm = MockLLMBackend(lambda *_: json.dumps({"candidates": [{"skill_name": "push", "code": code}]}))
    engine = SelfEvolutionEngine(registry, llm, max_rounds=1, n_perturbations=0)
    scene = _simple_block_scene()
    result = engine.run("grasp", scene, "block_01")
    assert result.ok and result.regression_report.decision == "accept_update"
    assert result.selected_skill_name != "push" and result.registered_record.preconditions["task_type"] == "grasp"
    reloaded = SkillRegistry(tmp_path)
    assert reloaded.get_skill("push") == original
    assert reloaded.retrieve_for_task(scene, "block_01", "push") == [original]
    assert reloaded.retrieve_for_task(scene, "block_01", "grasp") == [result.registered_record]


@pytest.mark.parametrize("source", ["unspecified", "sim_assumption", "", "unknown"])
def test_untrusted_state_source_fails_before_rehearsal(source, cell_path, monkeypatch, tmp_path):
    from franka_rsi.evolution import episode_manager as em

    scene = _simple_block_scene()
    scene.robot_state_source = source
    factory = Mock(side_effect=AssertionError("unexpected construction"))
    monkeypatch.setattr(em, "UltraLaViRAEnvAdapter", factory)
    monkeypatch.setattr(em, "evaluate_skill_code", Mock(return_value=SimpleNamespace(ok=True)))
    result = deploy_with_dual_gate(
        "def execute(robot, scene, target_id, params): pass",
        scene,
        "block_01",
        tmp_path,
        shadow=False,
        no_robot=False,
        cell_path=cell_path,
    )
    assert result.gate_failed == "cell_preflight"
    factory.assert_not_called()


@pytest.mark.parametrize("missing", [None, "hold", "carry", "target", "release", "event", "retreat"])
def test_place_requires_ordered_host_evidence(adapter, missing):
    """Synthetic host trace isolates each requirement, including the positive case."""
    from franka_rsi.evolution.episode_manager import _shadow_passed

    scene = _simple_block_scene()
    spec = TaskSpec("place", place_target_xy=(0.46, -0.22))
    initial_y = -0.22 if missing == "carry" else 0.0
    target_y = -0.1 if missing == "target" else -0.22
    release_width = 0.04 if missing == "release" else 0.08
    trace = [
        (initial_y, 0.2),
        (target_y, 0.2),
        (target_y, 0.06),
        (target_y, 0.06),
        (target_y, 0.06 if missing == "retreat" else 0.2),
    ]
    for i, (y, z) in enumerate(trace):
        adapter.telemetry["tcp_poses"].append(dict(t=i, pose_wxyz=[0.46, y, z, 1, 0, 0, 0]))
        adapter.telemetry["gripper_states"].append(
            dict(t=i, width_m=0.04 if i < 3 else release_width, is_grasped=i < 3 and missing != "hold")
        )
        if i:
            adapter.cmd_stream.append(
                dict(
                    t=i - 0.1,
                    event="gripper" if i == 3 else "joint",
                    q_cmd=Q_READY.tolist(),
                    gripper_width_m=0.08,
                    gripper_force_n=30.0,
                )
            )
    if missing != "event":
        adapter.telemetry["gripper_events"].append(
            dict(
                t=2.9,
                requested_width_m=0.08,
                requested_force_n=30.0,
                measured_width_m=release_width,
            )
        )
    assert bool(_shadow_passed(adapter, SkillOutcome(True), spec, scene, "block_01")) == (missing is None)


@pytest.mark.parametrize("fault", [None, "wrong_direction", "short", "high", "way_off", "no_retreat"])
def test_push_requires_directed_contact_and_retreat(fault):
    from franka_rsi.evolution.episode_manager import _push_path

    path = np.array([[-0.05, 0, 0.18], [-0.05, 0, 0.036], [0, 0, 0.036], [0.07, 0, 0.036], [0.07, 0, 0.18]])
    if fault == "wrong_direction":
        path = path[::-1]
    if fault == "short":
        path[2:, 0] = -0.04
    if fault == "high":
        path[:, 2] = 0.18
    if fault == "way_off":
        path[:, 1] = 0.1
    if fault == "no_retreat":
        path = path[:-1]
    spec = TaskSpec("push", push_direction_xy=(1, 0))
    target = ObjectNode(
        id="b",
        type="box",
        pose_wxyz=[0.0, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0],
        geometry="box",
        dimensions=[0.044, 0.044, 0.08],
    )
    assert _push_path(path, target, spec) == (fault is None)


def test_push_shadow_rejects_noncontact_elongated_box():
    """P0-B: A 240x40x80 mm box pushed along -Y has near face at Y=+20 mm; stopping at Y=+70 mm must be rejected."""
    from franka_rsi.evolution.episode_manager import _push_path

    target = ObjectNode(
        id="long_box",
        type="box",
        pose_wxyz=[0.46, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0],
        geometry="box",
        dimensions=[0.24, 0.04, 0.08],
    )
    spec = TaskSpec("push", push_direction_xy=(0.0, -1.0), push_min_disp_m=0.04)

    # Non-contact counterexample: starts at Y=+140 mm, ends at Y=+70 mm (still 50 mm away from near face Y=+20 mm!)
    non_contact = np.array([
        [0.46, 0.14, 0.18],
        [0.46, 0.14, 0.036],
        [0.46, 0.10, 0.036],
        [0.46, 0.07, 0.036],
        [0.46, 0.07, 0.18],
    ])
    assert _push_path(non_contact, target, spec) is False

    # Genuine contact stroke: starts behind near face at Y=+45 mm, crosses Y=+20 mm, pushes to Y=-30 mm
    valid_contact = np.array([
        [0.46, 0.045, 0.18],
        [0.46, 0.045, 0.036],
        [0.46, 0.010, 0.036],
        [0.46, -0.030, 0.036],
        [0.46, -0.030, 0.18],
    ])
    assert _push_path(valid_contact, target, spec) is True


def test_push_shadow_rejects_noncontact_rotated_box():
    """P0-B: Oriented box rotation must be respected when projecting near face along push direction."""
    from scipy.spatial.transform import Rotation as Ro
    from franka_rsi.evolution.episode_manager import _push_path

    # Rotate 240x40x80 mm box by 90 deg about Z -> short axis (40 mm) now aligns with X!
    qx, qy, qz, qw = Ro.from_euler("z", 90.0, degrees=True).as_quat()
    target = ObjectNode(
        id="rot_box",
        type="box",
        pose_wxyz=[0.46, 0.0, 0.04, float(qw), float(qx), float(qy), float(qz)],
        geometry="box",
        dimensions=[0.24, 0.04, 0.08],
    )
    spec = TaskSpec("push", push_direction_xy=(-1.0, 0.0), push_min_disp_m=0.04)

    # Near face along -X is at X = 0.46 + 0.02 = 0.48 m; stopping at X = 0.53 m (50 mm short) must fail
    non_contact = np.array([
        [0.60, 0.0, 0.18],
        [0.60, 0.0, 0.036],
        [0.56, 0.0, 0.036],
        [0.53, 0.0, 0.036],
        [0.53, 0.0, 0.18],
    ])
    assert _push_path(non_contact, target, spec) is False

    # Crossing X = 0.48 m and advancing to X = 0.43 m must pass
    valid_contact = np.array([
        [0.505, 0.0, 0.18],
        [0.505, 0.0, 0.036],
        [0.470, 0.0, 0.036],
        [0.430, 0.0, 0.036],
        [0.430, 0.0, 0.18],
    ])
    assert _push_path(valid_contact, target, spec) is True


@pytest.mark.parametrize(
    "yaw_deg,x_offset_m,y_start_m,y_end_m,expected",
    [
        # Codex non-contact oblique counterexamples (passing through empty AABB corners!)
        (60.0, 0.0, 0.140, 0.070, False),
        (60.0, -0.060, 0.140, 0.070, False),
        (45.0, -0.080, 0.125, 0.050, False),
        # Codex strict unpadded counterexamples (just outside contour or < 40 mm advance)
        (45.0, 0.100, 0.140, 0.010, False),
        (60.0, 0.078, 0.140, 0.010, False),
        (0.0, 0.0, 0.060, -0.019, False),   # 39 mm advance < 40 mm
        (45.0, 0.0, 0.120, -0.010, False),  # 38.28 mm advance < 40 mm
        (60.0, 0.0, 0.135, 0.003, False),   # 37 mm advance < 40 mm
        # Genuine oblique contact strokes crossing the rotated rectangle and advancing >= 40 mm
        (60.0, 0.0, 0.135, -0.020, True),
        (45.0, 0.0, 0.120, -0.025, True),
    ],
)
def test_push_shadow_oblique_rotated_box_exact_intersection(yaw_deg, x_offset_m, y_start_m, y_end_m, expected):
    """P0-B: Oblique (45/60 deg) rotated boxes must use exact local-frame segment-OBB intersection."""
    from scipy.spatial.transform import Rotation as Ro
    from franka_rsi.evolution.episode_manager import _push_path

    qx, qy, qz, qw = Ro.from_euler("z", yaw_deg, degrees=True).as_quat()
    target = ObjectNode(
        id="oblique_box",
        type="box",
        pose_wxyz=[0.46, 0.0, 0.04, float(qw), float(qx), float(qy), float(qz)],
        geometry="box",
        dimensions=[0.24, 0.04, 0.08],
    )
    spec = TaskSpec("push", push_direction_xy=(0.0, -1.0), push_min_disp_m=0.04)
    x = 0.46 + x_offset_m
    path = np.array([
        [x, y_start_m, 0.18],
        [x, y_start_m, 0.036],
        [x, 0.5 * (y_start_m + y_end_m), 0.036],
        [x, y_end_m, 0.036],
        [x, y_end_m, 0.18],
    ])
    assert _push_path(path, target, spec) is expected


def test_push_shadow_rejects_tangent_cylinder_miss_and_lateral_departure():
    """P0-B: Reject cylinder 1 mm miss, exact tangent, corner graze, and lateral departure after contact."""
    from franka_rsi.evolution.episode_manager import _push_path

    spec = TaskSpec("push", push_direction_xy=(0.0, -1.0), push_min_disp_m=0.04)

    # 1) Cylinder radius=20 mm: X offset +21 mm (1 mm miss) and +20 mm (pure tangent) must both fail
    cyl = ObjectNode("cyl", "cylinder", [0.46, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0], "cylinder", [0.04, 0.04, 0.08])
    for x_off in (0.021, 0.020):
        x = 0.46 + x_off
        p = np.array([[x, 0.06, 0.18], [x, 0.06, 0.036], [x, -0.05, 0.036], [x, -0.05, 0.18]])
        assert _push_path(p, cyl, spec) is False

    # 2) Box: corner tangent, edge-then-lateral-depart, and 1 mm dip-then-depart must all fail
    box = ObjectNode("box", "box", [0.46, 0.0, 0.04, 1.0, 0.0, 0.0, 0.0], "box", [0.24, 0.04, 0.08])
    bad_paths = [
        # Corner tangent
        [[0.56, 0.075, 0.18], [0.56, 0.075, 0.036], [0.58, 0.020, 0.036], [0.60, -0.035, 0.036], [0.60, -0.035, 0.18]],
        # Edge then lateral depart
        [[0.57, 0.075, 0.18], [0.57, 0.075, 0.036], [0.57, 0.020, 0.036], [0.605, 0.020, 0.036], [0.605, -0.040, 0.036], [0.605, -0.040, 0.18]],
        # 1 mm dip then lateral depart (35 mm and 14 mm)
        [[0.57, 0.075, 0.18], [0.57, 0.075, 0.036], [0.57, 0.019, 0.036], [0.605, 0.019, 0.036], [0.605, -0.040, 0.036], [0.605, -0.040, 0.18]],
        [[0.57, 0.075, 0.18], [0.57, 0.075, 0.036], [0.57, 0.019, 0.036], [0.584, 0.019, 0.036], [0.584, -0.040, 0.036], [0.584, -0.040, 0.18]],
        # Front-edge 14 mm lateral slide then depart
        [[0.57, 0.075, 0.18], [0.57, 0.075, 0.036], [0.57, 0.020, 0.036], [0.584, 0.020, 0.036], [0.584, -0.040, 0.036], [0.584, -0.040, 0.18]],
        # Pure colinear boundary slide along X = 0.46 + 0.12 = 0.580 m
        [[0.58, 0.075, 0.18], [0.58, 0.075, 0.036], [0.58, -0.040, 0.036], [0.58, -0.040, 0.18]],
        # Repeated 1 mm shallow oscillation cycles (must never accumulate fake forward advance)
        [[0.577, 0.075, 0.18], [0.577, 0.075, 0.036], [0.577, 0.019, 0.036]]
        + [[0.577, 0.0199, 0.036], [0.577, 0.019, 0.036]] * 12
        + [[0.582, 0.019, 0.036], [0.582, -0.040, 0.036], [0.582, -0.040, 0.18]],
    ]
    for pts in bad_paths:
        assert _push_path(np.array(pts), box, spec) is False

    # Exact 8.0 mm lateral drift during a genuine push through the object must still pass (float tolerance)
    exact_8mm = np.array([
        [0.460, 0.075, 0.18],
        [0.460, 0.075, 0.036],
        [0.460, 0.010, 0.036],
        [0.468, 0.010, 0.036],
        [0.468, -0.040, 0.036],
        [0.468, -0.040, 0.18],
    ])
    assert _push_path(exact_8mm, box, spec) is True


@pytest.mark.parametrize("field,value", [("gripper_width", False), ("joint_positions", ["0"] * 7)])
def test_fci_input_types_checked_before_scene_conversion(field, value):
    data = _simple_block_scene().to_dict()
    data["robot"].update(state_source="fci")
    data["robot"][field] = value
    with pytest.raises(ValueError, match="FCI"):
        SceneGraph.from_dict(data)


def test_effective_stream_checked_before_control(cell_path, isolated_sdk, monkeypatch):
    from ultra_lavira.franka import runtime

    robot, _ = isolated_sdk
    make = runtime.make_env

    def changed(*args):
        env = make(*args)
        env.duration_ms = 0
        return env

    monkeypatch.setattr(runtime, "make_env", changed)
    with pytest.raises(RuntimeError, match="Effective control"):
        UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False)
    robot.recover_from_errors.assert_not_called()
    robot.set_collision_behavior.assert_not_called()


def test_faulted_controller_never_auto_recovers(cell_path, isolated_sdk):
    robot, _ = isolated_sdk
    robot.has_errors = True
    with pytest.raises(RuntimeError, match="controller state"):
        UltraLaViRAEnvAdapter(cell_path, shadow=False, no_robot=False)
    robot.recover_from_errors.assert_not_called()
    robot.set_collision_behavior.assert_not_called()
