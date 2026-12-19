"""P2 Verification: AST sandbox, dual LLM backends (OpenAI API + Codex CLI), skill retrieval,
and SkyDiscover-style multi-branch self-evolution with persistence and reuse.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil

from franka_rsi.agent.evolution_loop import SelfEvolutionEngine
from franka_rsi.agent.llm_client import (
    CodexCLIBackend,
    MockLLMBackend,
    OpenAIAPIBackend,
    create_llm_backend,
)
from franka_rsi.agent.sandbox import execute_skill_in_sandbox, validate_skill_code
from franka_rsi.core.types import ObjectNode, SceneGraph
from franka_rsi.evolution.version_manager import DEFAULT_SKILL_LIB_DIR, SkillRegistry
from franka_rsi.real2sim.scene_builder import build_mujoco_scene


def test_p2_ast_sandbox_blocks_unsafe_code_and_timeouts(tmp_path: Path):
    unsafe_samples = [
        "import os\ndef execute(robot, scene, target_id, params): return os.system('echo hi')",
        "import subprocess\ndef execute(robot, scene, target_id, params): return subprocess.run(['ls'])",
        "def execute(robot, scene, target_id, params): return open('/etc/passwd').read()",
        "def execute(robot, scene, target_id, params): return robot._env.stop()",
        "def execute(robot, scene, target_id, params): return ().__class__.__base__.__subclasses__()",
    ]
    for sample in unsafe_samples:
        v = validate_skill_code(sample)
        assert v, f"Expected AST sandbox to reject unsafe code:\n{sample}"

    # Verify subprocess timeout terminates infinite loops cleanly
    sg = SceneGraph(scene_id="timeout_scene", table_height_m=0.0, objects=[])
    built = build_mujoco_scene(sg, tmp_path / "timeout_scene")
    loop_code = (
        "from franka_rsi.core.types import SkillOutcome\n"
        "def execute(robot, scene, target_id, params):\n"
        "    while True:\n"
        "        pass\n"
    )
    res = execute_skill_in_sandbox(loop_code, built.world_xml, sg, "none", {}, timeout_s=1.5)
    assert not res.outcome.ok
    assert res.outcome.fail_code == "timeout"


def test_p2_dual_llm_backends_factory_and_codex_command(tmp_path: Path):
    api_be = create_llm_backend("openai", model="gpt-5.2", api_key="sk-test", base_url="https://example.test/v1")
    assert isinstance(api_be, OpenAIAPIBackend)
    assert api_be.model == "gpt-5.2"
    assert api_be.base_url == "https://example.test/v1"

    codex_be = create_llm_backend(
        "codex",
        model="gpt-6.3-astra",
        reasoning_effort="high",
        fast_mode=True,
        workdir=tmp_path,
        sandbox="read-only",
    )
    assert isinstance(codex_be, CodexCLIBackend)
    cmd = codex_be.build_command(tmp_path / "out.txt", "hello")
    assert "exec" in cmd
    assert "--skip-git-repo-check" in cmd
    assert "--ephemeral" in cmd
    assert "-s" in cmd and "read-only" in cmd
    assert "-m" in cmd and "gpt-6.3-astra" in cmd
    assert 'model_reasoning_effort="high"' in cmd
    assert 'service_tier="fast"' in cmd


def test_p2_skill_retrieval_passes_standard_block_and_hollow_cup_zero_llm_calls(tmp_path: Path):
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    registry = SkillRegistry(lib_copy)
    mock_llm = MockLLMBackend(lambda _sys, _usr: "{}")
    engine = SelfEvolutionEngine(registry, mock_llm, max_rounds=3, n_branches=2, n_perturbations=1)

    # 1) Solid narrow block -> retrieves grasp_top directly
    sg_block = SceneGraph(
        scene_id="p2_block",
        table_height_m=0.0,
        objects=[
            ObjectNode(
                id="block_01",
                type="block",
                pose_wxyz=[0.46, 0.0, 0.040, 1.0, 0.0, 0.0, 0.0],
                geometry="box",
                dimensions=[0.044, 0.044, 0.080],
            )
        ],
    )
    res_blk = engine.run("Pick up block_01", sg_block, "block_01")
    assert res_blk.ok and not res_blk.evolved
    assert res_blk.selected_skill_name == "grasp_top"
    assert len(mock_llm.calls) == 0

    # 2) Wide hollow cup -> retrieves grasp_rim directly
    sg_cup = SceneGraph(
        scene_id="p2_cup",
        table_height_m=0.0,
        objects=[
            ObjectNode(
                id="cup_01",
                type="cup",
                pose_wxyz=[0.46, 0.14, 0.045, 1.0, 0.0, 0.0, 0.0],
                geometry="hollow_cylinder",
                dimensions=[0.096, 0.096, 0.090],
                hollow=True,
                wall_thickness=0.006,
            )
        ],
    )
    res_cup = engine.run("Pick up cup_01", sg_cup, "cup_01")
    assert res_cup.ok and not res_cup.evolved
    assert res_cup.selected_skill_name == "grasp_rim"
    assert len(mock_llm.calls) == 0


def test_p2_multibranch_self_evolution_solves_wall_blocked_grasp_and_reuses_skill(tmp_path: Path):
    """Block is flush against a side wall blocking default Y-axis gripper opening.
    Naive `grasp_top` fails -> multi-branch evolution evaluates 2 branches:
      - Branch 0 (bad): unchanged Y-axis orientation -> still collides / fails
      - Branch 1 (good): rotates 90 deg parallel to wall (X-axis opening) & lifts cleanly
    Best branch passes perturbations, gets persisted in SkillRegistry, and is reused with 0 LLM calls.
    """
    lib_copy = tmp_path / "skill_library"
    shutil.copytree(DEFAULT_SKILL_LIB_DIR, lib_copy, ignore=shutil.ignore_patterns("*.db*"))
    registry = SkillRegistry(lib_copy)

    # Block at y=0.00 (half-width 2.2cm) next to a tall wall at y=+0.088 (half-thick 1.8cm -> face at y=+0.070)
    # Default grasp_top opens along +Y/-Y (hand rail extends ~10 cm -> hits wall at y=+0.070!).
    # Rotating 90 deg aligns the narrow hand thickness (~3 cm) along Y, clearing the wall cleanly.
    sg_wall = SceneGraph(
        scene_id="p2_wall_blocked",
        table_height_m=0.0,
        objects=[
            ObjectNode(
                id="block_wall_01",
                type="block",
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

    branch_bad_code = """from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next(o for o in scene.objects if o.id == target_id)
    cx, cy, _ = obj.pose_wxyz[:3]
    # Still opens along Y into the wall -> should fail collision/IK check
    p_grasp = top_down_tcp_pose([cx, cy, 0.055], 0.0)
    if robot.check_ik(p_grasp, check_collision=True) is None:
        return SkillOutcome(ok=False, fail_code="ik_unreachable", message="Still hits side wall")
    return SkillOutcome(ok=False, fail_code="collision", message="Collided")
"""

    branch_good_code = """import math
from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    obj = next((o for o in scene.objects if o.id == target_id), None)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target missing")
    cx, cy, _ = [float(v) for v in obj.pose_wxyz[:3]]
    dx, dy, dz = [float(v) for v in obj.dimensions[:3]]
    # Detect obstacle side along Y vs X and align gripper finger opening axis parallel to the wall!
    grasp_yaw = math.pi / 2.0
    if scene.obstacles:
        obs = scene.obstacles[0]
        ox, oy = float(obs.pose_wxyz[0]), float(obs.pose_wxyz[1])
        grasp_yaw = math.pi / 2.0 if abs(oy - cy) >= abs(ox - cx) else 0.0

    top_z = float(scene.table_height_m) + dz
    p_pre = top_down_tcp_pose([cx, cy, top_z + 0.10], grasp_yaw)
    p_grasp = top_down_tcp_pose([cx, cy, max(0.030, top_z - 0.028)], grasp_yaw)
    p_lift = top_down_tcp_pose([cx, cy, top_z + 0.12], grasp_yaw)

    robot.set_gripper(min(0.075, min(dx, dy) + 0.028))
    for name, pose, spd in [("pre", p_pre, 0.8), ("descend", p_grasp, 0.5)]:
        res = robot.move_tcp(pose, mode="line", speed_scale=spd)
        if not res.ok:
            return SkillOutcome(ok=False, fail_code=res.reason, message=f"{name} failed")
    robot.set_gripper(0.0, force_n=35.0)
    res_up = robot.move_tcp(p_lift, mode="line", speed_scale=0.6)
    if not res_up.ok:
        return SkillOutcome(ok=False, fail_code=res_up.reason, message="lift failed")
    st = robot.get_state()
    ok = st.gripper_width_m > 0.004
    return SkillOutcome(ok=ok, fail_code=None if ok else "grasp_slip", message="Wall-parallel grasp succeeded")
"""

    def _mock_evolve(_sys: str, _usr: str) -> str:
        return json.dumps(
            {
                "candidates": [
                    {
                        "skill_name": "grasp_top_retry",
                        "category": "primitive",
                        "hypothesis": "keep_y_opening_higher_z",
                        "description": "Naive retry along Y",
                        "preconditions": {"max_min_width_m": 0.068, "near_obstacle": True},
                        "code": branch_bad_code,
                    },
                    {
                        "skill_name": "grasp_wall_parallel",
                        "category": "composite",
                        "hypothesis": "align_gripper_fingers_parallel_to_adjacent_wall",
                        "description": "Obstacle-aware grasp orienting finger opening axis parallel to nearby wall",
                        "preconditions": {"max_min_width_m": 0.068, "hollow": False, "near_obstacle": True},
                        "code": branch_good_code,
                    },
                ]
            }
        )

    llm = MockLLMBackend(_mock_evolve)
    engine = SelfEvolutionEngine(registry, llm, max_rounds=3, n_branches=2, n_perturbations=1)

    # First run: naive grasp_top fails -> LLM evolves 2 branches -> Branch 1 wins & persists!
    evo1 = engine.run("Pick up block_wall_01 next to side_wall", sg_wall, "block_wall_01")
    assert evo1.ok, f"Evolution failed: {[c.eval_report.summary_dict() for c in evo1.archive]}"
    assert evo1.evolved is True
    assert evo1.rounds_used == 1
    assert evo1.selected_skill_name == "grasp_wall_parallel"
    assert evo1.registered_record is not None
    assert len(llm.calls) == 1
    assert any(not c.eval_report.ok for c in evo1.archive), "Expected initial/bad branch to fail before evolution succeeded"

    # Second run on same obstacle class: immediately retrieves newly evolved skill with ZERO additional LLM calls!
    evo2 = engine.run("Pick up block_wall_01 next to side_wall", sg_wall, "block_wall_01")
    assert evo2.ok and not evo2.evolved
    assert evo2.selected_skill_name == "grasp_wall_parallel"
    assert len(llm.calls) == 1
