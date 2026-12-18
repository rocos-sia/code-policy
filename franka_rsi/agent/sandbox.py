"""AST whitelist validator and isolated subprocess sandbox for GPT-generated skills.

Enforces the immutable-kernel boundary:
  - GPT code can ONLY import safe math/geometry modules (`math`, `numpy`, `scipy.spatial.transform`,
    `franka_rsi.core.frames`, `franka_rsi.core.types`).
  - Forbids filesystem, shell, network, reflection (`__subclasses__`, `eval`, `exec`, `open`, etc.),
    and direct access to hardware drivers or safety configs.
  - Executes inside a spawned subprocess with strict wall-clock timeout so infinite loops or
    runtime crashes never affect the orchestrator or hardware controller.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import multiprocessing as mp
from pathlib import Path
import time
import traceback
from typing import Any

from franka_rsi.core.types import SceneGraph, SkillOutcome

ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "math",
        "numpy",
        "scipy",
        "scipy.spatial",
        "scipy.spatial.transform",
        "typing",
        "dataclasses",
        "franka_rsi.core.frames",
        "franka_rsi.core.types",
    }
)

FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
    }
)

FORBIDDEN_ATTR_PREFIXES = ("__", "_env", "_arm_hw", "_grip_hw", "safety")


def validate_skill_code(code: str) -> list[str]:
    """Static AST whitelist check returning a list of violation descriptions (empty = safe)."""
    violations: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax_error: line {exc.lineno}: {exc.msg}"]

    has_execute_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "execute":
            has_execute_fn = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod not in ALLOWED_IMPORTS:
                violations.append(f"forbidden_import_from: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"forbidden_call: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("__") or attr in FORBIDDEN_ATTR_PREFIXES:
                violations.append(f"forbidden_attribute: {attr}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id != "__name__":
                violations.append(f"forbidden_name: {node.id}")

    if not has_execute_fn:
        violations.append("missing_entrypoint: must define `def execute(robot, scene, target_id, params) -> SkillOutcome`")
    return violations


@dataclass
class SandboxRunResult:
    outcome: SkillOutcome
    duration_s: float
    safety_rejects: int = 0
    cmd_count: int = 0
    object_poses_before: dict[str, list[float]] = field(default_factory=dict)
    object_poses_after: dict[str, list[float]] = field(default_factory=dict)
    object_max_z: dict[str, float] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    traceback_str: str | None = None


def _safe_builtins() -> dict[str, Any]:
    import builtins

    allowed = (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "float", "int", "isinstance",
        "iter", "len", "list", "max", "min", "next", "pow", "range", "reversed", "round", "set",
        "sorted", "str", "sum", "tuple", "zip", "Exception", "ValueError", "RuntimeError",
        "KeyError", "TypeError", "StopIteration", "True", "False", "None", "__build_class__",
    )
    out = {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
    # Restrict __import__ strictly to ALLOWED_IMPORTS
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level != 0 or name not in ALLOWED_IMPORTS:
            raise ImportError(f"Sandbox blocked import: {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    out["__import__"] = _guarded_import
    return out


def _worker_run_skill(
    code: str,
    world_xml: str,
    scene_dict: dict[str, Any],
    target_id: str,
    params: dict[str, Any],
    result_queue: mp.Queue,
) -> None:
    t0 = time.perf_counter()
    try:
        import numpy as np

        from franka_rsi.core.frames import Q_READY, T_to_pose_wxyz
        from franka_rsi.core.robot_env import RobotAPI
        from franka_rsi.core.types import SceneGraph, SkillOutcome
        from franka_rsi.sim.mujoco_env import MuJoCoEnv

        sg = SceneGraph.from_dict(scene_dict)
        env = MuJoCoEnv(xml_path=world_xml, table_z_in_base=sg.table_height_m)
        if sg.joint_positions and len(sg.joint_positions) == 7:
            env.reset(np.asarray(sg.joint_positions, dtype=float), gripper_width_m=sg.gripper_width_m)
        else:
            env.reset(Q_READY, gripper_width_m=sg.gripper_width_m)

        obj_names = env.get_object_names()
        before = {oid: [float(v) for v in T_to_pose_wxyz(env.get_object_pose(oid))] for oid in obj_names}
        max_z = {oid: float(before[oid][2]) for oid in obj_names}

        # Wrap env._step_control to track peak Z height during lifting
        orig_step = env._step_control

        def _tracked_step(*args, **kwargs):
            orig_step(*args, **kwargs)
            for oid in obj_names:
                z = float(env.get_object_pos(oid)[2])
                if z > max_z[oid]:
                    max_z[oid] = z

        env._step_control = _tracked_step  # type: ignore[method-assign]

        ns: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": "sandbox_skill"}
        compiled = compile(code, "<gpt_skill>", "exec")
        exec(compiled, ns, ns)  # noqa: S102
        exec_fn = ns["execute"]

        robot_api = RobotAPI(env)
        out = exec_fn(robot_api, sg, target_id, dict(params or {}))
        if not isinstance(out, SkillOutcome):
            out = SkillOutcome(ok=bool(out), fail_code=None if out else "invalid_return", message=str(out))

        after = {oid: [float(v) for v in T_to_pose_wxyz(env.get_object_pose(oid))] for oid in obj_names}
        res = SandboxRunResult(
            outcome=out,
            duration_s=time.perf_counter() - t0,
            safety_rejects=int(env.safety_rejects),
            cmd_count=len(env.cmd_stream),
            object_poses_before=before,
            object_poses_after=after,
            object_max_z=max_z,
        )
        result_queue.put(res)
    except Exception as exc:  # noqa: BLE001
        res = SandboxRunResult(
            outcome=SkillOutcome(ok=False, fail_code="runtime_exception", message=f"{type(exc).__name__}: {exc}"),
            duration_s=time.perf_counter() - t0,
            traceback_str=traceback.format_exc()[-2000:],
        )
        result_queue.put(res)


def execute_skill_in_sandbox(
    code: str,
    world_xml: str | Path,
    scene: SceneGraph,
    target_id: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
) -> SandboxRunResult:
    """Validate AST whitelist and execute `code` in a timeout-guarded isolated MuJoCo subprocess."""
    violations = validate_skill_code(code)
    if violations:
        return SandboxRunResult(
            outcome=SkillOutcome(
                ok=False,
                fail_code="sandbox_violation",
                message="; ".join(violations),
            ),
            duration_s=0.0,
            violations=violations,
        )

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    proc = ctx.Process(
        target=_worker_run_skill,
        args=(code, str(world_xml), scene.to_dict(), str(target_id), dict(params or {}), q),
    )
    t0 = time.perf_counter()
    proc.start()
    proc.join(timeout=float(timeout_s))
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
        return SandboxRunResult(
            outcome=SkillOutcome(
                ok=False,
                fail_code="timeout",
                message=f"Skill execution exceeded sandbox timeout ({timeout_s:.1f}s)",
            ),
            duration_s=time.perf_counter() - t0,
        )

    if not q.empty():
        return q.get()
    return SandboxRunResult(
        outcome=SkillOutcome(
            ok=False,
            fail_code="sandbox_crash",
            message=f"Sandbox worker exited with code {proc.exitcode} without returning a result",
        ),
        duration_s=time.perf_counter() - t0,
    )
