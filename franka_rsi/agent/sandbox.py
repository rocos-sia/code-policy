"""AST whitelist validator and isolated subprocess sandboxes for GPT-generated skills.

Enforces the immutable-kernel boundary across ALL execution paths (MuJoCo evaluation,
Web Studio live playback, and Shadow/Real deployment):
  - GPT code can ONLY import safe math/geometry modules (`math`, `numpy`, `scipy.spatial.transform`,
    `franka_rsi.core.frames`, `franka_rsi.core.types`).
  - Forbids filesystem, shell, network, reflection (`__subclasses__`, `eval`, `exec`, `open`, etc.),
    and direct access to hardware drivers or safety configs.
  - Provides TWO process-isolated executors:
    1) `execute_skill_in_sandbox(...)`: isolated MuJoCo subprocess with strict timeout & unified safety floor.
    2) `execute_skill_isolated_rpc(...)`: spawns an untrusted policy subprocess communicating ONLY via
       structured action RPCs over a pipe to a trusted host `RobotEnv` (used by deployment & Web live).
"""

from __future__ import annotations

import ast
import json
import math
import os
from dataclasses import asdict, dataclass, field
import multiprocessing as mp
from pathlib import Path
import threading
import time
import traceback
from typing import Any

import numpy as np

from franka_rsi.core.types import MotionResult, RobotState, SceneGraph, SkillOutcome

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
            if (
                node.level > 0
                or mod not in ALLOWED_IMPORTS
                or any(a.name.startswith("_") or a.name == "*" for a in node.names)
            ):
                violations.append(f"forbidden_import_from: {mod}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append(f"forbidden_call: {node.func.id}")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_") or attr in FORBIDDEN_ATTR_PREFIXES:
                violations.append(f"forbidden_attribute: {attr}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id != "__name__":
                violations.append(f"forbidden_name: {node.id}")

    if not has_execute_fn:
        violations.append(
            "missing_entrypoint: must define `def execute(robot, scene, target_id, params) -> SkillOutcome`"
        )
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
    sim_duration_s: float = 0.0
    final_gripper_width_m: float | None = None
    final_gripper_is_grasped: bool = False
    initially_held_target: bool = False
    stable_release: bool = False
    hand_commands: list[list[float]] = field(default_factory=list)


def _safe_builtins() -> dict[str, Any]:
    import builtins

    allowed = (
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "divmod",
        "enumerate",
        "float",
        "int",
        "isinstance",
        "iter",
        "len",
        "list",
        "max",
        "min",
        "next",
        "pow",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "Exception",
        "ValueError",
        "RuntimeError",
        "KeyError",
        "TypeError",
        "StopIteration",
        "True",
        "False",
        "None",
        "__build_class__",
    )
    out = {k: getattr(builtins, k) for k in allowed if hasattr(builtins, k)}
    real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level != 0 or name not in ALLOWED_IMPORTS:
            raise ImportError(f"Sandbox blocked import: {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    out["__import__"] = _guarded_import
    return out


# ---------------- Isolated RPC Proxy for Trusted Host RobotEnv ----------------


def _serialize_robot_state(st: RobotState) -> dict[str, Any]:
    return {
        "timestamp": float(st.timestamp),
        "q": [float(v) for v in np.asarray(st.q, float).ravel()[:7]],
        "dq": [float(v) for v in np.asarray(st.dq, float).ravel()[:7]],
        "tcp_pose_base": np.asarray(st.tcp_pose_base, float).reshape(4, 4).tolist(),
        "gripper_width_m": float(st.gripper_width_m),
        "gripper_is_grasped": bool(st.gripper_is_grasped),
        "tau_ext": None if st.tau_ext is None else [float(v) for v in np.asarray(st.tau_ext, float).ravel()[:7]],
        "wrench_ext": None
        if st.wrench_ext is None
        else [float(v) for v in np.asarray(st.wrench_ext, float).ravel()[:6]],
    }


def _deserialize_robot_state(d: dict[str, Any]) -> RobotState:
    return RobotState(
        timestamp=float(d["timestamp"]),
        q=np.asarray(d["q"], dtype=float).reshape(7),
        dq=np.asarray(d["dq"], dtype=float).reshape(7),
        tcp_pose_base=np.asarray(d["tcp_pose_base"], dtype=float).reshape(4, 4),
        gripper_width_m=float(d["gripper_width_m"]),
        gripper_is_grasped=bool(d["gripper_is_grasped"]),
        tau_ext=None if d["tau_ext"] is None else np.asarray(d["tau_ext"], dtype=float).reshape(7),
        wrench_ext=None if d["wrench_ext"] is None else np.asarray(d["wrench_ext"], dtype=float).reshape(6),
    )


def _serialize_motion_result(m: MotionResult) -> dict[str, Any]:
    return {
        "ok": bool(m.ok),
        "reason": str(m.reason),
        "final_tcp_err_m": float(m.final_tcp_err_m),
        "final_rot_err_rad": float(m.final_rot_err_rad),
        "steps": int(m.steps),
        "safety_rejects": int(m.safety_rejects),
    }


def _deserialize_motion_result(d: dict[str, Any]) -> MotionResult:
    return MotionResult(
        ok=bool(d["ok"]),
        reason=str(d["reason"]),
        final_tcp_err_m=float(d["final_tcp_err_m"]),
        final_rot_err_rad=float(d["final_rot_err_rad"]),
        steps=int(d["steps"]),
        safety_rejects=int(d["safety_rejects"]),
    )


MAX_MESSAGE_BYTES = 65536


def _restrict_worker():
    """Linux-only, applied after trusted imports and simulator initialization."""
    import ctypes
    import errno
    import resource
    import scipy.spatial.transform  # noqa: F401 - preload before seccomp
    import franka_rsi.core.frames  # noqa: F401 - preload before seccomp

    os.environ.clear()
    # Account for virtual address space already reserved by BLAS and native libraries.
    used = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
    for kind, limit in (
        (resource.RLIMIT_CPU, 60),
        (resource.RLIMIT_AS, used + 512 * 1024**2),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_FSIZE, 0),
    ):
        _, hard = resource.getrlimit(kind)
        limit = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        resource.setrlimit(kind, (limit, limit))

    # Default deny. No opening files/devices, networking, exec, fork, ptrace or signals to peers.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    ctx = ctypes.c_void_p(lib.seccomp_init(0x00050000 | errno.EPERM))
    if not ctx:
        raise RuntimeError("Cannot initialize worker syscall filter")
    try:
        allowed = """read write close fstat lseek brk mmap munmap mremap mprotect madvise
            futex sched_yield sched_getaffinity getpid gettid getrandom clock_gettime
            clock_nanosleep nanosleep gettimeofday rt_sigaction rt_sigprocmask rt_sigreturn
            sigaltstack restart_syscall exit exit_group"""
        for name in allowed.split():
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0) != 0:
                raise RuntimeError("Cannot configure worker syscall filter")
        # TSYNC applies the policy to existing native library threads too.
        if lib.seccomp_attr_set(ctx, 4, 1) or lib.seccomp_load(ctx):
            raise RuntimeError("Cannot enforce worker syscall filter")
    finally:
        lib.seccomp_release(ctx)


def _send_json(conn, message):
    raw = json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_MESSAGE_BYTES:
        raise ValueError("Oversized worker message")
    conn.send_bytes(raw)


def _recv_json(conn):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return obj

    def finite(value, depth=0):
        if depth > 16:
            raise ValueError("Excessive nesting")
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError("Nonfinite JSON value")
        if isinstance(value, (dict, list)):
            for item in value.values() if isinstance(value, dict) else value:
                finite(item, depth + 1)

    raw = conn.recv_bytes(MAX_MESSAGE_BYTES)
    msg = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if len(raw) > MAX_MESSAGE_BYTES or not isinstance(msg, dict):
        raise ValueError("Expected JSON object")
    finite(msg)
    return msg


def _validate_rpc(msg):
    fields = {
        "get_state": set(),
        "stop": set(),
        "check_ik": {"T_base_tcp", "q_seed", "check_collision"},
        "move_tcp": {"T_base_tcp", "speed_scale", "mode"},
        "move_joints": {"q_target", "speed_scale"},
        "set_gripper": {"width_m", "force_n"},
    }
    op, args = msg["op"], msg["args"]
    if (
        set(msg) != {"kind", "op", "args"}
        or not isinstance(args, dict)
        or op not in fields
        or set(args) != fields[op]
    ):
        raise ValueError("Invalid RPC schema")
    for key, (lo, hi) in {"speed_scale": (0.1, 2.0), "force_n": (1.0, 70.0), "width_m": (0.0, 0.08)}.items():
        if key in args and (type(args[key]) not in (float, int) or not lo <= args[key] <= hi):
            raise ValueError(f"Invalid {key}")
    if args.get("mode", "line") not in ("line", "joint") or type(args.get("check_collision", True)) is not bool:
        raise ValueError("Invalid movement options")
    for key in ("T_base_tcp", "q_seed", "q_target"):
        if key not in args or (key == "q_seed" and args[key] is None):
            continue
        arr = np.asarray(args[key], dtype=object)
        pose = key == "T_base_tcp"
        if arr.shape != ((4, 4) if pose else (7,)) or any(type(x) not in (int, float) for x in arr.flat):
            raise ValueError(f"Invalid {key} array")
        arr = arr.astype(float)
        if not np.isfinite(arr).all() or np.abs(arr).max() > (3 if pose else 2 * math.pi):
            raise ValueError(f"Invalid {key} range")
        if pose:
            rot = arr[:3, :3]
            if (
                not np.allclose(arr[3], [0, 0, 0, 1])
                or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
                or np.linalg.det(rot) < 0.999
            ):
                raise ValueError("Invalid SE(3) pose")
    return op, args


def _decode_outcome(od):
    if (
        not isinstance(od, dict)
        or set(od) != {"ok", "message", "metrics", "artifacts", "fail_code"}
        or type(od["ok"]) is not bool
        or not isinstance(od["message"], str)
        or not isinstance(od["fail_code"], (str, type(None)))
        or (od["ok"] and od["fail_code"] is not None)
        or not isinstance(od["artifacts"], dict)
        or not isinstance(od["metrics"], dict)
        or any(type(v) not in (float, int) for v in od["metrics"].values())
    ):
        raise ValueError("Invalid outcome")
    return SkillOutcome(**od)


class _ProxyRobotAPI:
    """Client-side stub living inside the untrusted subprocess; only sends structured RPC dicts."""

    def __init__(self, conn: Any):
        self._conn = conn

    def _call(self, op: str, **kwargs: Any) -> Any:
        _send_json(self._conn, {"kind": "rpc", "op": op, "args": kwargs})
        resp = _recv_json(self._conn)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", f"RPC {op} rejected by host"))
        return resp["value"]

    def get_state(self) -> RobotState:
        return _deserialize_robot_state(self._call("get_state"))

    def get_tcp_pose(self) -> np.ndarray:
        return self.get_state().tcp_pose_base.copy()

    def get_joint_positions(self) -> np.ndarray:
        return self.get_state().q.copy()

    def get_gripper_width(self) -> float:
        return float(self.get_state().gripper_width_m)

    def get_ext_wrench(self) -> np.ndarray | None:
        w = self.get_state().wrench_ext
        return None if w is None else w.copy()

    def check_ik(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        check_collision: bool = True,
    ) -> np.ndarray | None:
        val = self._call(
            "check_ik",
            T_base_tcp=np.asarray(T_base_tcp).tolist(),
            q_seed=None if q_seed is None else np.asarray(q_seed).tolist(),
            check_collision=check_collision,
        )
        return None if val is None else np.asarray(val, dtype=float).reshape(7)

    def move_tcp(
        self,
        T_base_tcp: np.ndarray,
        mode: str = "line",
        speed_scale: float = 0.5,
    ) -> MotionResult:
        return _deserialize_motion_result(
            self._call(
                "move_tcp",
                T_base_tcp=np.asarray(T_base_tcp).tolist(),
                mode=str(mode),
                speed_scale=speed_scale,
            )
        )

    def move_joints(self, q_target: np.ndarray, speed_scale: float = 0.5) -> MotionResult:
        return _deserialize_motion_result(
            self._call(
                "move_joints",
                q_target=np.asarray(q_target).tolist(),
                speed_scale=speed_scale,
            )
        )

    def set_gripper(self, width_m: float, force_n: float = 30.0) -> bool:
        return bool(self._call("set_gripper", width_m=width_m, force_n=force_n))

    def stop(self) -> None:
        self._call("stop")


def _rpc_policy_worker(
    code: str,
    scene_dict: dict[str, Any],
    target_id: str,
    params: dict[str, Any],
    conn: Any,
) -> None:
    try:
        sg = SceneGraph.from_dict(scene_dict)
        ns: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": "sandbox_skill"}
        _restrict_worker()
        exec(compile(code, "<gpt_skill_rpc>", "exec"), ns, ns)  # noqa: S102
        out = ns["execute"](_ProxyRobotAPI(conn), sg, str(target_id), dict(params or {}))
        if not isinstance(out, SkillOutcome) or type(out.ok) is not bool:
            raise ValueError("Expected SkillOutcome with boolean ok")
        _send_json(
            conn,
            {
                "kind": "done",
                "outcome": {
                    "ok": bool(out.ok),
                    "fail_code": out.fail_code,
                    "message": str(out.message),
                    "metrics": {str(k): float(v) for k, v in (out.metrics or {}).items()},
                    "artifacts": dict(out.artifacts or {}),
                },
            },
        )
    except Exception as exc:  # noqa: BLE001
        try:
            _send_json(
                conn,
                {
                    "kind": "error",
                    "fail_code": "runtime_exception",
                    "message": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                },
            )
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


def execute_skill_isolated_rpc(
    code: str,
    env: Any,
    scene: SceneGraph,
    target_id: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = 60.0,
    max_actions: int = 200,
    cancel_event: threading.Event | None = None,
) -> SkillOutcome:
    """Execute untrusted skill code in a separate spawned process over a structured RPC pipe.

    The trusted host process retains sole ownership of `env` (hardware/simulator/SafetyLayer),
    checks `cancel_event` and wall-clock timeout between every RPC, and terminates the child on abort.
    """
    violations = validate_skill_code(code)
    if violations:
        return SkillOutcome(ok=False, fail_code="sandbox_violation", message="; ".join(violations))

    from franka_rsi.core.robot_env import RobotAPI

    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("Invalid timeout")
    api = RobotAPI(env)
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(
        target=_rpc_policy_worker,
        args=(code, scene.to_dict(), str(target_id), dict(params or {}), child_conn),
    )
    proc.start()
    child_conn.close()

    deadline = time.monotonic() + float(timeout_s)
    done = threading.Event()
    abort = []

    def watchdog():
        while not done.wait(0.01):
            cancelled = cancel_event is not None and cancel_event.is_set()
            if cancelled or time.monotonic() >= deadline:
                abort.append("cancelled" if cancelled else "timeout")
                try:
                    env.stop()
                finally:
                    if proc.is_alive():
                        proc.kill()
                return

    guard = threading.Thread(target=watchdog, daemon=True)
    guard.start()

    def failure(reason, detail=""):
        env.stop()
        return SkillOutcome(ok=False, fail_code=reason, message=detail or reason)

    def expired():
        if abort:
            return abort[0]
        if cancel_event is not None and cancel_event.is_set():
            return "cancelled"
        if time.monotonic() >= deadline:
            return "timeout"
        return None

    action_count = 0
    try:
        while True:
            if reason := expired():
                return failure(reason)
            if not parent_conn.poll(0.02):
                if not proc.is_alive():
                    return failure(expired() or "sandbox_crash")
                continue
            msg = _recv_json(parent_conn)
            if reason := expired():
                return failure(reason)
            kind = msg["kind"]
            if kind == "done" and set(msg) == {"kind", "outcome"}:
                out = _decode_outcome(msg["outcome"])
                if out.fail_code in ("timeout", "cancelled", "runtime_exception", "sandbox_crash"):
                    env.stop()
                return out
            if kind == "error":
                return failure("runtime_exception", str(msg.get("message", "")))
            if kind != "rpc":
                return failure("sandbox_crash", "Unknown message kind")
            action_count += 1
            if action_count > max_actions:
                return failure("action_budget_exceeded")
            op, args = _validate_rpc(msg)
            try:
                if op == "get_state":
                    val: Any = _serialize_robot_state(api.get_state())
                elif op == "check_ik":
                    q_sol = api.check_ik(
                        np.asarray(args["T_base_tcp"], dtype=float).reshape(4, 4),
                        q_seed=None
                        if args.get("q_seed") is None
                        else np.asarray(args["q_seed"], dtype=float).reshape(7),
                        check_collision=bool(args.get("check_collision", True)),
                    )
                    val = None if q_sol is None else [float(v) for v in np.asarray(q_sol, float).ravel()[:7]]
                elif op == "move_tcp":
                    val = _serialize_motion_result(
                        api.move_tcp(
                            np.asarray(args["T_base_tcp"], dtype=float).reshape(4, 4),
                            mode=str(args.get("mode", "line")),
                            speed_scale=float(args.get("speed_scale", 0.5)),
                        )
                    )
                elif op == "move_joints":
                    val = _serialize_motion_result(
                        api.move_joints(
                            np.asarray(args["q_target"], dtype=float).reshape(7),
                            speed_scale=float(args.get("speed_scale", 0.5)),
                        )
                    )
                elif op == "set_gripper":
                    val = bool(
                        api.set_gripper(
                            width_m=float(args["width_m"]),
                            force_n=float(args.get("force_n", 30.0)),
                        )
                    )
                elif op == "stop":
                    api.stop()
                    val = True
                if reason := expired():
                    return failure(reason)
                _send_json(parent_conn, {"ok": True, "value": val})
            except Exception as exc:
                return failure(expired() or "runtime_exception", str(exc))
    except Exception as exc:
        return failure(expired() or "sandbox_crash", str(exc))
    finally:
        done.set()
        guard.join()
        parent_conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=1.0)


# ---------------- Isolated MuJoCo Subprocess Sandbox ----------------


def _worker_run_skill(
    code: str,
    world_xml: str,
    obs_scene_dict: dict[str, Any],
    true_scene_dict: dict[str, Any],
    target_id: str,
    params: dict[str, Any],
    min_tcp_z_clear: float,
    result_conn: Any,
    safety_cell: dict | None = None,
) -> None:
    t0 = time.perf_counter()
    try:
        from franka_rsi.core.frames import Q_READY, T_to_pose_wxyz
        from franka_rsi.core.robot_env import RobotAPI
        from franka_rsi.core.types import SceneGraph, SkillOutcome
        from franka_rsi.sim.mujoco_env import MuJoCoEnv

        sg_obs = SceneGraph.from_dict(obs_scene_dict)
        sg_true = SceneGraph.from_dict(true_scene_dict)
        safety_layer = None
        if safety_cell is not None:
            from franka_rsi.adapters.ultra_lavira_env import _ensure_ultra_on_path

            _ensure_ultra_on_path()
            from ultra_lavira.core.safety import SafetyLayer
            from ultra_lavira.franka import robot_spec, runtime

            safety_layer = SafetyLayer(robot_spec.spec_from_cell(safety_cell), runtime.safety_cfg(safety_cell))
            min_tcp_z_clear = max(min_tcp_z_clear, safety_layer.cfg.min_tcp_clear)
        env = MuJoCoEnv(
            safety_layer=safety_layer,
            xml_path=world_xml,
            table_z_in_base=sg_true.table_height_m,
            min_tcp_z_clear=float(min_tcp_z_clear),
        )
        if sg_true.joint_positions and len(sg_true.joint_positions) == 7:
            env.reset(np.asarray(sg_true.joint_positions, dtype=float), gripper_width_m=sg_true.gripper_width_m)
        else:
            env.reset(Q_READY, gripper_width_m=sg_true.gripper_width_m)

        obj_names = env.get_object_names()
        before = {oid: [float(v) for v in T_to_pose_wxyz(env.get_object_pose(oid))] for oid in obj_names}
        max_z = {oid: float(before[oid][2]) for oid in obj_names}

        target = next((o for o in sg_true.objects if o.id == target_id), None)
        if target and "calibrated_grip_force_n" in target.extra:
            env.grip_force_scale = float(target.extra["calibrated_grip_force_n"]) / float(
                target.extra["reference_grip_force_n"]
            )
        initial_hold = env.holds_object(target_id)
        hand_commands = []
        orig_hand = env.set_gripper

        def _tracked_hand(width_m, force_n=30.0):
            ok = orig_hand(width_m, force_n)
            if ok:
                hand_commands.append([float(width_m), float(force_n)])
            return ok

        env.set_gripper = _tracked_hand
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
        _restrict_worker()
        exec(compiled, ns, ns)  # noqa: S102
        exec_fn = ns["execute"]

        robot_api = RobotAPI(env)
        # P1-08: Policy receives ONLY the observation SceneGraph `sg_obs`, NOT ground-truth `sg_true`
        out = exec_fn(robot_api, sg_obs, target_id, dict(params or {}))
        if not isinstance(out, SkillOutcome) or type(out.ok) is not bool:
            raise ValueError("Expected SkillOutcome with boolean ok")

        stable = False
        if initial_hold:
            released_at = env.get_object_pos(target_id)
            env.step_sim(100)
            stable = np.linalg.norm(env.get_object_pos(target_id) - released_at) < 0.005
        st_end = env.get_state()
        after = {oid: [float(v) for v in T_to_pose_wxyz(env.get_object_pose(oid))] for oid in obj_names}
        res = SandboxRunResult(
            outcome=out,
            duration_s=time.perf_counter() - t0,
            safety_rejects=int(env.safety_rejects),
            cmd_count=len(env.cmd_stream),
            object_poses_before=before,
            object_poses_after=after,
            object_max_z=max_z,
            sim_duration_s=float(env.data.time),
            final_gripper_width_m=float(st_end.gripper_width_m),
            initially_held_target=initial_hold,
            stable_release=bool(stable),
            hand_commands=hand_commands,
            final_gripper_is_grasped=bool(st_end.gripper_is_grasped),
        )
        _send_json(result_conn, asdict(res))
    except Exception as exc:  # noqa: BLE001
        res = SandboxRunResult(
            outcome=SkillOutcome(ok=False, fail_code="runtime_exception", message=f"{type(exc).__name__}: {exc}"),
            duration_s=time.perf_counter() - t0,
            traceback_str=traceback.format_exc()[-2000:],
        )
        _send_json(result_conn, asdict(res))


def execute_skill_in_sandbox(
    code: str,
    world_xml: str | Path,
    scene: SceneGraph,
    target_id: str,
    params: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
    true_scene: SceneGraph | None = None,
    min_tcp_z_clear: float = 0.028,
    safety_cell: dict | None = None,
) -> SandboxRunResult:
    """Validate AST whitelist and execute `code` in a timeout-guarded isolated MuJoCo subprocess.

    - `scene`: observation passed to the policy (may omit ground-truth perturbation noise).
    - `true_scene`: ground-truth scene corresponding to `world_xml` (defaults to `scene`).
    - `min_tcp_z_clear`: unified tabletop TCP clearance matching Franka SafetyLayer (`0.028 m`).
    """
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

    sg_true = true_scene if true_scene is not None else scene
    ctx = mp.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_worker_run_skill,
        args=(
            code,
            str(world_xml),
            scene.to_dict(),
            sg_true.to_dict(),
            str(target_id),
            dict(params or {}),
            float(min_tcp_z_clear),
            writer,
            safety_cell,
        ),
    )
    t0 = time.perf_counter()
    proc.start()
    writer.close()

    # poll reports a readable header even if a worker stalls halfway through the payload.
    def kill_stalled_worker():
        if proc.is_alive():
            proc.kill()

    timer = threading.Timer(timeout_s, kill_stalled_worker)
    timer.start()
    try:
        if reader.poll(timeout_s):
            data = _recv_json(reader)
            data["outcome"] = _decode_outcome(data["outcome"])
            return SandboxRunResult(**data)
        reason = "timeout"
    except (EOFError, OSError, TypeError, KeyError, ValueError, OverflowError, RecursionError):
        reason = "timeout" if time.perf_counter() - t0 >= timeout_s else "sandbox_crash"
    finally:
        timer.cancel()
        timer.join()
        reader.close()
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=1.0)
    return SandboxRunResult(
        outcome=SkillOutcome(ok=False, fail_code=reason, message=f"Sandbox failure: {reason}"),
        duration_s=time.perf_counter() - t0,
    )
