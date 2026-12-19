"""P4 Deterministic MuJoCo replay of recorded real-robot control command streams (`cmd_stream.csv`).

Hardening guarantees (P1-10, P1-11):
  - Rejects empty command streams explicitly (`replay_valid=False`, `fail_code="invalid_empty_replay"`).
  - Preserves recorded timestamp spacing without artificially stretching sub-10ms ticks by 18x,
    replays explicit `gripper` events, and records both `original_duration_s` and `replay_duration_s`.
  - Updates `peak_lift_m` across every settle step so `peak_lift_m >= final_lift_m` always holds.
"""

from __future__ import annotations

from contextlib import closing
from copy import deepcopy
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from franka_rsi.core.frames import Q_READY
from franka_rsi.core.types import SceneGraph
from franka_rsi.real2sim.scene_builder import build_mujoco_scene
from franka_rsi.sim.mujoco_env import MuJoCoEnv


@dataclass
class ReplayResult:
    sim_ok: bool
    target_id: str
    peak_lift_m: float
    final_lift_m: float
    final_obj_pos: list[float]
    final_gripper_width_m: float
    n_commands: int
    params_used: dict[str, Any]
    replay_valid: bool = True
    fail_code: str | None = None
    original_duration_s: float = 0.0
    replay_duration_s: float = 0.0
    timeline: str = "unknown"
    settle_duration_s: float = 0.0


def load_cmd_stream_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(
                {
                    "t": float(r["t"]),
                    "q_cmd": [float(r[f"q{i}"]) for i in range(1, 8)],
                    "gripper_width_m": float(r["gripper_width_m"]),
                    "gripper_force_n": float(r["gripper_force_n"])
                    if r.get("gripper_force_n") not in (None, "")
                    else None,
                    "event": str(r.get("event") or "joint"),
                    "velocity": [float(r[f"v{i}"]) for i in range(1, 8)] if r.get("v1") else None,
                }
            )
    return rows


def replay_episode_in_mujoco(
    episode_dir: str | Path,
    *,
    scene_override: SceneGraph | None = None,
    friction_override: float | None = None,
    mass_override: float | None = None,
    grip_force_n: float | None = None,
    target_xy_offset: tuple[float, float] = (0.0, 0.0),
    lift_threshold_m: float = 0.05,
) -> ReplayResult:
    """Replay an episode's `cmd_stream.csv` in MuJoCo with optional physical parameter overrides."""
    ep = Path(episode_dir).resolve()
    sg = (
        deepcopy(scene_override)
        if scene_override is not None
        else SceneGraph.from_dict(json.loads((ep / "scene_graph.json").read_text(encoding="utf-8")))
    )
    res_meta = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    target_id = str(res_meta["target_id"])
    mode = res_meta.get("execution_mode")
    timeline = res_meta.get("timeline", "synthetic" if mode == "shadow" else "recorded")

    def invalid(reason):
        return ReplayResult(
            False,
            target_id,
            0.0,
            0.0,
            [0.0] * 3,
            float(sg.gripper_width_m),
            0,
            {},
            replay_valid=False,
            fail_code=reason,
            timeline=timeline,
        )

    try:
        cmd_stream = load_cmd_stream_csv(ep / "robot" / "cmd_stream.csv")
    except (OSError, KeyError, TypeError, ValueError):
        return invalid("invalid_command_stream")
    if not cmd_stream:
        return invalid("invalid_empty_replay")
    times = np.asarray([r["t"] for r in cmd_stream])
    if not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0) or times[-1] - times[0] > 3600:
        return invalid("invalid_timestamps")
    if timeline not in ("recorded", "synthetic") or (mode == "real" and timeline != "recorded"):
        return invalid("invalid_timeline")
    if not any(o.id == target_id for o in sg.objects):
        return invalid("invalid_target")
    for row in cmd_stream:
        force = row["gripper_force_n"]
        if (
            not np.isfinite(row["q_cmd"]).all()
            or np.max(np.abs(row["q_cmd"])) > 2 * np.pi
            or row["event"] not in ("joint", "gripper")
            or not 0 <= row["gripper_width_m"] <= 0.08
            or (force is not None and not 0 <= force <= 70)
            or (row["velocity"] is not None and not np.isfinite(row["velocity"]).all())
        ):
            return invalid("invalid_command_stream")

    for o in sg.objects:
        if o.id == target_id:
            if friction_override is not None:
                o.friction = float(friction_override)
            if mass_override is not None:
                o.mass = float(mass_override)
            o.pose_wxyz[0] = float(o.pose_wxyz[0]) + float(target_xy_offset[0])
            o.pose_wxyz[1] = float(o.pose_wxyz[1]) + float(target_xy_offset[1])
            break

    with tempfile.TemporaryDirectory(prefix="franka_replay_") as td:
        built = build_mujoco_scene(sg, Path(td) / "replay_scene")
        with closing(MuJoCoEnv(xml_path=built.world_xml, table_z_in_base=sg.table_height_m)) as env:
            q0 = np.asarray(sg.joint_positions, float) if len(sg.joint_positions) == 7 else Q_READY.copy()
            env.reset(q0, gripper_width_m=sg.gripper_width_m, clear_estop=True)

            p0 = env.get_object_pos(target_id)
            max_z = float(p0[2])
            dt = float(env.model.opt.timestep)
            t_start = float(cmd_stream[0]["t"])
            t_end = float(cmd_stream[-1]["t"])
            orig_dur = max(0.0, t_end - t_start)

            elapsed_steps = 0
            prev_q = q0.copy()
            for idx, row in enumerate(cmd_stream):
                q_cmd = np.asarray(row["q_cmd"], float)
                w = row["gripper_width_m"]
                force = grip_force_n if grip_force_n is not None else row["gripper_force_n"]
                env._grip_force_n = (30.0 if force is None else force) if w < 0.015 else 0.0
                if timeline == "recorded":
                    # Zero-order hold until the next event. Multiple events can share a physics tick.
                    end = times[min(idx + 1, len(times) - 1)]
                    substeps = round((end - t_start) / dt) - elapsed_steps
                elif row["event"] == "gripper":
                    substeps = round(0.18 / dt)
                else:
                    substeps = round(max(0.014, float(np.max(np.abs(q_cmd - prev_q))) / 1.8) / dt)
                prev_q = q_cmd
                env._step_control(q_cmd, w, substeps=0)
                for _ in range(substeps):
                    env.step_sim()
                    max_z = max(max_z, float(env.get_object_pos(target_id)[2]))
                elapsed_steps += substeps

            # Track peak Z throughout final settle so peak_lift_m >= final_lift_m always holds
            for _ in range(50):
                env.step_sim(1)
                z_cur = float(env.get_object_pos(target_id)[2])
                if z_cur > max_z:
                    max_z = z_cur

            p1 = env.get_object_pos(target_id)
            peak_lift = max(0.0, max_z - float(p0[2]))
            final_lift = max(0.0, float(p1[2]) - float(p0[2]))
            sim_ok = (peak_lift >= float(lift_threshold_m)) and (final_lift >= 0.7 * float(lift_threshold_m))

            return ReplayResult(
                sim_ok=sim_ok,
                target_id=target_id,
                peak_lift_m=peak_lift,
                final_lift_m=final_lift,
                final_obj_pos=[round(float(v), 5) for v in p1],
                final_gripper_width_m=float(env.get_state().gripper_width_m),
                n_commands=len(cmd_stream),
                params_used={
                    "friction": friction_override,
                    "mass": mass_override,
                    "grip_force_n": grip_force_n,
                    "target_xy_offset": list(target_xy_offset),
                },
                replay_valid=True,
                fail_code=None if sim_ok else "replay_failed",
                original_duration_s=round(orig_dur, 5),
                replay_duration_s=elapsed_steps * dt,
                timeline=timeline,
                settle_duration_s=50 * dt,
            )
