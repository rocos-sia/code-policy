"""P4 Deterministic MuJoCo replay of recorded real-robot control command streams (`cmd_stream.csv`).

Replays recorded `(q_cmd, gripper_width_m)` commands with timestamp-aligned simulation substeps
— NEVER overwriting joint measurements directly — to test whether current simulation physics
reproduces a real-world failure.
"""
from __future__ import annotations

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
                }
            )
    return rows


def replay_episode_in_mujoco(
    episode_dir: str | Path,
    *,
    scene_override: SceneGraph | None = None,
    friction_override: float | None = None,
    mass_override: float | None = None,
    grip_force_n: float = 30.0,
    target_xy_offset: tuple[float, float] = (0.0, 0.0),
    lift_threshold_m: float = 0.05,
) -> ReplayResult:
    """Replay an episode's `cmd_stream.csv` in MuJoCo with optional physical parameter overrides."""
    ep = Path(episode_dir).resolve()
    sg = deepcopy(scene_override) if scene_override is not None else SceneGraph.from_dict(
        json.loads((ep / "scene_graph.json").read_text(encoding="utf-8"))
    )
    res_meta = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    target_id = str(res_meta["target_id"])
    cmd_stream = load_cmd_stream_csv(ep / "robot" / "cmd_stream.csv")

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
        env = MuJoCoEnv(xml_path=built.world_xml, table_z_in_base=sg.table_height_m)
        q0 = np.asarray(sg.joint_positions, float) if len(sg.joint_positions) == 7 else Q_READY.copy()
        env.reset(q0, gripper_width_m=sg.gripper_width_m)

        p0 = env.get_object_pos(target_id)
        max_z = float(p0[2])
        dt = float(env.model.opt.timestep)

        prev_t = cmd_stream[0]["t"] if cmd_stream else 0.0
        for row in cmd_stream:
            t_cur = float(row["t"])
            dt_cmd = max(0.01, min(0.15, t_cur - prev_t)) if t_cur > prev_t else 0.02
            substeps = max(4, int(round(dt_cmd / dt)))
            prev_t = t_cur
            w = float(row["gripper_width_m"])
            env._grip_force_n = float(grip_force_n) if w < 0.015 else 0.0
            env._step_control(np.asarray(row["q_cmd"], float), w, substeps=substeps)
            z_cur = float(env.get_object_pos(target_id)[2])
            if z_cur > max_z:
                max_z = z_cur

        # Let object settle briefly after final command
        env.step_sim(50)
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
        )
