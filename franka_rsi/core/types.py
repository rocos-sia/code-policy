"""Strong-typed data contracts shared across perception, Real2Sim, MuJoCo, Franka, and GPT skills."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RobotState:
    """Canonical single-arm Franka state expressed in `panda_link0` (base) frame."""

    timestamp: float
    q: np.ndarray                          # (7,) rad, panda_joint1..7
    dq: np.ndarray                         # (7,) rad/s
    tcp_pose_base: np.ndarray              # (4, 4) T_{base <- tcp}
    gripper_width_m: float                 # [0.0, 0.08] m total opening width
    gripper_is_grasped: bool = False
    tau_ext: np.ndarray | None = None      # (7,) Nm estimated external joint torque
    wrench_ext: np.ndarray | None = None   # (6,) [fx, fy, fz, tx, ty, tz] in base frame


@dataclass
class MotionResult:
    """Result of a single motion command (`move_joints` / `move_tcp`)."""

    ok: bool
    reason: str                            # "ok" | "ik_fail" | "collision" | "safety_reject" | "stall" | "estop"
    final_tcp_err_m: float = 0.0
    final_rot_err_rad: float = 0.0
    steps: int = 0
    safety_rejects: int = 0


@dataclass
class SkillOutcome:
    """Standard return contract for all primitive, composite, and evolved GPT skills."""

    ok: bool
    fail_code: str | None = None           # None | "precondition_failed" | "ik_unreachable" | "grasp_slip" | "collision" | "timeout"
    message: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectNode:
    """Single scene object in `panda_link0` frame (`mass` and `friction` remain None unless calibrated)."""

    id: str
    type: str
    pose_wxyz: list[float]                 # [x, y, z, qw, qx, qy, qz] in panda_link0
    geometry: str                          # "box" | "cylinder" | "hollow_cylinder" | "mesh"
    dimensions: list[float]                # [dx, dy, dz] or [diameter_x, diameter_y, height] in m
    hollow: bool = False
    wall_thickness: float | None = None
    confidence: float = 1.0
    mass: float | None = None
    friction: float | None = None
    mesh_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneGraph:
    """Canonical `scene_graph.json` schema in `panda_link0` frame."""

    scene_id: str
    frame: str = "panda_link0"
    robot_type: str = "franka_panda"
    joint_positions: list[float] = field(default_factory=list)
    gripper_width_m: float = 0.08
    table_height_m: float = 0.0
    table_pose_wxyz: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    objects: list[ObjectNode] = field(default_factory=list)
    obstacles: list[ObjectNode] = field(default_factory=list)
    unobserved_regions: list[dict[str, Any]] = field(default_factory=list)
    robot_state_source: str = "unspecified"

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "frame": self.frame,
            "robot": {
                "type": self.robot_type,
                "state_source": self.robot_state_source,
                "joint_positions": [float(v) for v in self.joint_positions],
                "gripper_width": float(self.gripper_width_m),
            },
            "table": {
                "geometry": "plane",
                "pose": [float(v) for v in self.table_pose_wxyz],
                "height": float(self.table_height_m),
            },
            "objects": [asdict(o) for o in self.objects],
            "obstacles": [asdict(o) for o in self.obstacles],
            "unobserved_regions": list(self.unobserved_regions),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneGraph":
        robot = data.get("robot") or {}
        table = data.get("table") or {}
        if robot.get("state_source") == "fci":
            # Do not turn booleans, strings or missing fields into plausible measurements.
            joints = robot.get("joint_positions")
            if (
                not isinstance(joints, list)
                or len(joints) != 7
                or any(
                    type(v) not in (float, int)
                    for v in (*joints, robot.get("gripper_width"), table.get("height"))
                )
            ):
                raise ValueError("Missing or malformed FCI state")
        return cls(
            scene_id=str(data["scene_id"]),
            frame=str(data.get("frame", "panda_link0")),
            robot_state_source=str(robot.get("state_source", "unspecified")),
            robot_type=str(robot.get("type", "franka_panda")),
            joint_positions=[float(v) for v in robot.get("joint_positions", [])],
            gripper_width_m=float(robot.get("gripper_width", 0.08)),
            table_height_m=float(table.get("height", 0.0)),
            table_pose_wxyz=[float(v) for v in table.get("pose", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])],
            objects=[ObjectNode(**o) for o in data.get("objects", [])],
            obstacles=[ObjectNode(**o) for o in data.get("obstacles", [])],
            unobserved_regions=list(data.get("unobserved_regions", [])),
        )
