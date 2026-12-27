"""Read-only RUABench Panda catalogue, action conversion and local skill proxies.

Importing a checkout would also import its simulator stack. Read only the
catalogue and selected atomic YAML fields. Never import a task class or open
held-out instructions, layouts, task configs, demonstrations or results.
"""

from __future__ import annotations

from importlib.util import find_spec
import json
from numbers import Real
import os
from pathlib import Path

import numpy as np
import yaml

from franka_rsi.cerebellum.protocol import ShortActionChunk
from franka_rsi.core.frames import PANDA_Q_HI, PANDA_Q_LO, T_hand_tcp

from .task_registry import MuJoCoTaskEnv, TaskRegistry, UnifiedTaskSpec


_DEFAULT_ROOT = Path(
    "/home/rocos/.gemini/antigravity/brain/3c5b752a-f6a1-45db-9eed-3dd95338fca1/"
    "scratch/ruabench_research/RUABench"
)
_SNAPSHOT = Path(__file__).with_name("ruabench_snapshot.json")
_ATOMIC_COUNT = 32

# Each maps only a physical subskill. In particular a belt lift omits sorting
# or spelling, and the rod/slot proxies use the local peg and hole geometry.
# Values are (native family, public translational speed to transfer).
_EQUIVALENTS = {
    "C-TR-01": ("moving_grasp", "belt_speed_m_s"),
    "C-TR-02": ("moving_grasp", "belt_speed_m_s"),
    "W-U02": ("moving_grasp", "carrier_speed_m_s"),
    "WORD-ASSEMBLY-01": ("moving_grasp", "feed_speed_m_s"),
    "W-U03": ("insertion", None),
    "W-U17": ("assembly", "carrier_speed_m_s"),
}
# Local routing buckets for catalogue searches. A bucket alone never
# authorizes a rollout for an unrelated workflow (e.g. liquid dispensing).
_FAMILIES = {
    "target_selection": "moving_grasp",
    "motion_prediction": "moving_grasp",
    "precise_execution": "insertion",
    "reactive_control": "insertion",
    "long_horizon_compositional": "assembly",
}


def _root(root: str | Path | None) -> Path:
    return Path(root or os.environ.get("RUABENCH_ROOT") or _DEFAULT_ROOT).expanduser()


def _read_checkout(task_dir: Path, rows: list[dict]) -> None:
    """Refresh public fields in a fresh snapshot copy. Reject split/identity drift."""
    catalogue = json.loads((task_dir / "catalogue.json").read_text(encoding="utf-8"))
    panda = sorted((r for r in catalogue if r["number"] <= 42), key=lambda r: r["number"])
    if len(panda) != len(rows):
        raise ValueError("RUABench Panda catalogue changed, review the 32+10 split")
    for entry, row in zip(panda, rows):
        config = Path(entry["config"])
        workflow = config.parent.name.removesuffix("_single")
        primary = config.parent.parent.name
        # Pin before opening a file. Neither another embodiment nor a
        # renumbered composite may silently enter the atomic training set.
        expected = f"config/{row['capability_axes'][0]}/{row['workflow']}_single/task.yaml"
        if (entry["number"] != row["number"] or entry["task_id"] != row["ruabench_id"]
                or entry["config"] != expected):
            raise ValueError(f"RUABench catalogue mismatch at task {row['number']}")
        row["workflow"] = workflow
        row["capability_axes"][0] = primary
        if entry["number"] > _ATOMIC_COUNT:
            continue
        data = yaml.safe_load((task_dir / config).read_text(encoding="utf-8"))
        if data["task_id"] != entry["task_id"]:
            raise ValueError(f"RUABench task ID mismatch in {config}")
        # The pinned keys are an allowlist, excluding scene entities,
        # randomization, target IDs and any future privileged fields.
        for key, default in row["public_params"].items():
            source = data["overrides"]["runtime"] if key == "max_env_steps" else data["parameters"]
            value = source[key]
            if isinstance(default, list):
                valid = (type(value) is list and len(value) == len(default)
                         and all(type(x) is int for x in value))
            elif type(default) is bool:
                valid = type(value) is bool
            else:
                valid = type(value) in (int, float) and np.isfinite(value)
            if not valid:
                raise ValueError(f"Invalid public parameter {key} in {config}")
            row["public_params"][key] = value


def _spec(row: dict) -> UnifiedTaskSpec:
    # Keep RUABench's original vocabulary in the metadata. The local fifth
    # axis also covers composition, including locally generated workflows.
    axes = tuple(
        "long_horizon_compositional" if axis == "long_horizon_planning" else axis
        for axis in row["capability_axes"]
    )
    official_id = row["ruabench_id"]
    equivalent, _ = _EQUIVALENTS.get(official_id, (None, None))
    held_out = row["split"] == "compositional"
    # Local curriculum heuristic, unrelated to RUABench scores.
    tier = 5 if held_out else len(axes) + (len(row["skill_tags"]) >= 3) + (
        "long_horizon_compositional" in axes
    )
    return UnifiedTaskSpec(
        task_id=f"ruabench:{official_id}", source="ruabench_catalog",
        capability_axes=axes, domain_family=equivalent or _FAMILIES[axes[0]],
        difficulty_tier=tier, safe_peak_force_n=18.0,
        params={**row, "mujoco_equivalent": equivalent}, is_external_blind=held_out,
    )


def load_ruabench_catalog(root: str | Path | None = None) -> tuple[UnifiedTaskSpec, ...]:
    """Return 32 atomic + 10 held-out records in release order, offline if needed."""
    rows = json.loads(_SNAPSHOT.read_text(encoding="utf-8"))["tasks"]
    if (len(rows) != 42 or any(
        r["number"] != i or r["split"] != ("atomic" if i <= _ATOMIC_COUNT else "compositional")
        for i, r in enumerate(rows, 1)
    )):
        raise ValueError("Invalid RUABench Panda snapshot split")
    task_dir = _root(root) / "ruabench/task"
    if (task_dir / "catalogue.json").is_file():
        _read_checkout(task_dir, rows)
    return tuple(_spec(row) for row in rows)


def register_ruabench_tasks(
    registry: TaskRegistry, root: str | Path | None = None, *, include_compositional: bool = False,
) -> tuple[UnifiedTaskSpec, ...]:
    """Default to atomic workflows. Held-out records are catalogue-only."""
    specs = load_ruabench_catalog(root)
    selected = specs if include_compositional else specs[:_ATOMIC_COUNT]
    for spec in selected:
        registry.register(spec)
    return selected


def _pose(value) -> np.ndarray:
    pose = np.asarray(value, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("Expected a finite 4x4 transform")
    rot = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
            or np.linalg.det(rot) <= 0):
        raise ValueError("Expected a rigid transform")
    return pose


def _usd_bundle(assets: Path) -> bool:
    """Reject empty bundles, Git LFS pointers and incomplete downloads."""
    try:
        version = json.loads((assets / "ASSET_VERSION.json").read_text(encoding="utf-8"))
        with (assets / "robots/panda/panda_instanceable.usd").open("rb") as model:
            header = model.read(8)
    except (OSError, ValueError):
        return False
    return (isinstance(version, dict) and header.startswith((b"#usda", b"PXR-USDC"))
            and any((assets / "scenes/workcells").glob("*/configs/*.yaml")))


class RUABenchPandaAdapter:
    """Panda protocol adapter. Simulator availability is independent of local proxies."""

    def __init__(self, spec: UnifiedTaskSpec | None = None, root: str | Path | None = None):
        if spec is not None and spec.source != "ruabench_catalog":
            raise ValueError("Expected a RUABench catalogue task")
        self.spec = spec
        self.root = _root(root)

    def probe(self) -> dict:
        """Check local prerequisites without importing Isaac, downloading, or running it."""
        venv = self.root / ".venv-isaac"
        isaac = find_spec("isaacsim") is not None or (
            (venv / "bin/python").is_file()
            and any(venv.glob("lib/python*/site-packages/isaacsim/__init__.py"))
        )
        configured = os.environ.get("RUABENCH_USD_ASSETS", "").strip()
        assets = Path(configured).expanduser() if configured else self.root / "assets"
        usd = _usd_bundle(assets)
        catalogue = (self.root / "ruabench/task/catalogue.json").is_file()
        return {
            "status": "ready" if isaac and usd and catalogue else "unavailable_missing_assets",
            "isaac_sim": isaac, "usd_assets": usd, "catalogue": catalogue,
        }

    @property
    def status(self) -> str:
        return self.probe()["status"]

    @staticmethod
    def base_tcp_to_world_hand(T_world_base, T_base_tcp) -> np.ndarray:
        """Remove the 103.4 mm local +z offset exactly once."""
        return _pose(T_world_base) @ _pose(T_base_tcp) @ np.linalg.inv(T_hand_tcp())

    @staticmethod
    def world_hand_to_base_tcp(T_world_base, T_world_hand) -> np.ndarray:
        return np.linalg.inv(_pose(T_world_base)) @ _pose(T_world_hand) @ T_hand_tcp()

    @staticmethod
    def joint_abs(rows) -> np.ndarray:
        """Validate VLAAdapter's [H,8] absolute radians and full jaw aperture in m."""
        if isinstance(rows, ShortActionChunk):
            if rows.mode != "joint_abs":
                raise ValueError("Expected a joint_abs chunk")
            rows = rows.actions
        raw = np.asarray(rows, dtype=object)
        if (raw.ndim != 2 or raw.shape[1] != 8 or not 1 <= len(raw) <= 256
                or any(isinstance(x, bool) or not isinstance(x, Real) for x in raw.flat)):
            raise ValueError("Expected numeric joint_abs [H,8] with 1 <= H <= 256")
        actions = raw.astype(float)
        joints, widths = actions[:, :7], actions[:, 7]
        if (not np.isfinite(actions).all() or (joints < PANDA_Q_LO).any()
                or (joints > PANDA_Q_HI).any() or (widths < 0).any() or (widths > 0.08).any()):
            raise ValueError("Invalid Panda joint_abs angle or total gripper width")
        return actions

    def joint_abs_payload(self, rows) -> dict:
        """Encode one 20 Hz chunk for the single-arm InteractiveBridge."""
        return {"actions": [
            dict(robot_id="panda", kind="joint_abs", duration_s=0.05,
                 joint_names=[f"panda_joint{i}" for i in range(1, 8)],
                 values=row[:7].tolist(), gripper_width_m=float(row[7]))
            for row in self.joint_abs(rows)
        ]}

    def as_mujoco_env(self) -> MuJoCoTaskEnv:
        """Build a native subskill from a narrow parameter mapping only."""
        spec = self.spec
        if (spec is None or spec.is_external_blind or spec.params["split"] != "atomic"
                or spec.params["ruabench_id"] not in _EQUIVALENTS):
            raise ValueError("No MuJoCo equivalent for this RUABench task")
        family, speed_key = _EQUIVALENTS[spec.params["ruabench_id"]]
        # Give equal-speed workflows distinct, repeatable initial layouts.
        params = {"seed": 100 * (spec.params["number"] - 1)}
        if speed_key:
            speed = spec.params["public_params"][speed_key]
            if not -0.10 <= speed <= 0.10:
                raise ValueError("Public speed outside the local conveyor range")
            params["belt_speed_m_s"] = speed
        native = UnifiedTaskSpec(
            task_id=f"mujoco:{spec.task_id}", source="mujoco_native",
            capability_axes=spec.capability_axes, domain_family=family,
            difficulty_tier=spec.difficulty_tier, safe_peak_force_n=spec.safe_peak_force_n,
            params=params, is_external_blind=False,
        )
        return MuJoCoTaskEnv(native)

    def run(self, policy: str, *, trials: int = 3) -> tuple[dict, ...]:
        """Run a labelled MuJoCo equivalent only. Never generate an Isaac score."""
        status = self.status
        if self.spec is None or not self.spec.params["mujoco_equivalent"]:
            return ({"backend": "isaac_sim", "status": (
                "not_evaluated" if status == "ready" else status
            )},)
        results = self.as_mujoco_env().run(policy, trials=trials)
        return tuple({**row, "backend": "mujoco", "isaac_sim_status": status,
                      "ruabench_id": self.spec.params["ruabench_id"]} for row in results)
