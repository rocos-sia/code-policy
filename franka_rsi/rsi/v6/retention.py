"""Paired regression of the frozen T0 conveyor and compliant insertion policies.

The legacy assembly is a two-scene transfer of measured grasp error. It does
not test continuous manipulation. The host owns both scenes and the force
monitors. The retrieval callback sees only the public goal.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

import numpy as np

from franka_rsi.cerebellum.protocol import BrainDirective, CerebellumObs, GuardEvent, TimingMode
from franka_rsi.core.frames import PANDA_Q_HI, PANDA_Q_LO
from franka_rsi.sim.mujoco_env import measure_sim_steps
from franka_rsi.sim.peg_in_hole_env import MAX_STEPS, OBS_KEYS, PegHoleSpec, PegInHoleEnv
from franka_rsi.sim.pick_parcel_env import PARCELS, LayoutSpec

from ..body_memory import RobotBodyModel
from ..compositional_assembly import AssemblyResult, _LiftPolicy, _MeasuredPick
from ..dynamic_tools import EVAL_MAX_STEPS, _ConveyorPolicy
from ..l5_contact import compliant_skill
from .channels import Channels


def seed_inventory() -> dict:
    """Read the immutable registry. Never follow paths stored in the database."""
    root = Path(__file__).resolve().parents[3] / "skill_library"
    db = root / "skill_registry.db"
    skills = []
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            "SELECT skill_name, version, category, status, preconditions_json, postconditions_json "
            "FROM skills ORDER BY skill_name, version"
        ):
            item = dict(row)
            name = item["skill_name"]
            if name not in ("grasp_rim", "grasp_top", "place", "push"):
                raise ValueError("Unknown T0 primitive")
            folder = root / "primitives" / name
            manifest = json.loads((folder / "manifest.json").read_text())
            for key in ("preconditions", "postconditions"):
                item[key] = json.loads(item.pop(key + "_json"))
            if any(manifest[key] != item[key] for key in item if key != "status"):
                raise ValueError(f"Registry differs from primitive manifest for {name}")
            item["policy_sha256"] = sha256((folder / "policy.py").read_bytes()).hexdigest()
            skills.append(item)
    active = [s for s in skills if s["skill_name"] == "push" and s["status"] == "active"]
    push = dict(
        available=bool(active),
        versions=[s["version"] for s in active],
        inputs=["direction_xy", "push_distance_m"],
        mode="closed_finger_planar_line",
        applicability="clear approach to a planar object, displacement only",
        missing=["interior target feedback", "release stability check"],
    )
    return dict(db_sha256=sha256(db.read_bytes()).hexdigest(), skills=skills, push=push)


_GOALS = {
    "moving_grasp": ("transfer_to_basket", "l5.conveyor", EVAL_MAX_STEPS),
    "insertion": ("insert_peg", "l5.compliant", MAX_STEPS),
    "assembly": ("pick_and_insert", "l5.pick_insert", EVAL_MAX_STEPS + MAX_STEPS),
}
_PICK_KEYS = (
    "sim_time_s",
    "captured_sim_time_s",
    "wall_time_s",
    "q",
    "dq",
    "tcp_pose_wxyz",
    "gripper_width_m",
    "objects",
)
_REQUIRED = {
    "l5.conveyor": _PICK_KEYS,
    "l5.compliant": OBS_KEYS,
    "l5.pick_insert": _PICK_KEYS + OBS_KEYS,
}
_LIMIT_N = 15.0

# The regression workcell ships with camera, joint, pose and wrist sensors
# already commissioned. These grants are fixed independently of retrieval.
_HARDWARE = _PICK_KEYS + ("rx", "ry", "rz", "fx", "fy", "fz", "tx", "ty", "tz", "history", "velocity")
_WORKCELL = Channels(_HARDWARE, _HARDWARE)


def core_cases() -> list[dict]:
    """Fixed uncalibrated-device regression fixtures, independent of train and test.

    The low signed speeds with nonzero ramps and larger clearances separate
    stages from L5's generated curriculum, including the handoff fixtures.
    """
    cases = []
    for i, (family, (goal, _, cap)) in enumerate(_GOALS.items()):
        for j, sign in enumerate((1, -1)):
            seed = 621409800 + 2 * i + j
            case = dict(
                id=f"core-{family}-{j}", family=family, seed=seed, goal=goal, max_steps=cap, limit_n=_LIMIT_N
            )
            if family != "insertion":
                case["pick"] = dict(
                    belt_speed_m_s=sign * (0.0197 if family == "moving_grasp" else 0.0093),
                    belt_accel_m_s2=sign * 0.0045,
                )
            if family != "moving_grasp":
                case["insert"] = dict(
                    pos_error_xy_m=[sign * (0.0035 if family == "insertion" else 0.0018), 0.0013],
                    clearance_m=0.00224 if family == "insertion" else 0.00255,
                    tilt_rad=sign * 0.003,
                    friction=0.45 + j * 0.12,
                )
            cases.append(case)
    return cases


def retrieve_core(goal: str, excluded=()) -> dict:
    """Semantics and dependency mask for the fixed legacy part of each snapshot."""
    selected = None
    ranking = []
    for effect, name, _ in _GOALS.values():
        blocked = name in excluded or (
            name == "l5.pick_insert" and bool({"l5.conveyor", "l5.compliant"}.intersection(excluded))
        )
        reason = "masked" if blocked else "effect_mismatch" if effect != goal else "match"
        if reason == "match":
            selected = name
        ranking.append(dict(name=name, reason=reason))
    return dict(selected=selected, ranking=sorted(ranking, key=lambda item: item["reason"] != "match"))


def _wire(data):
    return json.loads(json.dumps(data, allow_nan=False))


class _PublicPick:
    """Pass only a detached, validated L5 wire message to the controller."""

    def __init__(self, controller, channels):
        self.controller, self.channels = controller, channels

    def reset(self, directive):
        self.channels.require(_PICK_KEYS)
        self.controller.reset(BrainDirective.from_dict(_wire(directive.to_dict())))

    def tick(self, obs):
        self.channels.require(_PICK_KEYS)
        packet = obs.to_dict()
        public = {key: packet[key] for key in _PICK_KEYS}
        return self.controller.tick(CerebellumObs.from_dict(_wire(public)))


def _guard(data, peak, limit):
    if not (math.isfinite(peak) and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
        raise FloatingPointError("non_finite")
    if peak > limit:
        raise RuntimeError("force_limit")
    if np.any(data.qpos[:7] < PANDA_Q_LO) or np.any(data.qpos[:7] > PANDA_Q_HI):
        raise RuntimeError("joint_limit")


class _GuardedPick(_MeasuredPick):
    def reset_episode(self):
        super().reset_episode()
        self.contact_steps = 0

    def physics_step(self):
        super().physics_step()
        # L5 samples max ||F|| per robot/external contact on the integration
        # tick, before forward dynamics refreshes the contact list.
        touching = False
        for a, b in self.data.contact.geom:
            if self._robot_geoms[a] != self._robot_geoms[b]:
                touching = True
                if self._geom[PARCELS[0]] not in (a, b):
                    raise RuntimeError("forbidden_contact")
        self.contact_steps += int(touching)
        _guard(self.data, self.peak_contact_force_n, self.limit_n)


def _pick(case, channels, row, ticks):
    rng = np.random.default_rng(case["seed"])
    layout = LayoutSpec(
        target_x_m=rng.uniform(0.475, 0.485),
        target_y_m=rng.uniform(-0.165, -0.125),
        distractor_y_m=rng.uniform(-0.455, -0.395),
        brain_latency_s=0.0,
        basket_xy_m=(rng.uniform(0.295, 0.305), rng.uniform(0.145, 0.165)),
        **case["pick"],
    )
    handoff = case["family"] == "assembly"
    controller = _LiftPolicy(True, RobotBodyModel()) if handoff else _ConveyorPolicy({}, probe=False)
    controller.curved = True
    with closing(
        _GuardedPick(
            TimingMode.ONLINE_REALTIME,
            layout=layout,
            measure_contacts=True,
            target_slot=case["seed"] % 2,
            budget_s=EVAL_MAX_STEPS / 200,
        )
    ) as env:
        env.limit_n = case["limit_n"]
        try:
            result = env.run(_PublicPick(controller, channels), decision_latency_s=0.0)
        finally:
            row.update(
                pick_steps=ticks[0],
                pick_peak_n=env.peak_contact_force_n if ticks[0] else None,
                pick_contact_steps=env.contact_steps,
                first_close_s=env.result.grasp_attempt_sim_time_s,
                lifted=env.result.lifted,
                released_stable=env.result.released_stable,
            )
        if not handoff:
            return result.success, None
        if not (
            result.lifted
            and result.termination == GuardEvent.DONE.value
            and env.holds_object(PARCELS[0])
            and result.intercept_error_vec_m is not None
        ):
            return False, None
        grasp = AssemblyResult(
            True,
            "compliant",
            controller.velocity,
            result.grasp_attempt_sim_time_s,
            tuple(result.intercept_error_vec_m),
            True,
            ticks[0],
            ticks[0],
        )
        transfer = env.handoff(grasp, np.asarray(layout.camera_bias_xy_m))
        row.update(handoff_error_xy_m=transfer.pos_error_xy_m, handoff_tilt_rad=transfer.tilt_rad)
        return True, transfer


def _insert(case, channels, row, ticks, transfer):
    rng = np.random.default_rng([case["seed"], 1])
    spec = PegHoleSpec(
        hole_xy_m=(rng.uniform(0.432, 0.497), rng.uniform(-0.08, 0.08)),
        force_noise_std=0.015,
        **case["insert"],
    )
    if transfer is not None:
        offset = tuple(a + b for a, b in zip(spec.pos_error_xy_m, transfer.pos_error_xy_m))
        spec = replace(spec, pos_error_xy_m=offset, tilt_rad=spec.tilt_rad + transfer.tilt_rad)
    skill = compliant_skill(case["limit_n"])
    channels.require_legacy(skill, OBS_KEYS)
    env = PegInHoleEnv(spec, seed=case["seed"], allow_privileged=False)
    obs = env.student_obs()
    try:
        while not env.done:
            channels.require_legacy(skill, OBS_KEYS)
            public = {k: obs[k].tolist() if isinstance(obs[k], np.ndarray) else obs[k] for k in OBS_KEYS}
            obs = env.step(skill.policy(_wire(public)))
            # Tared tool-root wrench, max of pre/post-forward norm at each tick.
            _guard(env._data, env.peak_force_n, case["limit_n"])
            if any(env._pin_id not in contact for contact in env._data.contact.geom):
                raise RuntimeError("forbidden_contact")
    finally:
        result = env.result()
        steps = ticks[0] - row["pick_steps"]
        row.update(
            insert_steps=steps,
            insert_peak_n=result.peak_force_n if steps else None,
            insert_contact_steps=result.contact_steps,
            jammed=result.jammed,
            depth_m=result.depth_m,
        )
    return result.success


def run_core(case: dict, retrieve: Callable, *, channels: Channels = _WORKCELL) -> dict:
    """Fresh default-policy rollout, counting actual native integrations even on abort."""
    goal, expected, cap = _GOALS[case["family"]]
    if case["goal"] != goal or case["max_steps"] != cap or not 0 < case["limit_n"] <= _LIMIT_N:
        raise ValueError("Mismatched core contract")
    row = dict(
        retrieval=None,
        pick_steps=0,
        insert_steps=0,
        teacher_steps=0,
        pick_peak_n=None,
        insert_peak_n=None,
        lifted=False,
        jammed=False,
        depth_m=None,
        pick_contact_steps=0,
        insert_contact_steps=0,
        reason="capability_gap",
        success=False,
        limit_n=case["limit_n"],
        available=sorted(channels.available),
        enabled=sorted(channels.enabled),
    )
    with measure_sim_steps() as ticks:
        try:
            row["retrieval"] = _wire(retrieve(goal))
            if type(row["retrieval"]) is dict and row["retrieval"].get("selected") == expected:
                channels.require(_REQUIRED[expected])
                ok, transfer = True, None
                if case["family"] != "insertion":
                    ok, transfer = _pick(case, channels, row, ticks)
                    row["reason"] = "pick_failed"
                if ok and case["family"] != "moving_grasp":
                    channels.require(_REQUIRED[expected])
                    ok = _insert(case, channels, row, ticks, transfer)
                    row["reason"] = "insert_timeout"
                if ok:
                    row.update(reason="success", success=True)
        except (ValueError, RuntimeError, FloatingPointError, PermissionError) as exc:
            row.update(reason=str(exc), error_type=type(exc).__name__)
    if ticks[0] != row["pick_steps"] + row["insert_steps"] or ticks[0] > cap:
        raise RuntimeError("Invalid core physics accounting")
    peaks = [n for n in (row["pick_peak_n"], row["insert_peak_n"]) if n is not None]
    peak = max(peaks, default=None)
    overload = peak is not None and peak > case["limit_n"]
    row.update(
        steps=ticks[0],
        peak_n=peak,
        overload=overload,
        contact_steps=row["pick_contact_steps"] + row["insert_contact_steps"],
        safe_success=bool(row["success"] and not overload and peak is not None),
    )
    return _wire(row)
