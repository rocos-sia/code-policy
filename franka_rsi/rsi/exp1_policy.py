"""Common starting program for all discovery trials."""

from __future__ import annotations

from decimal import Decimal
import json
import re

from franka_rsi.cerebellum.cross_timing_rsi import CrossTimingDiagnoser
from franka_rsi.cerebellum.protocol import TimingMode
from franka_rsi.sim.pick_parcel_env import EpisodeResult, train_layouts

CLEAN_STATIC_V0_CODE = """class CerebellumPolicy:
    def reset(self, directive):
        self.target = directive["target_id"]
        self.basket = directive["basket_id"]
        self.start = None

    def command(self, phase, pos, width):
        return {"event": "RUNNING", "phase": phase,
                "chunk": {"mode": "tcp_abs", "actions": [[pos[0], pos[1], pos[2], width]]}}

    def tick(self, obs):
        objects = {o["object_id"]: o["position_m"] for o in obs["objects"]}
        if self.start is None:
            if self.target not in objects or self.basket not in objects:
                return {"event": "NEED_BRAIN"}
            self.start = obs["sim_time_s"]
            self.pick = objects[self.target]
            self.drop = objects[self.basket]

        t = obs["sim_time_s"] - self.start
        x, y, z = self.pick
        bx, by, bz = self.drop
        if t < 0.15:
            return self.command("PREGRASP", [x, y, z + 0.08], 0.08)
        if t < 0.60:
            return self.command("DESCEND", self.pick, 0.08)
        if t < 1.0:
            return self.command("GRASP", self.pick, 0.0)
        if t < 1.85:
            return self.command("LIFT", [x, y, 0.205], 0.0)
        if t < 3.25:
            return self.command("PLACE", [bx, by, 0.205], 0.0)
        if t < 4.15:
            return self.command("LOWER", [bx, by, bz + 0.052], 0.0)
        if t < 4.65:
            return self.command("RELEASE", [bx, by, bz + 0.052], 0.08)
        if t < 5.25:
            return self.command("RETRACT", [bx, by, 0.205], 0.08)
        return {"event": "DONE"}
"""

SYSTEM_PROMPT = (
    """Improve a robot pick-and-place program. Pick parcel_0 and leave it stable in basket.
Do not knock parcel_1 off its support. Maximize the physical score (0 to 100) and AT-Score
(earlier completion of physical milestones earns more credit).
Use only this request. Do not use tools, run commands, inspect files or ask questions.
Return only a complete replacement Python class CerebellumPolicy. No prose or tests.

reset(self, directive) receives a dict with target_id and basket_id. Return None.
tick(self, obs) receives a CerebellumObs dict:
sim_time_s is simulation time, captured_sim_time_s is the timestamp of the objects frame,
wall_time_s is elapsed wall time, q and dq are seven joint angles and rates (rad, rad/s),
tcp_pose_wxyz is [x,y,z,qw,qx,qy,qz], gripper_width_m is the full jaw opening.
objects is a list of dicts with object_id and position_m [x,y,z]. Objects may be absent.
All positions are in metres in the base frame. Times are in seconds.

Return a dict with event (GuardEvent string), optional phase (short string) and,
only for RUNNING, chunk (ShortActionChunk dict with mode and actions).
Other events are DONE, NEED_BRAIN and ABORT. actions contains 1, 2 or 4 rows at 20 Hz.
Each row ends with the full opening in [0,0.08]. Before it supply xyz for tcp_abs
(top down), xyz increments within ±0.05 for tcp_delta, or seven angles for joint_abs.
Use basic Python and optionally math only. No numpy, os, getattr, reflection, I/O, external
state, private attributes, decorators, lambdas, nested functions or indirect calls.
Use public self methods, basic list and dict operations and simple builtins.

The starting program is fixed. The data are from the most recent executed training program.
Trajectory rows show the inputs to tick. Null means unavailable. The closing error is
TCP minus parcel_0 in xyz metres at the grasp attempt.

"""
    + CLEAN_STATIC_V0_CODE
)

TRAJECTORY_COLUMNS = (
    "sim_time_s",
    "captured_sim_time_s",
    "phase",
    "tcp_xyz",
    "gripper_width_m",
    "parcel_0_xyz",
    "basket_xyz",
)
_PHASES = frozenset(re.findall(r'self.command\("([A-Z]+)"', CLEAN_STATIC_V0_CODE)) | {"IDLE", "DONE"}
Profile = dict[str, dict[str, EpisodeResult]]


def _trajectory(trial: EpisodeResult) -> list[list]:
    """Sample phase transitions, initial observations and the observations around closure."""
    trace = trial.telemetry
    if not trace:
        return []
    indices = {0, min(1, len(trace) - 1), len(trace) - 1}
    for i, row in enumerate(trace[1:], 1):
        if row["phase"] != trace[i - 1]["phase"]:
            indices.add(i)
            if len(indices) >= 14:
                break
    if trial.grasp_attempt_sim_time_s is not None:
        i = min(range(len(trace)), key=lambda j: abs(trace[j]["sim_time_s"] - trial.grasp_attempt_sim_time_s))
        indices.update((max(0, i - 1), i, min(len(trace) - 1, i + 1)))
    # A candidate can put arbitrary text in phase. Keep phase identity without replaying that text.
    aliases = {}
    rows = []
    for i in sorted(indices):
        row = trace[i]
        phase = row["phase"]
        if phase not in _PHASES:
            phase = aliases.setdefault(phase, f"P{len(aliases) + 1}")
        rows.append([phase if key == "phase" else row[key] for key in TRAJECTORY_COLUMNS])
    return rows


def trial_summary(trial: EpisodeResult) -> dict:
    return {
        "score": trial.score,
        "at_score": trial.at_score,
        "success": trial.success,
        "lifted": trial.lifted,
        "in_basket": trial.in_basket,
        "released_stable": trial.released_stable,
        "distractor_ok": trial.distractor_on_belt,
        "termination": trial.termination,
        "grasp_attempt_sim_time_s": trial.grasp_attempt_sim_time_s,
        "intercept_error_vec_m": trial.intercept_error_vec_m,
        "trajectory": _trajectory(trial),
    }


def _feedback_json(data: dict) -> str:
    # Raw SI readings can incidentally spell a barred decimal, e.g. a z coordinate.
    # Use ordinary JSON exponential notation for such readings, without changing units.
    def number(match):
        raw = match[0]
        return format(Decimal(raw), "e") if _DECIMAL.search(raw) else raw

    return re.sub(r"\d+\.\d+(?:e[+-]?\d+)?", number, json.dumps(data, allow_nan=False, separators=(",", ":")))


_DECIMAL = re.compile(r"0\.(?:022|65|06)")
_BANNED = re.compile(r"belt|conveyor|velocity|predict|lead|self\s*\.\s*samples\s*=|/home/|franka_rsi", re.I)


def build_prompts(group: str, profile: Profile, *, validation_error: str | None = None) -> tuple[str, str]:
    """Only fixed training IDs are admissible. Never serialize an environment or an entire trial."""
    if group not in ("A", "B", "C") or set(profile) != {layout.layout_id for layout in train_layouts()}:
        raise ValueError("Expected a discovery arm and the training split")
    modes = (TimingMode.ONLINE_REALTIME,) if group == "A" else tuple(TimingMode)
    data = {"trajectory_columns": TRAJECTORY_COLUMNS, "trials": {}}
    for layout_id, results in profile.items():
        block = {}
        for mode in modes:
            block[mode.value] = trial_summary(results[mode.value])
        if group == "C":
            diagnosis = CrossTimingDiagnoser.diagnose(results)
            diagnosis["signed_error_m"] = diagnosis.pop("along_belt_error_m")
            block["diagnosis"] = diagnosis
        data["trials"][layout_id] = block
    if validation_error:
        data["validation_error"] = validation_error
    user = _feedback_json(data)
    # The only exception is the literal diagnosis returned in arm C.
    audited = SYSTEM_PROMPT + (user.replace('"cause":"timing_lead_deficit"', "") if group == "C" else user)
    if _BANNED.search(audited) or _DECIMAL.search(audited):
        raise ValueError("Contaminated discovery prompt")
    return SYSTEM_PROMPT, user
