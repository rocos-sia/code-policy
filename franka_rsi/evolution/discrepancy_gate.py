"""P4 Discrepancy Diagnosis Matrix & Structured MuJoCo Physical Parameter Calibration.

Hardening guarantees (P1-11, P1-12):
  - Rejects Shadow / `no_robot` dry-run episodes from real-world physical calibration
    (`diagnosis="invalid_shadow_episode"`, `allow_evolution=False`).
  - Rejects empty/invalid replays explicitly (`diagnosis="invalid_episode"`, `allow_evolution=False`)
    instead of misclassifying them as `policy_error`.
  - Blocks promotion/evolution on `unresolved_model_error` (`calibrated_scene=None`, `allow_evolution=False`).
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import csv
import json
import numpy as np
from pathlib import Path
from typing import Any

from franka_rsi.core.types import SceneGraph
from franka_rsi.sim.replay import ReplayResult, load_cmd_stream_csv, replay_episode_in_mujoco


@dataclass
class DiscrepancyReport:
    diagnosis: str  # "policy_error" | "model_error" | "real_succeeded" | "unresolved_model_error" | "invalid_episode" | "invalid_shadow_episode"
    real_ok: bool
    nominal_replay: ReplayResult
    calibrated_replay: ReplayResult | None = None
    calibrated_scene: SceneGraph | None = None
    sweep_trials: int = 0
    notes: str = ""
    calibrated_params: dict[str, Any] = field(default_factory=dict)
    allow_evolution: bool = False


def _verified_gripper(robot, cmds, feedback, fail_code):
    """Match each host command to its event and a subsequent measured state."""
    events = json.loads((robot / "gripper_events.json").read_text())
    grips = [c for c in cmds if c["event"] == "gripper"]
    if not isinstance(events, list) or len(events) != len(grips):
        return False
    if fail_code == "grasp_slip" and (feedback[-1, 2] or not grips or grips[-1]["gripper_width_m"] >= 0.015):
        return False
    last_hand = None
    for row in cmds:
        if row["event"] == "gripper":
            last_hand = row
        elif last_hand and any(row[key] != last_hand[key] for key in ("gripper_width_m", "gripper_force_n")):
            return False
    fields = ("t", "requested_width_m", "requested_force_n", "measured_width_m")
    closed = False
    for i, (cmd, event) in enumerate(zip(grips, events)):
        if not isinstance(event, dict) or any(
            type(event.get(key)) not in (float, int) or not np.isfinite(event[key]) for key in fields
        ):
            return False
        t, width, force, measured = (event[key] for key in fields)
        if (
            t != cmd["t"]
            or width != cmd["gripper_width_m"]
            or force != cmd["gripper_force_n"]
            or not 1 <= force <= 70
            or not 0 <= measured <= 0.08
        ):
            return False
        # A blocking grasp may span several samples. Never borrow feedback
        # across another hand command or count a closure preceding this command.
        start = np.searchsorted(feedback[:, 0], t)
        end = np.searchsorted(feedback[:, 0], grips[i + 1]["t"]) if i + 1 < len(grips) else len(feedback)
        samples = feedback[start:end]
        matches = np.abs(samples[:, 1] - measured) <= 0.001
        if width < 0.015:
            if (
                force <= 1
                or event.get("accepted_force_n") != force
                or not 0.00035 < measured < 0.08
                or not start
                or feedback[start - 1, 1] - measured < 0.001
                or not np.any(matches & (samples[:, 2] == 1) & (samples[:, 1] <= feedback[start - 1, 1] - 0.001))
            ):
                return False
            closed = True
        elif abs(width - measured) > 0.006 or not np.any(matches & (samples[:, 2] == 0)):
            return False
    return closed


def _verified_feedback(ep, fail_code=None):
    """Check independent recorded feedback coverage before any physical attribution."""
    robot = ep / "robot"
    try:
        cmds = load_cmd_stream_csv(robot / "cmd_stream.csv")
        if len(cmds) < 2 or not any(c["event"] == "joint" for c in cmds):
            return False
        events = json.loads((ep / "execution/event_log.json").read_text())
        if not isinstance(events, list) or any(
            marker in str(events).lower()
            for marker in (
                "driver",
                "timeout",
                "estop",
                "exception",
                "fault",
                "cancel",
                "disconnect",
                "safety_reject",
            )
        ):
            return False
        for name, width in (("joint_states", 8), ("tcp_pose", 8), ("gripper_state", 3)):
            with (robot / f"{name}.csv").open() as f:
                rows = csv.reader(f)
                next(rows)
                data = np.asarray(list(rows), float)
            if (
                len(data) < 2
                or data.shape != (len(data), width)
                or not np.isfinite(data).all()
                or np.any(np.diff(data[:, 0]) <= 0)
                or data[0, 0] > cmds[0]["t"] + 0.05
                or data[-1, 0] < cmds[-1]["t"] - 0.05
            ):
                return False
            if name == "joint_states" and np.max(np.ptp(data[:, 1:], axis=0)) < 1e-6:
                return False
            if name == "tcp_pose" and (
                not np.allclose(np.linalg.norm(data[:, 4:], axis=1), 1.0, atol=0.001)
                or np.max(np.ptp(data[:, 1:4], axis=0)) < 1e-6
            ):
                return False
            if name == "gripper_state":
                if np.any((data[:, 1] < 0) | (data[:, 1] > 0.08)) or not np.isin(data[:, 2], [0, 1]).all():
                    return False
                return _verified_gripper(robot, cmds, data, fail_code)
        return False
    except (OSError, ValueError, KeyError, TypeError, StopIteration, OverflowError):
        return False


def diagnose_and_calibrate_episode(
    episode_dir: str | Path,
    *,
    lift_threshold_m: float = 0.05,
    friction_grid: tuple[float, ...] = (0.35, 0.20, 0.12, 0.06),
    mass_grid: tuple[float, ...] = (0.20, 0.45, 0.80),
    grip_force_grid: tuple[float, ...] = (30.0, 15.0),
    allow_shadow_episode: bool = False,
) -> DiscrepancyReport:
    """Replay a real episode in MuJoCo, classify Policy vs Model Error, and calibrate physics if needed."""
    ep = Path(episode_dir).resolve()
    try:
        sg = SceneGraph.from_dict(json.loads((ep / "scene_graph.json").read_text(encoding="utf-8")))
        res_meta = json.loads((ep / "result.json").read_text(encoding="utf-8"))
        if (
            not isinstance(res_meta, dict)
            or not isinstance(res_meta.get("target_id"), str)
            or not isinstance(res_meta.get("extra", {}), dict)
        ):
            raise ValueError("Malformed result metadata")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        invalid = ReplayResult(
            False, "", 0.0, 0.0, [], 0.0, 0, {}, replay_valid=False, fail_code="invalid_episode"
        )
        return DiscrepancyReport("invalid_episode", False, invalid, allow_evolution=False)
    real_ok = bool(res_meta.get("ok", False))
    target_id = str(res_meta["target_id"])
    extra = res_meta.get("extra") or {}
    exec_mode = res_meta.get("execution_mode")
    is_shadow = (exec_mode == "shadow") or bool(extra.get("shadow", False)) or bool(extra.get("no_robot", False))

    # Reject untrusted provenance before running any replay or parameter sweep.
    nominal = ReplayResult(
        False, target_id, 0.0, 0.0, [], 0.0, 0, {}, replay_valid=False, fail_code="invalid_episode"
    )

    # P1-11: Shadow / no_robot dry-runs carry no real contact physics evidence -> never calibrate from them
    if is_shadow:  # legacy allow_shadow_episode cannot authorize physical calibration
        return DiscrepancyReport(
            diagnosis="invalid_shadow_episode",
            real_ok=real_ok,
            nominal_replay=nominal,
            calibrated_scene=None,
            allow_evolution=False,
            notes="Episode originated from Shadow/no_robot dry-run without physical robot evidence; refusing calibration.",
        )

    if (
        exec_mode != "real"
        or extra.get("execution_mode", "real") != "real"
        or res_meta.get("timeline") != "recorded"
        or res_meta.get("safety_ok") is not True
        or type(res_meta.get("ok")) is not bool
        or res_meta.get("task_ok") is not real_ok
        or any(
            source.get(key)
            for source in (res_meta, extra)
            for key in ("driver_fault", "driver_error", "safety_rejects", "estop_latched", "timeout", "cancelled")
        )
        or extra.get("shutdown_confirmed", True) is not True
        or extra.get("shutdown_faults")
        or extra.get("task_type", "grasp") != "grasp"
        or res_meta.get("fail_code") not in ((None,) if real_ok else ("grasp_slip", "insufficient_lift"))
        or not _verified_feedback(ep, res_meta.get("fail_code"))
    ):
        return DiscrepancyReport(
            "invalid_episode",
            real_ok,
            nominal,
            allow_evolution=False,
            notes="Missing real feedback, unsafe execution or unsupported failure.",
        )
    nominal = replay_episode_in_mujoco(ep, scene_override=sg, lift_threshold_m=lift_threshold_m)

    # P1-11: Invalid / empty command streams cannot prove policy_error or model_error
    if not nominal.replay_valid:
        return DiscrepancyReport(
            diagnosis="invalid_episode",
            real_ok=real_ok,
            nominal_replay=nominal,
            calibrated_scene=None,
            allow_evolution=False,
            notes=f"Invalid replay ({nominal.fail_code}); cannot attribute failure to policy or physics model.",
        )

    if real_ok:
        return DiscrepancyReport(
            diagnosis="real_succeeded",
            real_ok=True,
            nominal_replay=nominal,
            calibrated_scene=sg,
            allow_evolution=False,
            notes="Real execution succeeded; no failure calibration required.",
        )

    # Case 1: Both Real and Nominal Sim failed -> Policy Error
    if not nominal.sim_ok:
        return DiscrepancyReport(
            diagnosis="policy_error",
            real_ok=False,
            nominal_replay=nominal,
            calibrated_replay=nominal,
            calibrated_scene=sg,
            allow_evolution=True,
            notes="Nominal MuJoCo replay already reproduces the real failure -> diagnose & evolve Code Policy.",
        )

    # Case 2: Real failed while Nominal Sim succeeded -> Model Error -> structured MuJoCo parameter sweep
    closes = [
        c
        for c in load_cmd_stream_csv(ep / "robot/cmd_stream.csv")
        if c["event"] == "gripper" and c["gripper_width_m"] < 0.015
    ]
    if not closes or not closes[-1]["gripper_force_n"]:
        return DiscrepancyReport("invalid_episode", real_ok, nominal, allow_evolution=False)
    n_sweeps = 0
    for mu in friction_grid:
        for mass in mass_grid:
            for gf in grip_force_grid:
                n_sweeps += 1
                rep = replay_episode_in_mujoco(
                    ep,
                    scene_override=sg,
                    friction_override=mu,
                    mass_override=mass,
                    grip_force_n=gf,
                    lift_threshold_m=lift_threshold_m,
                )
                if rep.replay_valid and not rep.sim_ok:
                    cal_sg = deepcopy(sg)
                    for o in cal_sg.objects:
                        if o.id == target_id:
                            o.friction = float(mu)
                            o.mass = float(mass)
                            o.extra["reference_grip_force_n"] = closes[-1]["gripper_force_n"]
                            o.extra["calibrated_grip_force_n"] = float(gf)
                            break
                    return DiscrepancyReport(
                        diagnosis="model_error",
                        real_ok=False,
                        nominal_replay=nominal,
                        calibrated_replay=rep,
                        calibrated_scene=cal_sg,
                        sweep_trials=n_sweeps,
                        calibrated_params={"friction": mu, "mass": mass, "grip_force_n": gf},
                        allow_evolution=True,
                        notes=(
                            f"Nominal sim lifted {nominal.final_lift_m * 100:.1f} cm while real failed. "
                            f"Candidate physics hypothesis (friction={mu}, mass={mass} kg, grip_force={gf} N) "
                            f"reproduces real slip failure (final_lift={rep.final_lift_m * 100:.1f} cm)."
                        ),
                    )

    # P1-12: Unresolved model discrepancy MUST block automatic policy promotion/evolution
    return DiscrepancyReport(
        diagnosis="unresolved_model_error",
        real_ok=False,
        nominal_replay=nominal,
        calibrated_scene=None,
        sweep_trials=n_sweeps,
        allow_evolution=False,
        notes="Parameter sweep did not reproduce real failure; blocking promotion until geometry/extrinsics are inspected.",
    )
