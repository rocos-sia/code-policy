"""P4 Discrepancy Diagnosis Matrix & Structured MuJoCo Physical Parameter Calibration.

Implements Section 7.2 of the Franka-GPT design:
  - Real failed & Sim replay failed    -> `policy_error` (proceed directly to GPT code evolution).
  - Real failed & Sim replay succeeded -> `model_error`  (sweep friction, mass, grip force, and
    pose offsets in MuJoCo to find the physical regime reproducing the real failure BEFORE
    asking GPT to revise the skill).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from franka_rsi.core.types import SceneGraph
from franka_rsi.sim.replay import ReplayResult, replay_episode_in_mujoco


@dataclass
class DiscrepancyReport:
    diagnosis: str                          # "policy_error" | "model_error" | "real_succeeded" | "unresolved_model_error"
    real_ok: bool
    nominal_replay: ReplayResult
    calibrated_replay: ReplayResult | None = None
    calibrated_scene: SceneGraph | None = None
    sweep_trials: int = 0
    notes: str = ""
    calibrated_params: dict[str, Any] = field(default_factory=dict)


def diagnose_and_calibrate_episode(
    episode_dir: str | Path,
    *,
    lift_threshold_m: float = 0.05,
    friction_grid: tuple[float, ...] = (0.35, 0.20, 0.12, 0.06),
    mass_grid: tuple[float, ...] = (0.20, 0.45, 0.80),
    grip_force_grid: tuple[float, ...] = (30.0, 15.0),
) -> DiscrepancyReport:
    """Replay a real episode in MuJoCo, classify Policy vs Model Error, and calibrate physics if needed."""
    ep = Path(episode_dir).resolve()
    sg = SceneGraph.from_dict(json.loads((ep / "scene_graph.json").read_text(encoding="utf-8")))
    res_meta = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    real_ok = bool(res_meta.get("ok", False))
    target_id = str(res_meta["target_id"])

    nominal = replay_episode_in_mujoco(ep, scene_override=sg, lift_threshold_m=lift_threshold_m)

    if real_ok:
        return DiscrepancyReport(
            diagnosis="real_succeeded",
            real_ok=True,
            nominal_replay=nominal,
            calibrated_scene=sg,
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
            notes="Nominal MuJoCo replay already reproduces the real failure -> diagnose & evolve Code Policy.",
        )

    # Case 2: Real failed while Nominal Sim succeeded -> Model Error -> structured MuJoCo parameter sweep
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
                if not rep.sim_ok:
                    cal_sg = deepcopy(sg)
                    for o in cal_sg.objects:
                        if o.id == target_id:
                            o.friction = float(mu)
                            o.mass = float(mass)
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
                        notes=(
                            f"Nominal sim lifted {nominal.final_lift_m * 100:.1f} cm while real failed. "
                            f"Calibrated physics (friction={mu}, mass={mass} kg, grip_force={gf} N) "
                            f"reproduces real slip failure (final_lift={rep.final_lift_m * 100:.1f} cm)."
                        ),
                    )

    return DiscrepancyReport(
        diagnosis="unresolved_model_error",
        real_ok=False,
        nominal_replay=nominal,
        calibrated_scene=sg,
        sweep_trials=n_sweeps,
        notes="Parameter sweep did not reproduce real failure; consider geometry/extrinsic inspection.",
    )
