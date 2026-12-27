"""Public, opt-in L5 interventions on independent calibration scenes."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace

import numpy as np

from franka_rsi.cerebellum.protocol import ShortActionChunk, TimingMode
from franka_rsi.sim.mujoco_env import measure_sim_steps
from franka_rsi.sim.peg_in_hole_env import OBS_KEYS
from franka_rsi.sim.pick_parcel_env import LayoutSpec, PickParcelEnv

from . import dynamic_tools as dyn
from .body_memory import RobotBodyModel
from .contact_tools import ContactSkill
from .hidden_fault_suite import ConveyorSkill
from .l5_contact import compliant_skill
from .peg_in_hole_tools import branch_audit
from .tool_executor import _TEACHERS
from .toolbox import (ImprovementHistory, LearningDecision, LearningToolSpec,
                      RealizabilityCheck, SkillEvaluation)
from .vision_tasks import Session


PUBLIC_TOOLS = {
    "fit_visual_motion": "Calibrate camera and jaw timing at rest and fit signed curved motion online",
    "track_curvature": "Enable online acceleration and reversal tracking with existing calibration",
    "enable_wrench": "Check missing channels and commission wrist feedback with a guarded approach",
    "fit_compliant_search": "With wrench enabled, localize rim by taps and center during insertion",
}


class _Bench(PickParcelEnv):
    """Record public aperture crossing at servo rate during an empty close."""
    crossing = None

    def physics_step(self):
        super().physics_step()
        sample = self.get_state()
        if self.crossing is None and sample.gripper_width_m <= .038:
            self.crossing = sample.timestamp


def _calibrate(fault, limit, observe):
    # Only the fixture constructor consumes the hardware configuration. At reset
    # the stationary calibration target is directly below the home TCP.
    layout = LayoutSpec(belt_speed_m_s=0., brain_latency_s=0., camera_bias_xy_m=fault.camera_bias_xy_m,
                        extra_gripper_delay_s=fault.extra_gripper_delay_s)
    with closing(_Bench(TimingMode.ONLINE_REALTIME, layout=layout, measure_contacts=True,
                        budget_s=dyn.PROBE_MAX_STEPS / 200)) as env:
        obs = env.observe(env.capture())
        marker = next(o.position_m for o in obs.objects if o.object_id == "parcel_0")
        bias = tuple(a - b for a, b in zip(marker[:2], obs.tcp_pose_wxyz[:2]))
        close = ShortActionChunk("joint_abs", [[*obs.q, 0.]])
        steps = 0
        while env.crossing is None and steps < dyn.PROBE_MAX_STEPS:
            env.execute_chunk(close)
            steps += 10
        observe(dict(success=env.crossing is not None, peak_force_n=env.peak_contact_force_n, steps=steps))
        if env.crossing is None:
            raise ValueError("No aperture crossing measured")
        # The original controller already projects 60 ms for nominal closure.
        return RobotBodyModel(bias, max(0., env.crossing - .06), limit,
                              provenance="stationary camera and aperture"), steps


def _commission(obs):
    # Verify the real sensor channels in a guarded approach before a search.
    if not np.isfinite([obs[k] for k in OBS_KEYS[3:9]]).all():
        raise ValueError("Unusable wrench")
    return np.array([-obs["rx"], -obs["ry"], max(-.0005, .001 - obs["rz"])])


class LearningSession(Session):
    """Same initial validation and V4 transactions, extended via V3 tool specs."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("on_validation") is None:
            raise ValueError("L5 requires an audit observer")
        self.history = ImprovementHistory()
        super().__init__(*args, **kwargs)

    def bound(self, name):
        if name in PUBLIC_TOOLS:
            return super().bound("evaluate_skill") + (dyn.PROBE_MAX_STEPS if name == "fit_visual_motion" else 0)
        return super().bound(name)

    def tools(self):
        specs = {k: LearningToolSpec(k, (v["description"],), v["estimated_budget"]).to_dict()
                 for k, v in super().tools().items()}
        if not self.remaining.calls:
            return specs
        choices = []
        if self.case.family != "insertion":
            choices.extend(("fit_visual_motion", "track_curvature"))
        if self.case.family != "moving_grasp":
            choices.append("enable_wrench" if self.skill.contact.blind else "fit_compliant_search")
        tried = {e["tool"] for e in self.trace}
        for name in choices:
            cap = self.bound(name)
            if name not in tried and cap <= self.remaining.steps:
                specs[name] = LearningToolSpec(name, (PUBLIC_TOOLS[name],), cap).to_dict()
        return specs

    def public_state(self):
        state = super().public_state()
        m = self.metrics
        peak = m["max_peak_force_n"]
        state["current_metrics"] = dict(sr=m["sr"], safe_sr=m["safe_sr"], overload_rate=m["overload_rate"],
                                        max_peak_force_n=None if peak is None else peak / m["safe_peak_force_n"],
                                        safe_peak_force_n=1.)
        return state

    def _apply(self, name):
        skill = self.skill
        limit = skill.body.contact_force_limit_n
        if name == "enable_wrench":
            if not skill.contact.blind:
                raise ValueError("Wrench already enabled")
            return replace(skill, contact=ContactSkill(OBS_KEYS, "commission", _commission)), 0, {}
        if name == "fit_compliant_search":
            if skill.contact.blind:
                raise ValueError("Wrench required")
            return replace(skill, contact=compliant_skill(limit)), 0, {}
        if name in ("fit_visual_motion", "track_curvature"):
            body, steps = skill.body, 0
            params = skill.conveyor.params
            if name == "fit_visual_motion":
                body, steps = _calibrate(self.case.fault, limit, self._observe_probe)
                params = body.dynamic_params()
            tracker = ConveyorSkill(dict(params, track_curvature=1.))
            return replace(skill, body=body, motion=True, conveyor=tracker), steps, {"training_episodes": int(steps > 0)}
        candidate, steps, evidence = super()._apply(name)
        self._evidence = evidence
        return candidate, steps, evidence

    def _observe_probe(self, trial):
        self.on_validation(f"{self._tool}/probe/{self._probe_index}", [trial])
        self._probe_index += 1

    def execute(self, tool, rationale, *, exploration=False):
        self._tool, self._probe_index, self._evidence = tool, 0, {}

        def branch(steps, peak):
            self.on_validation(f"{tool}/branch/{self._probe_index}", [dict(steps=steps, peak_force_n=peak)])
            self._probe_index += 1

        with measure_sim_steps() as ticks, dyn.probe_audit(self._observe_probe), branch_audit(branch):
            super().execute(tool, rationale, exploration=exploration)
        row = self.trace[-1]
        if ticks[0] != row["training_steps"] + row["validation_steps"]:
            raise RuntimeError("Physical step ledger mismatch")
        i = len(self.trace) - 1
        keys = self.skill.conveyor.keys if self.case.family == "moving_grasp" else self.skill.contact.keys
        decision = LearningDecision(f"v{i}", f"v{row['parent']}" if i else None, tool, _TEACHERS.get(tool),
                                    rationale, keys, row["cap"])
        m = row["metrics"]
        check = (RealizabilityCheck.from_dict(self._evidence["realizability_check"])
                 if tool == "check_realizability" else None)
        evaluation = SkillEvaluation(check.teacher_sr if check else m["sr"], m["sr"],
                                     self._evidence.get("teacher", {}).get("intervention_rate", 0.),
                                     m.get("mean_depth_m", 0.), m["mean_peak_force_n"] or 0.,
                                     m["steps"] / m["n_trials"], row["accepted"], m["n_trials"])
        self.history = self.history.append(decision, evaluation, check, ticks[0])
