"""One generation of paired policy improvement, with a deterministic reference proposer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import mujoco

from franka_rsi.agent.llm_client import LLMBackend, create_llm_backend, extract_python_code
from franka_rsi.sim.pick_parcel_env import EpisodeResult, PickParcelEnv
from .protocol import TimingMode
from .sandbox import CerebellumSandbox, validate_policy_code

# The two policies share the same time-based manipulation sequence. Only the
# target estimator changes. No clock mode, motion prior or referee state is available.
_POLICY = """class CerebellumPolicy:
    def reset(self, directive):
        self.target = directive["target_id"]
        self.basket = directive["basket_id"]
        self.start = None
        self.samples = []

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
        close_at = 0.65
        # ESTIMATOR
        x, y, z = self.pick
        bx, by, bz = self.drop
        if t < 0.15:
            return self.command("PREGRASP", [x, y, z + 0.08], 0.08)
        if t < close_at:
            return self.command("DESCEND", [x, y, z], 0.08)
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

STATIC_PICK_PARCEL_CODE = _POLICY.replace("        # ESTIMATOR\n", "")

_PREDICT = """if t <= close_at and self.target in objects:
            p = objects[self.target]
            stamp = obs["captured_sim_time_s"]
            self.samples.append((stamp, p))
            self.samples = self.samples[-6:]
            old_stamp, old = self.samples[0]
            dt = stamp - old_stamp
            if dt > 0.04:
                velocity = [(p[i] - old[i]) / dt for i in range(3)]
                reach = max(0.0, close_at - t) + 0.06
                horizon = obs["sim_time_s"] - stamp + reach
                self.pick = [p[i] + velocity[i] * horizon for i in range(3)]"""

PREDICTIVE_PICK_PARCEL_CODE = _POLICY.replace("# ESTIMATOR", _PREDICT)


@dataclass(frozen=True)
class Experiment:
    belt_speed_m_s: float = 0.022
    target_y_m: float = -0.10
    brain_latency_s: float = 2.0
    decision_latency_s: float = 0.01
    budget_s: float = 12.0
    virtual: bool = True


class CrossTimingDiagnoser:
    """Paired trials with identical layout, control code and latency within each profile."""

    def __init__(self, experiment: Experiment = Experiment()):
        self.experiment = experiment

    def rollout(self, code: str, mode: TimingMode, *, resident: bool) -> EpisodeResult:
        cfg = self.experiment
        with CerebellumSandbox(code) as policy:
            env = PickParcelEnv(
                mode,
                belt_speed_m_s=cfg.belt_speed_m_s,
                target_y_m=cfg.target_y_m,
                virtual=cfg.virtual,
                budget_s=cfg.budget_s,
            )
            try:
                return env.run(
                    policy,
                    brain_latency_s=0.0 if resident else cfg.brain_latency_s,
                    decision_latency_s=cfg.decision_latency_s,
                )
            finally:
                env.close()

    def evaluate(self, code: str, *, resident: bool = False) -> dict[str, EpisodeResult]:
        return {mode.value: self.rollout(code, mode, resident=resident) for mode in TimingMode}

    @staticmethod
    def diagnose(profile: dict[str, EpisodeResult]) -> dict:
        trials = [profile[mode.value] for mode in TimingMode]
        offline, _, _, rt = trials
        errors = [e.along_belt_error_m for e in trials]
        scores = [e.score for e in trials]
        latency = [max((t["decision_latency_s"] for t in e.telemetry), default=0) for e in trials]
        # Distinguish a growing signed miss from loss of a physically secured box.
        lost_lead = (
            all(v is not None for v in errors)
            and errors[-1] < -0.02
            and errors[-1] < errors[0] - 0.01
            and all(b <= a + 0.002 for a, b in zip(errors, errors[1:]))
        )
        if all(e.success for e in trials):
            cause = "none"
        elif not offline.success:
            cause = "contact_slip" if offline.lifted else "geometry_logic_error"
        elif rt.score < offline.score and lost_lead and not rt.lifted:
            cause = "timing_lead_deficit"
        elif any(e.lifted and not e.released_stable for e in trials):
            cause = "contact_slip"
        elif max(latency) >= 0.05 or rt.termination == "budget":
            cause = "blocking_decision_overhead"
        else:
            cause = "geometry_logic_error"
        return dict(
            cause=cause,
            modes=[mode.value for mode in TimingMode],
            scores=scores,
            along_belt_error_m=errors,
            max_decision_latency_s=latency,
        )


def _mock_proposer(system_prompt: str, user_prompt: str) -> str:
    """Rule-based edit selected by evidence, with no access to the simulator."""
    task = json.loads(user_prompt)
    if task["diagnosis"]["cause"] == "timing_lead_deficit":
        return PREDICTIVE_PICK_PARCEL_CODE
    return task["parent"]


_PROMPT = """Improve the supplied Panda pick-and-place policy using the paired diagnosis.
Return only a complete Python CerebellumPolicy class. Keep reset(self, directive), tick(self, obs)
and the parent's JSON dict schemas, 20 Hz top-down tcp_abs actions [x,y,z,total_width_m].
Width is in [0,0.08]. Only math imports and basic Python calculations are available.
The new policy is resident before frame one. It must also pass with the original startup delay.
Estimate velocity online from several position_m and captured_sim_time_s pairs. Predict the
position at first finger contact using frame age and remaining approach time, correcting
throughout approach. Retain the lift and placement sequence. No hardcoded speed, mode,
layout or access to evaluator feedback. If observations are missing, fail safely."""


def _gate(before: dict[str, EpisodeResult], after: dict[str, EpisodeResult], delayed: EpisodeResult) -> dict:
    rt = TimingMode.ONLINE_REALTIME
    checks = {
        f"{m.value}_nonregression": after[m].score >= before[m].score
        and (not before[m].success or after[m].success)
        for m in TimingMode
    }
    checks.update(
        completed=all(r.termination == "DONE" for r in after.values()),
        realtime_gain=after[rt].score >= before[rt].score + 25,
        anytime_gain=after[rt].at_score >= before[rt].at_score + 10,
        physical_success=after[rt].success and after[rt].released_stable and after[rt].distractor_on_belt,
        matched_delay_success=delayed.success,
        intercept=all(
            r.along_belt_error_m is not None and abs(r.along_belt_error_m) < 0.01
            for r in (after[rt], delayed)
        ),
    )
    return checks


def _markdown(report: dict) -> str:
    cfg = report["experiment"]
    lines = [
        "# Pick Parcel cross-timing regression",
        "",
        f"Backend `{report['backend']}` · MuJoCo {report['mujoco']} · "
        f"Diagnosis `{report['diagnosis']['cause']}` · **{'PASS' if report['accepted'] else 'REJECT'}**",
        "",
        f"Clock {'virtual' if cfg['virtual'] else 'monotonic'}, budget {cfg['budget_s']} s, "
        f"belt {cfg['belt_speed_m_s']} m/s, per-tick delay {cfg['decision_latency_s']} s.",
        "",
        f"v0 waits {cfg['brain_latency_s']} s on frame one. v1 is resident. "
        "Both additional controls run at 1× with the startup conditions exchanged.",
        "",
        "Each SR entry is a single trial. Negative error means behind the parcel. "
        "Offline AT-Score is a local diagnostic. These are simplified MuJoCo trials.",
        "",
        "| Policy | Timing | SR | Score | AT-Score | Along belt (mm) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key in ("v0", "v1", "controls"):
        for name, trial in report[key].items():
            error = trial["along_belt_error_m"]
            mm = "n/a" if error is None else f"{1000 * error:.6f}"
            lines.append(
                f"| {key} | {name} | {int(trial['success']):d} | {trial['score']} | "
                f"{trial['at_score']:.6f} | {mm} |"
            )
    lines += ["", "## Gate", ""]
    for check, passed in report["checks"].items():
        lines.append(f"- [{'x' if passed else ' '}] {check}")
    if report.get("error"):
        lines.append("See the rejection reason in report.json.")
    return "\n".join(lines) + "\n"


class CerebellumEvolutionEngine:
    """Sim-only policy improvement. Never register, import or deploy candidate source."""

    def __init__(
        self,
        backend: str | LLMBackend = "mock",
        *,
        model: str | None = None,
        experiment: Experiment = Experiment(),
    ):
        if isinstance(backend, str):
            kwargs = {"handler": _mock_proposer} if backend == "mock" else {"model": model}
            backend = create_llm_backend(backend, **kwargs)
        self.llm = backend
        self.diagnoser = CrossTimingDiagnoser(experiment)

    def run(self, output_dir: str | Path) -> dict:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        report = dict(
            backend=self.llm.name,
            mujoco=mujoco.__version__,
            experiment=asdict(self.diagnoser.experiment),
            diagnosis={"cause": "incomplete_profile"},
            v0={},
            v1={},
            controls={},
            checks={},
            accepted=False,
            parent_code=STATIC_PICK_PARCEL_CODE,
        )
        try:
            before = self.diagnoser.evaluate(STATIC_PICK_PARCEL_CODE)
            report["v0"] = {m: asdict(r) for m, r in before.items()}
            report["diagnosis"] = self.diagnoser.diagnose(before)
            request = dict(parent=STATIC_PICK_PARCEL_CODE, diagnosis=report["diagnosis"])
            response = self.llm.complete(_PROMPT, json.dumps(request), temperature=0)
            code = extract_python_code(response.text)
            report.update(model=response.model, candidate_code=code, usage=response.usage)
            violations = validate_policy_code(code)
            if violations:
                raise ValueError("; ".join(violations))
            after = self.diagnoser.evaluate(code, resident=True)
            report["v1"] = {m: asdict(r) for m, r in after.items()}
            report["candidate_diagnosis"] = self.diagnoser.diagnose(after)
            # Factorial controls isolate prediction and startup latency at 1x.
            rt = TimingMode.ONLINE_REALTIME
            delayed = self.diagnoser.rollout(code, rt, resident=False)
            resident = self.diagnoser.rollout(STATIC_PICK_PARCEL_CODE, rt, resident=True)
            report["controls"] = dict(v1_with_delay=asdict(delayed), v0_resident=asdict(resident))
            report["checks"] = _gate(before, after, delayed)
            report["accepted"] = all(report["checks"].values())
        except (ValueError, RuntimeError, TimeoutError) as exc:
            report["error"] = str(exc)
        (out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (out / "report.md").write_text(_markdown(report), encoding="utf-8")
        return report
