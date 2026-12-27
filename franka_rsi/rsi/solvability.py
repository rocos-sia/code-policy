"""Two paired physical gates for course admission, with permanent negative evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import mujoco

from franka_rsi.sim.mujoco_env import measure_sim_steps

from .capability_kb import FailureKnowledgeBase
from .scene_generator import internal_scene, overlaps_blind
from .task_registry import MuJoCoTaskEnv, UnifiedTaskSpec


@dataclass(frozen=True, slots=True)
class SolvabilityReport:
    accepted: bool
    rejection_reason: Literal["trivial", "unsolvable", "blind_overlap", "physics_error"] | None
    baseline_safe_sr: float | None
    oracle_safe_sr: float | None
    oracle_peak_force_n: float | None
    sim_steps_spent: int


class SolvabilityVerifier:
    """Only the host may run the privileged arm. A blocked scene has no scores."""

    def __init__(self, kb: FailureKnowledgeBase, *, trials: int = 5, internal_only: bool = False):
        if type(trials) is not int or trials < 1:
            raise ValueError("Expected a positive trial count")
        self.kb = kb
        self.trials = trials
        self.internal_only = internal_only

    def verify(self, spec: UnifiedTaskSpec) -> SolvabilityReport:
        baseline, oracle = [], []
        error = None
        reason = None
        with measure_sim_steps() as ticks:
            try:
                if spec.is_external_blind or (not internal_scene(spec) if self.internal_only else overlaps_blind(spec)):
                    reason = "blind_overlap"
                else:
                    env = MuJoCoTaskEnv(spec)
                    baseline.extend(env.iter_trials("v0", trials=self.trials))
                    oracle.extend(env.iter_trials("oracle", trials=self.trials))
                    if not ticks[0] or ticks[0] != sum(t["steps"] for t in baseline + oracle):
                        raise RuntimeError("Physical step ledger mismatch")
            except (ValueError, RuntimeError, ArithmeticError, mujoco.FatalError) as exc:
                reason = "physics_error"
                error = f"{type(exc).__name__}: {exc}"

        def rate(rows):
            if len(rows) == self.trials:
                return sum(row["safe_success"] for row in rows) / self.trials
            return None

        initial, upper = rate(baseline), rate(oracle)
        if reason is None:
            if initial >= .50:
                reason = "trivial"
            elif upper < .80 or any(row.get("jammed") for row in oracle):
                reason = "unsolvable"
        report = SolvabilityReport(
            reason is None, reason, initial, upper,
            max((row["peak_force_n"] for row in oracle), default=None),
            ticks[0],
        )
        with self.kb.batch():
            self.kb.record_trials(spec, baseline, policy="v0")
            self.kb.record_trials(spec, oracle, policy="oracle")
            self.kb.record("rejected_scene" if reason else "screening", spec,
                           reason=reason, error=error, report=asdict(report), baseline=baseline, oracle=oracle)
        return report
