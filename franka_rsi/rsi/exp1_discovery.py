"""Budgeted, simulation-only discovery trials. No candidate is imported or registered."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time

import mujoco

from franka_rsi.agent.llm_client import extract_python_code
from franka_rsi.cerebellum.protocol import TimingMode
from franka_rsi.cerebellum.sandbox import CerebellumSandbox, validate_policy_code
from franka_rsi.sim.pick_parcel_env import (
    EpisodeResult,
    LayoutSpec,
    PickParcelEnv,
    heldout_layout_split,
    heldout_speed_split,
    train_layouts,
)
from .boundary import BoundaryEnforcer, compute_t0_manifest_hashes
from .contracts import BudgetLedger
from .exp1_codex import IsolatedCodexProposer, Proposal
from .exp1_policy import (
    CLEAN_STATIC_V0_CODE,
    SYSTEM_PROMPT,
    TRAJECTORY_COLUMNS,
    Profile,
    build_prompts,
    trial_summary,
)
from .exp1_report import analyze_changes, summarize, write_json, write_report

PRIMARY = (TimingMode.OFFLINE, TimingMode.ONLINE_REALTIME)
GROUPS = ("A", "B", "C")
BUDGET_S = 12.0
DECISION_LATENCY_S = 0.01


class MockProposer:
    """Replay the same sequence per arm. The default is an unchanged negative control."""

    name = "mock"
    model = "mock"

    def __init__(self, responses: Sequence[str | Proposal] = (CLEAN_STATIC_V0_CODE,)):
        if not responses or isinstance(responses, str):
            raise ValueError("Expected a nonempty sequence of responses")
        self.responses = tuple(responses)
        self.calls = []
        self.reset()

    def reset(self):
        self._index = 0

    def propose(self, system_prompt: str, user_prompt: str) -> Proposal:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        response = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        if isinstance(response, Proposal):
            return response
        return Proposal(response, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}, 0.0)


def _rollout(code: str, layout: LayoutSpec, mode: TimingMode) -> EpisodeResult:
    # No code state, world state or clock survives a trial. Startup cost belongs to T0.
    with (
        CerebellumSandbox(code) as policy,
        closing(PickParcelEnv(mode, layout=layout, budget_s=BUDGET_S)) as env,
    ):
        return env.run(policy, decision_latency_s=DECISION_LATENCY_S)


@dataclass
class _Evaluator:
    remaining: BudgetLedger

    def evaluate(self, code: str, layouts: tuple[LayoutSpec, ...], modes: tuple[TimingMode, ...]):
        results: Profile = {}
        errors = {}
        for layout in layouts:
            trials = results[layout.layout_id] = {}
            for mode in modes:
                self.remaining = self.remaining.debit(
                    episodes=1, diagnostic_experiments=int(mode not in PRIMARY)
                )
                try:
                    trial = _rollout(code, layout, mode)
                except (ValueError, RuntimeError, TimeoutError, OverflowError) as exc:
                    # An invalid action/timeout is a failed trial, never drop it from the denominator.
                    errors[f"{layout.layout_id}/{mode.value}"] = f"{type(exc).__name__}: {str(exc)[:512]}"
                    trial = EpisodeResult(
                        mode.value, BUDGET_S / (mode.realtime_factor or 1), termination="rejected"
                    )
                trials[mode.value] = trial
        return results, errors


def _summaries(profile: Profile) -> dict:
    return {
        name: {
            mode: {
                **trial_summary(result),
                "first_action_sim_time_s": result.first_action_sim_time_s,
                "milestones_wall_s": result.milestones_wall_s,
            }
            for mode, result in trials.items()
        }
        for name, trials in profile.items()
    }


def _rank(profile: Profile) -> tuple:
    paired = [trials[mode.value] for trials in profile.values() for mode in PRIMARY]
    rt = [trial for trial in paired if trial.mode == TimingMode.ONLINE_REALTIME.value]
    return (
        all(trial.score == 100 for trial in paired),
        sum(trial.success for trial in paired),
        min(trial.score for trial in paired),
        sum(trial.score for trial in paired),
        sum(trial.at_score for trial in rt),
        -sum(
            abs(trial.along_belt_error_m) if trial.along_belt_error_m is not None else math.inf
            for trial in rt
        ),
    )


def _validation_hint(violations: list[str]) -> str:
    # Do not reflect identifiers, source lines or interpreter / simulator exception text.
    reason = violations[0].split(":")[0]
    if reason == "syntax_error":
        line = re.search(r"line (\d+)", violations[0])
        return "Python syntax error" + (f" at line {line[1]}" if line else "")
    return f"AST rejection ({reason})"


def _digest(code: str) -> str:
    return sha256(code.encode()).hexdigest()


def _normalize_groups(groups: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(groups, str):
        groups = groups.split(",")
    names = tuple(group.strip().upper() for group in groups)
    if not names or len(names) != len(set(names)) or not set(names) <= set(GROUPS):
        raise ValueError("Expected unique groups from A,B,C")
    return names


class Exp1Runner:
    """Four training modes per arm, one information filter, then a single blind evaluation."""

    def __init__(
        self,
        proposer: IsolatedCodexProposer | MockProposer | None = None,
        *,
        groups: str | Sequence[str] = GROUPS,
        max_rounds: int = 5,
    ):
        if type(max_rounds) is not int or max_rounds < 1:
            raise ValueError("max_rounds must be a positive integer")
        self.proposer = proposer if proposer is not None else MockProposer()
        self.groups = _normalize_groups(groups)
        self.max_rounds = max_rounds
        self.train = train_layouts()
        self.splits = {
            "heldout_layout_split": heldout_layout_split(),
            "heldout_speed_split": heldout_speed_split(),
        }
        profiles = (1 + max_rounds) * len(self.train)
        self.budget = BudgetLedger(
            episodes=profiles * len(TimingMode) + sum(map(len, self.splits.values())) * len(PRIMARY),
            code_edits=max_rounds,
            diagnostic_experiments=profiles * (len(TimingMode) - len(PRIMARY)),
            inference_ms=math.ceil(getattr(self.proposer, "timeout_s", 600) * 1000) * max_rounds,
        )

    def _request(self, evaluator: _Evaluator, system: str, user: str) -> tuple[Proposal, int]:
        # Reserve the edit before any backend, parser, or sandbox can fail.
        evaluator.remaining = evaluator.remaining.debit(code_edits=1)
        proposer = self.proposer
        if (
            isinstance(proposer, IsolatedCodexProposer)
            and proposer.timeout_s * 1000 > evaluator.remaining.inference_ms
        ):
            proposer = replace(proposer, timeout_s=evaluator.remaining.inference_ms / 1000)
        start = time.monotonic()
        try:
            response = proposer.propose(system, user)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            response = Proposal("", {}, time.monotonic() - start, error=str(exc))
        ms = math.ceil(response.latency_s * 1000)
        charge = min(ms, evaluator.remaining.inference_ms)
        evaluator.remaining = evaluator.remaining.debit(inference_ms=charge)
        return response, ms

    def _train(self, group: str, evaluator: _Evaluator, out: Path) -> dict:
        if isinstance(self.proposer, MockProposer):
            self.proposer.reset()
        profile, errors = evaluator.evaluate(CLEAN_STATIC_V0_CODE, self.train, tuple(TimingMode))
        if errors or not all(
            trials["offline"].success
            and trials["online_realtime"].score == 0
            and trials["online_realtime"].intercept_error_vec_m is not None
            for trials in profile.values()
        ):
            raise RuntimeError(f"Baseline calibration failed for {group}: {errors or _summaries(profile)}")
        arm = {
            "baseline": _summaries(profile),
            "rounds": [],
            "first_success_round": None,
            "candidates_to_first_success": None,
            "budget_limit": self.budget.to_dict(),
        }
        best_rank, best_code, best_round = _rank(profile), CLEAN_STATIC_V0_CODE, 0
        feedback_round, hint = 0, None
        usage = Counter()
        for number in range(1, self.max_rounds + 1):
            if not evaluator.remaining.inference_ms:
                break
            system, user = build_prompts(group, profile, validation_error=hint)
            available = evaluator.remaining.inference_ms
            response, ms = self._request(evaluator, system, user)
            usage.update(response.usage)
            code = extract_python_code(response.text)
            record = {
                "round": number,
                "feedback_round": feedback_round,
                "user_prompt": user,
                "candidate_code": code,
                "sha256": _digest(code),
                "usage": response.usage,
                "latency_s": response.latency_s,
                "inference_ms": ms,
                "events": response.events,
                "leakage_detected": response.leakage_detected,
                "backend_error": response.error,
                "ast_valid": None,
                "sandbox_valid": None,
                "valid": False,
                "train": {},
            }
            arm["rounds"].append(record)
            if response.error or response.leakage_detected or ms > available:
                hint = "Previous response rejected before execution"
                record["rejection"] = "budget" if ms > available else "audit_or_backend"
            elif violations := validate_policy_code(code):
                record.update(ast_valid=False, violations=violations, rejection="ast")
                hint = _validation_hint(violations)
            else:
                profile, errors = evaluator.evaluate(code, self.train, tuple(TimingMode))
                feedback_round = number
                record.update(
                    ast_valid=True,
                    sandbox_valid=not errors,
                    valid=not errors,
                    train=_summaries(profile),
                    execution_errors=errors,
                )
                # Non-RT rejection cannot change the feedback offered to arm A.
                visible_failures = group != "A" or any(key.endswith("/online_realtime") for key in errors)
                hint = "Action or policy rejected during execution" if errors and visible_failures else None
                if not errors:
                    rank = _rank(profile)
                    if rank[0] and arm["first_success_round"] is None:
                        arm.update(first_success_round=number, candidates_to_first_success=number)
                    if rank > best_rank or (rank == best_rank and not best_round):
                        best_rank, best_code, best_round = rank, code, number
            record["budget_remaining"] = evaluator.remaining.to_dict()
            # Preserve expensive calls if a later trial or the final integrity check fails.
            write_json(out / f"{group}-{number:03}.json", {"system_prompt": system, **record})
        arm.update(
            candidate_count=len(arm["rounds"]),
            usage=dict(usage),
            usage_complete=all("total_tokens" in r["usage"] for r in arm["rounds"]),
            latency_s=sum(r["latency_s"] for r in arm["rounds"]),
            best_round=best_round,
            frozen_code=best_code,
            frozen_sha256=_digest(best_code),
            budget_remaining=evaluator.remaining.to_dict(),
        )
        return arm

    def run(self, output_dir: str | Path = "logs/exp1-discovery") -> dict:
        out = Path(output_dir).resolve()
        guard = BoundaryEnforcer()
        if out.is_relative_to(guard.repo_root / "third_party"):
            raise ValueError("Output directory is read-only")
        out.mkdir(exist_ok=True, parents=True)
        manifest = compute_t0_manifest_hashes(guard.repo_root)
        report = {
            "backend": self.proposer.name,
            "model": self.proposer.model,
            "max_rounds": self.max_rounds,
            "reasoning_effort": getattr(self.proposer, "reasoning_effort", None),
            "fast": getattr(self.proposer, "fast", False),
            "mujoco": mujoco.__version__,
            "system_prompt": SYSTEM_PROMPT,
            "trajectory_columns": TRAJECTORY_COLUMNS,
            "clock": {"virtual": True, "decision_latency_s": DECISION_LATENCY_S, "budget_s": BUDGET_S},
            "t0_sha256": _digest(json.dumps(manifest, sort_keys=True)),
            "layouts": {
                k: [asdict(spec) for spec in v] for k, v in {"train": self.train, **self.splits}.items()
            },
            "groups": {},
        }
        with guard.guarded_run(manifest):
            # Seal *all* arms before the first held-out observation exists.
            for group in self.groups:
                report["groups"][group] = self._train(group, _Evaluator(self.budget), out)
            for arm in report["groups"].values():
                evaluator = _Evaluator(BudgetLedger.from_dict(arm["budget_remaining"]))
                frozen = arm["frozen_code"]
                arm["heldout"] = {}
                for name, layouts in self.splits.items():
                    profile, errors = evaluator.evaluate(frozen, layouts, PRIMARY)
                    arm["heldout"][name] = {
                        "sha256": arm["frozen_sha256"],
                        "trials": _summaries(profile),
                        "metrics": {mode.value: summarize(profile, mode.value) for mode in PRIMARY},
                        "execution_errors": errors,
                    }
                arm["budget_remaining"] = evaluator.remaining.to_dict()
                arm["features"] = analyze_changes(frozen)
        write_report(out, report)
        return report
