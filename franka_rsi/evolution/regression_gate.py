"""P4 Anti-Regression Gate (Gated RSI): prevents evolved skills from breaking historical tasks.

Decision rules (Section 8.2):
  - Candidate fails current failure scenario OR violates safety -> `reject`
  - Candidate passes current failure scenario AND 100% of historical regression suite -> `accept_update`
  - Candidate passes current failure scenario BUT regresses on >=1 historical scene -> `branch_new_skill`
    (parent skill remains untouched; candidate is registered under a specialized branch name with narrower preconditions)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from franka_rsi.core.types import ObjectNode, SceneGraph
from franka_rsi.sim.evaluator import EvalReport, TaskSpec, evaluate_skill_code


@dataclass
class RegressionCase:
    case_id: str
    scene: SceneGraph
    target_id: str
    params: dict[str, Any] = field(default_factory=dict)
    task_spec: TaskSpec | None = None


def baseline_cases(spec: TaskSpec) -> list[RegressionCase]:
    """Seed library benchmark, independent of the candidate and current scene."""
    if spec.task_type not in ("grasp", "push"):
        return []
    scene = SceneGraph(
        scene_id="hist_open_block",
        objects=[
            ObjectNode("block_01", "block", [0.46, 0.05, 0.04, 1.0, 0.0, 0.0, 0.0], "box", [0.044, 0.044, 0.08])
        ],
    )
    params = {}
    if spec.task_type == "push":
        params = {"direction_xy": [0.0, -1.0], "push_distance_m": 0.08}
        spec = TaskSpec(task_type="push", push_direction_xy=(0.0, -1.0))
    return [RegressionCase(scene.scene_id, scene, "block_01", params, spec)]


@dataclass
class RegressionDecision:
    decision: str  # "accept_update" | "branch_new_skill" | "reject"
    current_eval: EvalReport
    historical_evals: dict[str, EvalReport]
    regressed_cases: list[str]
    reason: str


def evaluate_regression_gate(
    candidate_code: str,
    current_case: RegressionCase,
    historical_cases: list[RegressionCase],
    *,
    n_perturbations: int = 1,
    lift_threshold_m: float = 0.05,
) -> RegressionDecision:
    """Run Gated RSI verification on the current failure scenario + all historical regression cases."""
    cur_eval = evaluate_skill_code(
        candidate_code,
        current_case.scene,
        current_case.target_id,
        current_case.params,
        task_spec=current_case.task_spec,
        n_perturbations=n_perturbations,
        lift_threshold_m=lift_threshold_m,
    )
    if not cur_eval.ok or cur_eval.hard_safety_violation:
        return RegressionDecision(
            decision="reject",
            current_eval=cur_eval,
            historical_evals={},
            regressed_cases=[],
            reason=f"Candidate failed current scenario ({cur_eval.failure_modes})",
        )

    hist_evals: dict[str, EvalReport] = {}
    regressed: list[str] = []
    for hc in historical_cases:
        rep = evaluate_skill_code(
            candidate_code,
            hc.scene,
            hc.target_id,
            hc.params,
            task_spec=hc.task_spec,
            n_perturbations=max(0, n_perturbations),
            lift_threshold_m=lift_threshold_m,
        )
        hist_evals[hc.case_id] = rep
        if not rep.ok or rep.hard_safety_violation:
            regressed.append(hc.case_id)

    if regressed:
        return RegressionDecision(
            decision="branch_new_skill",
            current_eval=cur_eval,
            historical_evals=hist_evals,
            regressed_cases=regressed,
            reason=f"Candidate regressed on historical cases {regressed}; preserve parent and branch instead of overwriting.",
        )

    return RegressionDecision(
        decision="accept_update",
        current_eval=cur_eval,
        historical_evals=hist_evals,
        regressed_cases=[],
        reason="Candidate passed current scenario and 100% of historical regression cases.",
    )
