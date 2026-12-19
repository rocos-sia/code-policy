"""SkyDiscover-inspired multi-branch physical self-evolution loop for Franka-GPT.

Hardening guarantees (P0-06, P1-07, P1-13, P2-02):
  - Task-aware retrieval & evaluation via `TaskSpec` (`grasp` | `push` | `place`).
  - Integrates `evaluate_regression_gate` directly BEFORE registering/activating evolved skills:
      * `reject` -> blocks registration.
      * `branch_new_skill` -> registers under a specialized branched name with narrowed preconditions
        instead of overwriting the general parent skill.
      * `accept_update` -> registers normally using numeric `registry.next_version(...)`.
  - Honors optional `cancel_event` (e.g. Web E-STOP or scene switch) before every round, branch, and register.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import threading
from typing import Any

from franka_rsi.agent.llm_client import LLMBackend, extract_json_payload, extract_python_code
from franka_rsi.core.types import SceneGraph
from franka_rsi.evolution.regression_gate import (
    RegressionCase,
    RegressionDecision,
    baseline_cases,
    evaluate_regression_gate,
)
from franka_rsi.evolution.version_manager import SkillRecord, SkillRegistry, TaskConflict
from franka_rsi.sim.evaluator import EvalReport, TaskSpec, evaluate_skill_code, infer_task_spec

EVOLUTION_SYSTEM_PROMPT = """You are the Code Policy Self-Evolution Engine for Franka-GPT (a 7-DOF Franka Panda robot in panda_link0 base frame).

Available safe imports ONLY:
  math, numpy, scipy.spatial.transform (Rotation as Ro), franka_rsi.core.frames (top_down_tcp_pose, make_T, pose_wxyz_to_T), franka_rsi.core.types (SkillOutcome)

Available synchronous RobotAPI methods on `robot`:
  - robot.get_state() -> RobotState (q, tcp_pose_base, gripper_width_m, gripper_is_grasped)
  - robot.check_ik(T_base_tcp, q_seed=None, check_collision=True) -> q | None
  - robot.move_tcp(T_base_tcp, mode="line"|"joint", speed_scale=0.5) -> MotionResult (.ok, .reason)
  - robot.move_joints(q_target, speed_scale=0.5) -> MotionResult
  - robot.set_gripper(width_m, force_n=30.0) -> bool

Rules:
  - Define `def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:`
  - NEVER import os, sys, subprocess, pathlib, open, eval, exec, or access private attributes starting with `_`.
  - Keep TCP above tabletop (`table_height_m + 0.028 m`) and clear of static obstacles.
  - Return JSON: {"candidates": [{"skill_name": "...", "category": "primitive"|"composite", "hypothesis": "...", "preconditions": {...}, "description": "...", "code": "..."}]}
"""


def _sanitize_skill_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = fallback
    return (
        cleaned if len(cleaned) <= 60 else cleaned[:47] + "_" + hashlib.sha256(cleaned.encode()).hexdigest()[:12]
    )


def _branch_name(parent: str, scene_id: str) -> str:
    digest = hashlib.sha256(f"{parent}/{scene_id}".encode()).hexdigest()[:16]
    name = f"{parent[:40]}_b_{digest}"
    return name if name != parent else name + "_s"


@dataclass
class CandidateEntry:
    candidate_id: str
    round_idx: int
    skill_name: str
    category: str
    hypothesis: str
    description: str
    preconditions: dict[str, Any]
    code: str
    parent_id: str | None
    eval_report: EvalReport


@dataclass
class EvolutionResult:
    ok: bool
    evolved: bool
    selected_skill_name: str | None
    selected_version: str | None
    best_candidate: CandidateEntry | None
    archive: list[CandidateEntry] = field(default_factory=list)
    rounds_used: int = 0
    registered_record: SkillRecord | None = None
    regression_report: RegressionDecision | None = None
    cancelled: bool = False


class SelfEvolutionEngine:
    """Skill Retrieval -> MuJoCo Evaluation -> Multi-Branch LLM Evolution -> Regression Gate -> Consolidation."""

    def __init__(
        self,
        registry: SkillRegistry,
        llm: LLMBackend,
        *,
        max_rounds: int = 5,
        n_branches: int = 2,
        n_perturbations: int = 2,
        lift_threshold_m: float = 0.05,
        min_success_rate: float = 0.99,
        sandbox_timeout_s: float = 25.0,
    ):
        self.registry = registry
        self.llm = llm
        self.max_rounds = max(1, min(10, int(max_rounds)))
        self.n_branches = max(1, int(n_branches))
        self.n_perturbations = max(0, int(n_perturbations))
        self.lift_threshold_m = float(lift_threshold_m)
        self.min_success_rate = float(min_success_rate)
        self.sandbox_timeout_s = float(sandbox_timeout_s)

    def _build_evolution_prompt(
        self,
        task_desc: str,
        scene: SceneGraph,
        target_id: str,
        archive: list[CandidateEntry],
        round_idx: int,
    ) -> str:
        available = [
            {
                "skill_name": s.skill_name,
                "version": s.version,
                "category": s.category,
                "description": s.description,
                "preconditions": s.preconditions,
            }
            for s in self.registry.list_skills(active_only=True)
        ]
        tried = [
            {
                "candidate_id": c.candidate_id,
                "skill_name": c.skill_name,
                "hypothesis": c.hypothesis,
                "eval": c.eval_report.summary_dict(),
            }
            for c in archive[-6:]
        ]
        payload = {
            "round": round_idx,
            "task": task_desc,
            "target_id": target_id,
            "n_branches_requested": self.n_branches,
            "scene_graph": scene.to_dict(),
            "available_skills": available,
            "previous_attempts": tried,
            "instruction": (
                f"Propose {self.n_branches} diverse candidate Python skill implementations "
                "to solve the physical failures observed above. If an obstacle blocks direct grasping, "
                "include a composite branch that first pushes or rotates the gripper parallel to the obstacle."
            ),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def _parse_candidates(self, raw_text: str, round_idx: int) -> list[dict[str, Any]]:
        try:
            data = extract_json_payload(raw_text)
            cands = data.get("candidates")
            if isinstance(cands, list):
                valid = [c for c in cands if isinstance(c, dict) and isinstance(c.get("code"), str)]
                if valid:
                    return valid
        except Exception:  # noqa: BLE001
            pass
        code = extract_python_code(raw_text)
        return [
            {
                "skill_name": f"evolved_skill_r{round_idx}",
                "category": "composite",
                "hypothesis": "direct_code_fallback",
                "description": "Auto-synthesized code policy",
                "preconditions": {},
                "code": code,
            }
        ]

    def run(
        self,
        task_desc: str,
        scene: SceneGraph,
        target_id: str,
        *,
        params: dict[str, Any] | None = None,
        auto_register: bool = True,
        task_spec: TaskSpec | None = None,
        regression_cases: list[RegressionCase] | None = None,
        cancel_event: threading.Event | None = None,
        publish_lock=None,
    ) -> EvolutionResult:
        archive: list[CandidateEntry] = []
        spec = task_spec if task_spec is not None else infer_task_spec(task_desc, params)
        if spec.task_type == "grasp" and task_spec is None:
            spec.lift_threshold_m = float(self.lift_threshold_m)

        if regression_cases is None:
            regression_cases = baseline_cases(spec)

        def _is_cancelled() -> bool:
            return cancel_event is not None and cancel_event.is_set()

        # Phase 1: Retrieve existing matching skills for the inferred task_type and verify in MuJoCo
        retrieved = self.registry.retrieve_for_task(scene, target_id, task_type=spec.task_type)
        best: CandidateEntry | None = None
        for idx, sk in enumerate(retrieved[:2]):
            if _is_cancelled():
                return EvolutionResult(
                    ok=False,
                    evolved=False,
                    selected_skill_name=None,
                    selected_version=None,
                    best_candidate=best,
                    archive=archive,
                    cancelled=True,
                )
            code = sk.read_code()
            rep = evaluate_skill_code(
                code,
                scene,
                target_id,
                params or {},
                task_spec=spec,
                n_perturbations=self.n_perturbations,
                lift_threshold_m=self.lift_threshold_m,
                min_success_rate=self.min_success_rate,
                timeout_s=self.sandbox_timeout_s,
            )
            entry = CandidateEntry(
                candidate_id=f"retrieved_{idx}_{sk.skill_name}_v{sk.version}",
                round_idx=0,
                skill_name=sk.skill_name,
                category=sk.category,
                hypothesis=f"retrieved_existing:{sk.skill_name}",
                description=sk.description,
                preconditions=sk.preconditions,
                code=code,
                parent_id=None,
                eval_report=rep,
            )
            archive.append(entry)
            if best is None or rep.score > best.eval_report.score:
                best = entry
            if rep.ok:
                return EvolutionResult(
                    ok=True,
                    evolved=False,
                    selected_skill_name=sk.skill_name,
                    selected_version=sk.version,
                    best_candidate=entry,
                    archive=archive,
                    rounds_used=0,
                    registered_record=sk,
                )

        # Phase 2: SkyDiscover-style multi-branch evolutionary synthesis & MuJoCo scoring
        parent_id = best.candidate_id if best is not None else None
        for r in range(1, self.max_rounds + 1):
            if _is_cancelled():
                return EvolutionResult(
                    ok=False,
                    evolved=False,
                    selected_skill_name=None,
                    selected_version=None,
                    best_candidate=best,
                    archive=archive,
                    rounds_used=r - 1,
                    cancelled=True,
                )

            user_prompt = self._build_evolution_prompt(task_desc, scene, target_id, archive, r)
            resp = self.llm.complete(EVOLUTION_SYSTEM_PROMPT, user_prompt, json_mode=True)
            proposals = self._parse_candidates(resp.text, r)

            round_best: CandidateEntry | None = None
            for b_idx, prop in enumerate(proposals[: self.n_branches]):
                if _is_cancelled():
                    return EvolutionResult(
                        ok=False,
                        evolved=False,
                        selected_skill_name=None,
                        selected_version=None,
                        best_candidate=best,
                        archive=archive,
                        rounds_used=r,
                        cancelled=True,
                    )
                code = str(prop.get("code") or "")
                if "def execute(" not in code:
                    code = extract_python_code(code)
                rep = evaluate_skill_code(
                    code,
                    scene,
                    target_id,
                    params or {},
                    task_spec=spec,
                    n_perturbations=self.n_perturbations,
                    lift_threshold_m=self.lift_threshold_m,
                    min_success_rate=self.min_success_rate,
                    timeout_s=self.sandbox_timeout_s,
                )
                sname = _sanitize_skill_name(str(prop.get("skill_name") or ""), f"evolved_skill_r{r}")
                entry = CandidateEntry(
                    candidate_id=f"r{r}_b{b_idx}_{sname}",
                    round_idx=r,
                    skill_name=sname,
                    category=str(prop.get("category") or "composite"),
                    hypothesis=str(prop.get("hypothesis") or f"branch_{b_idx}"),
                    description=str(prop.get("description") or "Evolved manipulation skill"),
                    preconditions=dict(prop.get("preconditions") or {}),
                    code=code,
                    parent_id=parent_id,
                    eval_report=rep,
                )
                archive.append(entry)
                if round_best is None or rep.score > round_best.eval_report.score:
                    round_best = entry
                if best is None or rep.score > best.eval_report.score:
                    best = entry

            if round_best is not None:
                parent_id = round_best.candidate_id

            if best is not None and best.eval_report.ok:
                if _is_cancelled():
                    return EvolutionResult(
                        ok=False,
                        evolved=False,
                        selected_skill_name=None,
                        selected_version=None,
                        best_candidate=best,
                        archive=archive,
                        rounds_used=r,
                        cancelled=True,
                    )

                # P1-13: Run anti-regression gate BEFORE activating/registering any evolved skill
                reg_report: RegressionDecision | None = None
                target_skill_name = best.skill_name
                target_preconditions = dict(best.preconditions, task_type=spec.task_type)

                if regression_cases:
                    reg_report = evaluate_regression_gate(
                        best.code,
                        current_case=RegressionCase(
                            case_id=scene.scene_id,
                            scene=scene,
                            target_id=target_id,
                            params=dict(params or {}),
                            task_spec=spec,
                        ),
                        historical_cases=regression_cases,
                        lift_threshold_m=self.lift_threshold_m,
                        n_perturbations=0,
                    )
                    if reg_report.decision not in ("accept_update", "branch_new_skill"):
                        continue
                    if reg_report.decision == "branch_new_skill":
                        # Protect general parent skill: branch under a specialized skill name
                        target_skill_name = _branch_name(best.skill_name, scene.scene_id)
                        target_preconditions["specialized_for"] = scene.scene_id

                if not self.registry.accepts_task(target_skill_name, spec.task_type):
                    target_skill_name = _sanitize_skill_name(f"{target_skill_name}_{spec.task_type}", "evolved")
                    if not self.registry.accepts_task(target_skill_name, spec.task_type):
                        continue

                reg_rec = None
                if auto_register:
                    existing = self.registry.get_skill(target_skill_name)
                    postconds = (
                        ["object_displaced"]
                        if spec.task_type == "push"
                        else (
                            ["object_placed"]
                            if spec.task_type == "place"
                            else ["gripper_holding", "object_lifted"]
                        )
                    )
                    if _is_cancelled():
                        return EvolutionResult(False, False, None, None, best, archive, cancelled=True)
                    try:
                        reg_rec = self.registry.register_evolved_skill(
                            skill_name=target_skill_name,
                            version=None,
                            status="active" if reg_report is not None else "pending_review",
                            publish_lock=publish_lock,
                            cancel_event=cancel_event,
                            category=best.category,
                            description=best.description,
                            code=best.code,
                            preconditions=target_preconditions,
                            postconditions=postconds,
                            sim_success_rate=best.eval_report.success_rate,
                            total_trials=best.eval_report.n_trials,
                            parent_version=existing.version if existing is not None else parent_id,
                            notes=f"Evolved in round {r} via {self.llm.name}: {best.hypothesis}",
                        )
                    except TaskConflict:
                        # Another publisher claimed the name after the history gate.
                        continue
                    except InterruptedError:
                        return EvolutionResult(False, False, None, None, best, archive, cancelled=True)
                return EvolutionResult(
                    ok=True,
                    evolved=True,
                    selected_skill_name=target_skill_name,
                    selected_version=reg_rec.version if reg_rec else "1.0",
                    best_candidate=best,
                    archive=archive,
                    rounds_used=r,
                    registered_record=reg_rec,
                    regression_report=reg_report,
                )

        return EvolutionResult(
            ok=False,
            evolved=False,
            selected_skill_name=best.skill_name if best else None,
            selected_version=None,
            best_candidate=best,
            archive=archive,
            rounds_used=self.max_rounds,
            registered_record=None,
        )
