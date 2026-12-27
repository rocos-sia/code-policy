"""Three supervised L5 rewrites. External fixtures are opened only after sealing."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from dataclasses import replace
from difflib import unified_diff
import json
from pathlib import Path
from tempfile import mkdtemp
from types import MappingProxyType

import mujoco

from . import task_registry
from .boundary import (BoundaryEnforcer, compute_t0_manifest_hashes,
                       validate_self_improver_source, verify_t0_integrity)
from .capability_kb import CapabilityProfile, FailureKnowledgeBase
from .curriculum import DeficitDrivenCurriculum, _frozen_policies
from .exp1_codex import IsolatedCodexProposer
from .l5_evaluation import evaluate_pool, pretrain
from .l5_report import render, summarize
from .l5_tools import PUBLIC_TOOLS
from .meta_rsi import (DEFAULT_CALLS, DEFAULT_STEPS, CodexBackend, SelfImproverPolicy,
                       _digest, _json, _output, _write)
from .scene_generator import AutoSceneGenerator, internal_scene, overlaps_blind
from .solvability import SolvabilityVerifier
from .task_registry import UnifiedTaskSpec
from .toolbox import ImprovementHistory


_PROMPT = """Improve the supplied parent using only the anonymous cumulative learning histories
and aggregate failure fingerprints. Return raw Python only, one class SelfImproverPolicy with one
stateless next_action(self, state: dict) -> dict. Return exactly two short literal strings for
tool (available name or stop) and rationale. Use only simple loops, conditionals and collections,
no imports, helpers, self attributes, string construction, task identifiers or physical constants.
Only integer literals 0, 1, 2, 3 and 30000 are supported. No tools or filesystem access.
state contains domain_family, current_metrics (sr, safe_sr, overload_rate, max_peak_force_n as
ratio or None, safe_peak_force_n=1), remaining_budget (steps, calls), tried_tools, probe_results,
active_observation_keys and available_tools (list of tool_name, preconditions and estimated_budget).
All tools consume a call and validation steps. Calibration performance can overestimate generalization.
Keep all previous safe successes, avoid force violations on every new intervention and independent
trial, maximize independent safe success and then reduce steps. Assemble components in safe order.
The supplied histories include failures. There is no access to validation evidence or scoring scenes."""


def _diff(before, after, name):
    return "".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                fromfile=f"U{int(name[1:])-1}.py", tofile=f"{name}.py"))


def _check_pool(specs, other=()):
    ids = {s.task_id for s in other}
    seeds = {s.params["seed"] for s in other}
    for spec in specs:
        if not internal_scene(spec) or spec.task_id in ids or spec.params["seed"] in seeds:
            raise PermissionError("Invalid training provenance or split collision")
        ids.add(spec.task_id)
        seeds.add(spec.params["seed"])


def _seed_pool(seed, tier, kb):
    """Independent draws covering all axes, admitted by the same two physical tests."""
    verifier = SolvabilityVerifier(kb, internal_only=True)
    generator = AutoSceneGenerator(seed, internal_only=True,
                                   on_reject=lambda spec, _: verifier.verify(spec))
    pool = []
    for axes in (("motion_prediction", "target_selection"), ("precise_execution", "reactive_control"),
                 ("long_horizon_compositional",)):
        for _ in range(8):
            spec, = generator.generate(axes, tier)
            if verifier.verify(spec).accepted:
                pool.append(spec)
                break
        else:
            raise RuntimeError("No admissible seed scene for this domain")
    return pool


def _evidence(specs, rows, wave):
    """A one-way projection. No identifiers, limits, calibration values or private trial data."""
    _check_pool(specs)
    if {s.task_id for s in specs} != rows.keys():
        raise ValueError("Unmatched training evidence")
    result = []
    for spec in specs:
        row = rows[spec.task_id]
        history = ImprovementHistory.from_dict(row["history"])
        calls = []
        for entry in history.entries:
            d = entry.decision
            calls.append(dict(tool=d.tool_name, parent=d.parent_skill_id,
                              observation_keys=d.observation_keys, steps=entry.budget_spent,
                              accepted=entry.evaluation.regression_passed,
                              sr=entry.evaluation.sr_independent))
        result.append(dict(wave=wave, family=spec.domain_family, history=calls, outcomes=row["trace"],
                           independent_safe_sr=row["safe_sr"], tool_overloads=row["tool_overloads"],
                           overloads=row["overloads"], adaptation_steps=row["adaptation_steps"]))
    return result


def _mock_source(data):
    """Greedy, one-domain edits of the actual parent, widening scope on retries."""
    source = data["parent_source"]
    score = Counter()
    for event in data["fingerprints"]:
        score[event["domain_family"]] += event["count"]
    ranks = defaultdict(list)
    for h in data["histories"]:
        # Retain prior waves as a tie-breaker, while ranking current failures first.
        if h["wave"] != data["wave"]:
            score[h["family"]] += sum(c["failed"] for c in h["outcomes"])
        if h["wave"] == data["wave"]:
            ranks[h["family"]].append(h)

    def priority(family):
        rows = ranks[family]
        return (sum(r["tool_overloads"] + r["overloads"] for r in rows),
                sum(1 - r["independent_safe_sr"] for r in rows),
                sum(e["steps"] for r in rows for e in r["history"][1:]), score[family])

    # Data selects which domain to edit. Each operator replaces a whole
    # composition because taking a partial action can cause an unsafe handoff.
    operators = {
        "moving_grasp": ["fit_visual_motion"],
        "insertion": ["enable_wrench", "fit_compliant_search"],
        "assembly": ["enable_wrench", "fit_compliant_search", "fit_visual_motion"],
    }
    ranked = sorted(ranks, key=priority, reverse=True)
    pending = [f for f in ranked if f'if domain == "{f}":' not in source]
    head, body = source.split(" -> dict:\n", 1)
    edits = []
    for family in pending[:data["attempt"]]:
        if data["attempt"] > len(pending) and "fit_visual_motion" in operators[family]:
            operators[family][-1] = "track_curvature"
        edits.append(f'''        if domain == "{family}":
            for name in {operators[family]!r}:
                if name in offered:
                    return {{"tool": name, "rationale": "Apply the next public calibration component"}}
            return {{"tool": "stop", "rationale": "Calibration sequence complete"}}
''')
    if edits:
        if "        domain = " not in body:
            body = ('        domain = state["domain_family"]\n'
                    '        offered = [s["tool_name"] for s in state["available_tools"]]\n') + body
        marker = '        metrics = state["current_metrics"]'
        return head + " -> dict:\n" + body.replace(marker, "".join(edits) + marker, 1)
    # Try saving the bench calibration cost only when a family used it.
    choices = [f for f in ranked if any(c["tool"] == "fit_visual_motion"
               for r in ranks[f] for c in r["history"])]
    if data["attempt"] <= len(choices):
        family = choices[data["attempt"] - 1]
        old = f'if domain == "{family}":\n            for name in {operators[family]!r}'
        return source.replace(old, old.replace("fit_visual_motion", "track_curvature"))
    return source


def _gate(incumbent, candidate):
    if not incumbent or incumbent.keys() != candidate.keys():
        raise ValueError("Mismatched promotion tasks")
    forgotten = []
    for key, a in incumbent.items():
        b = candidate[key]
        if a["initial"] != b["initial"]:
            raise ValueError("Unpaired calibration")
        for old, new in zip(a["trials"], b["trials"], strict=True):
            if old["trial_index"] != new["trial_index"]:
                raise ValueError("Unpaired evaluation")
            if old["safe_success"] and not new["safe_success"]:
                forgotten.append([key, old["trial_index"]])

    def totals(rows):
        safe = sum(r["safe_sr"] for r in rows.values())
        steps = sum(r["adaptation_steps"] for r in rows.values())
        return dict(safe_sr=safe / len(rows), efficiency=1000 * safe / steps, steps=steps,
                    overloads=sum(r["overloads"] for r in rows.values()),
                    tool_overloads=sum(r["tool_overloads"] for r in rows.values()))

    old, new = totals(incumbent), totals(candidate)
    reasons = []
    if new["overloads"] or new["tool_overloads"]:
        reasons.append("force_overload")
    if forgotten:
        reasons.append("forgotten_layout")
    if new["safe_sr"] < old["safe_sr"] or (
            new["safe_sr"] == old["safe_sr"] and new["efficiency"] < old["efficiency"]):
        reasons.append("utility_regression")
    improved = any(new[k] > old[k] for k in ("safe_sr", "efficiency"))
    return dict(before=old, after=new, forgotten=forgotten, reasons=reasons, improved=improved)


def _validate_candidate(source, parent, forbidden):
    validate_self_improver_source("SelfImproverPolicy", source, forbidden)
    tree = ast.parse(source)
    if ast.dump(tree) == ast.dump(ast.parse(parent.source)):
        raise ValueError("unchanged_parent")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if type(node.value) is not int or node.value not in (0, 1, 2, 3, DEFAULT_STEPS):
                raise ValueError("Only public integer counters and the original budget are allowed")
    return SelfImproverPolicy(source, forbidden)


class OpenEndedEvolutionRunner:
    """One single-use experiment with a private training archive and a write-once seal."""

    def __init__(self, output_dir="logs/l5-open-ended", *, backend="mock", model="gpt-6.3-astra",
                 reasoning_effort="high", fast=False, waves=3, budget_steps=DEFAULT_STEPS,
                 max_calls=DEFAULT_CALLS, max_attempts=3):
        if backend not in ("mock", "codex") or any(type(n) is not int or n < 1 for n in (
                waves, budget_steps, max_calls, max_attempts)) or waves > 3:
            raise ValueError("Expected mock or codex, 1–3 waves and positive integer budgets")
        if mujoco.__version__ != "3.3.6":
            raise RuntimeError("Requires MuJoCo 3.3.6")
        self.guard = BoundaryEnforcer()
        self.output = _output(output_dir, self.guard)
        self.backend = backend
        self.codex = (CodexBackend(IsolatedCodexProposer(model, reasoning_effort, fast))
                      if backend == "codex" else None)
        self.budget = dict(steps=budget_steps, calls=max_calls)
        self.waves, self.max_attempts = waves, max_attempts
        self.history, self.evidence = {}, []
        self._opened = False

    def _save(self, name, value):
        _write(self.output, name, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")

    def _measure(self, specs, name, policy, *, training=False):
        rows = evaluate_pool(specs, {name: policy}, self.budget, self.weights,
                             self.training if training else self.kb, trials=2)[name]
        self.history[name] = rows.copy()
        self._save("improvement_history.json", self.history)
        return rows

    def _propose(self, data):
        if self.codex is None:
            return _mock_source(data)
        try:
            text = self.codex._ask(_PROMPT, data)
        finally:
            self._save("codex_audit.json", self.codex.audit())
        if text.startswith("```python\n") and text.endswith("```"):
            text = text[10:-3].strip()
        return text + "\n"

    def _attempt(self, wave, attempt, parent, baseline, validation, prior_reasons):
        self.guard.assert_write_allowed("level2", "franka_rsi/rsi/improvers/candidate.py")
        verify_t0_integrity(self.guard.repo_root, self.manifest)
        name = f"U{wave}"
        label = f"{name}_attempt_{attempt}"
        info = dict(wave=wave, attempt=attempt, parent_sha256=parent.digest, promoted=False)
        data = dict(wave=wave, attempt=attempt, parent_source=parent.source, histories=self.evidence,
                    fingerprints=self.training.clusters(), public_tools=PUBLIC_TOOLS,
                    budget=self.budget, prior_rejections=prior_reasons)
        source, candidate = "", None
        try:
            source = self._propose(data)
            if type(source) is not str:
                source = ""
                raise ValueError("Missing candidate source")
            candidate = _validate_candidate(source, parent, parent.forbidden)
            rows = self._measure(self.pool + self.reserve, label, candidate)
            reasons = []
            for key, reference in (("training", baseline), ("validation", validation)):
                gate = _gate(reference, {k: rows[k] for k in reference})
                info[key] = gate
                reasons.extend(f"{key}/{reason}" for reason in gate["reasons"])
            if not (info["training"]["improved"] or info["validation"]["improved"]):
                reasons.append("no_strict_gain")
            info["reason"] = ", ".join(reasons) or "passed"
            info["promoted"] = not reasons
        except (ValueError, TimeoutError, SyntaxError, OverflowError, RecursionError, TypeError) as exc:
            info["reason"] = f"{type(exc).__name__}: {exc}"
            if not source and self.codex and self.codex.calls:
                # The isolation audit can reject a completed response.
                for event in self.codex.calls[-1]["events"]:
                    item = event.get("item")
                    if isinstance(item, dict) and item.get("type") == "agent_message":
                        source = item.get("text") or ""
        info["candidate_sha256"] = _digest(source)
        verify_t0_integrity(self.guard.repo_root, self.manifest)
        if not info["promoted"]:
            diff = _diff(parent.source, source, name)
            folder = self.output / "rejected_candidates"
            info["archive"] = f"rejected_candidates/{label}"
            self.kb.record("rejected_candidate", self.pool[0], scope="wave", source=source, diff=diff,
                           training_pool=[s.task_id for s in self.pool], **info)
            _write(folder, label + ".py", source)
            _write(folder, label + ".diff", diff)
            _write(folder, label + ".json", _json(info) + "\n")
            return info, parent
        return info, candidate

    def _wave(self, wave, parent):
        before = list(self.pool)
        _check_pool(before, self.reserve)
        profile = CapabilityProfile()
        baseline = self._measure(before, f"wave{wave}/pool", parent, training=True)
        for spec in before:
            profile.update(spec, baseline[spec.task_id]["trials"])
        self._save(f"profile_{wave}.json", profile.to_dict())
        course = DeficitDrivenCurriculum(profile, self.training, seed=72000 + 1000 * wave,
                                         internal_only=True).generate(batch_size=3)
        self._save(f"curriculum_{wave}.json", course)
        new = [UnifiedTaskSpec(**s) for s in course["tasks"]]
        _check_pool(new, before + self.reserve)
        self.pool.extend(new)
        if new:
            baseline.update(self._measure(new, f"wave{wave}/new", parent, training=True))
        self.evidence.extend(_evidence(self.pool, baseline, wave))
        validation = self._measure(self.reserve, f"wave{wave}/reserve", parent)
        attempts, child = [], parent
        if new and not (self.codex and self.codex.audit()["leakage_detected"]):
            for attempt in range(1, self.max_attempts + 1):
                reasons = ["promotion_failed" if "training" in a else "invalid_source_or_decision"
                           for a in attempts]
                info, child = self._attempt(wave, attempt, parent, baseline, validation, reasons)
                attempts.append(info)
                if info["promoted"] or (self.codex and self.codex.audit()["leakage_detected"]):
                    break
        wave_info = dict(wave=wave, parent_sha256=parent.digest, sha256=child.digest,
                         promoted=child.digest != parent.digest, attempts=attempts,
                         reason=attempts[-1]["reason"] if attempts else ("isolation_failure" if new else "no_admitted_scene"),
                         pool_before=[s.task_id for s in before], pool_after=[s.task_id for s in self.pool],
                         **{k: course[k] for k in ("target_axis", "accepted", "candidates", "rejection_reasons",
                                                    "sim_steps_spent", "deficits")})
        self._save(f"wave_{wave}.json", wave_info)
        return wave_info, child

    def _merge_training(self):
        # The course never receives the combined archive, including on retries.
        events = self.training.events
        with self.kb.batch():
            for event in events[self._merged:]:
                spec = UnifiedTaskSpec(**event["spec"])
                self.kb.record(event["kind"], spec, **event["details"])
        self._merged = len(events)

    def _commit(self, policies, name, policy):
        self.guard.assert_write_allowed("level2", "franka_rsi/rsi/lineage/" + name + ".py")
        if policies:
            old = next(reversed(policies))
            _write(self.output, f"{old}_to_{name}.diff", _diff(policies[old].source, policy.source, name))
        _write(self.output, name + ".py", policy.source)
        policies[name] = policy

    def _evolve(self):
        policies = {}
        for name, policy in _frozen_policies(()).items():
            self._commit(policies, name, policy)
        self.weights, self.library = pretrain(self.kb)
        self.pool = _seed_pool(52000, 3, self.training)
        self.reserve = _seed_pool(62000, 2, self.kb)
        waves = []
        for wave in range(3, 3 + self.waves):
            try:
                info, child = self._wave(wave, policies[f"U{wave-1}"])
                waves.append(info)
                self._commit(policies, f"U{wave}", child)
            finally:
                self._merge_training()
        return MappingProxyType(policies), waves

    def _blind(self, policies):
        if not self.guard.blind_test_frozen or self._opened:
            raise PermissionError("Requires an unused frozen boundary")
        self._opened = True
        for name, p in policies.items():
            if type(p) is not SelfImproverPolicy or _digest((self.output / f"{name}.py").read_text()) != p.digest:
                raise ValueError("Policy seal mismatch")
        specs = task_registry.external_blind_benchmark_specs()
        if len({s.task_id for s in specs}) != 12 or not all(s.is_external_blind for s in specs):
            raise ValueError("Invalid external split")
        # No training-time overlap oracle. Fail closed on accidental near-duplicates,
        # without drawing replacements or sending any feedback to the proposer.
        for spec in self.pool + self.reserve:
            if overlaps_blind(spec, reference=specs):
                raise PermissionError("Post-seal physical split collision")
        forbidden = set()
        for spec in specs:
            forbidden.add(spec.task_id)
            for value in spec.params.values():
                forbidden.update(value if isinstance(value, tuple) else (value,))
        for p in policies.values():
            validate_self_improver_source("SelfImproverPolicy", p.source, forbidden - {0, 1})
        arms = evaluate_pool(specs, {"v0": None, **policies}, self.budget, self.weights, self.kb,
                             trials=3, frozen=True)
        for key in arms["v0"]:
            for name in policies:
                if arms[name][key]["initial"] != arms["U0"][key]["initial"]:
                    raise ValueError("Initial skill was not paired")
        self._save("blind_arms.json", arms)
        return arms

    def run(self):
        if self._opened:
            raise FileExistsError("Experiment already sealed")
        if any(self.output.iterdir()):
            self.output = Path(mkdtemp(prefix="run-", dir=self.output))
        (self.output / "rejected_candidates").mkdir()
        self.manifest = compute_t0_manifest_hashes(self.guard.repo_root)
        self.kb = FailureKnowledgeBase(self.output / "failure_kb.json")
        self.training = FailureKnowledgeBase(self.output / "training_kb.json")
        self._merged = 0
        with self.guard.guarded_run(self.manifest):
            try:
                policies, waves = self._evolve()
            finally:
                self._merge_training()
                if self.codex:
                    self._save("codex_audit.json", self.codex.audit())
            self.guard = replace(self.guard, blind_test_frozen=True)
            seal = dict(blind_test_frozen=True, retain_all_failures=True, budget=self.budget,
                        manifest_sha256=_digest(_json(self.manifest)),
                        policy_sha256={k: v.digest for k, v in policies.items()},
                        library_sha256=_digest(_json(self.weights)),
                        reserve=[s.task_id for s in self.reserve], pool=[s.task_id for s in self.pool])
            self._save("freeze.json", seal)
            with self.guard.guarded_run(self.manifest):
                arms = self._blind(policies)
        counts = Counter(e["kind"] for e in self.kb.events)
        failures = {k: counts[k] for k in ("task_failure", "tool_failure", "force_overload",
                                           "rejected_scene", "rejected_candidate", "physics_error")}
        support = {k: sum(t["support_overloads"] for t in rows.values()) for k, rows in arms.items()}
        report = dict(**seal, backend=self.backend, mujoco=mujoco.__version__, library=self.library,
                      waves=waves, arms=arms, **summarize(arms), failure_counts=failures,
                      event_counts=dict(counts), support_overloads=support,
                      integrity=dict(verified=True, sha256=seal["manifest_sha256"], files=self.manifest))
        if self.codex:
            report["codex"] = self.codex.audit()
        self._save("report.json", report)
        render(report, self.output)
        return report
