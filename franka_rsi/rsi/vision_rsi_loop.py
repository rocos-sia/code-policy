"""Two train-only rewrites followed by a paired, write-locked MuJoCo comparison."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from difflib import unified_diff
import json
import math
from statistics import mean

import mujoco

from .body_memory import run_backward_transfer
from .boundary import BoundaryEnforcer, compute_t0_manifest_hashes
from .exp1_codex import IsolatedCodexProposer
from .meta_rsi import (CodexBackend, SelfImproverPolicy, _digest, _json, _output, _write,
                       DISCOVERY_CALLS, DISCOVERY_STEPS, DEFAULT_CALLS, DEFAULT_STEPS)
from .vision_report import figures, markdown
from .vision_tasks import MAX_STEPS, dyn, DAY7, WAVE1, WAVE2, Session, day5, evaluate, forbidden_literals, utility


# A fixed sequence, extended with the compositional tools available in V4.
_ORDER = ["identify_timing_model", "calibrate_spatial_bias", "train_residual_bc", "calibrate_params",
          "check_realizability", "expand_observations", "train_residual_dagger", "sim_branch_search",
          "reuse_motion", "identify_body", "reuse_contact"]
U0 = f'''class SelfImproverPolicy:
    def next_action(self, state: dict) -> dict:
        available = [t["tool_name"] for t in state["available_tools"]]
        if state["current_metrics"]["sr"] < 1:
            for name in {_ORDER!r}:
                if name in available:
                    return {{"tool": name, "rationale": "Next affordable intervention"}}
        return {{"tool": "stop", "rationale": "Sequence complete"}}
'''


def _adapt(case, policy, budget, limit, library, *, discover=False):
    session = Session(case, limit, budget, library)
    states = []
    while session.tools():
        state = session.public_state()
        states.append(state)
        action = policy.next_action(state)
        if action["tool"] == "stop":
            break
        session.execute(**action)
    # Training-only coverage after the parent's stop. Never attribute a host
    # exploration to the policy, or expose an audit layout during exploration.
    if discover:
        while available := session.tools():
            states.append(session.public_state())
            session.execute(next(iter(available)), "Training coverage", exploration=True)
    return session, states


def _history(cases, policy, limit, library):
    budget = dict(steps=DISCOVERY_STEPS, calls=DISCOVERY_CALLS)
    if cases not in (WAVE1, WAVE2):
        raise ValueError("Only training cases may enter evolution")
    evidence = []
    for case in cases:
        session, states = _adapt(case, policy, budget, limit, library, discover=True)
        evidence.append(dict(family=case.family, states=states, trace=session.trace,
                             probes=session.probes, parent_sha256=policy.digest))
    return evidence


def analyze(histories):
    """Learn diagnostic prerequisites and rank tools by observed safe return per cost."""
    returns = defaultdict(lambda: defaultdict(list))
    gap = False
    safe = defaultdict(set)
    for history in histories:
        gap |= history["probes"].get("check_realizability", {}).get("realizable") is False
        trace = history["trace"]
        for row in trace[1:]:
            name, result = row["tool"], row["metrics"]
            parent = trace[row["parent"]]["metrics"]
            if result["safe_sr"] > 0 and result["overload_rate"] == 0:
                safe[history["family"]].add(name)
            cost = row["training_steps"] + row["validation_steps"]
            # Score the candidate against the common starting point too. A last
            # safe method can tie the incumbent while using fewer demonstrations.
            gain = utility(result) - utility(parent)
            absolute = utility(result) - utility(trace[0]["metrics"])
            value = (gain + absolute) / 2
            returns[history["family"]][name].append(1000 * value / (cost + row["teacher_steps"]))
    return dict(observation_gap=gap, low_force={k: sorted(v) for k, v in safe.items()}, roi={
        family: {name: mean(values) for name, values in tools.items()}
        for family, tools in returns.items()
    })


def synthesize_mock(stats):
    orders = {family: sorted(tools, key=lambda name: -tools[name])
              for family, tools in stats["roi"].items()}
    return f'''class SelfImproverPolicy:
    def next_action(self, state: dict) -> dict:
        m = state["current_metrics"]
        if m["safe_sr"] >= 1:
            return {{"tool": "stop", "rationale": "Validation succeeded within the force limit"}}
        available = [t["tool_name"] for t in state["available_tools"]]
        if {stats["observation_gap"]!r} and "fz" not in state["active_observation_keys"]:
            for name in ["check_realizability", "expand_observations"]:
                if name in available:
                    return {{"tool": name, "rationale": "Resolve the observed teacher gap first"}}
        orders = {orders!r}
        order = orders.get(state["domain_family"], {_ORDER!r})
        if (m["max_peak_force_n"] or 0) > m["safe_peak_force_n"]:
            low_force = {stats["low_force"]!r}
            for name in order:
                if name in available and name in low_force.get(state["domain_family"], []):
                    return {{"tool": name, "rationale": "Switch to a method with safe validation successes"}}
        for name in order:
            if name in available:
                return {{"tool": name, "rationale": "Prefer higher force-adjusted return per cost"}}
        return {{"tool": "stop", "rationale": "No ranked affordable method"}}
'''


_EVOLVE = """Write an improved SelfImproverPolicy using only the anonymous training data below.
Output raw Python with exactly one class and one method next_action(self, state: dict) -> dict
returning only tool and rationale as short strings. No external tools, other functions, imports,
attributes on self, identifiers of cases, hidden physical constants or string construction.
Only simple conditions, loops, lists, dictionaries and basic builtins. Read the supplied states.
Pick one tool_name from available_tools or stop. Each tool is available at most once. Optimize
independent safe_sr under deployment_budget. Every final validation and audit peak must respect
safe_peak_force_n, even for failures. Preserve earlier skills and raw sr. Prefer fewer steps and
less teacher use. Missing peak means no insertion. Check realizability can unlock additional
observations. Adjacent components may require joint activation before performance improves.
An exploration flag marks extra training trials by the host after the parent stopped."""


def _evolve(parent, waves, budget, backend):
    """Build the prompt here from fresh training sessions only, before any scoring."""
    waves = list(waves)
    if len(waves) not in (1, 2):
        raise ValueError("Expected one or two waves")
    for cases, wave in zip((WAVE1, WAVE2), waves):
        if [h["family"] for h in wave] != [c.family for c in cases]:
            raise ValueError("Invalid training evidence")
    if any(h["parent_sha256"] != parent.digest for h in waves[-1]):
        raise ValueError("Unpaired history")
    evidence = [entry for wave in waves for entry in wave]
    stats = analyze(evidence)
    if backend is None:
        source = synthesize_mock(stats)
    else:
        source = backend._ask(_EVOLVE, dict(parent_source=parent.source, deployment_budget=budget,
                                            histories=evidence, analysis=stats))
        if source.startswith("```python\n") and source.endswith("```"):
            source = source[10:-3].strip()
        source += "\n"
    return SelfImproverPolicy(source, parent.forbidden), stats


def _score(session, trajectory):
    """A one-way referee. Scores are never used to select a snapshot or a tool."""
    final = session.active
    scores = {str(i): evaluate(session.case, skill, audit=True)
              for i, skill in session.snapshots.items() if trajectory or i in (0, final)}
    start, end = scores["0"], scores[str(final)]
    return dict(initial_sr=start["sr"], final_sr=end["sr"], safe_sr=end["safe_sr"],
                delta_pp=100 * (end["sr"] - start["sr"]), scores=scores, final_version=str(final),
                utility=utility(end), trace=session.trace, tools=[r["tool"] for r in session.trace[1:]],
                steps=session.trace[-1]["steps_so_far"], calls=len(session.trace)-1, budget=session.budget,
                teacher_steps=sum(r["teacher_steps"] for r in session.trace),
                audit_steps=sum(s["steps"] for s in scores.values()))


def _arm(cases, policy, budget, limit, library, *, trajectory=False):
    return {case.name: _score(_adapt(case, policy, budget, limit, library)[0], trajectory)
            for case in cases}


def _paired(old, new):
    if old.keys() != new.keys() or not old:
        raise ValueError("Unpaired tasks")
    for key, row in old.items():
        other = new[key]
        if (row["budget"] != other["budget"] or row["trace"][0] != other["trace"][0]
                or row["scores"]["0"] != other["scores"]["0"]):
            raise ValueError("Unpaired starting skill, layout or budget")
    return {key: new[key]["delta_pp"] - row["delta_pp"] for key, row in old.items()}


def promotion_gate(parent, child, limit):
    pairs = _paired(parent, child)
    losses = [key for key in parent if any(child[key][metric] < parent[key][metric]
                                            for metric in ("final_sr", "safe_sr"))]
    excess = {}
    for key, row in child.items():
        version = row["final_version"]
        peak = max(metrics["max_peak_force_n"] or 0 for metrics in (
            row["scores"][version], row["trace"][int(version)]["metrics"]))
        if peak > limit:
            excess[key] = peak
    gain = mean(child[key]["utility"] - parent[key]["utility"] for key in parent)
    saved = sum(parent[key]["steps"] - child[key]["steps"] for key in parent)
    improved = gain > 0 or (gain == 0 and saved > 0)
    return dict(passed=not losses and not excess and improved, regressions=losses, utility_gain=gain,
                steps_saved=saved,
                force_violations=excess, safe_peak_force_n=limit, paired_pp=pairs, R_pp=mean(pairs.values()))


def blind_comparison(guard, manifest, policies, budget, limit, library):
    if not guard.blind_test_frozen:
        raise PermissionError("Blind comparison requires a frozen boundary")
    if tuple(policies) != ("U0", "U1", "U2") or any(type(p) is not SelfImproverPolicy for p in policies.values()):
        raise ValueError("Three validated frozen programs required")
    with guard.guarded_run(manifest):
        arms = {name: _arm(DAY7, policy, budget, limit, library, trajectory=True)
                for name, policy in policies.items()}
        pairs = {f"R{i}": _paired(arms[f"U{i}"], arms[f"U{i+1}"]) for i in range(2)}
        return dict(blind_test_frozen=True, arms=arms, paired_pp=pairs,
                    gains_pp={key: mean(row.values()) for key, row in pairs.items()})


def _run(report, guard, manifest, backend, output):
    budget, limit = report["budget"], report["safe_peak_force_n"]
    policies = {"U0": SelfImproverPolicy(U0, forbidden_literals())}
    _write(output, "U0.py", U0)
    report["backward_transfer"] = run_backward_transfer(contact_force_limit_n=limit)
    library, report["day5"] = day5(limit)
    histories = {}
    for i, cases in enumerate((WAVE1, WAVE2)):
        parent_name, name = f"U{i}", f"U{i+1}"
        parent = policies[parent_name]
        cap = limit * 1.5 if i == 0 else limit
        histories[f"H{i}"] = _history(cases, parent, cap, library)
        _write(output, "improvement_history.json", _json(histories) + "\n")
        guard.assert_write_allowed("level2", f"franka_rsi/rsi/improvers/{name}.py")
        candidate, stats = _evolve(parent, histories.values(), budget, backend)
        if candidate.digest in {p.digest for p in policies.values()}:
            raise ValueError("Repeated program is not a new generation")
        diff = "".join(unified_diff(parent.source.splitlines(True), candidate.source.splitlines(True),
                                    fromfile=parent_name + ".py", tofile=name + ".py"))
        entry = dict(parent=parent_name, candidate=name, parent_sha256=parent.digest,
                     candidate_sha256=candidate.digest, analysis=stats, diff=diff, promoted=False)
        report["lineage"].append(entry)
        _write(output, f"{name}.py", candidate.source)
        _write(output, f"{parent_name}_to_{name}.diff", diff)
        # Re-execute both programs on all prior cases under the new ceiling.
        suite = WAVE1 if i == 0 else WAVE1 + WAVE2
        old = _arm(suite, parent, budget, cap, library)
        new = _arm(suite, candidate, budget, cap, library)
        gate = promotion_gate(old, new, cap)
        report["waves"].append(dict(gate=gate, arms={parent_name: old, name: new}))
        if not gate["passed"]:
            return
        entry["promoted"] = True
        policies[name] = candidate
    frozen = replace(guard, blind_test_frozen=True)
    report["meta_test"] = blind_comparison(frozen, manifest, policies, budget, limit, library)
    report["figures"] = figures(report["meta_test"])


def run_vision_rsi(output_dir, *, backend="mock", model="gpt-6.3-astra", reasoning_effort="high",
                   fast=False, budget_steps=DEFAULT_STEPS, max_calls=DEFAULT_CALLS, safe_force_n=18.0):
    if backend not in ("mock", "codex") or mujoco.__version__ != "3.3.6":
        raise ValueError("Expected mock or codex and MuJoCo 3.3.6")
    if (any(type(v) is not int or v < 1 for v in (budget_steps, max_calls))
            or type(safe_force_n) not in (int, float) or not 0 < safe_force_n < math.inf):
        raise ValueError("Expected positive integer caps and a finite positive force limit")
    if budget_steps < 2 * (dyn.EVAL_MAX_STEPS + MAX_STEPS):
        raise ValueError("Insufficient budget for the initial assembly evaluation")
    guard = BoundaryEnforcer()
    output = _output(output_dir, guard)
    manifest = compute_t0_manifest_hashes(guard.repo_root)
    proposer = (CodexBackend(IsolatedCodexProposer(model, reasoning_effort, fast))
                if backend == "codex" else None)
    report = dict(backend=backend, mujoco=mujoco.__version__, safe_peak_force_n=safe_force_n,
                  budget=dict(steps=budget_steps, calls=max_calls), lineage=[], waves=[])
    try:
        with guard.guarded_run(manifest):
            _run(report, guard, manifest, proposer, output)
    finally:
        if proposer:
            report["codex"] = proposer.audit()
            _write(output, "codex_audit.json", _json(report["codex"]) + "\n")
    report["integrity"] = dict(verified=True, sha256=_digest(_json(manifest)), files=manifest)
    if "figures" in report:
        _write(output, "figures.json", _json(report["figures"]) + "\n")
    _write(output, "report.json", json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    _write(output, "report.md", markdown(report))
    return report
