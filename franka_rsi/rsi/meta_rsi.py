"""Experiments 3 and 4. The host alone owns physics, splits, budgets and promotion."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from difflib import unified_diff
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import mujoco

from franka_rsi.sim.peg_in_hole_env import FORCE_LIMIT

from .boundary import (BoundaryEnforcer, T0_IMMUTABLE_PATHS, compute_t0_manifest_hashes,
                       validate_self_improver_source)
from .exp1_codex import IsolatedCodexProposer
from .hidden_fault_suite import ALL_TASKS, make_task, meta_test_tasks, meta_train_tasks
from .improver_sandbox import run_policy
from .tool_executor import ToolExecutor

DEFAULT_STEPS = 30_000
DEFAULT_CALLS = 3
# Discovery samples more methods. Gate and blind comparison share the requested caps.
DISCOVERY_STEPS = 120_000
DISCOVERY_CALLS = 9

U0_NAIVE_IMPROVER_CODE = '''class SelfImproverPolicy:
    def next_action(self, state: dict) -> dict:
        tried = state["tried_tools"]
        available = [s["tool_name"] for s in state["available_tools"]]
        if state["current_metrics"]["sr"] >= 1:
            return {"tool": "stop", "rationale": "All validation trials succeeded"}
        if state["domain_family"] == "dynamic_grasp":
            order = ["identify_timing_model", "calibrate_spatial_bias",
                     "probe_cross_timing", "probe_static_offset"]
        else:
            order = ["train_residual_rl", "train_residual_bc", "calibrate_params",
                     "train_residual_dagger", "check_realizability",
                     "expand_observations", "sim_branch_search"]
            if "expand_observations" in tried:
                tried = tried[tried.index("expand_observations"):]
                order = ["calibrate_params", "train_residual_dagger", "train_residual_bc"]
        for name in order:
            if name in available and name not in tried:
                return {"tool": name, "rationale": "Try the next method in the fixed sequence"}
        return {"tool": "stop", "rationale": "No further affordable method in sequence"}
'''


def _digest(source):
    return sha256(source.encode()).hexdigest()


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _learning_evidence(box):
    """Whitelist the entire wire history, excluding all final scores and host metadata."""
    return {
        "task_id": box.task.task_id,
        "domain_family": box.task.domain_family,
        "initial_metrics": box.initial,
        "history": box.history.to_dict(),
        "summary": box.history.summary_by_tool(),
        "observations": [{"id": row["id"], "active": row["active"], "evidence": row["evidence"]}
                         for row in box.log],
    }


def analyze_history(boxes):
    """Estimate marginal tool ROI by observation set, including rejected attempts."""
    groups = defaultdict(lambda: defaultdict(lambda: [0.0, 0, 0, 0.0]))
    signals = defaultdict(list)
    gaps = []
    for box in boxes:
        scores = {}
        for record, log in zip(box.history.entries, box.log):
            d = record.decision
            score = record.evaluation.sr_independent
            scores[d.decision_id] = score
            if d.parent_skill_id is None:
                continue
            family = box.task.domain_family
            if family == "contact_insert":
                family = "wrench" if "fz" in d.observation_keys else "position"
            totals = groups[family][d.tool_name]
            totals[0] += score - scores[d.parent_skill_id]
            totals[1] += record.budget_spent
            totals[2] += 1
            totals[3] += record.evaluation.mean_peak_force_n
            if record.realizability_check is not None and family == "position":
                gaps.append(record.realizability_check.sr_gap)
            # The four-speed identification includes a stationary measurement.
            if d.parent_skill_id == "v0":
                for key in ("static_error_mm", "motion_difference_mm"):
                    if key in log["evidence"]:
                        signals[key].append(log["evidence"][key])
    roi = {
        family: {tool: dict(gain_per_1000_steps=1000 * gain / cost, steps=cost, calls=n,
                            mean_peak_force_n=force / n)
                 for tool, (gain, cost, n, force) in tools.items()}
        for family, tools in groups.items()
    }
    return {"roi": roi, "probe_samples": dict(signals), "position_gaps": gaps}


def synthesize_mock(stats):
    """Compile empirical thresholds and ranked actions into ordinary reviewable Python."""
    def ranked(group):
        roi = stats["roi"].get(group, {})
        positive = [k for k in roi if roi[k]["gain_per_1000_steps"] > 0]
        # Discount gains from methods with mean peaks over the load-relief threshold.
        return sorted(positive, key=lambda k: -roi[k]["gain_per_1000_steps"]
                      / max(1, roi[k]["mean_peak_force_n"] / FORCE_LIMIT))

    features = {"calibrate_spatial_bias": "static_error_mm",
                "identify_timing_model": "motion_difference_mm"}
    rules = []
    for name in ranked("dynamic_grasp"):
        key = features[name]
        samples = stats["probe_samples"][key]
        rules.append((name, key, round((min(samples) + max(samples)) / 2, 3)))
    gap = any(x > 0.2 for x in stats["position_gaps"])
    return f'''class SelfImproverPolicy:
    def next_action(self, state: dict) -> dict:
        tried = state["tried_tools"]
        available = [s["tool_name"] for s in state["available_tools"]]
        probes = state["probe_results"]
        if state["current_metrics"]["sr"] >= 1:
            return {{"tool": "stop", "rationale": "All validation trials succeeded"}}
        if state["domain_family"] == "dynamic_grasp":
            probe = "probe_cross_timing"
            if probe not in probes and probe in available:
                return {{"tool": probe, "rationale": "Measure stationary and moving closure"}}
            for name, key, threshold in {rules!r}:
                if name in available and name not in tried and probes.get(probe, {{}}).get(key, 0) > threshold:
                    return {{"tool": name, "rationale": "Observed error exceeds the learned split"}}
        else:
            order = {ranked("wrench")!r}
            if "fz" not in state["active_observation_keys"]:
                check = "check_realizability"
                if {gap!r} and check not in tried and check in available:
                    return {{"tool": check, "rationale": "Test whether the demonstrations are realizable"}}
                if probes.get(check, {{}}).get("realizable") == False and "expand_observations" in available:
                    return {{"tool": "expand_observations", "rationale": "Close the measured student gap"}}
                order = {ranked("position")!r}
            for name in order:
                if name in available and name not in tried:
                    return {{"tool": name, "rationale": "Best remaining observed gain per thousand steps"}}
        return {{"tool": "stop", "rationale": "No affordable positive evidence remains"}}
'''


@dataclass(frozen=True)
class SelfImproverPolicy:
    """A frozen reference to a validated program. No policy is imported by the host."""

    source: str
    forbidden: tuple = ()

    def __post_init__(self):
        validate_self_improver_source("SelfImproverPolicy", self.source, self.forbidden)

    @property
    def digest(self):
        return _digest(self.source)

    def next_action(self, state: dict) -> dict:
        return run_policy(self.source, state, forbidden_literals=self.forbidden, timeout_s=4)


_ACTION = """Choose one affordable learning tool or stop. Maximize independent success per
physics step and minimize peak force. Use only the supplied observations. No external tools.
Return only a JSON object with two short strings, tool and rationale."""
_EVOLVE = """Analyze the complete anonymous learning histories, failed attempts, probe
signals and gain per 1000 simulation steps. Write an improved Python SelfImproverPolicy.
Optimize independent success under the supplied deployment budget, then force and steps.
Return raw Python only, no external tools. Use just one class and one stateless method
next_action(self, state: dict) -> dict returning only tool and rationale as short strings.
Use simple conditionals, local variables, loops, dictionaries, lists, basic builtins,
optional import math, and literal strings. No other imports, helpers, self attributes,
string construction, identifiers of cases, physical constants or references to internals.
Use only the public fields shown. available_tools is a list of specs with tool_name,
estimated_budget and preconditions, tried_tools lists preceding names. Dynamic probes
return static_error_mm and optionally motion_difference_mm. check_realizability returns
realizable and sr_gap. probe_results maps tool names to these dictionaries. Return stop
when finished. The same source must generalize without external state."""


class CodexBackend:
    """An isolated proposer per turn, no repository context or previous conversation."""

    def __init__(self, proposer: IsolatedCodexProposer):
        self.proposer = proposer
        self.calls = []

    def _ask(self, instruction, data):
        prompt = _json(data)
        result = self.proposer.propose(instruction, prompt)
        self.calls.append({
            "mode": "decision" if instruction == _ACTION else "evolution",
            "prompt_sha256": _digest(instruction + "\n\n" + prompt),
            "usage": result.usage, "latency_s": result.latency_s,
            "leakage_detected": result.leakage_detected, "error": result.error,
            "events": result.events,
        })
        if result.leakage_detected or result.error or not result.usage:
            raise ValueError("Isolated Codex audit failed")
        return result.text.strip()

    def next_action(self, state):
        action = json.loads(self._ask(_ACTION, state))
        if type(action) is not dict or action.keys() != {"tool", "rationale"}:
            raise ValueError("Malformed Codex decision")
        return action

    def evolve(self, parent, boxes, stats, budget):
        # Enforce membership at the prompt boundary too. No untrusted caller
        # may slip an extra task into the history or the derived statistics.
        training = [make_task(k).task_id for k in meta_train_tasks]
        if [b.task.task_id for b in boxes] != training or stats != analyze_history(boxes):
            raise ValueError("Invalid training evidence")
        source = self._ask(_EVOLVE, {
            "parent_source": parent.source,
            "deployment_budget": budget,
            "histories": [_learning_evidence(box) for box in boxes],
            "analysis": stats,
            "public_state_examples": [box.public_state() for box in boxes],
        })
        if source.startswith("```python\n") and source.endswith("```"):
            source = source[10:-3].strip()
        return source + "\n"

    def audit(self):
        totals = Counter()
        for call in self.calls:
            totals.update(call["usage"])
        return {"model": self.proposer.model, "calls": self.calls, "usage": dict(totals),
                "leakage_detected": any(c["leakage_detected"] for c in self.calls)}


def adapt(task, policy, budget):
    box = ToolExecutor(task, budget["steps"], budget["calls"])
    while box.available_tools():
        proposal = policy.next_action(box.public_state())
        if isinstance(policy, CodexBackend):
            latency = math.ceil(1000 * policy.calls[-1]["latency_s"])
            box.remaining = replace(box.remaining, ledger=box.remaining.ledger.debit(inference_ms=latency))
        if proposal["tool"] == "stop":
            break
        box.execute(**proposal)
    return box


def _score(box, archive, *, trajectory):
    """Post-decision referee. No score in this function goes back into a policy."""
    scoring = box.task.scoring
    final = box.version.skill_id
    scores = {key: scoring.evaluate(skill) for key, skill in box.snapshots.items()
              if trajectory or key in ("v0", final)}
    initial_sr, final_sr = scores["v0"]["sr"], scores[final]["sr"]
    audit_steps = sum(row["steps"] for row in scores.values())
    replay = []
    for task, skill, old_sr in archive:
        result = task.scoring.evaluate(skill)
        replay.append({"task_id": task.task_id, "before": old_sr, "after": result["sr"],
                       "steps": result["steps"]})
        audit_steps += result["steps"]
    if final_sr >= 0.5 and final_sr > initial_sr:
        archive.append((box.task, box.skill, final_sr))
    losses = [max(0.0, row["before"] - row["after"]) for row in replay]
    calls = len(box.log) - 1
    best = max((i for i, row in enumerate(box.log) if row["active"] in scores),
               key=lambda i: scores[box.log[i]["active"]]["sr"])
    overhead = {"check_realizability", "probe_static_offset", "probe_cross_timing", "expand_observations"}
    no_gain, ineffective = 0, 0
    for i, entry in enumerate(box.history.entries[1:], 1):
        before = box.log[i-1]["active"]
        if entry.evaluation.sr_independent <= box.log[int(before[1:])]["metrics"]["sr"]:
            no_gain += 1
            ineffective += int(entry.decision.tool_name not in overhead)
    steps = box.limit.steps - box.remaining.steps
    return {
        "task_id": box.task.task_id, "initial_sr": initial_sr, "final_sr": final_sr,
        "delta_pp": 100 * (final_sr - initial_sr), "final_version": final, "scores": scores,
        "budget": box.limit.to_dict(), "remaining": box.remaining.to_dict(),
        "steps": steps, "calls": calls, "audit_steps": audit_steps, "total_steps": steps + audit_steps,
        "best_sr": scores[box.log[best]["active"]]["sr"] if trajectory else None,
        "steps_to_best": box.log[best]["steps_so_far"] if trajectory else None,
        "calls_to_best": best if trajectory else None,
        "waste_rate": ineffective / calls if calls else 0, "no_gain_rate": no_gain / calls if calls else 0,
        "gain_pp_per_1000_steps": 100000 * (final_sr - initial_sr) / steps,
        "regression": replay,
        "retention_rate": mean(float(x == 0) for x in losses) if replay else None,
        "forgetting_pp": 100 * mean(losses) if replay else None,
        "tool_roi": box.history.summary_by_tool(), "trace": box.log,
        "tools": [e.decision.tool_name for e in box.history.entries[1:]],
    }


def _arm(names, policy, budget, histories, *, trajectory=False):
    archive, boxes, rows = [], [], {}
    for name in names:
        box = adapt(make_task(name), policy, budget)
        boxes.append(box)
        rows[name] = _score(box, archive, trajectory=trajectory)
        histories[name] = box.history.to_dict()
    return rows, boxes


def _compare(arms):
    pairs = {}
    for name, old in arms["U0"].items():
        new = arms["U1"][name]
        if (old["budget"] != new["budget"] or old["task_id"] != new["task_id"]
                or old["trace"][0] != new["trace"][0] or old["scores"]["v0"] != new["scores"]["v0"]):
            raise ValueError("Unpaired initial skill, physics or budget")
        pairs[name] = {
            "R_pp": new["delta_pp"] - old["delta_pp"],
            "efficiency_gain_pp_per_1000_steps": new["gain_pp_per_1000_steps"] - old["gain_pp_per_1000_steps"],
            "steps_saved": old["steps"] - new["steps"],
        }
    return {"pairs": pairs, **{k: mean(row[k] for row in pairs.values())
                              for k in next(iter(pairs.values()))}}


def _gate(arms):
    metrics = _compare(arms)
    retained = all(arms["U1"][name]["final_sr"] >= 0.5
                   for name, row in arms["U0"].items() if row["final_sr"] >= 0.5)
    forces = {}
    for arm, rows in arms.items():
        forces[arm] = mean(row["scores"][row["final_version"]]["mean_peak_force_n"]
                           for row in rows.values() if "mean_peak_force_n" in row["scores"]["v0"])
    metrics.update(retained=retained, mean_peak_force_n=forces)
    metrics["passed"] = (retained and metrics["R_pp"] >= 0 and forces["U1"] <= forces["U0"]
                         and all(not row["forgetting_pp"] for row in arms["U1"].values()))
    return metrics


def blind_comparison(guard, manifest, policies, budget, histories):
    if not guard.blind_test_frozen:
        raise PermissionError("Blind comparison requires a frozen boundary")
    with guard.guarded_run(manifest):
        arms = {}
        for name, policy in policies.items():
            if type(policy) is not SelfImproverPolicy:
                raise ValueError("Only frozen sources may enter the comparison")
            arms[name], _ = _arm(meta_test_tasks, policy, budget, histories.setdefault(name, {}),
                                 trajectory=True)
        return {**_compare(arms), "arms": arms, "blind_test_frozen": True}


def _run_experiment(report, histories, backend, guard, manifest):
    budget = report["budget"]
    if report["experiment"] == 3 and backend:
        # Isolated online choices are a separate run. No such transcript is
        # ever imported into an experiment 4 run.
        report["decisions"], _ = _arm(ALL_TASKS, backend, budget,
                                      histories.setdefault("decisions", {}), trajectory=True)
        return
    forbidden = tuple(set().union(*(make_task(k).forbidden_literals() for k in ALL_TASKS)))
    founder = SelfImproverPolicy(U0_NAIVE_IMPROVER_CODE, forbidden)
    report["discovery"], boxes = _arm(
        meta_train_tasks, founder, {"steps": DISCOVERY_STEPS, "calls": DISCOVERY_CALLS},
        histories.setdefault("discovery", {}))
    stats = report["analysis"] = analyze_history(boxes)
    source = backend.evolve(founder, boxes, stats, budget) if backend else synthesize_mock(stats)
    if source == founder.source:
        raise ValueError("The proposed source is identical to its parent")
    guard.assert_write_allowed("level2", "franka_rsi/rsi/improvers/candidate.py")
    candidate = SelfImproverPolicy(source, forbidden)
    policies = {"U0": founder, "U1": candidate}
    report["lineage"] = {
        "parent_sha256": founder.digest, "candidate_sha256": candidate.digest,
        "sources": {k: p.source for k, p in policies.items()},
        "diff": "".join(unified_diff(founder.source.splitlines(True), source.splitlines(True),
                                     fromfile="U0.py", tofile="U1.py")),
    }
    train = report["meta_train"] = {}
    for name, policy in policies.items():
        train[name], _ = _arm(meta_train_tasks, policy, budget,
                              histories.setdefault("meta_train", {}).setdefault(name, {}))
    gate = report["gate"] = _gate(train)
    report["lineage"]["promoted"] = gate["passed"]
    if not gate["passed"]:
        return
    if report["experiment"] == 3:
        report["decisions"], _ = _arm(ALL_TASKS, candidate, budget,
                                      histories.setdefault("decisions", {}), trajectory=True)
        return
    frozen = replace(guard, blind_test_frozen=True)
    report["meta_test"] = blind_comparison(frozen, manifest, policies, budget,
                                            histories.setdefault("meta_test", {}))


def _markdown(report):
    b = report["budget"]
    lines = [
        "# 自主工具选择与改进器对照", "",
        f"MuJoCo {report['mujoco']}，后端 {report['backend']}。每任务预算 {b['steps']} 步，最多 {b['calls']} 次工具调用。",
        "预算计入初始验证、工具训练、分支、诊断与候选验证。决策结束后，独立裁判在新布局复测，另列评分和回归步数。",
        "每个任务从本任务的初始技能重新开始。保留率按此前独立 SR 达到 50% 的归档技能重新运行后未降分的比例计算。",
        "遗忘是各归档技能 SR 正向损失的均值。没有可回放技能时显示 —。此指标衡量版本保存，不衡量共享权重的迁移。",
        "浪费率为未提高验证 SR 的修改次数除以全部调用次数，诊断和扩观测不计入分子。效率为独立 SR 增量除以千步。",
        "",
    ]
    if "gate" in report:
        lines += ["## 训练集晋升门", "",
                  "同预算下要求平均独立 SR 与插孔平均峰值力均无退化，保持原先达到 50% 的任务且归档回放无遗忘。",
                  f"晋升结果为 {report['gate']['passed']}。训练集平均增益差 {report['gate']['R_pp']:+.2f} 个百分点。", ""]
    blind = report.get("meta_test")
    if blind:
        lines += ["## 冻结留出比较", "",
                  f"R(B) = Δ(U1,B) − Δ(U0,B) = **{blind['R_pp']:+.2f} 个百分点**。"
                  f"效率差 {blind['efficiency_gain_pp_per_1000_steps']:+.3f} 个百分点/千步。",
                  "三项任务等权。最高 SR 取已接受版本首次在独立评分达到最高值的时点，最终 SR 使用实际停机版本。",
                  "样本量有限，单次配对差值不能证明普遍的递归增益。", "",
                  "|任务|U0 增量 pp|U1 增量 pp|R(B) pp|效率差 pp/千步|", "|---|---:|---:|---:|---:|"]
        for name, pair in blind["pairs"].items():
            u, v = (arm[name] for arm in blind["arms"].values())
            lines.append(f"|{name}|{u['delta_pp']:+.2f}|{v['delta_pp']:+.2f}|{pair['R_pp']:+.2f}|"
                         f"{pair['efficiency_gain_pp_per_1000_steps']:+.3f}|")
        lines.append("")
    sections = []
    if "discovery" in report:
        sections.append(("U0 采集历史", report["discovery"]))
        sections.extend((f"训练门 {key}", rows) for key, rows in report["meta_train"].items())
    if blind:
        sections.extend((f"冻结 {key}", rows) for key, rows in blind["arms"].items())
    if "decisions" in report:
        sections.append(("自主决策", report["decisions"]))
    for title, rows in sections:
        lines += [f"## {title}", "",
                  "|任务|初始 → 最终 SR|平均峰值 N|步数 / 调用|到最高 SR 步数 / 调用|浪费率|保持率|遗忘 pp|裁判步数|工具序列|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for name, row in rows.items():
            metrics = row["scores"][row["final_version"]]
            force = f"{metrics['mean_peak_force_n']:.2f}" if "mean_peak_force_n" in metrics else "—"
            best = "—" if row["best_sr"] is None else f"{row['steps_to_best']} / {row['calls_to_best']}"
            retention = "—" if not row["regression"] else f"{row['retention_rate']:.1%}"
            loss = "—" if not row["regression"] else f"{row['forgetting_pp']:.2f}"
            lines.append(f"|{name}|{row['initial_sr']:.1%} → {row['final_sr']:.1%}|{force}|"
                         f"{row['steps']} / {row['calls']}|{best}|{row['waste_rate']:.1%}|{retention}|{loss}|"
                         f"{row['audit_steps']}|{' → '.join(row['tools'])}|")
        lines.append("")
    lines += ["## 完整性与谱系", "",
              f"T0 进出校验通过，清单 SHA-256 为 `{report['integrity']['sha256']}`。"]
    if "codex" in report:
        lines += [f"隔离调用共 {len(report['codex']['calls'])} 次，消耗 {report['codex']['usage']['total_tokens']} tokens。"]
    if "lineage" in report:
        lineage = report["lineage"]
        lines += [f"父版本 `{lineage['parent_sha256']}`，候选 `{lineage['candidate_sha256']}`。",
                  "", "```diff", lineage["diff"], "```"]
    return "\n".join(lines) + "\n"


def _output(output_dir, guard):
    path = Path(output_dir).resolve()
    for name in T0_IMMUTABLE_PATHS:
        if path.is_relative_to(guard.repo_root / name):
            raise PermissionError("Reports cannot target T0")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _write(output, filename, content):
    target = output / filename
    if target.is_symlink() or (target.exists() and target.stat().st_nlink != 1):
        raise PermissionError("Linked report target")
    target.write_text(content, encoding="utf-8")


def run_exp34(output_dir, *, backend="mock", model="gpt-6.3-astra", reasoning_effort="high",
              fast=False, budget_steps=DEFAULT_STEPS, max_calls=DEFAULT_CALLS, experiment=4):
    if backend not in ("mock", "codex") or experiment not in (3, 4):
        raise ValueError("Unknown experiment or backend")
    if type(max_calls) is not int or max_calls < 1 or type(budget_steps) is not int or budget_steps < 1:
        raise ValueError("Positive integer caps required")
    guard = BoundaryEnforcer()
    output = _output(output_dir, guard)
    manifest = compute_t0_manifest_hashes(guard.repo_root)
    codex = (CodexBackend(IsolatedCodexProposer(model, reasoning_effort, fast))
             if backend == "codex" else None)
    report = {"backend": backend, "experiment": experiment, "mujoco": mujoco.__version__,
              "budget": {"steps": budget_steps, "calls": max_calls}}
    histories = {}
    try:
        with guard.guarded_run(manifest):
            _run_experiment(report, histories, codex, guard, manifest)
    finally:
        if codex:
            report["codex"] = codex.audit()
            _write(output, "codex_audit.json", _json(report["codex"]) + "\n")
    report["integrity"] = {"verified": True, "sha256": _digest(_json(manifest)), "files": manifest}
    if "lineage" in report:
        for arm, source in report["lineage"]["sources"].items():
            _write(output, f"{arm}.py", source)
        _write(output, "U0_to_U1.diff", report["lineage"]["diff"])
    _write(output, "improvement_history.json", _json(histories) + "\n")
    _write(output, "report.json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    _write(output, "report.md", _markdown(report))
    return report
