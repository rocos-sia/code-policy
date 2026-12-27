"""Frozen V4 transfer audit followed by deficit-driven, physically gated training."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean

import mujoco
import numpy as np

from .boundary import BoundaryEnforcer, compute_t0_manifest_hashes
from .capability_kb import CapabilityProfile, FailureKnowledgeBase
from .contact_tools import ContactTask
from .meta_rsi import DEFAULT_CALLS, DEFAULT_STEPS, SelfImproverPolicy, _digest, _json, _output, _write
from .peg_in_hole_tools import training_audit
from .ruabench_bridge import RUABenchPandaAdapter, load_ruabench_catalog
from .scene_generator import AutoSceneGenerator
from .solvability import SolvabilityVerifier
from .task_registry import MuJoCoTaskEnv, TaskRegistry, UnifiedTaskSpec, external_blind_benchmark_specs
from .vision_rsi_loop import U0
from .vision_tasks import Case, DEMO, Session, forbidden_literals, summarize_trials


class DeficitDrivenCurriculum:
    """Use the weakest measured axis and only sanitized history to propose a wave."""

    def __init__(self, profile: CapabilityProfile, kb: FailureKnowledgeBase, *, seed=51001, trials=5, internal_only=False):
        self.profile, self.kb = profile, kb
        self.seed = seed
        self.verifier = SolvabilityVerifier(kb, trials=trials, internal_only=internal_only)

    def generate(self, *, batch_size: int = 5) -> dict:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected a positive batch size")
        target = self.profile.weakest_axis()
        deficits = self.profile.deficits()
        history = Counter()
        for group in self.kb.clusters():
            if group["high_value"]:
                for axis in group["axes"]:
                    history[axis] += group["count"]
        # Preserve the measured target. Recurrent failures move the draw toward
        # the upper end of its tier, with a bounded effect for long histories.
        priorities = {a: d + (1 - d) * history[a] / (history[a] + 5) for a, d in deficits.items()}
        previous = sum(e["kind"] in ("screening", "rejected_scene") for e in self.kb.events)
        proposals, accepted = [], []
        rejected = Counter()

        def screen(spec, reason=None):
            report = self.verifier.verify(spec)
            if reason is not None and report.rejection_reason != reason:
                raise RuntimeError("Generator and verifier disagree on exclusion")
            proposals.append(dict(spec=spec.to_dict(), **asdict(report)))
            if report.accepted:
                accepted.append(spec.to_dict())
            else:
                rejected[report.rejection_reason] += 1

        generator = AutoSceneGenerator(self.seed + previous, on_reject=screen,
                                       internal_only=self.verifier.internal_only)
        tiers = np.linspace(1, 5, batch_size).round().astype(int).tolist() if batch_size > 1 else [3]
        for tier in tiers:
            spec, = generator.generate((target,), tier, deficits=priorities)
            screen(spec)
        return dict(target_axis=target, deficits=deficits, historical_failures=dict(history),
                    seed=self.seed + previous, trials_per_role=self.verifier.trials,
                    candidates=len(proposals), accepted=len(accepted), pass_rate=len(accepted) / len(proposals),
                    rejection_reasons=dict(rejected), tasks=accepted, screening=proposals,
                    sim_steps_spent=sum(p["sim_steps_spent"] for p in proposals))


def _frozen_policies(specs):
    # These exact promoted programs come from logs/vision-rsi/live-codex-v4.
    # No scores, cached skill weights or tool decisions are loaded.
    frozen = json.loads(Path(__file__).with_name("l5_policies.json").read_text())
    forbidden = set(forbidden_literals())
    for spec in specs:
        forbidden.add(spec.task_id)
        for v in spec.params.values():
            forbidden.update(v if isinstance(v, tuple) else (v,))
    literals = tuple(forbidden - {0, 1})
    policies = {"U0": SelfImproverPolicy(U0, literals)}
    for i in (1, 2):
        name = f"U{i}"
        item = frozen[name]
        policy = SelfImproverPolicy(item["source"], literals)
        if policy.digest != item["sha256"] or item["parent_sha256"] != policies[f"U{i-1}"].digest:
            raise ValueError("Invalid frozen policy lineage")
        policies[name] = policy
    return policies


def _adapt(spec, env, name, policy, library, kb):
    # Calibrate the same hardware on separate, nominal constant-speed runs.
    # The audit ramp, speed, handoff, socket and evaluation seeds are withheld.
    support = Case("support", spec.domain_family, spec.params["seed"] + 50,
                   "T7_contact" if spec.params.get("missing_force") else "T5",
                   replace(env.fault, belt_accel_m_s2=0.), .052)
    budget = dict(steps=DEFAULT_STEPS, calls=DEFAULT_CALLS)

    def archive(tool, trials):
        kb.record_trials(spec, trials, policy=f"{name}/support/{tool}")

    tool = "evaluate_skill"
    try:
        session = Session(support, spec.safe_peak_force_n, budget, library, on_validation=archive)
        while session.tools():
            # Expose dimensionless peak/limit ratios to the old comparison API.
            state = session.public_state()
            metrics = session.metrics
            peak = metrics["max_peak_force_n"]
            state["current_metrics"] = dict(
                sr=metrics["sr"], safe_sr=metrics["safe_sr"], overload_rate=metrics["overload_rate"],
                max_peak_force_n=None if peak is None else peak / spec.safe_peak_force_n,
                safe_peak_force_n=1.,
            )
            tool = "next_action"
            action = policy.next_action(state)
            tool = action["tool"]
            if tool == "stop":
                break
            session.execute(**action)
            row = session.trace[-1]
            if tool != "check_realizability" and (not row["accepted"] or row["metrics"]["safe_sr"] < 1):
                kb.record("tool_failure", spec, policy=name, tool=tool, steps=row["steps_so_far"],
                          reason="rejected" if not row["accepted"] else "unsafe_or_incomplete")
    except Exception as exc:
        kb.record("tool_failure", spec, policy=name, tool=tool, error_type=type(exc).__name__)
        raise
    return session


def _audit_arm(spec, env, name, policy, library, kb, profile, trials):
    session = _adapt(spec, env, name, policy, library, kb) if policy else None
    skill = session.skill if session else "v0"
    results = []
    try:
        results.extend(env.iter_trials(skill, trials=trials))
    except Exception as exc:
        kb.record("physics_error", spec, policy=name, error_type=type(exc).__name__)
        raise
    finally:
        kb.record_trials(spec, results, policy=name)
    if profile is not None:
        profile.update(spec, results)
    # Only outcome measures, no layouts or measured handoff vectors, leave the referee.
    measures = ("success", "safe_success", "peak_force_n", "steps", "lifted", "failure",
                "pick_peak_force_n", "insert_peak_force_n", "jammed")
    return dict(**summarize_trials(results, spec.safe_peak_force_n),
                trials=[{k: t[k] for k in measures if k in t} for t in results],
                adaptation_steps=session.trace[-1]["steps_so_far"] if session else 0,
                tools=[r["tool"] for r in session.trace[1:]] if session else [])


def paired_bootstrap(before, after, metric="safe_sr"):
    """Resample whole matched tasks. Never treat repeated seeds as independent tasks."""
    if not before or before.keys() != after.keys():
        raise ValueError("Expected paired tasks")
    if metric not in ("sr", "safe_sr", "adaptation_steps"):
        raise ValueError("Unknown comparison metric")
    steps = metric == "adaptation_steps"
    scale = 1 if steps else 100
    changes = np.array([scale * (after[k][metric] - before[k][metric]) for k in before])
    draws = np.random.default_rng(51000).choice(changes, size=(10000, len(changes)))
    unit = "steps" if steps else "pp"
    return {"n_pairs": len(changes), "constant_difference": bool(np.ptp(changes) == 0),
            f"delta_{unit}": float(changes.mean()),
            f"ci95_{unit}": np.percentile(draws.mean(axis=1), [2.5, 97.5]).tolist()}


def _benchmark(guard, registry, kb, *, trials=3):
    if not guard.blind_test_frozen:
        raise PermissionError("Blind audit requires a frozen boundary")
    specs = external_blind_benchmark_specs()
    policies = _frozen_policies(specs)
    # Shared library training uses only the original V4 demonstration split.
    local = ContactTask("T5", DEMO.seed, n_train=6, n_val=3, safe_peak_force_n=18.)

    def archive_demo(layout, result):
        params = asdict(layout)
        task_id = params.pop("layout_id")
        spec = UnifiedTaskSpec(task_id, "mujoco_native", ("precise_execution", "reactive_control"),
                               "insertion", 3, 18., params)
        kb.record_trials(spec, [asdict(result)], policy="library/train_residual_dagger")

    with kb.batch(), training_audit(archive_demo):
        library, cost, _ = local.apply("train_residual_dagger", local.initial())
    arms = {name: {} for name in ("v0", *policies)}
    profile = CapabilityProfile()
    for spec in specs:
        registry.register(spec)
        env = MuJoCoTaskEnv(spec)
        for name in arms:
            with kb.batch():
                arms[name][spec.task_id] = _audit_arm(
                    spec, env, name, policies.get(name), library, kb, profile if name == "U2" else None, trials)
    scores = {name: {key: mean(row[key] for row in rows.values()) for key in ("sr", "safe_sr")}
              for name, rows in arms.items()}
    pairs = {f"{a}_to_{b}": {metric: paired_bootstrap(arms[a], arms[b], metric)
                             for metric in ("sr", "safe_sr", "adaptation_steps")}
             for a, b in (("v0", "U0"), ("v0", "U1"), ("v0", "U2"),
                          ("U0", "U1"), ("U1", "U2"), ("U0", "U2"))}
    return profile, dict(mujoco=mujoco.__version__, frozen=True, tasks=len(specs), trials_per_task=trials,
                         library_steps=cost, policy_sha256={n: p.digest for n, p in policies.items()},
                         budget=dict(steps=DEFAULT_STEPS, calls=DEFAULT_CALLS),
                         arms=arms, scores=scores, paired_bootstrap=pairs)


def _markdown(result, audit):
    lines = [
        "# L5 课程验收", "",
        f"MuJoCo {audit['mujoco']}。RUABench 导入 {result['atomic']} 项原子目录，另留出 "
        f"{result['held_out']} 项组合目录。Isaac Sim 为 `{result['isaac_status']}`，未计入成绩。", "",
        "## 外部冻结盲测", "",
        f"{audit['tasks']} 项任务，每项 {audit['trials_per_task']} 个配对布局。v0 为未经适配的技能。"
        "U0、U1、U2 采用 V4 冻结策略，每臂在独立校准布局上最多使用 3 次工具和 30000 步。"
        "评测使用真实抓取和插孔，组合任务跨场景传递实测残差，未模拟两场景间的搬运轨迹。", "",
        "|策略|SR|Safe-SR|", "|---|---:|---:|",
    ]
    for name, score in audit["scores"].items():
        lines.append(f"|{name}|{score['sr']:.2%}|{score['safe_sr']:.2%}|")
    lines.extend(["", "以任务为配对单位重采样 10000 次，报告平均差值和 95% 百分位区间。"
                  "适配步数包含工具调用和验证，不含最终盲测。", "",
                  "|比较|Safe-SR 差值（百分点）|每任务适配步数差值|",
                  "|---|---:|---:|"])
    for name, pair in audit["paired_bootstrap"].items():
        item = pair["safe_sr"]
        lo, hi = item["ci95_pp"]
        cost = pair["adaptation_steps"]
        low, high = cost["ci95_steps"]
        lines.append(f"|{name.replace('_to_', ' → ')}|{item['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
                     f"|{cost['delta_steps']:+.1f} [{low:+.1f}, {high:+.1f}]|")
    if any(pair["safe_sr"]["constant_difference"] for pair in audit["paired_bootstrap"].values()):
        lines.extend(["", "若所有配对任务上的差值相同，重采样区间会退化到一个点。"
                      "零宽区间不能证明两种策略等效。"])
    lines.extend(["", "## U2 缺陷驱动课程", "",
                  f"目标为 `{result['target_axis']}`。通过 {result['accepted']}/{result['candidates']} "
                  f"（{result['pass_rate']:.1%}）。拒绝统计为 `{_json(result['rejection_reasons'])}`。",
                  "能力表按实测回合加权，未测组合留空。失败档案中的外部盲测事件不参与训练指纹聚类。",
                  "具体配对结果见 blind_audit.json，全部筛选记录见 generated_curriculum.json。", ""])
    return "\n".join(lines)


def run_curriculum_check(output_dir):
    if mujoco.__version__ != "3.3.6":
        raise RuntimeError("Requires MuJoCo 3.3.6")
    guard = BoundaryEnforcer()
    output = _output(output_dir, guard)
    manifest = compute_t0_manifest_hashes(guard.repo_root)
    kb = FailureKnowledgeBase(output / "failure_kb.json")
    with guard.guarded_run(manifest):
        catalog = load_ruabench_catalog()
        registry = TaskRegistry(s for s in catalog if not s.is_external_blind)
        atomic = len(registry)
        frozen = replace(guard, blind_test_frozen=True)
        with frozen.guarded_run(manifest):
            profile, audit = _benchmark(frozen, registry, kb)
        profile.save(output / "capability_profile.json")
        audit["manifest_sha256"] = _digest(_json(manifest))
        _write(output, "blind_audit.json", _json(audit) + "\n")
        course = DeficitDrivenCurriculum(profile, kb).generate()
        _write(output, "generated_curriculum.json", _json(course) + "\n")
    result = dict(report=str(output / "report.md"), atomic=atomic, held_out=len(catalog) - atomic,
                  isaac_status=RUABenchPandaAdapter().status, scores=audit["scores"],
                  **{k: course[k] for k in ("target_axis", "candidates", "accepted", "pass_rate", "rejection_reasons")})
    _write(output, "report.md", _markdown(result, audit))
    return result
