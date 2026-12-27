"""Independent MuJoCo arms. Only JSON crosses a process boundary."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys

from franka_rsi.sim.mujoco_env import measure_sim_steps
from franka_rsi.sim.peg_in_hole_env import OBS_KEYS

from .contact_tools import ContactSkill, ContactTask, _SoftRimResidual
from .l5_tools import LearningSession
from .meta_rsi import SelfImproverPolicy, _json
from .peg_in_hole_tools import ResidualMLP, training_audit
from .scene_generator import internal_scene
from .task_registry import MuJoCoTaskEnv, UnifiedTaskSpec
from .vision_tasks import Case, DEMO, _teacher_steps, summarize_trials


def pretrain(kb):
    """One shared, independent V4 demonstration library, billed separately."""
    task = ContactTask("T5", DEMO.seed, n_train=6, n_val=3, safe_peak_force_n=18.)

    def archive(layout, result):
        params = asdict(layout)
        spec = UnifiedTaskSpec(params.pop("layout_id"), "mujoco_native", ("precise_execution",),
                               "insertion", 3, 18., params)
        kb.record_trials(spec, [asdict(result)], policy="library/train_residual_dagger")

    with kb.batch(), training_audit(archive), measure_sim_steps() as ticks:
        skill, cost, evidence = task.apply("train_residual_dagger", task.initial())
    if cost != ticks[0]:
        raise RuntimeError("Library step mismatch")
    weights = [w.tolist() for w in skill.policy.model._params()]
    return weights, dict(steps=cost, teacher_steps=_teacher_steps(evidence))


def _library(weights):
    model = ResidualMLP(3)
    for dest, values in zip(model._params(), weights, strict=True):
        dest[:] = values
    return ContactSkill(OBS_KEYS, "dagger", _SoftRimResidual(model))


def _measures(trials):
    keys = ("success", "safe_success", "peak_force_n", "steps", "jammed", "failure", "lifted",
            "pick_peak_force_n", "insert_peak_force_n")
    return [dict(trial_index=i, **{k: t[k] for k in keys if k in t}) for i, t in enumerate(trials)]


def _evaluate(spec, source, budget, weights, trials):
    env = MuJoCoTaskEnv(spec)
    limit = spec.safe_peak_force_n
    support, calls, final = [], [], []
    row = dict(support=support, trace=calls, history={"entries": []}, trials=final)
    tool = "evaluate_skill"

    def observe(label, results):
        support.append(dict(label=label, trials=_measures(results)))

    try:
        skill = "v0"
        if source is not None:
            policy = SelfImproverPolicy(source)
            # Preserve the V4 support protocol. Scoring ramps, speeds, handoffs,
            # layouts and bands of clearance do not enter the calibration.
            case = Case("support", spec.domain_family, spec.params["seed"] + 50,
                        "T7_contact" if spec.params.get("missing_force") else "T5",
                        replace(env.fault, belt_accel_m_s2=0.), .052)
            session = LearningSession(case, limit, budget, _library(weights), on_validation=observe)
            row["initial"] = session.metrics
            row["history"] = session.history.to_dict()
            while session.tools():
                tool = "next_action"
                action = policy.next_action(session.public_state())
                tool = action["tool"]
                if tool == "stop":
                    break
                session.execute(**action)
                entry = session.trace[-1]
                metrics = entry["metrics"]
                failed = tool != "check_realizability" and (not entry["accepted"] or metrics["safe_sr"] < 1)
                calls.append(dict(tool=tool, accepted=entry["accepted"], failed=failed, safe_sr=metrics["safe_sr"],
                                  overload_rate=metrics["overload_rate"], teacher_steps=entry["teacher_steps"],
                                  training_steps=entry["training_steps"], validation_steps=entry["validation_steps"],
                                  steps=entry["steps_so_far"]))
                row["history"] = session.history.to_dict()
            skill = session.skill
        tool = "score"
        with measure_sim_steps() as ticks:
            for i, trial in enumerate(env.iter_trials(skill, trials=trials)):
                final.append(dict(_measures([trial])[0], trial_index=i))
        if ticks[0] != sum(t["steps"] for t in final):
            raise RuntimeError("Evaluation step mismatch")
        summary = summarize_trials(final, limit)
        overloads = [s["label"] for s in support for t in s["trials"] if t["peak_force_n"] > limit]
        row.update(sr=summary["sr"], safe_sr=summary["safe_sr"], steps=ticks[0],
                   mean_peak_force_n=summary["mean_peak_force_n"], max_peak_force_n=summary["max_peak_force_n"],
                   overloads=sum(t["peak_force_n"] > limit for t in final),
                   support_overloads=len(overloads), tool_overloads=sum(k != "evaluate_skill" for k in overloads),
                   adaptation_steps=sum(e["budget_spent"] for e in row["history"]["entries"]),
                   teacher_steps=sum(c["teacher_steps"] for c in calls), calls=len(calls),
                   wasted_calls=sum(c["failed"] for c in calls), tools=[c["tool"] for c in calls])
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", failed_tool=tool)
    return row


def _worker(data):
    spec = UnifiedTaskSpec(**data.pop("spec"))
    if spec.is_external_blind != data.pop("frozen") or (not spec.is_external_blind and not internal_scene(spec)):
        raise PermissionError("Wrong evaluation split")
    return _evaluate(spec, **data)


def _launch(request):
    result = subprocess.run([sys.executable, "-B", "-m", "franka_rsi.rsi.l5_evaluation"],
                            input=_json(request), capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[2])
    if result.returncode:
        return dict(error=f"Worker exit {result.returncode}", failed_tool="worker",
                    support=[], trials=[], trace=[])
    return json.loads(result.stdout)


def _archive(kb, spec, label, row):
    for group in row["support"]:
        policy = f"{label}/support/{group['label']}"
        if "/branch/" in group["label"]:
            # Lookahead segments are partial trajectories, not failed insertions.
            for t in group["trials"]:
                if t["peak_force_n"] > spec.safe_peak_force_n:
                    kb.record("force_overload", spec, policy=policy, trial=t, trial_index=t["trial_index"])
        else:
            kb.record_trials(spec, group["trials"], policy=policy)
    kb.record_trials(spec, row["trials"], policy=label)
    for call in row["trace"]:
        failed = call["failed"]
        reason = ("incomplete" if call["accepted"] else "rejected") if failed else "accepted_or_diagnostic"
        kb.record("tool_failure" if failed else "tool_call", spec, policy=label, reason=reason, **call)
    if "error" in row:
        tool = row["failed_tool"]
        kind = "physics_error" if tool in ("score", "worker") else "tool_failure"
        kb.record(kind, spec, policy=label, tool=tool, error_type=row["error"].split(":")[0])


def evaluate_pool(specs, policies, budget, weights, kb, *, trials, frozen=False):
    """Run a fresh, independently billed session for every task and policy."""
    jobs = [(name, spec) for name in policies for spec in specs]
    if not jobs or any(spec.is_external_blind != frozen or (not frozen and not internal_scene(spec))
                       for spec in specs):
        raise PermissionError("Empty or contaminated task split")
    requests = [dict(spec=s.to_dict(), source=policies[name].source if policies[name] else None,
                     budget=budget, weights=weights, trials=trials, frozen=frozen) for name, s in jobs]
    results = {name: {} for name in policies}
    errors = []
    # Threads supervise fresh Python processes. Commit in deterministic order.
    workers = min(len(jobs), os.cpu_count() or 1, 12)
    with ThreadPoolExecutor(workers) as pool, kb.batch():
        for (name, spec), row in zip(jobs, pool.map(_launch, requests), strict=True):
            _archive(kb, spec, name, row)
            if "error" in row:
                errors.append(row["error"])
            results[name][spec.task_id] = row
    if errors:
        raise ValueError(errors[0])
    return results


if __name__ == "__main__":
    print(_json(_worker(json.load(sys.stdin))))
