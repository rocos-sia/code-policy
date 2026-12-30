"""Frozen, between-episode acquisition. No model calls occur inside the backend."""

from __future__ import annotations

from dataclasses import asdict
import difflib
import json
from pathlib import Path

from .audit import AuditChain
from .brain import BrainError, CodexBrain, MockBrain
from .evaluator import checked_episode, finish, full, runner_for
from .freeze import BUDGET, require_freeze
from .local_runner import InMemoryRunner, legacy_regression
from .registry import (
    build_k0_registry,
    digest,
    load_registry,
    retrieve_experience_cards,
    write_json,
)
from .router import HOLD
from .sandbox import verify_candidate_subprocess


def _stage(directory, k0, code, sha, prompt, lineage, *, final=False, extra_prompts=()):
    if digest(code) != sha:
        raise ValueError("Candidate changed after verification")
    sid = "V14-" + digest(prompt.encode())[:16]
    relative = f"promoted/{sid}.py"
    path = directory / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(code)
    patterns = sorted({prompt, *(p for p in extra_prompts if p)})
    registry = load_registry(k0)
    registry["skills"].append(
        dict(
            skill_id=sid,
            module_path=relative,
            class_name="Policy",
            module_sha256=sha,
            keywords=sorted(set(prompt.casefold().split())),
            prompt_patterns=patterns,
            description=prompt,
            experience_card="Use measured state and image timestamps to close the servo loop.",
            origin="v14_acquired",
            lineage=lineage,
        )
    )
    return write_json(
        directory / ("registry_k1.json" if final else "registry.json"), registry
    )


def _probe(runner, k0, task, work, audit, report):
    folder = work / "probe"
    probe = checked_episode(runner, k0, task, 0, folder, False, audit, "probe")
    report["probe"] = probe
    if not probe["valid"] or probe["phase"] != HOLD:
        raise ValueError("No valid capability gap in the probe")
    events = [
        json.loads(line)
        for line in (folder / "gap_queue.jsonl").read_bytes().splitlines()
    ]
    frames = [
        r
        for r in map(json.loads, (folder / "trace.jsonl").read_bytes().splitlines())
        if r["keyframe"]
    ]
    if (
        len(events) != 1
        or events[0]["kind"] != "CapabilityGap"
        or events[0]["prompt"] != probe["prompt"]
        or len(frames) < 2
        or frames[0]["episode_id"] != events[0]["episode_id"]
        or frames[-1]["state_sim_time_s"] <= frames[0]["state_sim_time_s"]
    ):
        raise ValueError("Probe lacks a unique gap or continuous observations")
    for row in frames:
        for side in ("main", "wrist"):
            if not (folder / f"{row['keyframe']}_{side}.png").is_file():
                raise ValueError("Incomplete paired capture")
    if report["mode"] == "B" and probe.get("first_http_ms", probe["router_ms"]) >= 5:
        raise ValueError("Gap handler exceeded 5 ms")
    report["gap"] = events[0]
    audit.append("CapabilityGap", events[0])
    return events[0]["prompt"]


def _dev_feedback(dev, directory, source):
    # Both paired results, and the earliest failing episode's observations.
    failed = next((r for r in dev if not full(r)), dev[0])
    frames = directory / f"dev_{failed['seed']}"
    summary = []
    for item in dev:
        path = directory / f"dev_{item['seed']}" / "trace.jsonl"
        for row in map(json.loads, path.read_bytes().splitlines()):
            if row["keyframe"]:
                summary.append(dict(row, seed=item["seed"]))
    return dict(
        previous_code=source,
        frames_dir=frames,
        trace_summary=summary,
        status=failed["status"],
        reason=failed["reason"],
        metrics={str(r["seed"]): r["metrics"] for r in dev},
        score=[r["score"] for r in dev],
    )


def _acquire(task, work, k0, brain, runner, report, audit, freeze_manifest=None):
    mode = report["mode"]
    prompt = _probe(runner, k0, task, work, audit, report)
    cards = retrieve_experience_cards(prompt, k0, BUDGET["top_k"])
    audit.append("retrieve", cards)
    feedback = None
    previous = ""
    for gen in range(1, BUDGET["max_candidates"] + 1):
        folder = work / f"gen_{gen}"
        item = dict(generation=gen, dev=[], promoted=False)
        report["candidates"].append(item)
        audit.append(
            "generation_started",
            dict(generation=gen, feedback=mode != "C" and bool(feedback)),
        )
        try:
            result = brain.generate(
                run_id=audit.run_id,
                generation=gen,
                prompt=prompt,
                cards=cards,
                probe_dir=work / "probe",
                output_dir=folder,
                feedback=None if mode == "C" else feedback,
                no_feedback=mode == "C",
                timeout_s=BUDGET["max_candidate_wall_s"],
            )
        except BrainError as exc:
            result = exc.result
            item["error"] = str(exc)
        if (
            result.tokens > BUDGET["max_tokens_per_candidate"]
            or result.wall_s > BUDGET["max_candidate_wall_s"]
        ):
            item["error"] = "Model budget exceeded"
        code = result.code_path.read_bytes() if result.code_path.exists() else b""
        source = code.decode("utf-8", errors="replace")
        item.update(
            module_sha256=digest(code),
            input_digest=result.input_digest,
            tokens=result.tokens,
            wall_s=result.wall_s,
        )
        diff = "".join(
            difflib.unified_diff(previous.splitlines(True), source.splitlines(True))
        )
        (folder / "candidate.diff").write_text(diff)
        previous = source
        event = audit.append(
            "brain",
            dict(
                item,
                diff_sha256=digest(diff.encode()),
                artifacts={
                    name: digest((folder / name).read_bytes())
                    for name in (
                        "prompt.txt",
                        "stdout.jsonl",
                        "stderr.log",
                        "brain.json",
                    )
                },
            ),
            input_digest=result.input_digest,
            output_sha256=digest(code),
            tokens=result.tokens,
            wall_s=result.wall_s,
        )
        feedback = dict(
            previous_code=source, status="invalid", reason=item.get("error", "")
        )
        if "error" in item:
            continue
        check = verify_candidate_subprocess(result.code_path, work / "probe")
        item["sandbox"] = asdict(check)
        audit.append("sandbox", item["sandbox"], input_digest=digest(code))
        if not check.passed or check.mean_cpu_ms >= BUDGET["max_mean_cpu_ms"]:
            feedback["reason"] = " ".join(check.ast_errors + check.runtime_errors)
            continue
        lineage = dict(
            run_id=audit.run_id,
            candidate_gen=gen,
            audit_event_id=event["event_id"],
            dev_scores=[],
            mode=mode,
            freeze_sha256=report.get("freeze_sha256"),
        )
        staged = _stage(folder, k0, code, check.module_sha256, prompt, lineage)
        item["registry"] = str(staged)
        for seed in BUDGET["dev_seeds"]:
            result = checked_episode(
                runner,
                staged,
                task,
                seed,
                folder / f"dev_{seed}",
                True,
                audit,
                "candidate_dev",
            )
            item["dev"].append(result)
        lineage["dev_scores"] = [r["score"] for r in item["dev"]]
        successful = all(
            full(r) and r["module_sha256"] == check.module_sha256 for r in item["dev"]
        )
        if successful:
            # B tests removal in a separate library, so test the original legacy routes independently.
            regression = legacy_regression(
                work / "original" / "registry.json" if mode == "B" else staged
            )
            item["legacy_passed"] = regression
            audit.append("legacy_regression", dict(passed=regression, generation=gen))
            if regression:
                if freeze_manifest:
                    require_freeze(freeze_manifest, report["freeze_sha256"])
                promoted = _stage(
                    work,
                    k0,
                    code,
                    check.module_sha256,
                    prompt,
                    lineage,
                    final=True,
                    extra_prompts=[r.get("prompt") for r in item["dev"]],
                )
                report.update(
                    outcome="promoted",
                    promoted_generation=gen,
                    registry_k1=str(promoted),
                )
                item["promoted"] = True
                audit.append(
                    "promotion",
                    dict(lineage=lineage, added=load_registry(promoted)["skills"][-1]),
                    input_digest=digest(Path(k0).read_bytes()),
                    output_sha256=digest(promoted.read_bytes()),
                )
                return
        feedback = _dev_feedback(item["dev"], folder, source) if mode != "C" else None
    report["outcome"] = "budget_exhausted"


def _run(task, work_dir, mode, brain_mode, runner_mode, brain, runner, freeze_manifest):
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Use a new work directory for each independent experiment")
    runner = runner or runner_for(runner_mode)
    brain = brain or {"real": CodexBrain, "mock": MockBrain}[brain_mode]()
    audit = AuditChain(work)
    report = dict(
        run_id=audit.run_id,
        mode=mode,
        task_id=task,
        baseline=[],
        candidates=[],
        promoted_generation=None,
        outcome="aborted",
        synthetic=isinstance(runner, InMemoryRunner) or isinstance(brain, MockBrain),
    )
    try:
        if mode == "B":
            original = build_k0_registry(work / "original")
            row = checked_episode(
                runner, original, task, 0, work / "present", False, audit, "present"
            )
            report["baseline"].append(row)
            if row["skill"] != task or (work / "present" / "gap_queue.jsonl").exists():
                raise ValueError("B1 did not route the existing skill")
            reduced = load_registry(original)
            reduced["skills"] = [r for r in reduced["skills"] if r["skill_id"] != task]
            k0 = write_json(work / "reduced" / "registry.json", reduced)
        else:
            manifest = require_freeze(freeze_manifest)
            report["freeze_sha256"] = manifest["freeze_sha256"]
            audit.append(
                "freeze_before", dict(freeze_sha256=report["freeze_sha256"], mode=mode)
            )
            k0 = Path(manifest["k0_dir"]) / "registry.json"
            for seed in BUDGET["dev_seeds"]:
                row = checked_episode(
                    runner,
                    k0,
                    task,
                    seed,
                    work / f"baseline_{seed}",
                    True,
                    audit,
                    "baseline",
                )
                report["baseline"].append(row)
            if not all(r["valid"] for r in report["baseline"]):
                raise ValueError("Invalid baseline evidence")
        if mode != "B" and all(full(r) for r in report["baseline"]):
            report["outcome"] = "existing_transfer"
        else:
            _acquire(task, work, k0, brain, runner, report, audit, freeze_manifest)
    except Exception as exc:
        report.update(error=str(exc), outcome="aborted")
        raise
    finally:
        if freeze_manifest and "freeze_sha256" in report:
            try:
                require_freeze(freeze_manifest, report["freeze_sha256"])
                audit.append(
                    "freeze_after", dict(freeze_sha256=report["freeze_sha256"])
                )
            except Exception as exc:
                report.update(outcome="freeze_violation", error=str(exc))
                finish(work, report, audit)
                raise
        finish(work, report, audit)
    return report


def run_experiment_b(
    work_dir, brain_mode="real", runner_mode="remote", *, brain=None, runner=None
):
    return _run("W-U12", work_dir, "B", brain_mode, runner_mode, brain, runner, None)


def run_acquisition(
    task_id,
    freeze_manifest,
    mode="A",
    work_dir=None,
    *,
    brain_mode="real",
    runner_mode="remote",
    brain=None,
    runner=None,
):
    if mode not in ("A", "C") or not work_dir or not freeze_manifest:
        raise ValueError("Specify mode A/C, a work directory and a freeze manifest")
    return _run(
        task_id, work_dir, mode, brain_mode, runner_mode, brain, runner, freeze_manifest
    )
