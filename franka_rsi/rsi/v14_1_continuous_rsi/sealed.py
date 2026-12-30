"""One locked adjudication plan. No episode from this phase can return to training."""

from collections import Counter
from pathlib import Path

from ..v14_autonomous_acquisition.registry import load_registry, write_json
from .checkpoint import Exhausted, InfrastructureHalt, read
from .snapshot import publish_deployment_snapshot, require_snapshot


def measures(rows):
    return dict(
        full=sum(r["complete"] for r in rows),
        mean=sum(r["score"] for r in rows) / len(rows),
        valid=sum(r["valid"] is True for r in rows),
    )


def _plan(run):
    s = run.state
    start, final = run.manifest["start_snapshot_dir"], s["active_snapshot_dir"]
    locks = {start: run.manifest["snapshot_sha256"], final: s["active_snapshot_sha256"]}
    cases = {}

    def add(directory, task, seeds):
        return [
            cases.setdefault(
                f"sealed/{locks[directory]}/{task}/{seed}",
                dict(directory=directory, task=task, seed=seed),
            )
            for seed in seeds
        ]

    tests = {}
    previous = {}
    for job in s["completed_jobs"]:
        task = job["task_id"]
        locks[job["parent_dir"]] = job["parent_snapshot_sha256"]
        locks[job["child_dir"]] = job["child_snapshot_sha256"]
        versions = dict(
            start=start, final=final, parent=job["parent_dir"], child=job["child_dir"]
        )
        tests[task] = {
            name: add(path, task, run.budget["sealed_seeds"])
            for name, path in versions.items()
        }
        if job["outcome"] == "val_promoted":
            previous[task] = job
    for directory, sha in locks.items():
        require_snapshot(directory, sha)
    legacy = {}
    seeds = run.spec["final_legacy_seeds"]
    for task in run.spec["legacy_tasks"]:
        legacy[task] = (add(start, task, seeds), add(final, task, seeds))
    for entry in load_registry(Path(final) / "registry.json")["skills"]:
        if entry.get("stage") not in {"val_promoted", "deployable"}:
            continue
        task = entry["task_id"]
        if task in legacy:
            continue
        if task in previous:
            # Compare to the exact promoted policy's frozen, read-only Dev episodes.
            job = previous[task]
            base = f"{job['key']}/gen_{job['generation']}"
            baseline = [dict(result=run.steps[f"{base}/dev_{seed}"]) for seed in seeds]
        else:
            baseline = add(start, task, seeds)
        legacy[task] = (baseline, add(final, task, seeds))
    return locks, cases, tests, legacy


def _evidence(row):
    return {
        k: row.get(k)
        for k in (
            "seed",
            "score",
            "status",
            "valid",
            "complete",
            "skill",
            "module_sha256",
            "readonly",
            "rejected_replies",
            "out_of_limit_count",
            "trace_sha256",
            "registry_sha256",
        )
    }


def _regressions(run, legacy):
    failures, comparisons = [], []
    for task, (old, new) in legacy.items():
        for first, last in zip(old, new):
            a, b = first["result"], last["result"]
            failure = (
                not run.clean(a)
                or not run.clean(b)
                or a["complete"]
                and not b["complete"]
                or not b.get("skill")
            )
            if failure:
                failures.append([task, b["seed"]])
            comparisons.append(
                dict(
                    task_id=task,
                    seed=b["seed"],
                    baseline=_evidence(a),
                    final=_evidence(b),
                    regression=failure,
                )
            )
    return failures, comparisons


def _delta(new, old):
    return {k: new[k] - old[k] for k in ("full", "mean")} if new and old else None


def _costs(run, job):
    task = job["task_id"]
    usage = run.usage(task)
    val = job.get("child_val", job.get("parent_val"))
    return dict(
        task_id=task,
        mode=job["mode"],
        outcome=job["outcome"],
        generations=usage["candidates"],
        episodes=usage["sim_episodes"],
        tokens=usage["tokens"],
        wall_s=usage["wall_s"],
        parent_val=job.get("parent_val"),
        child_val=val,
        val_delta=_delta(val, job.get("parent_val")),
        parent_dev=job.get("parent_dev"),
        child_dev=job.get("child_dev", job.get("parent_dev")),
        stop_reason=job.get("stop_reason"),
        trials={
            k: v
            for k, v in run.steps.items()
            if k.startswith(job["key"] + "/gen_") and k.endswith("/decision")
        },
    )


def _report(run, tests, legacy):
    s = run.state
    failures, comparisons = _regressions(run, legacy)
    rows, deploy = [], []
    p = run.policy
    for job in s["completed_jobs"]:
        task = job["task_id"]
        episodes = {
            name: [r["result"] for r in seq] for name, seq in tests[task].items()
        }
        scores = {name: measures(seq) for name, seq in episodes.items()}
        gain = _delta(scores["child"], scores["parent"])
        total = _delta(scores["final"], scores["start"])
        valid = all(run.clean(r) for seq in episodes.values() for r in seq)
        passed = (
            job["outcome"] == "val_promoted"
            and valid
            and len(failures) <= p["max_new_legacy_failures"]
            and all(
                r["skill"] == job["skill_id"]
                and r["module_sha256"] == job["module_sha256"]
                for name in ("child", "final")
                for r in episodes[name]
            )
            and min(scores[k]["full"] for k in ("child", "final"))
            >= p["sealed_min_full"]
            and (
                job["mode"] == "acquire"
                or min(gain["full"], total["full"]) >= p["refine_min_net_successes"]
            )
        )
        if passed:
            deploy.append(job["skill_id"])
        rows.append(
            dict(
                **_costs(run, job),
                deployable=passed,
                valid=valid,
                legacy_regressions=failures,
                sealed=scores,
                sealed_delta=gain,
                start_final_delta=total,
                net_successes_over_parent=gain["full"],
                evidence={
                    name: list(map(_evidence, seq)) for name, seq in episodes.items()
                },
            )
        )
    return dict(
        learning_efficiency=rows,
        deployable=deploy,
        legacy_regressions=failures,
        legacy_comparisons=comparisons,
    )


def _write(run):
    s = run.state
    if s["phase"] == "sealed_incomplete":
        evidence = dict(
            reason="Interrupted sealed episode",
            deployable=[],
            learning_efficiency=[
                dict(
                    _costs(run, j),
                    deployable=False,
                    legacy_regressions=None,
                    sealed_delta=None,
                )
                for j in s["completed_jobs"]
            ],
        )
        evidence.update(s.get("adjudication", {}))
    else:
        evidence = s["adjudication"]
    report = dict(
        evidence,
        phase=s["phase"],
        freeze_sha256=s["freeze_sha256"],
        audit_head=read(run.audit.head)["event_hash"],
        synthetic=s["synthetic"],
        active_snapshot_dir=s["active_snapshot_dir"],
        active_snapshot_sha256=s["active_snapshot_sha256"],
        locked_versions=s.get("locked_versions"),
        failures=s["failures"],
        used_tokens=s["used_tokens"],
        used_wall_s=s["used_wall_s"],
        used_candidates=s["used_candidates"],
        used_sim_episodes=s["used_sim_episodes"],
        interventions=0,
    )
    write_json(run.work / "report.json", report)
    lines = [
        "# V14.1 cold start",
        "",
        "Synthetic offline evidence only."
        if s["synthetic"]
        else "Official Real-Time 1×",
        "",
        s["phase"],
        "",
        f"Freeze SHA-256 `{s['freeze_sha256']}`",
        "",
        "## Learning efficiency",
        "",
        "|Task|Generations|Episodes|Tokens|Wall s|Val Δ full / mean|Sealed Δ full / mean|Legacy failures|Deployable|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def change(d):
        return f"{d['full']:+d} / {d['mean']:+.2f}" if d else "—"

    for row in report.get("learning_efficiency", []):
        count = (
            len(row["legacy_regressions"])
            if row["legacy_regressions"] is not None
            else "—"
        )
        lines.append(
            f"|{row['task_id']}|{row['generations']}|{row['episodes']}|{row['tokens']}|"
            f"{row['wall_s']:.2f}|{change(row['val_delta'])}|{change(row['sealed_delta'])}|"
            f"{count}|{row['deployable']}|"
        )
    lines.extend(
        [
            "",
            "## Full successes and mean score",
            "",
            "|Task|Val parent|Val child|Sealed parent|Sealed child|Sealed start|Sealed final|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    def metric(d):
        return f"{d['full']} / {d['mean']:.2f}" if d else "—"

    for row in report["learning_efficiency"]:
        scores = row.get("sealed", {})
        cells = [row["task_id"], metric(row["parent_val"]), metric(row["child_val"])]
        cells.extend(
            metric(scores.get(v)) for v in ("parent", "child", "start", "final")
        )
        lines.append("|" + "|".join(cells) + "|")
    lines.extend(
        [
            "",
            "## Legacy checks",
            "",
            "|Task|Seed|Baseline|Final|Regression|",
            "|---|---:|---:|---:|---|",
        ]
    )
    for pair in report.get("legacy_comparisons", []):
        lines.append(
            f"|{pair['task_id']}|{pair['seed']}|{pair['baseline']['score']}|"
            f"{pair['final']['score']}|{pair['regression']}|"
        )
    if report.get("reason"):
        lines.extend(["", report["reason"]])
    (run.work / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def adjudicate(run):
    s = run.state
    if s["phase"] in ("sealed_complete", "sealed_incomplete"):
        return _write(run)
    if s["phase"] not in ("curriculum_complete", "sealing"):
        raise ValueError("Sealing requires a completed curriculum")
    locks, cases, tests, legacy = _plan(run)
    if s["phase"] == "curriculum_complete":
        s.update(locked_versions=locks, phase="sealing")
        run.commit("locked_versions")
    if locks != s["locked_versions"]:
        raise ValueError("Locked versions changed")
    try:
        remaining = Counter(v["task"] for k, v in cases.items() if k not in run.steps)
        run.guard("sim_episodes", count=sum(remaining.values()))
        for task, n in remaining.items():
            run.guard("sim_episodes", task, count=n)
        for key, case in cases.items():
            run.owner = case["task"]
            directory = case["directory"]
            require_snapshot(directory, locks[directory])
            case["result"] = run.episode(
                key, Path(directory) / "registry.json", run.owner, case["seed"]
            )
        run.owner = None
        parent = run.check()
        for directory, sha in locks.items():
            require_snapshot(directory, sha)
        report = _report(run, tests, legacy)
        if report["deployable"]:
            label = f"K{len(parent['lineage']) + 1}"
            target = run.work / "snapshots" / label
            changes = dict(
                deployable=report["deployable"],
                run_id=run.audit.run_id,
                synthetic=s["synthetic"],
                freeze_sha256=s["freeze_sha256"],
            )
            if target.exists():
                child = require_snapshot(target)
                if (
                    child["changeset"] != changes
                    or child["parent_snapshot_sha256"] != parent["snapshot_sha256"]
                ):
                    raise ValueError("Unexpected deployment snapshot")
            else:
                child = publish_deployment_snapshot(
                    s["active_snapshot_dir"],
                    target,
                    skill_ids=report["deployable"],
                    version_label=label,
                    changeset=changes,
                )
            s.update(
                active_snapshot_dir=str(target),
                active_snapshot_sha256=child["snapshot_sha256"],
            )
        run.check()
        s.update(phase="sealed_complete", adjudication=report)
    except (InfrastructureHalt, Exhausted) as exc:
        s.update(
            phase="sealed_incomplete", adjudication=dict(reason=str(exc), deployable=[])
        )
    run.commit(s["phase"])
    return _write(run)
