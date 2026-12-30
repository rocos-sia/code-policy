"""Evaluation is separate from acquisition and never supplies sealed feedback."""

from __future__ import annotations

import json
from pathlib import Path

from .audit import AuditChain
from .freeze import BUDGET, require_freeze
from .local_runner import InMemoryRunner
from .registry import (
    canonical,
    digest,
    load_registry,
    match_prompt,
    module_file,
    write_json,
)
from .remote_runner import RemoteIsaacRunner

LEGACY = (("W-U12", (0, 1)), ("C-TR-01", (0, 1)))


def runner_for(mode):
    return {"local": InMemoryRunner, "remote": RemoteIsaacRunner}[mode]()


def full(result):
    return (
        result.get("valid") is True
        and result["status"] == "success"
        and result["score"] == BUDGET["promotion_min_score"]
        and result.get("rejected_replies") == 0
        and result.get("out_of_limit_count") == 0
    )


def checked_episode(runner, registry, task, seed, directory, readonly, audit, kind):
    directory = Path(directory)
    source = Path(registry).read_bytes()
    entries = load_registry(registry)
    for row in entries["skills"]:
        if digest(module_file(row).read_bytes()) != row["module_sha256"]:
            raise ValueError("Registry module SHA-256 mismatch")
    result = runner.run(
        task_id=task,
        seed=seed,
        registry_path=registry,
        output_dir=directory,
        readonly=readonly,
        sample_interval_s=BUDGET["sample_interval_s"],
        difficulty="realtime",
    )
    if Path(registry).read_bytes() != source or (
        readonly and (directory / "gap_queue.jsonl").exists()
    ):
        raise ValueError("Policy mutated its inputs or emitted a read-only gap")
    if (result["task_id"], result["seed"], result["readonly"]) != (
        task,
        seed,
        readonly,
    ):
        raise ValueError("Episode identity mismatch")
    trace = directory / "trace.jsonl"
    rows = [json.loads(line) for line in trace.read_bytes().splitlines()]
    if rows:
        prompt = result["prompt"]
        sid, _, _ = match_prompt(prompt, entries)
        sha = next(
            (r["module_sha256"] for r in entries["skills"] if r["skill_id"] == sid),
            None,
        )
        for r in [result, *rows]:
            if (r["prompt"], r["skill"], r["module_sha256"]) != (prompt, sid, sha):
                raise ValueError("Loaded module SHA-256 or route differs from registry")
        result["mean_router_ms"] = sum(row["router_ms"] for row in rows) / len(rows)
        result["gap_detected"] = sid is None
    elif result["valid"]:
        raise ValueError("Missing policy trace")
    if isinstance(runner, RemoteIsaacRunner) and result["difficulty"] != "realtime":
        raise ValueError("Expected Real-Time 1×")
    result["trace_sha256"] = digest(trace.read_bytes())
    result["frames_sha256"] = digest(
        canonical({p.name: digest(p.read_bytes()) for p in directory.glob("*.png")})
    )
    result["registry_sha256"] = digest(source)
    result["complete"] = full(result)
    audit.append(
        kind,
        result,
        input_digest=digest(canonical([digest(source), task, seed, readonly])),
        wall_s=result["wall_s"],
    )
    return result


def write_report(work, report):
    path = Path(work)
    write_json(path / "report.json", report)
    lines = [
        f"# V14 experiment {report['mode']}",
        "",
        f"**{report['outcome']}**",
        "",
        "Synthetic offline checks only." if report["synthetic"] else "Real-Time 1×",
        "",
        f"Audit head {report['audit_head']}",
        "",
        f"Freeze {report.get('freeze_sha256') or 'pre-freeze'}",
        "",
    ]
    if report.get("error"):
        lines += [report["error"], ""]
    if "candidates" in report:
        lines += [
            "| Generation | Sandbox | Dev scores | Promoted |",
            "|---|---|---|---|",
        ]
        for c in report["candidates"]:
            lines.append(
                f"| {c['generation']} | {c.get('sandbox', {}).get('passed', False)} "
                f"| {[d['score'] for d in c['dev']]} | {c['promoted']} |"
            )
        lines.append("")
    if "regression_failures" in report:
        lines += [
            f"New legacy failures {report['regression_failures']}",
            f"Net additional successes {report['net_successes']}",
            "",
        ]
    lines += [
        "| Version | Task | Seed | Valid | Score | Status | Complete | Rejected | Limits | Module SHA-256 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = report.get("episodes", {"baseline": report.get("baseline", [])})
    for version, rows in groups.items():
        for r in rows:
            lines.append(
                f"| {version} | {r['task_id']} | {r['seed']} | {r['valid']} | "
                f"{r['score']} | {r['status']} | {r['complete']} | {r['rejected_replies']} "
                f"| {r['out_of_limit_count']} | {r['module_sha256'] or 'HOLD'} |"
            )
    lines += [
        "",
        "## Full evidence",
        "",
        "~~~json",
        json.dumps(report, indent=2),
        "~~~",
    ]
    (path / "report.md").write_text("\n".join(lines) + "\n")


def finish(work, report, audit):
    event = audit.append(
        "report",
        {k: report[k] for k in ("mode", "outcome")},
        output_sha256=digest(canonical(report)),
    )
    report["audit_head"] = event["event_hash"]
    if not audit.verify(report["audit_head"]):
        raise ValueError("Invalid audit chain")
    write_report(work, report)
    return report


def _check_version(path, task, mode, base, pinned, real, first=False):
    """Validate lineage, acquisition report, loaded bytes and the exact one-entry delta."""
    root = path.parent.parent if first else path.parent
    report = json.loads((root / "report.json").read_bytes())
    chain = AuditChain(root)
    head = report.pop("audit_head")
    if not chain.verify(head):
        raise ValueError("Acquisition audit chain failed")
    events = [json.loads(line) for line in chain.path.read_bytes().splitlines()]
    if (
        events[-1]["output_sha256"] != digest(canonical(report))
        or report.get("freeze_sha256") != pinned
        or report["mode"] != mode
        or report["task_id"] != task
        or report["outcome"] != "promoted"
        or real
        and report["synthetic"]
    ):
        raise ValueError("Acquisition report is ineligible for sealed evaluation")
    entries = load_registry(path)["skills"]
    if entries[:-1] != base["skills"] or entries[-1]["origin"] != "v14_acquired":
        raise ValueError("Expected exactly one addition to K0")
    new = entries[-1]
    gen = 1 if first else report["promoted_generation"]
    item = report["candidates"][gen - 1]
    if (
        not item["sandbox"]["passed"]
        or item["module_sha256"] != new["module_sha256"]
        or new["lineage"]["run_id"] != report["run_id"]
        or new["lineage"]["candidate_gen"] != gen
        or digest(module_file(new).read_bytes()) != new["module_sha256"]
    ):
        raise ValueError("Inconsistent loaded module SHA-256 or candidate lineage")
    expected = (
        item["dev"][0]["registry_sha256"]
        if first
        else next(e["output_sha256"] for e in events if e["kind"] == "promotion")
    )
    if expected != digest(path.read_bytes()):
        raise ValueError("Registry changed since acquisition")
    return head


def run_cold_start_eval(
    k0_dir,
    k1_dir,
    task_id,
    sealed_seeds=(2, 3, 4),
    legacy_tasks=LEGACY,
    *,
    work_dir=None,
    freeze_manifest=None,
    runner_mode="remote",
    runner=None,
    exp_c_dir=None,
    include_gen1=False,
):
    """Lock all versions before the first episode, then reveal the batch together."""
    if list(sealed_seeds) != BUDGET["sealed_seeds"]:
        raise ValueError("Sealed split differs from the freeze")
    k0, k1 = Path(k0_dir).resolve(), Path(k1_dir).resolve()
    freeze_manifest = Path(freeze_manifest or k0 / "freeze_manifest.json")
    work = Path(work_dir or k1.parent / "cold_start").resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Refusing to overwrite an evaluation")
    runner = runner or runner_for(runner_mode)
    audit = AuditChain(work)
    report = dict(
        mode="cold-start",
        task_id=task_id,
        synthetic=isinstance(runner, InMemoryRunner),
        outcome="aborted",
        episodes={},
        run_id=audit.run_id,
    )
    try:
        frozen = require_freeze(freeze_manifest)
        pinned = report["freeze_sha256"] = frozen["freeze_sha256"]
        if k0 != Path(frozen["k0_dir"]):
            raise ValueError("Wrong frozen baseline")
        versions = {"K0": k0 / "registry.json", "K1": k1 / "registry_k1.json"}
        base = load_registry(versions["K0"])
        heads = report["acquisition_heads"] = {}
        heads["K1"] = _check_version(
            versions["K1"], task_id, "A", base, pinned, not report["synthetic"]
        )
        reduced = load_registry(versions["K1"])
        reduced["skills"].pop()
        versions["K1_minus_new"] = write_json(work / "minus" / "registry.json", reduced)
        if exp_c_dir:
            versions["ExpC"] = Path(exp_c_dir) / "registry_k1.json"
            heads["ExpC"] = _check_version(
                versions["ExpC"], task_id, "C", base, pinned, not report["synthetic"]
            )
        if include_gen1:
            versions["ExpA_gen1"] = k1 / "gen_1" / "registry.json"
            heads["ExpA_gen1"] = _check_version(
                versions["ExpA_gen1"],
                task_id,
                "A",
                base,
                pinned,
                not report["synthetic"],
                first=True,
            )
        locked = {name: digest(path.read_bytes()) for name, path in versions.items()}
        audit.append(
            "locked_versions", dict(hashes=locked, heads=heads, freeze_sha256=pinned)
        )
        tests = [(task_id, seed) for seed in sealed_seeds]
        regressions = [(task, seed) for task, seeds in legacy_tasks for seed in seeds]
        if not {(t, s) for t, seeds in LEGACY for s in seeds} <= set(regressions):
            raise ValueError("Incomplete legacy split")
        records = {}
        for name, registry in versions.items():
            records[name] = []
            for i, (task, seed) in enumerate(
                tests + (regressions if name in ("K0", "K1") else [])
            ):
                if digest(registry.read_bytes()) != locked[name]:
                    raise ValueError("Locked registry changed")
                row = checked_episode(
                    runner,
                    registry,
                    task,
                    seed,
                    work / name / str(i),
                    True,
                    audit,
                    "sealed" if i < len(tests) else "legacy",
                )
                records[name].append(row)
        require_freeze(freeze_manifest, pinned)
        n = len(tests)
        successes = {
            v: sum(r["complete"] for r in rows[:n]) for v, rows in records.items()
        }
        valid = {v: sum(r["valid"] for r in rows[:n]) for v, rows in records.items()}
        losses = [
            (old["task_id"], old["seed"])
            for old, new in zip(records["K0"][n:], records["K1"][n:])
            if old["complete"] and not new["complete"]
        ]
        net = successes["K1"] - successes["K0"]
        passed = successes["K1"] >= 2 and net > 0 and not losses and audit.verify()
        if any(not r["valid"] for rows in records.values() for r in rows):
            outcome = "insufficient_evidence"
        else:
            outcome = "passed" if passed else "failed"
        report.update(
            outcome=outcome,
            episodes=records,
            net_successes=net,
            successes=successes,
            valid_counts=valid,
            regression_failures=losses,
        )
    except Exception as exc:
        report.update(error=str(exc), outcome="aborted")
        raise
    finally:
        finish(work, report, audit)
    return report
