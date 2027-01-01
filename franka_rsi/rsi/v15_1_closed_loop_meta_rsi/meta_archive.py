"""Allowlisted historical evidence and Dev-only replays for the offline gate."""

from difflib import SequenceMatcher
import json
from pathlib import Path

from ..v14_autonomous_acquisition.registry import ROOT, digest, write_json
from ..v14_1_continuous_rsi.brain import experience_cards
from ..v15_meta_rsi import meta_archive as prior
from ..v15_meta_rsi.freeze import TASKS as SPENT
from ..v15_meta_rsi.improver_api import scrub
from ..v15_meta_rsi.snapshot import K4
from .snapshot import K7_SHA
from ..v14_1_continuous_rsi.snapshot import require_snapshot

ARCHIVE = "v15_1_archive_summary.json"
PAIRED = ROOT / "logs/rsi-v15/paired_run"
archive_digest = prior.archive_digest


def _delta(new, old):
    return {k: new[k] - old[k] for k in ("full", "mean")}


def forensics(root, state, job):
    """Only emit counts and aggregates. No code, prompt, paths or episode rows."""
    base = job["key"]
    steps = state["steps"]
    prompt = steps.get(base + "/dev_0", {}).get("prompt", "")
    parent = Path(job["parent_dir"])
    if (
        parent != K4
        and job["parent_snapshot_sha256"] != K7_SHA
        and not parent.resolve().is_relative_to(root / "snapshots")
    ):
        raise ValueError("Unexpected parent library")
    require_snapshot(parent, job["parent_snapshot_sha256"])
    available = len(experience_cards(prompt, parent / "registry.json"))
    generations = []
    previous = None
    for item in job["dev_history"]:
        gen = item["gen"]
        key = f"{base}/gen_{gen}"
        choice = state["hooks"][key + "/select_memory"]["decision"]
        code = None
        if sha := steps[key].get("module_sha256"):
            data = (root / key / "candidate_skill.py").read_bytes()
            if digest(data) != sha:
                raise ValueError("Changed policy source")
            code = data.splitlines()
        churn = None
        if previous is not None and code is not None:
            churn = sum(
                b - a + d - c
                for op, a, b, c, d in SequenceMatcher(
                    None, previous, code, autojunk=False
                ).get_opcodes()
                if op != "equal"
            )
        previous = code
        rows = item["dev_rows"]
        repeats = item["repeats"]
        scores = {r["seed"]: r["score"] for r in rows}
        passed = sum(r["valid"] and r["score"] >= scores[r["seed"]] for r in repeats)
        decision = steps.get(key + "/decision", {})
        generations.append(
            dict(
                gen=gen,
                dev_mean=sum(scores.values()) / len(scores) if scores else None,
                dev_full=sum(x == 100 for x in scores.values()),
                repeats=len(repeats),
                repeat_pass_rate=passed / len(repeats) if repeats else None,
                val=decision.get("val"),
                legacy_failures=len(decision.get("legacy_failures") or []),
                select_memory=dict(
                    available=available,
                    selected=len(choice),
                    skill_cards=sum("skill_id" in c for c in choice),
                ),
                diff_lines=churn,
            )
        )
    return generations


def archive_summary():
    report = json.loads((PAIRED / "paired_report.json").read_bytes())
    if report["synthetic"]:
        raise ValueError("Expected official paired evidence")
    jobs = [{} for _ in SPENT]
    for arm in ("arm_u0", "arm_u1"):
        root = PAIRED / arm
        state = json.loads((root / "state.json").read_bytes())
        if (
            state["synthetic"]
            or state["phase"] != "sealed_complete"
            or state["freeze_sha256"] != report["freeze_sha256"]
            or [j["task_id"] for j in state["completed_jobs"]] != SPENT
        ):
            raise ValueError("Historical run mismatch")
        for i, job in enumerate(state["completed_jobs"]):
            row = report["arms"][arm]["learning_efficiency"][i]
            if row["task_id"] != SPENT[i] or job["key"] != f"jobs/{i}":
                raise ValueError("Historical job mismatch")
            jobs[i][arm] = dict(
                promoted=row["outcome"] == "val_promoted",
                dev_delta=_delta(row["child_dev"], row["parent_dev"]),
                val_delta=_delta(row["child_val"], row["parent_val"]),
                sealed_delta=_delta(row["sealed"]["final"], row["sealed"]["start"]),
                replay_change=_delta(row["sealed"]["final"], row["sealed"]["child"]),
                retained_full=sum(
                    a["complete"] and b["complete"]
                    for a, b in zip(
                        row["evidence"]["child"], row["evidence"]["final"], strict=True
                    )
                ),
                generations=forensics(root, state, job),
            )
            if arm == "arm_u0" and i == 0:
                cards = state["hooks"]["jobs/0/gen_1/select_memory"]["decision"]
            if arm == "arm_u1" and i == 1:
                # First perfect Dev trial immediately preceding unchanged code.
                replay = scrub(
                    dict(
                        mode=job["mode"],
                        prompt=state["steps"]["jobs/1/dev_0"]["prompt"],
                        parent_dev_metrics=job["parent_dev"],
                        parent_dev=[
                            prior.dev_summary(state["steps"][f"jobs/1/dev_{s}"])
                            for s in prior.DEV
                        ],
                        probe_summary=prior.dev_summary(state["steps"]["jobs/1/probe"]),
                        attempt_history=job["dev_history"][:2],
                        outcome="promoted",
                    )
                )
    for job in jobs:
        job["u1_minus_u0"] = {
            k: _delta(job["arm_u1"][k], job["arm_u0"][k])
            for k in ("dev_delta", "val_delta", "sealed_delta")
        }
    return dict(
        v14_1=prior.archive_summary(),
        v15=dict(
            jobs=jobs,
            final_sr_gain=report["R"]["final_sr"],
            failure_rationale="After perfect Dev, preservation advice coincided with zero lines changed on retries. "
            "Successful repeats failed to predict generalization. Failure lessons displaced prior skill cards. "
            "Offline selection never measured the resulting regression before lock.",
            skill_cards=scrub(cards),
            perfect_dev_replay=replay,
        ),
    )


def export_archive(directory):
    path = write_json(Path(directory) / ARCHIVE, archive_summary())
    return digest(path.read_bytes())


def replay_fixtures(archive):
    data = json.loads(Path(archive).read_bytes())
    recent = data["v15"]
    common = dict(
        skill_cards=recent["skill_cards"],
        failure_memory=[{"lesson": "Recheck contact."}],
    )
    fixtures = []
    for job in data["v14_1"]["jobs"]:
        case = {k: v for k, v in job.items() if k not in ("cost", "replay_change")}
        case["attempt_history"] = case["attempt_history"][:3]
        fixtures.append(dict(case, **common, external_retry=False))
    # Control mode, prompt and retry bit while varying only the Dev history.
    perfect = recent["perfect_dev_replay"]
    fixtures.append(
        dict(
            perfect,
            **common,
            external_retry=False,
            attempt_history=perfect["attempt_history"][:1],
        )
    )
    return fixtures + [
        dict(recent["perfect_dev_replay"], **common, external_retry=bit)
        for bit in (False, True)
    ]
