"""Task-interleaved pairing and reproducible gains from committed evidence."""

import fcntl
import json
from pathlib import Path

from ..v14_autonomous_acquisition.registry import write_json
from ..v15_meta_rsi.paired import (
    PairedMetaExperiment,
    _difference,
    _job_delta,
    metrics,
)
from .freeze import BLIND_TASKS, require_freeze, verify_h1_manifest
from .scheduler import HeuristicArmRunner


def _markdown(data):
    lines = [
        "# V15.2 paired experiment",
        "",
        "Synthetic offline evidence" if data["synthetic"] else "Official Real-Time 1×",
        "",
        f"Freeze `{data['freeze_sha256']}`",
        f"H1 `{data['h1_sha256']}`",
        "",
        "## Structural heuristic telemetry",
        "",
        "|Metric|U0|H1|",
        "|---|---:|---:|",
    ]
    left, right = data["telemetry"].values()
    for key in left:
        lines.append(f"|{key}|{left[key]}|{right[key]}|")
    lines.extend(
        ["", "## Blind comparison", "", "R_heuristic(B′) = Δ(H1, B′) − Δ(U0, B′)", ""]
    )
    if data["R"] is None:
        lines.append("Incomplete adjudication. No gain is claimed.")
    else:
        lines.extend(
            [
                "Final gains use K7. Child gains use each parent. Costs are signed H1 minus U0.",
                "",
                "|Metric|U0|H1|Δ U0|Δ H1|R(B′)|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for key, gain in data["R"].items():
            values = [
                m[group][key]
                for group in ("raw", "delta")
                for m in data["metrics"].values()
                if key in m[group]
            ]
            if len(values) == 2:
                values = [None, None] + values
            lines.append(
                "|"
                + key
                + "|"
                + "|".join("—" if x is None else str(x) for x in [*values, gain])
                + "|"
            )
    for arm, report in data["arms"].items():
        lines.extend(
            [
                "",
                f"### {arm}",
                "",
                report["phase"],
                report.get("reason", ""),
                f"[Developer trace]({arm}/heuristic_trace.jsonl) · [Adjudication]({arm}/report.md)",
            ]
        )
    lines.extend(
        ["", "## U0 → H1", "", data["rationale"], "", "```diff", data["diff"], "```"]
    )
    return "\n".join(lines) + "\n"


class PairedHeuristicExperiment(PairedMetaExperiment):
    def __init__(
        self,
        freeze_manifest,
        h1_manifest,
        work_dir,
        *,
        brain_mode="real",
        runner_mode="remote",
        brains=None,
        runners=None,
    ):
        self.work = Path(work_dir).resolve()
        self.lock = Path(h1_manifest)
        frozen = require_freeze(freeze_manifest)
        self.record = verify_h1_manifest(self.lock, frozen["freeze_sha256"])
        self.arms = {}
        for i, name in enumerate(("arm_u0", "arm_h1")):
            self.arms[name] = HeuristicArmRunner(
                freeze_manifest,
                self.work / name,
                h1_manifest=self.lock if i else None,
                brain_mode=brain_mode,
                runner_mode=runner_mode,
                brain=brains[i] if brains else None,
                runner=runners[i] if runners else None,
            )
        a, b = self.arms.values()
        if (
            a.brain is b.brain
            or a.runner.runner is b.runner.runner
            or a.work == b.work
            or a.manifest != b.manifest
            or a.synthetic != b.synthetic
        ):
            raise ValueError("Invalid paired controls")

    def run_paired(self):
        self.work.mkdir(parents=True, exist_ok=True)
        with (self.work / ".pair.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            binding = self.work / "pair.json"
            identity = {
                name: dict(
                    developer=a.identity,
                    freeze=a.manifest["freeze_sha256"],
                    runner=a.runner_mode,
                    brain=a.brain_mode,
                )
                for name, a in self.arms.items()
            }
            if not binding.exists():
                write_json(binding, identity)
            if json.loads(binding.read_bytes()) != identity:
                raise ValueError("Paired session changed")
            for task in BLIND_TASKS:
                for arm in self.arms.values():
                    arm.run_one_task(task)
            return self.run_sealed()

    def _write_reports(self, reports):
        scores = {}
        gains = None
        by_task = {}
        if all(r["phase"] == "sealed_complete" for r in reports.values()):
            scores = {name: metrics(r) for name, r in reports.items()}
            a, b = (m["delta"] for m in scores.values())
            gains = _difference(a, b)
            for left, right in zip(
                *(r["learning_efficiency"] for r in reports.values())
            ):
                if left["task_id"] != right["task_id"]:
                    raise ValueError("Unpaired task records")
                by_task[left["task_id"]] = _difference(
                    _job_delta(left), _job_delta(right)
                )
        arm = self.arms["arm_h1"]
        data = dict(
            freeze_sha256=arm.manifest["freeze_sha256"],
            synthetic=arm.synthetic,
            h1_sha256=arm.identity["sha256"],
            u0_sha256=arm.manifest["u0_sha256"],
            R_heuristic=gains,
            manifest_sha256=self.record["manifest_sha256"],
            arms=reports,
            metrics=scores,
            R=gains,
            R_by_task=by_task,
            telemetry={name: a.state["telemetry"] for name, a in self.arms.items()},
            rationale=self.lock.with_name("meta_rationale.md").read_text(),
            diff=self.lock.with_name("u0_to_h1.diff").read_text(),
            causal_trace={
                name: dict(
                    hooks=[a.state["hooks"][k] for k in a.state["hook_order"]],
                    jobs=a.state["completed_jobs"],
                )
                for name, a in self.arms.items()
            },
        )
        write_json(self.work / "paired_report.json", data)
        (self.work / "paired_report.md").write_text(_markdown(data))
        return data
