"""Task-interleaved pairing and reproducible gains from committed evidence."""

from pathlib import Path
import fcntl
import json

from ..v14_autonomous_acquisition.registry import write_json
from .freeze import TASKS
from .scheduler import MetaArmRunner


def _ratio(value, count):
    return value / count if count else None


def metrics(report):
    rows = report["learning_efficiency"]
    n = len(rows)
    promotions = sum(r["outcome"] == "val_promoted" for r in rows)
    result = dict(
        promotions=promotions,
        val_promotion_rate=promotions / n,
        legacy_failures=len(report["legacy_regressions"]),
        legacy_stable=int(not report["legacy_regressions"]),
        generations=report["used_candidates"],
        episodes=report["used_sim_episodes"],
        tokens=report["used_tokens"],
        wall_s=report["used_wall_s"],
    )
    for version in ("start", "parent", "child", "final"):
        full = sum(r["sealed"][version]["full"] for r in rows)
        count = sum(len(r["evidence"][version]) for r in rows)
        result[f"{version}_full"] = full
        result[f"{version}_sr"] = full / count
        result[f"{version}_mean"] = sum(r["sealed"][version]["mean"] for r in rows) / n
        result[f"{version}_valid"] = sum(r["sealed"][version]["valid"] for r in rows)
    for name in ("parent_val", "child_val"):
        result[name + "_mean"] = (
            sum(r[name]["mean"] for r in rows) / n
            if all(r[name] for r in rows)
            else None
        )
    retained = sum(
        a["complete"] and b["complete"] and a["seed"] == b["seed"]
        for r in rows
        for a, b in zip(r["evidence"]["child"], r["evidence"]["final"])
    )
    result.update(
        retained_full=retained, retention=_ratio(retained, result["child_full"])
    )
    for metric in ("generations", "episodes", "tokens", "wall_s"):
        for label, denom in (("promotion", promotions), ("full", result["final_full"])):
            result[f"{metric}_per_{label}"] = _ratio(result[metric], denom)
    delta = dict(result)
    for version, base in (("child", "parent"), ("final", "start")):
        for field in ("full", "sr", "mean"):
            key = version + "_" + field
            delta[key] = result[key] - result[base + "_" + field]
            if version == "child":
                delta[version + "_vs_start_" + field] = (
                    result[key] - result["start_" + field]
                )
    if result["child_val_mean"] is not None:
        delta["child_val_mean"] = result["child_val_mean"] - result["parent_val_mean"]
    return dict(raw=result, delta=delta)


def _difference(first, second):
    return {
        k: second[k] - v if None not in (v, second[k]) else None
        for k, v in first.items()
    }


def _job_delta(row):
    measures = {k: row[k] for k in ("generations", "episodes", "tokens", "wall_s")}
    measures["promoted"] = int(row["outcome"] == "val_promoted")
    measures["val_mean"] = row["val_delta"]["mean"] if row["val_delta"] else None
    for version, field in (("child", "sealed_delta"), ("final", "start_final_delta")):
        measures[version + "_full"] = row[field]["full"]
        measures[version + "_sr"] = row[field]["full"] / len(row["evidence"][version])
        measures[version + "_mean"] = row[field]["mean"]
    return measures


def _decisions(arm):
    return [
        dict(
            task_id=j["task_id"],
            diagnoses=sum(
                bool(
                    arm.state["hooks"][f"{j['key']}/gen_{t['gen']}/diagnose_dev"][
                        "decision"
                    ]
                )
                for t in j["dev_history"]
            ),
            repeats=sum(len(t["repeats"]) for t in j["dev_history"]),
            rejected=sum(bool(t["reject_reason"]) for t in j["dev_history"]),
            memory_entries=len(
                arm.state["hooks"][j["key"] + "/distill_outcome"]["decision"]
            ),
        )
        for j in arm.state["completed_jobs"]
    ]


def _markdown(data):
    lines = [
        "# V15 paired experiment",
        "",
        "Synthetic offline evidence" if data["synthetic"] else "Official Real-Time 1×",
        "",
        f"Freeze `{data['freeze_sha256']}`",
        f"U1 `{data['u1_sha256']}`",
        "",
    ]
    if data["R"] is None:
        lines.append("Incomplete adjudication. No gain is claimed.")
    else:
        lines.extend(
            [
                "Child gains use parent scores. Final gains use K4. Costs and failure counts are signed U1 minus U0.",
                "",
                "|Metric|U0|U1|Δ U0|Δ U1|R(B)|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        a, b = data["metrics"].values()

        def fmt(x):
            return "—" if x is None else f"{x:.8g}"

        for k, r in data["R"].items():
            values = [x[group].get(k) for group in ("raw", "delta") for x in (a, b)]
            lines.append("|" + k + "|" + "|".join(map(fmt, [*values, r])) + "|")
        lines.extend(
            [
                "",
                "|Task|R child full|R final full|R final mean|R Val mean|R episodes|",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for task, row in data["R_by_task"].items():
            cells = [
                fmt(row[k])
                for k in (
                    "child_full",
                    "final_full",
                    "final_mean",
                    "val_mean",
                    "episodes",
                )
            ]
            lines.append("|" + task + "|" + "|".join(cells) + "|")
    for arm, report in data["arms"].items():
        lines.extend(
            [
                "",
                f"## {arm}",
                "",
                report["phase"],
                report.get("reason", ""),
                "|Task|Outcome|Val mean|Child full / mean|Final full / mean|Generations|Episodes|Tokens|Wall s|",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["learning_efficiency"]:

            def score(version):
                m = row.get("sealed", {}).get(version)
                return f"{m['full']} / {m['mean']:.4g}" if m else "—"

            lines.append(
                f"|{row['task_id']}|{row['outcome']}|{(row['child_val'] or {}).get('mean', '—')}|"
                f"{score('child')}|{score('final')}|{row['generations']}|{row['episodes']}|{row['tokens']}|{row['wall_s']:.2f}|"
            )
        lines.extend(
            [
                "",
                f"Legacy failures {report.get('legacy_regressions', 'unavailable')}",
                f"[Developer decisions and memory]({arm}/improver_trace.jsonl)",
            ]
        )
        lines.extend(
            [
                "",
                "|Task|Nonempty diagnoses|Repeats|Rejected trials|Memory entries|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for item in data["decisions"][arm]:
            lines.append(
                f"|{item['task_id']}|{item['diagnoses']}|{item['repeats']}|{item['rejected']}|{item['memory_entries']}|"
            )
    lines.extend(
        [
            "",
            "## U0 → U1",
            "",
            data["rationale"],
            "",
            "```diff",
            data["diff"],
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


class PairedMetaExperiment:
    def __init__(
        self,
        freeze_manifest,
        u1_manifest,
        work_dir,
        *,
        brain_mode="real",
        runner_mode="remote",
        brains=None,
        runners=None,
    ):
        self.work = Path(work_dir).resolve()
        self.lock = Path(u1_manifest)
        self.arms = {}
        for i, name in enumerate(("arm_u0", "arm_u1")):
            self.arms[name] = MetaArmRunner(
                freeze_manifest,
                self.work / name,
                u1_manifest=self.lock if i else None,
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
            for task in TASKS:
                for arm in self.arms.values():
                    arm.run_one_task(task)
            return self.run_sealed()

    def _preflight(self, phases):
        for arm in self.arms.values():
            with arm.session(sealed=True):
                arm.check()
                if arm.state["phase"] not in phases:
                    raise ValueError("Both arms must finish before adjudication")

    def run_sealed(self):
        self._preflight(
            {"curriculum_complete", "sealing", "sealed_complete", "sealed_incomplete"}
        )
        reports = {name: arm.run_sealed() for name, arm in self.arms.items()}
        return self._write_reports(reports)

    def report(self):
        self._preflight({"sealed_complete", "sealed_incomplete"})
        # V14.1 regenerates completed reports from the authenticated state only.
        reports = {name: arm.run_sealed() for name, arm in self.arms.items()}
        return self._write_reports(reports)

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
        arm = self.arms["arm_u1"]
        data = dict(
            freeze_sha256=arm.manifest["freeze_sha256"],
            synthetic=arm.synthetic,
            u1_sha256=arm.identity["sha256"],
            u0_sha256=arm.manifest["u0_sha256"],
            arms=reports,
            metrics=scores,
            R=gains,
            R_by_task=by_task,
            decisions={name: _decisions(a) for name, a in self.arms.items()},
            rationale=self.lock.with_name("meta_rationale.md").read_text(),
            diff=self.lock.with_name("u0_to_u1.diff").read_text(),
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
