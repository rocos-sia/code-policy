"""The developer controls Dev decisions only. Validation and publication stay frozen."""

from pathlib import Path
import time
import os
import json

from ..v14_autonomous_acquisition.audit import AuditChain

from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from ..v14_autonomous_acquisition.local_runner import InMemoryRunner
from ..v14_1_continuous_rsi.brain import experience_cards
from ..v14_1_continuous_rsi.checkpoint import Checkpoint, Exhausted, InfrastructureHalt
from ..v14_1_continuous_rsi.scheduler import ContinuousRunner
from ..v14_1_continuous_rsi.snapshot import require_snapshot
from .brain import CodexBrain, MockBrain
from .freeze import U0, require_freeze, verify_u1_manifest
from .improver_api import scrub
from .improver_sandbox import ImproverSandbox
from .meta_archive import dev_summary
from .runner import ClassifiedRunner, runner_for


class MetaArmRunner(ContinuousRunner):
    def __init__(
        self,
        freeze_manifest,
        work_dir,
        *,
        u1_manifest=None,
        brain_mode="real",
        runner_mode="remote",
        runner=None,
        brain=None,
        clock=time.monotonic,
    ):
        self.freeze_path = Path(freeze_manifest).resolve()
        manifest = require_freeze(self.freeze_path)
        if (
            Path(work_dir)
            .resolve()
            .is_relative_to(Path(manifest["start_snapshot_dir"]))
        ):
            raise ValueError("Keep run outside K4")
        Checkpoint.__init__(self, work_dir, manifest, runner_mode, brain_mode, clock)
        self.spec = manifest["spec"]
        self.policy = self.spec["promotion"]
        self.runner = (
            runner_for(runner_mode) if runner is None else ClassifiedRunner(runner)
        )
        self.brain = brain or {"real": CodexBrain, "mock": MockBrain}[brain_mode]()
        self.synthetic = (
            runner_mode == "local"
            or brain_mode == "mock"
            or isinstance(runner, InMemoryRunner)
            or isinstance(self.brain, MockBrain)
        )
        self.lock = Path(u1_manifest) if u1_manifest else None
        self.identity = dict(arm="u0", sha256=manifest["u0_sha256"])
        path = U0
        if self.lock:
            record = verify_u1_manifest(self.lock, manifest["freeze_sha256"])
            if record["archive_sha256"] != manifest["archive_sha256"]:
                raise ValueError("U1 archive mismatch")
            if record["synthetic"] and not self.synthetic:
                raise ValueError("Mock evolution cannot enter production")
            path = self.lock.with_name("improver_u1.py")
            self.identity = dict(
                arm="u1", sha256=record["u1_sha256"], lock=record["manifest_sha256"]
            )
        self.improver = ImproverSandbox(path, self.identity["sha256"])

    def check(self):
        require_freeze(self.freeze_path, self.state["freeze_sha256"])
        if (
            self.lock
            and verify_u1_manifest(self.lock, self.state["freeze_sha256"])[
                "manifest_sha256"
            ]
            != self.identity["lock"]
        ):
            raise ValueError("U1 lock changed")
        return require_snapshot(
            self.state["active_snapshot_dir"], self.state["active_snapshot_sha256"]
        )

    def _load(self, sealed):
        super()._load(sealed)
        s = self.state
        if "developer" not in s:
            s.update(
                developer=self.identity,
                synthetic=self.synthetic,
                failure_memory=[],
                hooks={},
                hook_order=[],
            )
            self.commit("bind_developer")
        if s["developer"] != self.identity or s["synthetic"] != self.synthetic:
            raise ValueError("Arm identity changed")
        self._sync()

    def _sync(self):
        # Files are views of the same journaled state. Repair interrupted exports.
        s = self.state
        write_json(self.work / "failure_memory.json", s["failure_memory"])
        temp = self.work / ".trace.tmp"
        temp.write_bytes(
            b"".join(canonical(s["hooks"][k]) + b"\n" for k in s["hook_order"])
        )
        os.replace(temp, self.work / "improver_trace.jsonl")

    def _hook(self, key, method, **args):
        s = self.state
        if s["phase"] != "curriculum":
            raise ValueError("Training is closed")
        name = f"{key}/{method}"
        if name not in s["hooks"]:
            event = dict(key=name, hook=method, input_sha256=digest(canonical(args)))
            try:
                event["decision"] = self.improver.call(method, **args)
            except ValueError:
                event["error"] = "Rejected hook"
            s["hooks"][name] = event
            s["hook_order"].append(name)
            self.commit("improver." + method, event)
            self._sync()
        event = s["hooks"][name]
        if "error" in event:
            raise ValueError(f"Rejected hook {name}")
        return event["decision"]

    def record(self, key, result, **kwargs):
        # A crash can land between the per-episode audit and the arm checkpoint.
        active = self.state["in_flight"]
        if (
            kwargs.get("kind") == "interrupted"
            and active["resource"] == "sim_episodes"
            and self.state["phase"] == "curriculum"
        ):
            folder = self.work / key / f"attempt_{self.state['used_sim_episodes']}"
            evidence = AuditChain(folder / "evidence")
            if evidence.path.exists():
                if not evidence.verify():
                    raise ValueError("Corrupt interrupted episode")
                event = json.loads(evidence.path.read_bytes())
                row = event["payload"]
                if (
                    event["kind"] != "evaluation"
                    or row["task_id"] != active["task"]
                    or digest((folder / "trace.jsonl").read_bytes())
                    != row["trace_sha256"]
                ):
                    raise ValueError("Mismatched interrupted episode")
                if not row.get("infrastructure_error"):
                    result = dict(row, frames_dir=str(folder))
                    kwargs.update(error=None, kind="recovered_episode")
        # Invalid but completed policy telemetry is evidence, never a retry or infra strike.
        if result is not None and kwargs.get("error") == "Invalid simulator telemetry":
            kwargs["error"] = None
        return super().record(key, result, **kwargs)

    def remaining_episodes(self):
        return min(
            self.budget["max_sim_episodes_per_task"]
            - self.usage(self.owner)["sim_episodes"],
            self.budget["max_total_sim_episodes"] - self.state["used_sim_episodes"],
        )

    def _generate(self, job, key, gen, parent, dev, probe, feedback):
        if key in self.steps:
            return self.steps[key]
        self.guard("candidates", self.owner)
        self.guard("sim_episodes", self.owner, len(self.budget["dev_seeds"]))
        prompt = (probe or dev[0])["prompt"]
        cards = experience_cards(prompt, Path(job["parent_dir"]) / "registry.json")
        anonymous = [scrub(dict(c, skill_id=f"card{i}")) for i, c in enumerate(cards)]
        prompt = scrub(prompt)
        selected = self._hook(
            key,
            "select_memory",
            prompt=prompt,
            skill_cards=anonymous,
            failure_memory=self.state["failure_memory"],
            max_items=len(cards),
        )
        diagnosis = self._hook(
            key,
            "diagnose_dev",
            mode=job["mode"],
            prompt=prompt,
            probe_summary=dev_summary(probe) if probe else None,
            parent_dev=[dev_summary(r) for r in dev],
            attempt_history=self.history,
        )
        brief = self._hook(
            key,
            "compose_brief",
            mode=job["mode"],
            prompt=prompt,
            diagnosis=diagnosis,
            selected_memory=selected,
            gen=gen,
            max_gens=self.budget["max_candidates_per_task"],
            remaining_episodes=self.remaining_episodes(),
        )
        restored = [
            cards[anonymous.index(c)]
            if c in anonymous
            else dict(
                experience_card=c.get("experience_card")
                or c.get("lesson")
                or canonical(c).decode()
            )
            for c in selected
        ]
        self.brain.directives = (restored, diagnosis, brief)
        try:
            return super()._generate(job, key, gen, parent, dev, probe, feedback)
        finally:
            self.brain.directives = None

    def _trial(self, job, gen, trial):
        key = job["key"] + f"/gen_{gen}"
        rows = [
            dev_summary(self.steps[f"{key}/dev_{s}"])
            for s in self.budget["dev_seeds"]
            if f"{key}/dev_{s}" in self.steps
        ]
        item = dict(
            gen=gen,
            dev_rows=rows,
            repeats=[],
            brief=self.state["hooks"][key + "/compose_brief"]["decision"],
            reject_reason="" if trial else "Policy generation or screening failed",
        )
        self.history.append(item)
        if not trial:
            return False
        plan = self._hook(
            key,
            "plan_dev_verification",
            gen=gen,
            dev_rows=rows,
            parent_dev_metrics=job["parent_dev"],
            remaining_episodes=self.remaining_episodes(),
        )
        item["reject_reason"] = plan["reject_reason"]
        for seed in plan["repeat_seeds"]:
            replay = self.episode(
                f"{key}/repeat_{seed}", Path(trial["registry"]), self.owner, seed
            )
            item["repeats"].append(dev_summary(replay))
            if (
                not self.clean(replay)
                or replay["skill"] != trial["entry"]["skill_id"]
                or replay["score"] < self.steps[f"{key}/dev_{seed}"]["score"]
            ):
                item["reject_reason"] = "Unstable Dev repeat"
        if key + "/stability" not in self.steps:
            self.steps[key + "/stability"] = dict(
                repeats=item["repeats"], reject_reason=item["reject_reason"]
            )
            self.commit("dev_verification", key + "/stability")
        return plan["validate_now"]

    def _select(self, job, parent, dev, probe):
        best = feedback = None
        trials = {}
        for gen in range(1, self.budget["max_candidates_per_task"] + 1):
            try:
                trial, feedback = self._candidate(
                    job, gen, parent, dev, probe, feedback
                )
                now = self._trial(job, gen, trial)
                if not trial or self.history[-1]["reject_reason"]:
                    continue
                trials[f"g{gen}"] = trial
                if (
                    now
                    and self._eligible(trial["dev"], job["parent_dev"])
                    and self._validate(job, trial)
                ):
                    if not best or self._rank(trial["val"]) > self._rank(best["val"]):
                        best = trial
                    if (
                        trial["val"]["full"]
                        == self.budget[self.policy["early_stop_budget_key"]]
                    ):
                        return best
            except Exhausted as exc:
                job["stop_reason"] = str(exc)
                break
        if trials and self.policy["dev_final_best_fallback"]:
            order = self._hook(
                job["key"],
                "rank_for_validation",
                trials=[
                    dict(key=k, gen=t["gen"], dev=t["dev"]) for k, t in trials.items()
                ],
                parent_dev_metrics=job["parent_dev"],
            )
            top = trials[order[0]]
            try:
                if (
                    "val" not in top
                    and self._validate(job, top)
                    and (not best or self._rank(top["val"]) > self._rank(best["val"]))
                ):
                    best = top
            except Exhausted as exc:
                job["stop_reason"] = str(exc)
        return best

    def _finish(self):
        s = self.state
        job = s["pending_job"]
        self.owner = job["task_id"]
        key = job["key"]
        outcome = {
            "val_promoted": "promoted",
            "already_mastered": "already_mastered",
        }.get(job["outcome"], "rolled_back")
        code = None
        if outcome == "promoted":
            path = self.work / key / f"gen_{job['generation']}" / "candidate_skill.py"
            if digest(path.read_bytes()) != job["module_sha256"]:
                raise ValueError("Promoted code changed")
            code = "\n".join(scrub(line) for line in path.read_text().splitlines())
        s["failure_memory"] = self._hook(
            key,
            "distill_outcome",
            outcome=outcome,
            mode=job["mode"],
            prompt=scrub(self.steps.get(key + "/dev_0", {}).get("prompt") or ""),
            dev_history=job["dev_history"],
            final_code=code,
            existing_memory=s["failure_memory"],
        )
        s["completed_jobs"].append(s.pop("pending_job"))
        if len(s["completed_jobs"]) == len(self.manifest["curriculum_tasks"]):
            s["phase"] = "curriculum_complete"
        self.commit(job["outcome"], key)
        self._sync()

    def run_one_task(self, task):
        with self.session():
            self.check()
            s = self.state
            if s.get("pending_job"):
                self._finish()
            if any(j["task_id"] == task for j in s["completed_jobs"]):
                return s
            i = len(s["completed_jobs"])
            if (
                s["phase"] != "curriculum"
                or task != self.manifest["curriculum_tasks"][i]
            ):
                raise ValueError("Out of order or closed curriculum")
            self.owner = task
            self.history = []
            job = dict(
                task_id=task,
                key=f"jobs/{i}",
                parent_dir=s["active_snapshot_dir"],
                parent_snapshot_sha256=s["active_snapshot_sha256"],
                mode="baseline",
                outcome="rolled_back_budget_exhausted",
            )
            try:
                self.guard()
                if (
                    s["used_candidates"] >= self.budget["max_total_candidates"]
                    or s["used_tokens"] >= self.budget["max_total_tokens"]
                ):
                    raise Exhausted("Batch generation budget exhausted")
                self._job(job)
            except Exhausted as exc:
                job["stop_reason"] = str(exc)
            except InfrastructureHalt as exc:
                s["phase"] = "halted_infra_failure"
                self.commit("halted_infra_failure", job["key"])
                raise InfrastructureHalt(str(exc)) from exc
            job.update(
                child_dir=s["active_snapshot_dir"],
                child_snapshot_sha256=s["active_snapshot_sha256"],
                job_key=[task, job["parent_snapshot_sha256"], job["mode"]],
                dev_history=self.history,
            )
            s["pending_job"] = job
            self.commit("task_outcome", job["key"])
            self._finish()
            return s

    def run_curriculum(self):
        for task in self.manifest["curriculum_tasks"]:
            self.run_one_task(task)
        return self.state
