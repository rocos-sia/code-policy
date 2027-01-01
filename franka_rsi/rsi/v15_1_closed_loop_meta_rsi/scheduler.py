"""V15 journal, screening, publication and adjudication with one retry bit."""

from pathlib import Path
import time

from ..v14_autonomous_acquisition.local_runner import InMemoryRunner
from ..v14_autonomous_acquisition.registry import load_registry, match_prompt
from ..v14_1_continuous_rsi.checkpoint import Checkpoint
from ..v14_1_continuous_rsi.scheduler import _local_regression
from ..v14_1_continuous_rsi.snapshot import require_snapshot
from ..v14_autonomous_acquisition.evaluator import runner_for
from ..v15_meta_rsi.runner import ClassifiedRunner
from ..v15_meta_rsi.scheduler import MetaArmRunner
from .brain import CodexBrain, MockBrain
from .freeze import U0, require_freeze, verify_u1_star_manifest
from .improver_api import RETRY
from .improver_sandbox import ImproverSandbox


class ClosedLoopArmRunner(MetaArmRunner):
    def __init__(
        self,
        freeze_manifest,
        work_dir,
        *,
        phase="curriculum",
        u1_manifest=None,
        candidate=None,
        candidate_sha256=None,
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
            raise ValueError("Keep runs outside K7")
        self.phase = phase
        if phase == "meta_val":
            manifest.update(
                curriculum_tasks=manifest["meta_val_tasks"],
                budget=manifest["meta_val_budget"],
            )
        elif phase != "curriculum":
            raise ValueError("Unknown phase")
        Checkpoint.__init__(self, work_dir, manifest, runner_mode, brain_mode, clock)
        self.spec = manifest["spec"]
        self.policy = self.spec["promotion"]
        self.runner = ClassifiedRunner(
            runner_for(runner_mode) if runner is None else runner
        )
        self.brain = brain or {"real": CodexBrain, "mock": MockBrain}[brain_mode]()
        self.synthetic = (
            runner_mode == "local"
            or brain_mode == "mock"
            or isinstance(runner, InMemoryRunner)
            or isinstance(self.brain, MockBrain)
        )
        if runner is None and runner_mode == "local":
            self.runner.runner.prompts.update(
                zip(
                    manifest["curriculum_tasks"],
                    (
                        "rotate cobalt prism",
                        "slide jade cylinder",
                        "raise amber cube",
                        "turn ivory wheel",
                    ),
                )
            )
        if isinstance(self.runner.runner, InMemoryRunner):
            # K7 includes deployable routes that the original toy runner lacks.
            registry = load_registry(
                Path(manifest["start_snapshot_dir"]) / "registry.json"
            )
            for row in registry["skills"]:
                if row.get("stage") == "deployable":
                    self.runner.runner.prompts.setdefault(
                        row["task_id"], row["description"]
                    )
        self.lock = Path(u1_manifest) if u1_manifest else None
        path = U0
        self.identity = dict(phase=phase, arm="u0", sha256=manifest["u0_sha256"])
        if self.lock:
            record = verify_u1_star_manifest(self.lock, manifest["freeze_sha256"])
            if phase != "curriculum" or not record["meta_promoted"]:
                raise ValueError("Requires a promoted U1* for the blind curriculum")
            if (
                record["archive_sha256"] != manifest["archive_sha256"]
                or record["synthetic"]
                and not self.synthetic
            ):
                raise ValueError("Incompatible selection evidence")
            path = self.lock.with_name("improver_u1_star.py")
            self.identity.update(
                arm="u1_star",
                sha256=record["u1_sha256"],
                lock=record["manifest_sha256"],
            )
        if candidate is not None:
            if phase != "meta_val" or not candidate_sha256:
                raise ValueError("Only pinned offline candidates may enter Meta-Val")
            path = Path(candidate)
            self.identity.update(arm="candidate", sha256=candidate_sha256)
        self.improver = ImproverSandbox(path, self.identity["sha256"])

    def check(self):
        sha = self.state["freeze_sha256"]
        require_freeze(self.freeze_path, sha)
        if (
            self.lock
            and verify_u1_star_manifest(self.lock, sha)["manifest_sha256"]
            != self.identity["lock"]
        ):
            raise ValueError("U1* lock changed")
        return require_snapshot(
            self.state["active_snapshot_dir"], self.state["active_snapshot_sha256"]
        )

    def _retry(self, key):
        # Only _validate journals /decision. Early stop never starts another
        # generation. Derive from the immediate predecessor even on resume.
        base, gen = key.rsplit("/gen_", 1)
        return f"{base}/gen_{int(gen) - 1}/decision" in self.steps

    def commit(self, kind, key=None, **kwargs):
        if kind.startswith("improver.") and key["hook"] in RETRY:
            key["external_retry"] = self._retry(key["key"].rsplit("/", 1)[0])
        return super().commit(kind, key, **kwargs)

    def _hook(self, key, method, **args):
        if method in RETRY:
            args["external_retry"] = self._retry(key)
        return super()._hook(key, method, **args)

    def _legacy(self, job, trial):
        before = Path(job["parent_dir"]) / "registry.json"
        after = Path(trial["registry"])
        all_prior = [
            r
            for r in load_registry(before)["skills"]
            if r.get("stage") in {"val_promoted", "deployable"}
            and r["task_id"] != self.owner
        ]
        # Verify routing for every prior K7/promoted skill locally; run live
        # intermediate legacy episodes on base legacy_tasks plus newly promoted
        # skills from this run (final run_sealed checks all K7 deployable skills).
        live_prior = [r for r in all_prior if r.get("stage") == "val_promoted"]
        local = trial["key"] + "/local_regression"
        if local not in self.steps:
            self.steps[local] = _local_regression(after) and all(
                match_prompt(r["description"], after)[0] == r["skill_id"]
                for r in all_prior
            )
            self.commit("local_regression", local)
        if not self.steps[local]:
            return ["local_regression"]
        failures = []
        for task in dict.fromkeys(
            self.spec["legacy_tasks"] + [r["task_id"] for r in live_prior]
        ):
            for seed in self.spec["legacy_seeds"]:
                suffix = f"/legacy/{task}/{seed}"
                old = self.episode(job["key"] + suffix, before, task, seed)
                new = self.episode(trial["key"] + suffix, after, task, seed)
                if (
                    not self.clean(old)
                    or not self.clean(new)
                    or old["complete"]
                    and not new["complete"]
                    or task != self.owner
                    and (old["skill"], old["module_sha256"])
                    != (new["skill"], new["module_sha256"])
                ):
                    failures.append([task, seed])
        return failures

    def run_sealed(self):
        if self.phase != "curriculum":
            raise ValueError("Meta-Val has no Sealed split")
        return super().run_sealed()
