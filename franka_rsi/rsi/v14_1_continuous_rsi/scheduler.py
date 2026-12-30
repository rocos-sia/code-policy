"""Between-episode curriculum with stable journal keys across restarts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time

from ..v14_autonomous_acquisition.audit import AuditChain
from ..v14_autonomous_acquisition.evaluator import checked_episode, runner_for
from ..v14_autonomous_acquisition.local_runner import (
    LEGACY_PROMPTS,
    legacy_regression,
    InMemoryRunner,
    observation,
)
from ..v14_autonomous_acquisition.registry import (
    ROOT,
    canonical,
    digest,
    load_registry,
    match_prompt,
    module_file,
    write_json,
)
from ..v14_autonomous_acquisition.router import HOLD, V14Router
from ..v14_autonomous_acquisition.sandbox import verify_candidate_subprocess

from .brain import (
    BrainError,
    CodexBrain,
    MockBrain,
    experience_cards,
    lesson_from_source,
)
from .checkpoint import Checkpoint, Exhausted, InfrastructureHalt, deadline
from .freeze import require_freeze
from .snapshot import publish_successor_snapshot, require_snapshot
from .sealed import adjudicate, measures


def _probe(row):
    folder = Path(row["frames_dir"])
    events = list(
        map(json.loads, (folder / "gap_queue.jsonl").read_bytes().splitlines())
    )
    frames = [
        r
        for r in map(json.loads, (folder / "trace.jsonl").read_bytes().splitlines())
        if r.get("keyframe")
    ]
    if (
        row["phase"] != HOLD
        or len(events) != 1
        or events[0]["kind"] != "CapabilityGap"
        or events[0]["prompt"] != row["prompt"]
        or len(frames) < 2
        or any(r["episode_id"] != events[0]["episode_id"] for r in frames)
        or any(
            b["state_sim_time_s"] <= a["state_sim_time_s"]
            for a, b in zip(frames, frames[1:])
        )
    ):
        raise ValueError(
            "Probe needs one unique capability gap and advancing Dev observations"
        )
    for r in frames:
        for side in ("main", "wrist"):
            name = f"{r['keyframe']}_{side}.png"
            if Path(name).name != name or not (folder / name).is_file():
                raise ValueError("Incomplete paired probe frames")


def _stage(parent, folder, entry, code):
    """Preserve inherited relative paths in a private trial registry."""
    registry = load_registry(parent / "registry.json")
    rows = registry["skills"]
    selected = entry.get("replaces_skill_id", entry["skill_id"])
    staged = dict(entry, stage="experimental_candidate")
    staged.pop("replaces_skill_id", None)
    for index, row in enumerate(rows):
        if row["skill_id"] == selected:
            rows[index] = staged
            break
    else:
        rows.append(staged)
    for row in rows:
        if row["origin"] == "v14_acquired":
            path = folder / row["module_path"]
            path.parent.mkdir(exist_ok=True)
            data = code if row is staged else module_file(row).read_bytes()
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(data)
            if path.is_symlink() or digest(path.read_bytes()) != row["module_sha256"]:
                raise ValueError("Staged module changed")
    target = folder / "registry.json"
    if target.exists():
        if target.read_bytes() != canonical(registry) + b"\n":
            raise ValueError("Staged registry changed")
        return target
    return write_json(target, registry)


def _local_regression(path):
    """A refined atomic policy has a new isolated ID, but keeps its old public route."""
    replacements = {
        row["atomic_skill_id"]: row["skill_id"]
        for row in load_registry(path)["skills"]
        if "atomic_skill_id" in row
    }
    if not replacements:
        return legacy_regression(path)
    router = V14Router(path, readonly=True)
    try:
        for old, prompt in LEGACY_PROMPTS.items():
            for tick in range(2):
                router(observation(prompt, tick, tick / 20))
                if router.last_trace["skill"] != replacements.get(old, old):
                    return False
        return True
    except (RuntimeError, ValueError, TimeoutError):
        return False
    finally:
        router.close()


class ContinuousRunner(Checkpoint):
    def __init__(
        self,
        freeze_manifest,
        work_dir,
        *,
        brain_mode="real",
        runner_mode="remote",
        brain=None,
        runner=None,
        clock=time.monotonic,
    ):
        self.freeze_path = Path(freeze_manifest).resolve()
        manifest = require_freeze(self.freeze_path)
        if (
            Path(work_dir)
            .resolve()
            .is_relative_to(Path(manifest["start_snapshot_dir"]))
        ):
            raise ValueError("Keep work outside the starting snapshot")
        super().__init__(work_dir, manifest, runner_mode, brain_mode, clock=clock)
        self.runner = runner if runner is not None else runner_for(runner_mode)
        self.brain = (
            brain
            if brain is not None
            else {"real": CodexBrain, "mock": MockBrain}[brain_mode]()
        )
        self.spec = manifest["spec"]
        self.policy = self.spec["promotion"]
        self.synthetic = (
            runner_mode == "local"
            or brain_mode == "mock"
            or isinstance(self.runner, InMemoryRunner)
            or isinstance(self.brain, MockBrain)
            or require_snapshot(manifest["start_snapshot_dir"])["synthetic"]
        )

    def check(self):
        require_freeze(self.freeze_path, self.state["freeze_sha256"])
        return require_snapshot(
            self.state["active_snapshot_dir"], self.state["active_snapshot_sha256"]
        )

    @property
    def steps(self):
        return self.state["steps"]

    def clean(self, row):
        return (
            row.get("valid") is True
            and row.get("rejected_replies") == self.policy["max_rejected"]
            and row.get("out_of_limit_count") == self.policy["max_out_of_limit"]
            and 0 <= row["score"] <= 100
            and row["status"] in {"success", "failure"}
            and (row["score"] == 100) == (row["status"] == "success")
            and 0 <= row.get("mean_cpu_ms", 0) < self.budget["max_mean_cpu_ms"]
        )

    def episode(self, key, registry, task, seed, *, probe=False):
        if key in self.steps:
            row = self.steps[key]
            if (
                row["task_id"],
                row["seed"],
                row["registry_sha256"],
                row["readonly"],
            ) != (task, seed, digest(registry.read_bytes()), not probe):
                raise ValueError("Cached episode identity changed")
            return row
        while True:
            # The remote bundler reads these bytes anew for every SSH launch.
            for name, sha in self.manifest["files"].items():
                if (
                    not name.startswith("start/")
                    and digest((ROOT / name).read_bytes()) != sha
                ):
                    raise ValueError(f"Frozen source changed: {name}")
            self.reserve(key, "sim_episodes", task)
            folder = self.work / key / f"attempt_{self.state['used_sim_episodes']}"
            try:
                with deadline(self.remaining_wall()):
                    row = checked_episode(
                        self.runner,
                        registry,
                        task,
                        seed,
                        folder,
                        not probe,
                        AuditChain(folder / "evidence"),
                        "evaluation",
                    )
                # A completed invalid trial is still evidence. Never reroll a
                # validation score until the telemetry happens to pass.
                if row.get("infrastructure_error"):
                    raise RuntimeError("Simulator infrastructure failure")
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.record(key, None, error=exc)
                if self.state["phase"] == "sealing":
                    raise InfrastructureHalt("Ambiguous sealed episode") from exc
                continue
            row["frames_dir"] = str(folder)
            self.record(
                key,
                row,
                elapsed=row.get("wall_s", 0),
                error=None if row["valid"] else "Invalid simulator telemetry",
            )
            self.guard()
            return row

    def _split(self, key, path, split):
        return [
            self.episode(f"{key}/{split}_{seed}", path, self.owner, seed)
            for seed in self.budget[split + "_seeds"]
        ]

    def _generate(self, job, key, gen, parent, dev, probe, feedback):
        if key in self.steps:
            return self.steps[key]
        self.guard("candidates", self.owner)
        self.guard("sim_episodes", self.owner, count=len(self.budget["dev_seeds"]))
        self.check()
        prompt = probe["prompt"] if probe else dev[0]["prompt"]
        inputs = dict(
            mode=job["mode"],
            prompt=prompt,
            feedback=feedback,
            cards=experience_cards(prompt, Path(job["parent_dir"]) / "registry.json"),
        )
        if probe:
            inputs["probe_dir"] = probe
        else:
            inputs.update(
                parent_source=module_file(parent).read_text(encoding="utf-8"),
                parent_dev=dev,
            )
        self.reserve(key, "candidates", self.owner)
        error = infra = None
        limit = min(self.budget["max_candidate_wall_s"], self.remaining_wall())
        try:
            result = self.brain.generate(
                run_id=self.audit.run_id,
                generation=gen,
                output_dir=self.work / key,
                timeout_s=limit,
                **inputs,
            )
        except BrainError as exc:
            result = exc.result
            error = str(exc)
            if error != "missing or invalid candidate file":
                infra = error
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            item = dict(error=str(exc)[:512])
            self.record(key, item, error=exc, kind="generation")
            return item
        tokens = result.tokens
        if type(tokens) is not int or tokens < 0:
            raise ValueError("Invalid token accounting")
        if infra and not tokens and not isinstance(self.brain, MockBrain):
            tokens = self.budget["max_tokens_per_candidate"]
        if (
            tokens > self.budget["max_tokens_per_candidate"]
            or self.state["used_tokens"] + tokens > self.budget["max_total_tokens"]
            or self.usage(self.owner)["tokens"] + tokens
            > self.budget["max_tokens_per_task"]
            or result.wall_s > limit
        ):
            error = "Model budget exceeded"
        item = dict(
            tokens=tokens,
            wall_s=result.wall_s,
            input_digest=result.input_digest,
            module_sha256=digest(result.code_path.read_bytes())
            if result.code_path.exists()
            else None,
            error=error,
        )
        self.record(
            key,
            item,
            error=infra,
            tokens=tokens,
            elapsed=result.wall_s,
            kind="generation",
        )
        return item

    def _candidate(self, job, gen, parent, dev, probe, feedback):
        key = job["key"] + f"/gen_{gen}"
        result = self._generate(job, key, gen, parent, dev, probe, feedback)
        self.guard()
        if result.get("error"):
            return None, dict(status="invalid", reason=result["error"])
        folder = self.work / key
        path = folder / "candidate_skill.py"
        code = path.read_bytes()
        if digest(code) != result["module_sha256"]:
            raise ValueError("Candidate changed after generation")
        source = code.decode("utf-8", errors="replace")
        screen = key + "/sandbox"
        if screen not in self.steps:
            check = verify_candidate_subprocess(
                path,
                probe["frames_dir"] if probe else None,
                timeout_s=min(20, self.remaining_wall()),
            )
            self.steps[screen] = asdict(check)
            self.commit("sandbox", screen)
        check = self.steps[screen]
        if (
            not check["passed"]
            or check["module_sha256"] != result["module_sha256"]
            or check["mean_cpu_ms"] >= self.budget["max_mean_cpu_ms"]
        ):
            return None, dict(
                previous_code=source,
                status="invalid",
                reason=" ".join(check["ast_errors"] + check["runtime_errors"]),
            )
        prompt = probe["prompt"] if probe else dev[0]["prompt"]
        sid = "V14-" + digest(prompt.encode())[:16]
        if parent and parent["origin"] == "v14_acquired":
            sid = parent["skill_id"]
        patterns = list(parent["prompt_patterns"]) if parent else []
        for phrase in [prompt, *(r["prompt"] for r in dev)]:
            if phrase not in patterns:
                patterns.append(phrase)
        entry = dict(
            skill_id=sid,
            task_id=self.owner,
            class_name="Policy",
            module_path=f"promoted/{sid}.py",
            module_sha256=result["module_sha256"],
            origin="v14_acquired",
            prompt_patterns=patterns,
            description=prompt,
            experience_card=lesson_from_source(source),
            keywords=sorted(set(prompt.casefold().split())),
            lineage=dict(
                run_id=self.audit.run_id,
                candidate_gen=gen,
                mode=job["mode"],
                freeze_sha256=self.state["freeze_sha256"],
                input_digest=result["input_digest"],
            ),
        )
        if parent and sid != parent["skill_id"]:
            entry["replaces_skill_id"] = parent["skill_id"]
            entry["atomic_skill_id"] = parent["skill_id"]
            patterns.append(parent["skill_id"])
        elif parent and "atomic_skill_id" in parent:
            entry["atomic_skill_id"] = parent["atomic_skill_id"]
        registry = _stage(Path(job["parent_dir"]), folder, entry, code)
        rows = self._split(key, registry, "dev")
        feedback = [dict(r, previous_code=source) for r in rows]
        if not all(self.clean(r) and r["skill"] == sid for r in rows):
            return None, feedback
        return dict(
            key=key, gen=gen, registry=str(registry), entry=entry, dev=measures(rows)
        ), feedback

    def _rank(self, score):
        return tuple(score[k] for k in self.policy["strict_validation_order"])

    def _eligible(self, dev, parent):
        p = self.policy
        if parent["mean"] == 0:
            return (
                dev["mean"] >= p["dev_zero_parent_min_mean"]
                or dev["full"] >= p["dev_zero_parent_min_full"]
            )
        return self._rank(dev) > self._rank(parent)

    def _legacy(self, job, trial):
        before = Path(job["parent_dir"]) / "registry.json"
        after = Path(trial["registry"])
        prior = [
            r
            for r in load_registry(before)["skills"]
            if r.get("stage") in {"val_promoted", "deployable"}
            and r["task_id"] != self.owner
        ]
        local = trial["key"] + "/local_regression"
        if local not in self.steps:
            self.steps[local] = _local_regression(after) and all(
                match_prompt(r["description"], after)[0] == r["skill_id"] for r in prior
            )
            self.commit("local_regression", local)
        if not self.steps[local]:
            return ["local_regression"]
        failures = []
        for task in dict.fromkeys(
            self.spec["legacy_tasks"] + [r["task_id"] for r in prior]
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

    def _validate(self, job, trial):
        key = trial["key"] + "/decision"
        if key not in self.steps:
            rows = self._split(trial["key"], Path(trial["registry"]), "val")
            val = measures(rows)
            p = self.policy
            passed = (
                all(
                    self.clean(r) and r["skill"] == trial["entry"]["skill_id"]
                    for r in rows
                )
                and self._rank(val) > self._rank(job["parent_val"])
                and val["full"] >= p["val_min_full"]
                and (
                    not p["require_non_decreasing_dev_mean"]
                    or trial["dev"]["mean"] >= job["parent_dev"]["mean"]
                )
            )
            legacy = self._legacy(job, trial) if passed else None
            self.steps[key] = dict(
                val=val,
                legacy_failures=legacy,
                passed=passed and len(legacy) <= p["max_new_legacy_failures"],
            )
            self.commit("validation_decision", key)
        trial.update(self.steps[key])
        return trial["passed"]

    def _select(self, job, parent, dev, probe):
        best = top_dev = feedback = None
        for gen in range(1, self.budget["max_candidates_per_task"] + 1):
            try:
                trial, feedback = self._candidate(
                    job, gen, parent, dev, probe, feedback
                )
                if trial is None:
                    continue
                if not top_dev or self._rank(trial["dev"]) > self._rank(top_dev["dev"]):
                    top_dev = trial
                if self._eligible(trial["dev"], job["parent_dev"]) and self._validate(
                    job, trial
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
        if self.policy["dev_final_best_fallback"] and top_dev and "val" not in top_dev:
            try:
                if self._validate(job, top_dev) and (
                    not best or self._rank(top_dev["val"]) > self._rank(best["val"])
                ):
                    best = top_dev
            except Exhausted as exc:
                job["stop_reason"] = str(exc)
        return best

    def _publish(self, job, best):
        self.guard()
        manifest = self.check()
        label = f"K{len(manifest['lineage']) + 1}"
        target = self.work / "snapshots" / label
        entry = best["entry"]
        changes = dict(
            task_id=self.owner,
            mode=job["mode"],
            synthetic=self.synthetic,
            generation=best["gen"],
            validation=best["val"],
            dev=best["dev"],
            legacy_failures=best["legacy_failures"],
            skill_id=entry["skill_id"],
            module_sha256=entry["module_sha256"],
            run_id=self.audit.run_id,
        )
        if target.exists():
            # Recovery from a crash after the atomic rename but before the commit.
            child = require_snapshot(target)
            if (
                child["parent_snapshot_sha256"] != job["parent_snapshot_sha256"]
                or child["changeset"] != changes
                or child["files"].get(entry["module_path"]) != entry["module_sha256"]
            ):
                raise ValueError("Unexpected successor")
        else:
            child = publish_successor_snapshot(
                job["parent_dir"],
                target,
                updated_entry=entry,
                module_bytes=(
                    self.work / best["key"] / "candidate_skill.py"
                ).read_bytes(),
                changeset=changes,
                version_label=label,
            )
        self.state.update(
            active_snapshot_dir=str(target),
            active_snapshot_sha256=child["snapshot_sha256"],
        )
        job.update(
            outcome="val_promoted",
            generation=best["gen"],
            skill_id=entry["skill_id"],
            module_sha256=entry["module_sha256"],
            child_val=best["val"],
            child_dev=best["dev"],
        )

    def _job(self, job):
        path = Path(job["parent_dir"]) / "registry.json"
        dev = self._split(job["key"], path, "dev")
        val = self._split(job["key"], path, "val")
        matches = {r["skill"] for r in dev if r["skill"]}
        if len(matches) > 1 or not all(self.clean(r) for r in dev + val):
            job["stop_reason"] = "Ambiguous or invalid parent baseline"
            return
        parent = next(
            (r for r in load_registry(path)["skills"] if r["skill_id"] in matches), None
        )
        job.update(
            mode="refine" if parent else "acquire",
            parent_dev=measures(dev),
            parent_val=measures(val),
        )
        if parent and all(
            r["complete"] and r["skill"] == parent["skill_id"] for r in dev + val
        ):
            job["outcome"] = "already_mastered"
            return
        probe = None
        if not parent:
            probe = self.episode(job["key"] + "/probe", path, self.owner, 0, probe=True)
            if not self.clean(probe):
                job["stop_reason"] = "Invalid probe"
                return
            try:
                _probe(probe)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                job["stop_reason"] = f"Invalid probe evidence: {exc}"
                return
        best = self._select(job, parent, dev, probe)
        if best:
            self._publish(job, best)

    def run_curriculum(self):
        with self.session():
            s = self.state
            if "synthetic" not in s:
                s["synthetic"] = self.synthetic
            self.check()
            if s["phase"] != "curriculum":
                return s
            for i, task in enumerate(self.manifest["curriculum_tasks"]):
                if any(j["task_id"] == task for j in s["completed_jobs"]):
                    continue
                self.owner = task
                self.check()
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
                    job.update(outcome="halted_infra_failure", stop_reason=str(exc))
                    s["phase"] = "halted_infra_failure"
                job.update(
                    child_dir=s["active_snapshot_dir"],
                    child_snapshot_sha256=s["active_snapshot_sha256"],
                    job_key=[task, job["parent_snapshot_sha256"], job["mode"]],
                )
                s["completed_jobs"].append(job)
                self.commit(job["outcome"], job["key"])
                if s["phase"] == "halted_infra_failure":
                    return s
            self.owner = None
            self.check()
            s["phase"] = "curriculum_complete"
            self.commit("curriculum_complete")
            return s

    def run_sealed(self):
        with self.session(sealed=True):
            self.check()
            return adjudicate(self)
