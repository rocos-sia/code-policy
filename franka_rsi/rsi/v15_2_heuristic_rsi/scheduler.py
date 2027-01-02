"""Structural Dev search over a per-task, replayable archive."""

import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from ..v14_1_continuous_rsi.brain import BrainError, experience_cards
from ..v14_1_continuous_rsi.checkpoint import Checkpoint
from ..v14_1_continuous_rsi.snapshot import require_snapshot
from ..v14_autonomous_acquisition.evaluator import runner_for
from ..v14_autonomous_acquisition.local_runner import InMemoryRunner
from ..v14_autonomous_acquisition.registry import (
    canonical,
    digest,
    load_registry,
    module_file,
    write_json,
)
from ..v14_autonomous_acquisition.sandbox import verify_candidate_subprocess
from ..v15_1_closed_loop_meta_rsi.scheduler import ClosedLoopArmRunner
from ..v15_meta_rsi.runner import ClassifiedRunner
from .archive_ops import ast_signature, build_contrast_diff, compute_novelty_stats
from .brain import CodexBrain, MockBrain
from .freeze import U0, require_freeze, verify_h1_manifest
from .heuristic_api import DEV, scrub
from .heuristic_sandbox import HeuristicSandbox
from .meta_archive import anonymous_cards


class _SafeScoreRunner(ClassifiedRunner):
    """Normalize null native scores on invalid episodes (e.g. RealtimeGuard overrun) to 0."""

    def run(self, **kwargs):
        result = super().run(**kwargs)
        if result.get("valid") is False and result.get("score") is None:
            result["score"] = 0
        return result


class HeuristicArmRunner(ClosedLoopArmRunner):
    """Reuse V15 selection, V15.1 retry bit and layered legacy, V14.1 cold adjudication."""

    def __init__(
        self,
        freeze_manifest,
        work_dir,
        *,
        h1_manifest=None,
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
        self.phase = "curriculum"
        Checkpoint.__init__(self, work_dir, manifest, runner_mode, brain_mode, clock)
        self.spec = manifest["spec"]
        self.policy = self.spec["promotion"]
        self.runner = _SafeScoreRunner(
            runner_for(runner_mode) if runner is None else runner
        )
        self.brain = brain or {"real": CodexBrain, "mock": MockBrain}[brain_mode]()
        self.synthetic = (
            runner_mode == "local"
            or brain_mode == "mock"
            or isinstance(runner, InMemoryRunner)
            or isinstance(self.brain, MockBrain)
        )
        if isinstance(self.runner.runner, InMemoryRunner):
            for task, prompt in zip(
                manifest["curriculum_tasks"],
                (
                    "rotate cobalt prism",
                    "slide jade cylinder",
                    "raise amber cube",
                    "turn ivory wheel",
                ),
            ):
                self.runner.runner.prompts.setdefault(task, prompt)
            # K7 includes deployable routes that the original toy runner lacks.
            registry = load_registry(
                Path(manifest["start_snapshot_dir"]) / "registry.json"
            )
            for row in registry["skills"]:
                if row.get("stage") == "deployable":
                    self.runner.runner.prompts.setdefault(
                        row["task_id"], row["description"]
                    )
        self.lock = Path(h1_manifest) if h1_manifest else None
        path = U0
        self.identity = dict(arm="u0", sha256=manifest["u0_sha256"])
        if self.lock:
            record = verify_h1_manifest(self.lock, manifest["freeze_sha256"])
            if (
                record["archive_sha256"] != manifest["archive_sha256"]
                or record["synthetic"]
                and not self.synthetic
            ):
                raise ValueError("Incompatible H1")
            path = self.lock.with_name("heuristic_h1.py")
            self.identity = dict(
                arm="h1", sha256=record["h1_sha256"], lock=record["manifest_sha256"]
            )
        self.heuristic = HeuristicSandbox(path, self.identity["sha256"])

    def check(self):
        sha = self.state["freeze_sha256"]
        require_freeze(self.freeze_path, sha)
        if (
            self.lock
            and verify_h1_manifest(self.lock, sha)["manifest_sha256"]
            != self.identity["lock"]
        ):
            raise ValueError("H1 lock changed")
        return require_snapshot(
            self.state["active_snapshot_dir"], self.state["active_snapshot_sha256"]
        )

    def commit(self, kind, key=None, **kwargs):
        s = self.state
        if kind == "bind_developer":
            s["telemetry"] = dict(
                dgm_parent_recoveries=0,
                eoh_complements_used=0,
                reevo_contrasts_used=0,
                shinka_novelty_rejections=0,
                max_micro_signal_len=0,
                min_skill_cards_selected=None,
            )
        return Checkpoint.commit(self, kind, key, **kwargs)

    def _sync(self):
        s = self.state
        write_json(self.work / "failure_memory.json", s["failure_memory"])
        temp = self.work / ".trace.tmp"
        temp.write_bytes(
            b"".join(canonical(s["hooks"][k]) + b"\n" for k in s["hook_order"])
        )
        os.replace(temp, self.work / "heuristic_trace.jsonl")

    def _hook(self, key, method, **args):
        s = self.state
        if s["phase"] != "curriculum":
            raise ValueError("Training closed")
        name = f"{key}/{method}"
        sha = digest(canonical(args))
        if name in s["hooks"]:
            event = s["hooks"][name]
            if event["input_sha256"] != sha:
                raise ValueError("Hook replay changed")
            return event["decision"]
        decision = self.heuristic.call(method, **args)
        event = dict(key=name, hook=method, input_sha256=sha, decision=decision)
        if "external_retry" in args:
            event["external_retry"] = args["external_retry"]
        t = s["telemetry"]
        if method == "select_memory":
            count = sum(c in args["skill_cards"] for c in decision)
            old = t["min_skill_cards_selected"]
            t["min_skill_cards_selected"] = count if old is None else min(old, count)
        elif method == "select_parents":
            g = decision["primary_gen"]
            t["dgm_parent_recoveries"] += int(g is not None and g < args["gen"] - 1)
            t["eoh_complements_used"] += int(decision["complement_gen"] is not None)
            t["reevo_contrasts_used"] += int(decision["contrast_gen"] is not None)
        elif method == "compose_micro_signal":
            t["max_micro_signal_len"] = max(t["max_micro_signal_len"], len(decision))
        elif method == "check_novelty":
            event["candidate_stats"] = args["candidate_stats"]
            if not decision["accept"] and key.endswith("/draft"):
                event.update(kind="novelty_rejected", sim_episodes=0)
                t["shinka_novelty_rejections"] += 1
        event["telemetry"] = dict(t)
        s["hooks"][name] = event
        s["hook_order"].append(name)
        self.commit(event.get("kind", "heuristic." + method), event)
        self._sync()
        return decision

    def _source(self, key):
        code = (self.work / key / "candidate_skill.py").read_bytes()
        if digest(code) != self.steps[key]["module_sha256"]:
            raise ValueError("Generation changed")
        return code.decode()

    def _inputs(self, job, key, gen, parent, dev, probe, feedback):
        prompt = (probe or dev[0])["prompt"]
        cards = experience_cards(prompt, Path(job["parent_dir"]) / "registry.json")
        anonymous = anonymous_cards(cards)
        selected = self._hook(
            key,
            "select_memory",
            prompt=scrub(prompt),
            skill_cards=anonymous,
            failure_memory=self.state["failure_memory"],
            max_items=len(cards),
        )
        restored = [
            cards[anonymous.index(c)]
            if c in anonymous
            else dict(experience_card=c.get("lesson") or c["experience_card"])
            for c in selected
        ]
        inputs = dict(
            prompt=prompt, mode=job["mode"], cards=restored, feedback=feedback
        )
        if probe:
            inputs["probe_dir"] = probe
        else:
            inputs.update(parent_source=module_file(parent).read_text(), parent_dev=dev)
        if gen > 1:
            context = dict(
                mode=job["mode"],
                archive=self.history,
                external_retry=self._retry(key),
                gen=gen,
                max_gens=self.budget["max_candidates_per_task"],
            )
            p = self._hook(key, "select_parents", **context)
            inputs["micro_signal"] = self._hook(
                key, "compose_micro_signal", parent_selection=p, **context
            )
            primary = p["primary_gen"]
            # Override previous feedback whenever H1 selects an evaluated archive parent;
            # if no generation has passed screening yet (primary is None), preserve the
            # sandbox error feedback so the next generation can fix the screen failure.
            if self.lock and primary:
                base = job["key"] + f"/gen_{primary}"
                source = self._source(base)
                inputs["feedback"] = [
                    dict(
                        self.steps[f"{base}/dev_{s}"],
                        previous_code=source,
                    )
                    for s in DEV
                ]
            if g := p["complement_gen"]:
                inputs["complement_info"] = dict(
                    source=self._source(job["key"] + f"/gen_{g}"),
                    summary=self.history[g - 1],
                )
            if g := p["contrast_gen"]:
                entries = self._evaluated(job)
                inputs["contrast_diff"] = build_contrast_diff(
                    entries[primary], entries[g]
                )
        return inputs

    def _evaluated(self, job):
        return {
            r["gen"]: dict(r, source=self._source(job["key"] + "/gen_" + str(r["gen"])))
            for r in self.history
            if r["sandbox_passed"]
        }

    def _draft(self, key, gen, inputs, retry):
        if key in self.steps:
            return self.steps[key]
        self.check()
        self.guard("sim_episodes", self.owner, len(DEV))
        if retry:
            # Same generation, independent token and wall reservation. Interrupted
            # model calls receive the inherited worst-case token charge.
            self.guard("tokens", self.owner)
            if self.state["in_flight"]:
                raise ValueError("Concurrent retry")
            self.state["in_flight"] = dict(
                key=key,
                resource="candidates",
                task=self.owner,
                owner=self.owner,
                started=time.time(),
            )
            self.commit("retry_reserved", key)
        else:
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

    def _generate(self, job, key, gen, parent, dev, probe, feedback):
        if key in self.steps:
            return self.steps[key]
        if key + "/draft" not in self.steps:
            self.guard("candidates", self.owner)
            self.guard("sim_episodes", self.owner, len(DEV))
        inputs = self._inputs(job, key, gen, parent, dev, probe, feedback)
        for retry in range(self.manifest["max_novelty_retries"] + 1):
            draft = key + ("/retry" if retry else "/draft")
            item = self._draft(draft, gen, inputs, retry)
            self.guard()
            if item.get("error"):
                break
            source = self._source(draft)
            screen = draft + "/sandbox"
            if screen not in self.steps:
                check = verify_candidate_subprocess(
                    self.work / draft / "candidate_skill.py",
                    probe["frames_dir"] if probe else None,
                    timeout_s=min(20, self.remaining_wall()),
                )
                self.steps[screen] = asdict(check)
                self.commit("sandbox", screen)
            check = self.steps[screen]
            if check["passed"] and check["module_sha256"] != item["module_sha256"]:
                raise ValueError("Screened bytes changed")
            if (
                check["passed"]
                and check["mean_cpu_ms"] < self.budget["max_mean_cpu_ms"]
            ):
                bit = self._retry(key)
                stats = compute_novelty_stats(
                    source, self._evaluated(job).values(), bit
                )
                choice = self._hook(
                    draft,
                    "check_novelty",
                    candidate_stats=stats,
                    archive=self.history,
                    external_retry=bit,
                )
                if (
                    not choice["accept"]
                    and retry < self.manifest["max_novelty_retries"]
                ):
                    inputs["novelty_feedback"] = choice["reason"]
                    continue
            # Expose only the final draft under the stable V14.1 trial key.
            path = self.work / key / "candidate_skill.py"
            temp = path.with_suffix(".tmp")
            temp.write_bytes(source.encode())
            os.replace(temp, path)
            self.steps[key + "/sandbox"] = check
            break
        self.steps[key] = dict(item, draft=draft)
        self.commit("generation_selected", key)
        return self.steps[key]

    def _trial(self, job, gen, trial):
        # V15 replays the generation loop on resume. Reconstruct each prefix
        # from committed Dev and screening steps, never from a trace export.
        key = job["key"] + f"/gen_{gen}"
        check = self.steps.get(key + "/sandbox", {})
        rows = [
            self.steps[f"{key}/dev_{s}"] for s in DEV if f"{key}/dev_{s}" in self.steps
        ]
        sha = fingerprint = ""
        lines = []
        if check:
            try:
                sha, lines = ast_signature(self._source(key))
            except (SyntaxError, RecursionError):
                if check["passed"]:
                    raise
            else:
                fingerprint = digest(canonical(lines))
        usable = (
            bool(trial)
            and len(rows) == len(DEV)
            and all(
                self.clean(r) and type(r.get("score")) in (int, float) for r in rows
            )
        )
        self.history.append(
            dict(
                gen=gen,
                sandbox_passed=usable,
                dev_scores={str(r["seed"]): r["score"] for r in rows} if usable else {},
                dev_full=sum(bool(r.get("complete")) for r in rows),
                dev_mean=sum((r.get("score") or 0) for r in rows) / len(DEV),
                dev_valid=sum(self.clean(r) for r in rows),
                cpu_ms=check.get("mean_cpu_ms") or 0,
                ast_hash=sha,
                code_lines=len(lines),
                norm_tokens_fingerprint=fingerprint,
                external_checked=False,
                reject_reason="" if trial else "Generation, screening or Dev failed",
            )
        )
        return True

    def _validate(self, job, trial):
        passed = super()._validate(job, trial)
        self.history[trial["gen"] - 1]["external_checked"] = True
        return passed

    def _finish(self):
        s = self.state
        job = s["pending_job"]
        self.owner = job["task_id"]
        key = job["key"]
        outcome = {
            "val_promoted": "promoted",
            "already_mastered": "already_mastered",
        }.get(job["outcome"], "rolled_back")
        s["failure_memory"] = self._hook(
            key,
            "distill_memory",
            outcome=outcome,
            prompt=scrub(self.steps.get(key + "/dev_0", {}).get("prompt") or ""),
            archive=job["dev_history"],
            existing_memory=s["failure_memory"],
        )
        s["completed_jobs"].append(s.pop("pending_job"))
        if len(s["completed_jobs"]) == len(self.manifest["curriculum_tasks"]):
            s["phase"] = "curriculum_complete"
        self.commit(job["outcome"], key)
        self._sync()
