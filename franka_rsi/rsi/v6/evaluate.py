"""Trusted host orchestration. No trial from a gate is passed to P0."""

from collections import Counter
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from ..toolbox import ImprovementHistory, LearningDecision, SkillEvaluation
from . import acquire, trainer
from .baselines import GOAL, Pursuit, SeedPush, planar_push
from .cold import Cold
from .lever_env import run
from .protocol import Ledger, append, digest, read, save, sha, trusted, ROOT
from ..boundary import verify_t0_integrity
from .recount import recount
from .retention import retrieve_core, run_core
from .runtime import Controller, bounded

BASELINES = ("old", "generic", "pursuit", "gentle")


def metrics(results):
    n = len(results)
    return dict(
        n=n,
        safe_sr=sum(r["safe_success"] for r in results) / n,
        overloads=sum(r["overload"] for r in results),
        peak_n=max((r["peak_n"] or 0.0) for r in results),
        steps=sum(r["steps"] for r in results),
    )


def gate(groups, before, after, cases):
    counts = Counter(c["config_seed"] for c in cases)
    ids = {c["id"] for c in cases}
    complete = (
        len(counts) == 10
        and set(counts.values()) == {3}
        and len({c["layout_seed"] for c in cases}) == len(ids) == 30
        and all(
            len(groups[a]) == 30 and {r["case"] for r in groups[a]} == ids for a in (*BASELINES, "candidate")
        )
    )
    if not complete:
        return dict(passed=False, reason="insufficient or unmatched release layouts")
    a, b = ({r["case"]: r for r in seq} for seq in (before, after))
    if (
        len(a) != 6
        or a.keys() != b.keys()
        or any(r.get("error_type") and r["reason"] != "force_limit" for r in before + after)
    ):
        return dict(passed=False, reason="invalid core coverage")
    lost = [i for i in a if a[i]["safe_success"] and not b[i]["safe_success"]]
    added = [i for i in a if b[i]["overload"] and not a[i]["overload"]]
    results = {k: metrics(v) for k, v in groups.items()}
    sr = results["candidate"]
    gain = (sr["safe_sr"] - max(results[k]["safe_sr"] for k in BASELINES)) * 100
    passed = (
        sr["safe_sr"] >= 0.8
        and gain + 1e-10 >= 20
        and sr["overloads"] == 0
        and sr["peak_n"] <= 15
        and not lost
        and not added
    )
    return dict(
        passed=passed,
        gain_pp=gain,
        lost_core=len(lost),
        new_core_overloads=len(added),
        losses=lost,
        added=added,
        comparisons=results,
        **sr,
    )


class Experiment:
    def __init__(self, directory, store):
        self.path = directory
        self.store = store
        self.stage = read(directory / "stage.json")
        self.store.restore(self.stage["snapshot"])
        self.ledger = Ledger(directory)
        if digest(read(directory / "improver_lineage.json")) != self.stage["improver"]:
            raise PermissionError("checkpoint improver changed")
        self.history = ImprovementHistory()
        self.labels = []

    def mark(self, stage, **detail):
        if stage in ("published", "rejected"):
            self.stage.pop("pending_candidate", None)
        self.stage.update(stage=stage, snapshot=self.store.snapshot()["sha256"], **detail)
        save(self.path / "stage.json", self.stage)

    def cases(self, split):
        return read(self.path / "splits" / f"{split}.json")

    def log(self, actor, **event):
        append(self.path / "decisions.jsonl", dict(actor=actor, utc=time.time(), **event))

    def batch(self, split, arm, cases, make=None, *, teacher=False, dagger=False, preview=None, prepare=None):
        support = split in ("train", "dev")
        if (teacher or dagger) and split != "train":
            raise PermissionError("privileged source outside training")
        if not cases or any(c not in self.cases(split) for c in cases):
            raise PermissionError("unregistered layout")
        label = split + "-" + arm
        if label in self.labels:
            raise PermissionError("replay of a physical batch")
        self.labels.append(label)
        cap = sum(c.get("max_steps", 1600) for c in cases)
        self.ledger.reserve(
            label, cap, support=support, teacher=teacher or dagger, final=split in ("cold", "fixture")
        )
        self.log("host", reserved=label, cap=cap, support=support, teacher=teacher or dagger)
        if prepare:
            make = prepare()
            if make is None:
                self.ledger.settle(0)
                return [], []
        results, traces = [], []
        for case in cases:
            if self.ledger.left["seconds"] <= 0:
                raise TimeoutError("wall budget exhausted")
            if split == "regression":

                def retrieve(goal):
                    v, rank = self.store.retrieve(goal, {}, preview=preview)
                    choice = retrieve_core(goal)
                    if v:
                        choice["selected"] = v
                    choice["ranking"] += rank
                    return choice

                row = run_core(case, retrieve)
            else:
                policy = None if teacher else make()
                with policy if isinstance(policy, Cold) else nullcontext(policy) as actor:
                    row = run(case["layout"], actor, teacher=teacher, dagger=dagger)
                    if isinstance(actor, Cold):
                        row["retrieval"] = actor.first
                    elif hasattr(actor, "retrieval"):
                        row["retrieval"] = actor.retrieval
                trace = row.pop("trace")
                path = self.path / "traces" / f"{label}-{case['id']}.json"
                if path.exists():
                    raise FileExistsError(path)
                save(path, trace)
                row.update(
                    trace=str(path.relative_to(self.path)),
                    trace_sha256=sha(path),
                    overload=row["peak_n"] > 15,
                    first_action=trace[0].get("action"),
                )
                fields = ["obs", "action"] + (["label"] if teacher or dagger else [])
                if support:
                    traces.append([{k: x[k] for k in fields} for x in trace])
            row.update(split=split, arm=arm, batch=label, case=case["id"], support=support)
            append(self.path / "episodes.jsonl", row)
            results.append(row)
        stats = metrics(results)
        self.ledger.settle(stats["steps"])
        self.log("host", settled=label, summary=stats, remaining=self.ledger.left)
        print(label, stats, flush=True)
        return results, traces

    def baselines(self, split, cases):
        groups = {}
        trajectories = {}
        for arm, make in zip(
            BASELINES, [SeedPush, lambda: Controller(planar_push()), Pursuit, lambda: Pursuit(0.003)]
        ):
            groups[arm], trajectories[arm] = self.batch(split, arm, cases, make)
        return groups, trajectories

    def reject(self, reason, version=None, evidence=None):
        if version:
            self.store.quarantine(version, reason, evidence)
        append(self.path / "rejections.jsonl", dict(reason=reason, version=version, evidence=evidence))
        self.store.remember("failure", GOAL, reason)
        self.mark("rejected", reason=reason)
        self.lineage()
        return self.stage

    def lineage(self):
        manifest = read(self.path / "manifest.json")
        save(
            self.path / "skill_lineage.json",
            dict(K0=manifest["k0"], K1=self.store.snapshot(), gate=self.stage.get("gate")),
        )
        save(self.path / "history.json", self.history.to_dict())

    def learn(self, summary, train, teacher_sr):
        history, proposals, dataset = [], [], []
        model = None
        teacher_steps = 0
        for i in range(9):
            plan = acquire.decide(summary, history, self.ledger.left)
            self.log("P0", inputs=summary, history=history, plan=plan.export())
            if plan.stop:
                break
            tag = f"p{i}-{plan.route}"
            candidate = {}
            verdict = None
            if plan.route in ("bc", "dagger"):
                if self.ledger.left["calls"] < 3:
                    break
                dagger = plan.route == "dagger"
                nominal = planar_push() if plan.settings["output"] == "residual" else None
                demo, obs = self.batch(
                    "train",
                    tag + "-samples",
                    train[4:6],
                    lambda: Controller(*model),
                    teacher=not dagger,
                    dagger=dagger,
                )
                teacher_steps += metrics(demo)["steps"]

            def prepare():
                nonlocal model, verdict
                weights = None
                if plan.route == "probe":
                    p = planar_push(speed=plan.settings["speed"])
                elif plan.route == "program":
                    p, info = acquire.synthesize(
                        summary, plan.settings, [r for r in history if r["route"] == "program"]
                    )
                    self.log("P0", search=info)
                else:
                    dataset.extend(trainer.samples(obs, nominal, plan.settings["window"], source="train"))
                    save(self.path / (tag + "-samples.json"), dataset)
                    verdict, p, weights = trainer.fit(dataset, teacher_sr, summary["baseline"], nominal)
                    self.log("P0", realizability=verdict.to_dict())
                    if not verdict.realizable:
                        return None
                    model = (p, weights)
                candidate.update(
                    wave=len(proposals) // 3 + 1,
                    program=p,
                    weights=weights,
                    teacher_steps=teacher_steps if weights else 0,
                    method=plan.route,
                    tag=tag,
                )
                save(self.path / (tag + ".json"), candidate)
                return lambda: Controller(p, weights)

            n = 2 if plan.route == "probe" else 4
            result, traces = self.batch("train", tag, train[:n], prepare=prepare)
            if not result:
                append(self.path / "rejections.jsonl", dict(tag=tag, reason="conflicting labels"))
                history.append(dict(route=plan.route, safe_sr=0.0, refused=True))
                continue
            stats = metrics(result)
            effect = dict(route=plan.route, **stats, **acquire.diagnose(traces))
            if candidate["weights"]:
                effect["deviation"] = max(trainer.deviation(candidate["weights"], t) for t in traces)
            history.append(effect)
            self.log("P0", outcome=effect)
            if plan.route != "probe":
                proposals.append((effect, candidate))
            decision = LearningDecision(
                tag,
                None,
                plan.tool["tool_name"],
                plan.teacher["teacher_kind"] if plan.teacher else None,
                plan.hypothesis,
                plan.observations,
                plan.budget["cap"],
            )
            evaluation = SkillEvaluation(
                teacher_sr,
                stats["safe_sr"],
                0.0,
                0.0,
                sum(r["peak_n"] for r in result) / n,
                stats["steps"] / n,
                False,
                n,
            )
            self.history = self.history.append(
                decision,
                evaluation,
                verdict,
                stats["steps"] + (metrics(demo)["steps"] if plan.teacher else 0),
            )
        if not proposals:
            return None
        effect, candidate = max(
            proposals,
            key=lambda pair: (
                pair[0]["safe_sr"],
                -pair[0]["overloads"],
                -abs(pair[0]["residual"]),
                -pair[0]["steps"],
            ),
        )
        for other, p in proposals:
            if p is not candidate:
                append(
                    self.path / "rejections.jsonl",
                    dict(tag=p["tag"], reason="lower support rank", effect=other),
                )
        self.log("P0", selected=candidate["tag"], support=effect)
        return candidate

    def diagnostic(self, train):
        """Separate tool sanity check, never eligible for proposal or ranking."""
        if (
            self.ledger.left["calls"] < 3
            or self.ledger.left["teacher"] < 3200
            or self.ledger.left["steps"] < 19200
        ):
            self.log("diagnostic", reason="insufficient remaining support")
            return
        demo, traces = self.batch("train", "diagnostic-teacher", train[6:], teacher=True)

        def train_bc():
            samples = trainer.samples(traces, source="train")
            check, p, w = trainer.fit(samples, metrics(demo)["safe_sr"], self.baseline_sr)
            save(
                self.path / "bc-diagnostic.json",
                dict(
                    check=check.to_dict(),
                    program=p,
                    weights=w,
                    samples=samples,
                    source="existing",
                    eligible=False,
                ),
            )
            return (lambda: Controller(p, w)) if check.realizable else None

        self.batch("train", "diagnostic-bc", train[:2], prepare=train_bc)

    def pilot(self):
        if self.stage["stage"] != "ready" or self.ledger.state["run"] or (self.path / "seal.json").exists():
            raise PermissionError("pilot already attempted or sealed")
        self.mark(
            "running",
            producer_pid=os.getpid(),
            producer_start=Path("/proc/self/stat").read_text().split()[21],
        )
        train = self.cases("train")
        self.log(
            "host",
            capability_gap="no registered orientation postcondition; adapt active v1.0 push",
            baselines=BASELINES,
        )
        old, public = self.baselines("train", train)
        self.baseline_sr = max(metrics(x)["safe_sr"] for x in old.values())
        teacher, _ = self.batch("train", "reference", train, teacher=True)
        teacher_sr = metrics(teacher)["safe_sr"]
        self.log("host", reference="existing privileged controller, feasibility only", safe_sr=teacher_sr)
        if teacher_sr < 0.8 or self.baseline_sr >= 0.8:
            return self.reject("insufficient feasibility" if teacher_sr < 0.8 else "already covered")
        summary = dict(
            **acquire.diagnose(public["generic"]),
            baseline=self.baseline_sr,
            overloads=metrics(old["generic"])["overloads"],
        )
        selected = self.learn(summary, train, teacher_sr)
        if not selected:
            return self.reject("all candidates refused")
        if not selected["weights"]:
            self.diagnostic(train)
        version = self.store.propose(
            dict(
                goal=GOAL,
                source="autonomous",
                kind="new_skill",
                trigger="public displacement deficit after push",
                method=selected["method"],
                teacher_steps=selected["teacher_steps"],
                program=selected["program"],
            ),
            selected["weights"],
        )
        self.store.validate(version)
        self.mark("running", pending_candidate=version)
        make = lambda: Controller(selected["program"], selected["weights"])
        dev, _ = self.batch("dev", "selected", self.cases("dev"), make)
        stats = metrics(dev)
        if stats["safe_sr"] < 0.8 or stats["overloads"]:
            return self.reject("development screen failed", version, stats)
        lock = dict(
            version=version,
            candidate=digest(selected),
            methods=BASELINES,
            manifest=self.stage["manifest"],
            history=digest(self.history.to_dict()),
            support_log=sha(self.path / "decisions.jsonl"),
            producer=os.getpid(),
        )
        with (self.path / "release.lock").open("x") as f:
            f.write(digest(lock))
        save(self.path / "release.json", lock)
        core = self.cases("regression")
        before, _ = self.batch("regression", "K0", core)
        after, _ = self.batch("regression", "K1", core, preview=version)
        cases = self.cases("publish")
        groups, _ = self.baselines("publish", cases)
        groups["candidate"], _ = self.batch("publish", "candidate", cases, make)
        evidence = gate(groups, before, after, cases)
        evidence.update(release=digest(lock), episode_log_sha256=sha(self.path / "episodes.jsonl"))
        self.stage["gate"] = evidence
        if not evidence["passed"]:
            return self.reject("publication gate failed", version, evidence)
        # All independent evidence must replay before the atomic switch.
        current = read(self.path / "manifest.json")
        verify_t0_integrity(ROOT, current["t0"])
        if trusted() != current["host"] or digest(lock) != (self.path / "release.lock").read_text():
            raise PermissionError("evaluation freeze changed")
        recount(self.path)
        self.store.publish(version, evidence)
        self.store.remember(
            "failure", GOAL, f"90-120 deg linear push support SafeSR {metrics(old['generic'])['safe_sr']:.3f}"
        )
        self.mark("published")
        self.lineage()
        return self.stage

    def cold(self):
        if self.stage["stage"] == "rejected":
            return dict(stage="rejected", reason="no published artifact for reuse")
        if self.stage["stage"] != "published" or (self.path / "seal.json").exists():
            raise PermissionError("requires a fresh, published snapshot")
        if (
            self.stage["producer_pid"] == os.getpid()
            and self.stage["producer_start"] == Path("/proc/self/stat").read_text().split()[21]
        ):
            raise PermissionError("restart after pilot")
        recount(self.path)
        self.mark("cold-running")
        cases = self.cases("cold")
        with tempfile.TemporaryDirectory() as tmp:
            deployed = self.store.export_published(Path(tmp))
            for p in deployed.path.iterdir():
                p.chmod(0o444)
            self.batch("cold", "new", cases, lambda: Cold(deployed, GOAL))

            def masked():
                fallback = SeedPush()

                def act(obs):
                    if not hasattr(act, "retrieval"):
                        v, ranking = deployed.retrieve(GOAL, obs, blocked=(GOAL,))
                        if v is not None:
                            raise PermissionError("blocked effect survived")
                        act.retrieval = dict(ranking=ranking, fallback="seed push")
                    return fallback(obs)

                return act

            self.batch("cold", "masked", cases, masked)
        self.baselines("cold", cases)
        v = self.store.snapshot()["published"][GOAL]
        spec, weights = self.store.load(v)
        if weights:

            def ablation(mean):
                policy = (
                    Controller({"states": spec["program"]["states"]}) if spec["program"]["states"] else None
                )

                def step(obs):
                    base = policy(obs) if policy else [0.0] * 3
                    return bounded(np.asarray(base) + (weights["label_mean"] if mean else 0.0))

                return step

            for arm in ["without-model", "label-mean", "code-only"]:
                self.batch("cold", arm, cases, lambda: ablation(arm == "label-mean"))
        self.store.restore(self.stage["snapshot"])
        self.mark("cold-complete")
        return self.stage
