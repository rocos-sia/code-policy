"""Long-lived snapshots, device-limited transfer and independent release of contact programs."""

import os
from pathlib import Path
import tempfile
import numpy as np

from . import learner, lever_env, slider_env as slide
from .baselines import GOAL, planar_push, SeedPush, Pursuit
from .batches import Trial, pin
from .cold import Cold
from .evaluate import gate, metrics
from .protocol import ROOT, LIMITS, append, digest, read, save, sha
from .retention import retrieve_core, run_core, core_cases
from .runtime import Controller
from .store import Store

SCOPE = dict(device="bench-shared", calibration="marker-v1")
CONTROL = dict(device="bench-neutral", calibration="marker-v1")
BASE = dict(
    old=SeedPush,
    generic=lambda: Controller(planar_push()),
    pursuit=Pursuit,
    gentle=lambda: Pursuit(0.003),
)


def snapshot(exp, name):
    lib = exp.store
    saved = Store(ROOT, lib.path.name + "-" + name, lib.channels)
    src = lib._index()
    if name == "K0":
        saved.restore(read(exp.path / "manifest.json")["k0"]["sha256"])
    else:
        with saved._transaction() as index:
            if index["records"] or index["memory"]:
                if digest(index) != digest(src):
                    raise PermissionError("snapshot already bound")
            else:
                for key in src["records"]:
                    spec = lib._read(key + ".json", key)
                    saved._write(key + ".json", spec)
                    if spec["weights_sha256"]:
                        w = spec["weights_sha256"]
                        saved._write(
                            w + ".weights.json", lib._read(w + ".weights.json", w)
                        )
                index.update(src)
        saved.restore(lib.snapshot()["sha256"])
    s = saved.snapshot()
    lineage = read(exp.path / "skill_lineage.json")
    lineage[name] = s | dict(branch=saved.path.name)
    save(exp.path / "skill_lineage.json", lineage)
    return Store(ROOT, saved.path.name, lib.channels, readonly=True)


def calibration(b, cases):
    # A repeatable standoff mark with a known vertical offset is a registration
    # fixture. Use the first A layout to fit; the second tests the correction.
    rows = b.physical(
        "calibration-train",
        "stationary",
        cases,
        lever_env.run,
        lambda: lambda obs: [0.0, 0.0, 0.0],
        unit="registration",
    )

    def measure(row):
        trace = read(b.root / row["trace"])
        return np.mean(
            [np.subtract(e["obs"]["tip"], e["obs"]["tcp"])[:2] for e in trace[:30]],
            axis=0,
        )

    fit, check = map(measure, rows)
    value = dict(dx=float(fit[0]), dy=float(fit[1]))
    if np.linalg.norm(fit - check) < 0.002 and np.linalg.norm(
        check - fit
    ) < np.linalg.norm(check):
        if not b.exp.store.recall("body", SCOPE):
            b.exp.store.remember("body", SCOPE, value)
            b.exp.mark("meta-locked")
    pin(
        b.root / "registration.json",
        dict(
            scope=SCOPE,
            fit=value,
            check=check.tolist(),
            residual=float(np.linalg.norm(fit - check)),
        ),
    )


def correction(lib, device, mask):
    memory = lib.recall("body", device) if not mask else []
    if not memory:
        return lambda factory: factory
    bias = [memory[-1]["dx"], memory[-1]["dy"], 0.0]

    def wrap(factory):
        def make():
            actor = factory()

            def act(obs):
                return actor(
                    obs
                    | {k: np.subtract(obs[k], bias).tolist() for k in ("tip", "pivot")}
                )

            return act

        return make

    return wrap


def transfer(b, sets, rule, k0, k1):
    records = []
    for device in (SCOPE, CONTROL):

        def cases(tag):
            return [
                c | {"layout": c["layout"] | dict(marker_bias=[0.0, 0.0, 0.0])}
                if device == CONTROL
                else c
                for c in sets[tag]
            ]

        for arm, lib in (("K0", k0), ("K1", k1), ("no-skill", k1), ("no-body", k1)):
            name = device["device"] + "-" + arm
            wrap = correction(lib, device, arm == "no-body")
            action = (
                lib.snapshot()["published"].get(GOAL) if arm != "no-skill" else None
            )
            # Test direct cross-geometry execution separately from exact-goal retrieval.
            make = (lambda: lib.execute(action)) if action else SeedPush
            first = b.physical(
                name,
                "zero",
                cases("transferTest"),
                slide.run,
                wrap(make),
                student=action,
            )
            trial = Trial(
                b, name, cases("transfer"), cases("transferValid"), slide.run, wrap
            )
            fit = learner.learn(rule, trial)
            student = fit["student"]
            adapted = b.physical(
                name,
                "adapted",
                cases("transferTest"),
                slide.run,
                wrap(lambda: Controller(**student)),
                student=student,
            )
            met = (
                metrics(adapted)["safe_sr"] >= 0.8
                and not metrics(adapted)["overloads"]
                and fit["met"]
            )
            item = dict(
                device=device,
                arm=arm,
                body_applied=bool(lib.recall("body", device)) and arm != "no-body",
                action=action,
                zero=metrics(first),
                initial=fit["initial"],
                adapted=metrics(adapted),
                costs=b.costs[name],
                met=met,
                charged=b.costs[name]["steps"]
                if met
                else LIMITS["acquire_steps_per_task"],
            )
            pin(b.root / (name + ".json"), dict(result=item, fit=fit))
            records.append(item)
    pin(b.root / "transfer.json", records)


def default_actor(lib, goal, mask=(), preview=None):
    def make():
        actor = None

        def act(obs):
            nonlocal actor
            if actor is None:
                key, ranking = lib.retrieve(goal, obs, blocked=mask, preview=preview)
                act.retrieval = dict(selected=key, ranking=ranking)
                if not key:
                    raise PermissionError("missing deployed effect")
                actor = lib.execute(key)
            return actor(obs)

        return act

    return make


def retention(b, sets, lib, key, preview=None):
    def retrieve(goal):
        version, ranking = lib.retrieve(goal, {}, preview=preview)
        choice = retrieve_core(goal)
        if version:
            choice["selected"] = version
        choice["ranking"] += ranking
        return choice

    core = b.batch(
        "retain-old", key, core_cases(), lambda case: run_core(case, retrieve)
    )
    other = []
    for family, effect, run in (
        ("A", GOAL, lever_env.run),
        ("B", slide.GOAL, slide.run),
    ):
        if preview and family == "B":
            continue
        cases = sets["retain" + family]
        if effect in lib.snapshot()["published"]:
            result = b.physical(
                "retain-" + family,
                key,
                cases,
                run,
                default_actor(lib, effect, preview=preview),
            )
        else:

            def reject(case):
                v, rank = lib.retrieve(effect, {})
                if v:
                    raise PermissionError("unexpected default")
                return dict(
                    reason="capability_gap",
                    steps=0,
                    teacher_steps=0,
                    peak_n=None,
                    safe_success=False,
                    retrieval=dict(selected=v, ranking=rank),
                )

            result = b.batch("retain-" + family, key, cases, reject)
        other.append(result)
    return core, other[0]


def locked_gate(groups, pre, post, cases, screen, reference):
    evidence = gate(groups, pre[0], post[0], cases)
    if "n" not in evidence:
        return evidence
    before, after = ({r["case"]: r for r in v[1]} for v in (pre, post))
    if not before or before.keys() != after.keys():
        raise ValueError("unpaired retention")
    lost = [
        k for k in before if before[k]["safe_success"] and not after[k]["safe_success"]
    ]
    added = [k for k in before if after[k]["overload"] and not before[k]["overload"]]
    evidence["lost_core"] += len(lost)
    evidence["new_core_overloads"] += len(added)
    evidence["losses"] += lost
    evidence["added"] += added
    direct = metrics(groups["directA"])
    evidence.update(transfer=direct, screen=screen, feasibility=reference)
    evidence["gain_pp"] = min(
        evidence["gain_pp"], 100 * (evidence["safe_sr"] - direct["safe_sr"])
    )
    evidence["passed"] = bool(
        evidence["passed"]
        and not lost
        and not added
        and screen["safe_sr"] >= 0.8
        and not screen["overloads"]
        and reference["safe_sr"] >= 0.8
        and direct["safe_sr"] < 0.8
        and evidence["gain_pp"] >= 20 - 1e-10
    )
    return evidence


def acquire(b, sets, methods):
    exp = b.exp
    rule = methods.get("P1", methods["P0"])
    if (
        "K1" not in read(b.root / "skill_lineage.json")
        or "branch" not in read(b.root / "skill_lineage.json")["K1"]
    ):
        calibration(b, sets["calibration"])
        snapshot(exp, "K0")
        snapshot(exp, "K1")
    ks = read(b.root / "skill_lineage.json")
    k0, k1 = (
        Store(ROOT, ks[t]["branch"], exp.store.channels, readonly=True)
        for t in ("K0", "K1")
    )
    retention(b, sets, k0, "K0")
    pre = retention(b, sets, k1, "K1")
    action = k1.snapshot()["published"][GOAL]
    baselines = BASE | dict(directA=lambda: k1.execute(action))
    feasibility = {
        arm: metrics(b.physical("b-feasible", arm, sets["feasible"], slide.run, make))
        for arm, make in baselines.items()
    }
    reference = metrics(
        b.physical(
            "b-reference-train",
            "teacher",
            sets["feasible"],
            slide.run,
            None,
            unit="b-feasibility",
            labels=True,
        )
    )
    pin(b.root / "b-feasibility.json", dict(reference=reference, controls=feasibility))
    if reference["safe_sr"] < 0.8:
        raise RuntimeError("reference infeasible")
    trial = Trial(b, "b-acquire", sets["support"], sets["validate"], slide.run)
    fit = learner.learn(rule, trial)
    student = fit["student"]
    pin(b.root / "b-student.json", fit)

    def make():
        return Controller(**student)

    version = exp.store.propose(
        dict(
            goal=slide.GOAL,
            source="autonomous",
            kind="new_skill",
            trigger="measured terminal displacement after contact",
            method=fit["selected"].get("route", "unchanged"),
            teacher_steps=b.costs["b-acquire"]["teacher"] if student["weights"] else 0,
            program=student["program"],
        ),
        student["weights"],
    )
    if version == action:
        raise PermissionError("duplicate cannot be released")
    exp.store.validate(version)
    exp.mark("b-screening", pending_b=version)
    screen = metrics(
        b.physical(
            "b-screen",
            "selected",
            sets["screen"],
            slide.run,
            make,
            unit="b-acquire",
            student=student,
        )
    )
    pin(
        b.root / "b-release.lock",
        dict(
            student=digest(student),
            version=version,
            k1=k1.snapshot()["sha256"],
            arms=list(baselines),
            release=digest(sets["release"]),
            screen=screen,
        ),
    )
    post = retention(b, sets, exp.store, "preview", preview=version)
    groups = {
        arm: b.physical(
            "b-release",
            arm,
            sets["release"],
            slide.run,
            actor,
            student=student if arm == "candidate" else None,
        )
        for arm, actor in (baselines | {"candidate": make}).items()
    }
    evidence = locked_gate(groups, pre, post, sets["release"], screen, reference)
    if max(m["safe_sr"] for m in feasibility.values()) >= 0.8 or not fit[
        "selected"
    ].get("route"):
        evidence.update(
            passed=False, reason="covered by available methods or no new program"
        )
    evidence["lock"] = sha(b.root / "b-release.lock")
    pin(b.root / "b-gate.json", evidence)
    if evidence["passed"]:
        exp.store.publish(version, evidence)
    else:
        exp.store.quarantine(version, "release criteria not met", evidence)
        append(
            b.root / "rejections.jsonl",
            dict(reason="B release gate", version=version, evidence=evidence),
        )
    exp.store.remember(
        "failure", slide.GOAL, "initial SafeSR %.3f" % fit["initial"]["safe_sr"]
    )
    exp.mark(
        "b-decided",
        b_gate=evidence,
        b_producer=os.getpid(),
        b_start=Path("/proc/self/stat").read_text().split()[21],
    )
    k2 = snapshot(exp, "K2")
    retention(b, sets, k2, "K2")
    transfer(b, sets, rule, k0, k1)
    exp.mark("b-complete")


def cold(b, sets):
    exp = b.exp
    if (
        exp.stage["b_producer"] == os.getpid()
        and exp.stage["b_start"] == Path("/proc/self/stat").read_text().split()[21]
    ):
        raise PermissionError("B requires producer exit")
    cases = sets["restart"]
    with tempfile.TemporaryDirectory() as tmp:
        lib = exp.store.export_published(Path(tmp))
        for file in lib.path.iterdir():
            file.chmod(0o444)
        if slide.GOAL in lib.snapshot()["published"]:
            b.physical("b-cold", "new", cases, slide.run, lambda: Cold(lib, slide.GOAL))
        else:
            # Ask a real isolated reader even when the gate refused publication.
            def refusal(c):
                from .cold import MissingSkill

                try:
                    with Cold(lib, slide.GOAL) as client:
                        slide.run(c["layout"], client)
                except MissingSkill as exc:
                    return dict(
                        steps=0,
                        teacher_steps=0,
                        safe_success=False,
                        reason="capability_gap",
                        peak_n=None,
                        retrieval=exc.details,
                    )
                raise PermissionError("unpublished version loaded")

            b.batch("b-cold", "new", cases, refusal)

        def masked():
            base = SeedPush()

            def act(obs):
                if not hasattr(act, "retrieval"):
                    key, rank = lib.retrieve(slide.GOAL, obs, blocked=[slide.GOAL])
                    if key:
                        raise PermissionError("masked version returned")
                    act.retrieval = dict(
                        selected=None, ranking=rank, fallback="seed push"
                    )
                return base(obs)

            return act

        b.physical("b-cold", "masked", cases, slide.run, masked)
        for arm, make in BASE.items():
            b.physical("b-cold", arm, cases, slide.run, make)
    exp.store.restore(exp.stage["snapshot"])
