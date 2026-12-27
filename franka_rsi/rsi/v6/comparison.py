"""Independent adaptation from one immutable empty task state. No score feedback."""

from . import learner, slider_env, lever_env, improve, paired
from .batches import Trial, pin
from .protocol import LIMITS, digest, read, sha
from .baselines import planar_push
from .runtime import Controller


def adapt(b, sets, record):
    methods = improve.verify(record)
    root = b.root
    k0 = read(root / "skill_lineage.json")["K0"]
    if k0["published"] or k0["history"]:
        raise PermissionError("answers in common start")
    initial = dict(program=planar_push(), weights=None)
    common = dict(
        k_start=k0,
        student=initial,
        body={},
        task_memory=[],
        tools=record["source"],
        caps=LIMITS,
    )
    pin(root / "common-start.json", common)
    all_fits = {}
    for i in range(10):
        for arm in sorted(methods):
            unit = f"adapt{i}-{arm}"
            # No store, state, student, or trajectory from another arm is passed into learn.
            trial = Trial(b, unit, sets[f"fit{i}"], sets[f"check{i}"], slider_env.run)
            fit = learner.learn(
                methods[arm], trial, record["history"] if arm == "history" else ()
            )
            costs = b.costs[unit]
            fit.update(
                costs=costs,
                start=digest(common),
                improver=record["methods"][arm],
                history_access=arm == "history",
                student_sha=digest(fit["student"]),
                charged=costs["steps"]
                if fit["met"]
                else LIMITS["acquire_steps_per_task"],
            )
            pin(root / (unit + ".json"), fit)
            all_fits[unit] = sha(root / (unit + ".json"))
    # Attempt the next update on fresh A-only learning traces, never B.
    if "P1" in methods:
        tr = Trial(b, "next", sets["nextTrain"], sets["nextVal"], lever_env.run)
        fit = learner.learn(methods["P1"], tr)
        rec = dict(state=fit["state"], history=fit["history"], split="train")
        proposals, stats, _ = improve.update(
            methods["P1"], [improve.training(), rec], {}
        )
        pin(
            root / "next-update.json",
            dict(
                trajectory=fit,
                candidates=proposals,
                estimates=stats,
                parent=record["methods"]["P1"],
                promotions=0,
                reason="no fresh paired evidence for a distinct rule"
                if not proposals
                else "no second independent gate",
            ),
        )
    pin(
        root / "students.lock",
        dict(
            initial=initial,
            methods=record["methods"],
            objects=all_fits,
            design=sha(root / "phase2-design.json"),
            start=sha(root / "common-start.json"),
        ),
    )


def score(b, sets, record):
    root = b.root
    lock = read(root / "students.lock")
    if lock["methods"] != record["methods"] or lock["design"] != sha(
        root / "phase2-design.json"
    ):
        raise PermissionError("changed comparison")
    records = []
    for i in range(10):
        cases = sets[f"score{i}"]
        for arm in sorted(lock["methods"]):
            unit = f"adapt{i}-{arm}"
            path = root / (unit + ".json")
            if sha(path) != lock["objects"][unit]:
                raise PermissionError("changed student")
            fit = read(path)
            pair = []
            for tag, student in (
                ("initial", lock["initial"]),
                ("final", fit["student"]),
            ):
                pair.append(
                    b.physical(
                        "score" + str(i),
                        arm + "-" + tag,
                        cases,
                        slider_env.run,
                        lambda: Controller(**student),
                        student=student,
                        final=True,
                    )
                )
            for case, a, z in zip(cases, *pair, strict=True):
                records.append(
                    dict(
                        seed=0,
                        config=case["config_seed"],
                        layout=case["layout_seed"],
                        arm=arm,
                        family="B",
                        initial=a["safe_success"],
                        final=z["safe_success"],
                        overload=z["overload"],
                    )
                )
    pin(root / "paired.json", paired.analyze(records))
