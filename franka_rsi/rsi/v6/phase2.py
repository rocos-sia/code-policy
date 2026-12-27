"""Producer exits before clean deployment. Once scoring begins, all inputs are read-only."""

import subprocess
import sys

from . import comparison, continual, expansion, improve, legacy_compare
from .batches import Batches, pin
from .channels import Channels
from .design import design
from .evaluate import Experiment
from .protocol import LOG, ROOT, guarded, name, read, sha, save, digest
from .store import Store
from .runtime import Controller


def producer(path, library):
    with guarded(path, library):
        if (path / "seal.json").exists():
            raise PermissionError("sealed")
        exp = Experiment(path, Store(ROOT, library, Channels.standard()))
        b = Batches(exp)
        stage = exp.stage["stage"]
        if stage == "cold-complete":
            record = improve.develop(b)
        elif stage in ("meta-locked", "b-screening"):
            record = read(path / "meta-lock.json")
        else:
            raise PermissionError("not an acquisition checkpoint")
        sets = design(exp, record)
        continual.acquire(b, sets, improve.verify(record))


def composition(b, sets):
    from . import coupled_env

    lib = b.exp.store
    cases = sets["coupled"]
    pin(
        b.root / "composition.lock",
        dict(
            snapshot=lib.snapshot(),
            cases=digest(cases),
            retrieval=sha(ROOT / "franka_rsi/rsi/v6/store.py"),
        ),
    )
    b.batch("coupled", "default", cases, lambda c: coupled_env.run(c["layout"], lib))
    actor = lib
    if continual.slide.GOAL not in lib.snapshot()["published"]:
        # Quarantined code may only be evaluated by a distinct diagnostic fixture.
        class Diagnostic:
            def retrieve(self, goal, obs):
                if goal == continual.slide.GOAL:
                    return "diagnostic", [dict(reason="unpublished frozen student")]
                return lib.retrieve(goal, obs)

            def execute(self, key):
                if key == "diagnostic":
                    return Controller(**read(b.root / "b-student.json")["student"])
                return lib.execute(key)

        actor = Diagnostic()
        b.batch(
            "coupled",
            "diagnostic",
            cases,
            lambda c: coupled_env.run(c["layout"], actor),
        )
    b.batch(
        "coupled",
        "blocked",
        cases,
        lambda c: coupled_env.run(c["layout"], actor, blocked_test=True),
    )


def resume(path, library):
    with guarded(path, library):
        stage = read(path / "stage.json")["stage"]
        if (path / "seal.json").exists():
            raise PermissionError("sealed")
        if stage == "pilot-complete":
            Experiment(path, Store(ROOT, library, Channels.standard(), readonly=True))
            return dict(stage=stage, replayed=0)
    if stage in ("cold-complete", "meta-locked", "b-screening"):
        subprocess.run(
            [sys.executable, "-B", "-m", __name__, path.name, library], check=True
        )
    with guarded(path, library):
        exp = Experiment(path, Store(ROOT, library, Channels.standard(), readonly=True))
        if exp.stage["stage"] not in ("b-complete", "scoring"):
            raise PermissionError("requires completed A cold-check and B producer")
        b = Batches(exp)
        record = read(path / "meta-lock.json")
        sets = design(exp, record)
        if exp.stage["stage"] != "scoring":
            continual.cold(b, sets)
            composition(b, sets)
            expansion.run(b, sets)
            comparison.adapt(b, sets, record)
            legacy_compare.run(exp)
            exp.mark("scoring", students=sha(path / "students.lock"))
        if sha(path / "students.lock") != exp.stage["students"]:
            raise PermissionError("student seal")
        comparison.score(b, sets, record)
        exp.store.restore(exp.stage["snapshot"])
        cost = {}
        for rr in b.by_batch.values():
            if unit := rr[0]["unit"]:
                c = cost.setdefault(
                    unit, dict(calls=0, steps=0, teacher=0, wall_seconds=0.0, samples=0)
                )
                c["calls"] += 1
                c["wall_seconds"] += rr[0]["wall_seconds"]
                for r in rr:
                    c["steps"] += r["steps"]
                    c["teacher"] += r["teacher_steps"]
                    c["samples"] += (r["steps"] + 9) // 10
        save(path / "accounts.json", cost)
        exp.mark(
            "pilot-complete",
            episodes=sha(path / "episodes.jsonl"),
            accounts=sha(path / "accounts.json"),
            archive={
                p.name: sha(p)
                for p in path.iterdir()
                if p.suffix in (".json", ".jsonl", ".lock")
                and p.name not in {"stage.json", "audit.json", "study-plan.json"}
            },
        )
        return dict(
            stage="pilot-complete",
            b=exp.stage["b_gate"]["passed"],
            remaining=exp.ledger.left,
        )


if __name__ == "__main__":
    producer(LOG / name(sys.argv[1]), name(sys.argv[2]))
