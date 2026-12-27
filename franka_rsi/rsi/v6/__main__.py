"""Local simulation only. Development seals cannot open the formal endpoint."""

import argparse
import json
from pathlib import Path
import tempfile

from .baselines import GOAL, planar_push
from .channels import Channels
from .cold import Cold
from .evaluate import Experiment
from .protocol import (
    LIMITS,
    LOG,
    ROOT,
    digest,
    encode,
    guarded,
    initialize,
    name,
    read,
    save,
)
from .report import report
from .runtime import Controller
from .store import Store


def study():
    arms = ["P0", "P1", "strong rules", "P0 with history"]
    tasks = 3 * len(arms) * 10
    acquire = tasks * LIMITS["acquire_steps_per_task"]
    score = tasks * 3 * 2 * 1600
    return dict(
        scope="one held-out family, no access to final data",
        seeds=3,
        arms=arms,
        configs=10,
        layouts=3,
        bootstrap=10000,
        acquisition_cap=acquire,
        paired_score_cap=score,
        required_steps_at_full_allocation=acquire + score,
        available=LIMITS["run_physics_steps"],
        fits=acquire + score <= LIMITS["run_physics_steps"],
        teacher_subset=tasks * LIMITS["teacher_steps_per_task"],
        max_tool_calls=tasks * LIMITS["tool_calls_per_task"],
        two_families=2 * (acquire + score),
        excluded="add separate meta-training, legacy regression and audit costs",
    )


def fixture_contract(exp):
    if (
        exp.stage["stage"] not in ("ready", "cold-complete", "rejected")
        or exp.ledger.state["pending"]
    ):
        raise PermissionError("unfinished pilot")
    contract = dict(
        scope="one-shot development fixture only",
        manifest=exp.stage["manifest"],
        snapshot=exp.stage["snapshot"],
        budget=digest(exp.ledger.state),
        split=digest(exp.cases("fixture")),
        baselines=["generic"],
        methods=["new"] if exp.store.snapshot()["published"] else [],
        primary="SafeSR",
        force_limit_n=15,
    )
    return contract


def seal(exp):
    contract = fixture_contract(exp)
    with (exp.path / "seal.json").open("x") as f:
        f.write(encode(contract))
    return contract


def evaluate_once(exp):
    contract = read(exp.path / "seal.json")
    if (
        contract != fixture_contract(exp)
        or not exp.store.readonly
        or contract["manifest"] != exp.stage["manifest"]
        or contract["snapshot"] != exp.stage["snapshot"]
        or contract["budget"] != digest(exp.ledger.state)
        or contract["split"] != digest(exp.cases("fixture"))
    ):
        raise PermissionError("seal or budget mismatch")
    with (exp.path / "opened.lock").open("x") as f:
        f.write(digest(contract))
    cases = exp.cases("fixture")
    exp.batch("fixture", "generic", cases, lambda: Controller(planar_push()))
    if contract["methods"]:
        with tempfile.TemporaryDirectory() as tmp:
            deployed = exp.store.export_published(Path(tmp))
            exp.batch("fixture", "new", cases, lambda: Cold(deployed, GOAL))
    exp.store.restore(contract["snapshot"])
    return report(exp.path)["groups"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in (
        "doctor",
        "pilot",
        "cold-check",
        "audit",
        "resume",
        "plan-study",
        "seal",
        "evaluate-once",
    ):
        sub = commands.add_parser(command)
        sub.add_argument("--run", required=command != "plan-study", type=name)
        sub.add_argument("--library", required=command != "plan-study", type=name)
        if command in ("pilot", "resume"):
            sub.add_argument(
                "--until",
                choices=["pilot-complete" if command == "resume" else "publish-a"],
                default="pilot-complete" if command == "resume" else "publish-a",
            )
        if command in ("seal", "evaluate-once", "cold-check"):
            sub.add_argument("--split", choices=["dev"], default="dev")
    args = parser.parse_args(argv)
    if args.command == "plan-study" and not args.run:
        return study()
    path = LOG / args.run
    if path.resolve() != path or path.is_symlink():
        raise PermissionError("linked run directory")
    if args.command == "doctor":
        result = initialize(path, args.library)
        report(path)
        return result
    if args.command == "resume":
        from .phase2 import resume

        result = resume(path, args.library)
        with guarded(path, args.library):
            report(path)
        return result
    with guarded(path, args.library) as manifest:
        if args.command == "plan-study":
            plan = study()
            save(path / "study-plan.json", plan)
            return plan
        store = Store(
            ROOT, args.library, Channels.standard(), readonly=args.command != "pilot"
        )
        exp = Experiment(path, store)
        if args.command == "seal":
            return seal(exp)
        if args.command == "evaluate-once":
            return evaluate_once(exp)
        if args.command == "audit":
            audit = report(path)
            return dict(
                host=manifest["host_sha256"],
                stage=audit["stage"],
                totals=audit["totals"],
                paired=audit["paired"],
                remaining=audit["remaining"],
            )
        try:
            return exp.pilot() if args.command == "pilot" else exp.cold()
        finally:
            report(path)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False, indent=2))
    except (OSError, ValueError, NotImplementedError) as exc:
        raise SystemExit(f"V6 refused: {exc}") from exc
