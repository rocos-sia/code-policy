"""Run from the project root. Only the exclusive sealed entry point creates test cases."""

import json
import shutil
import subprocess
import sys
from .baseline import SOURCE, LOG, LIB, read, sha, write, inventory, now
from .protocol import register, verify_plan, unseal, SEALED, CHAINS
from .pilot import stage1, arms
from .replication import confirm
from .evolve import lineage, regress, learn_spec
from .fixture import reference_check
from .branch import demonstrate
from .host import batch
from .results import finalize


def library(path):
    base = LIB / path.name
    return {str(f.relative_to(base)): sha(f) for f in base.rglob("*") if f.is_file()}


def protected(path):
    if inventory() != read(path / "baseline_snapshot.json")["files"]:
        raise ValueError("protected inputs changed")


def freeze(path):
    verify_plan(path)
    protected(path)
    if not read(path / "confirmation.json")["expand"]:
        raise ValueError("pilot gate")
    parent = read(path / "parent.json")
    chains = read(path / "stage2_lineage.json")
    specs = {k: arms()[k] for k in ("original", "new", "hand")}
    specs["best"] = read(path / "pilot_gate.json")["program"]
    specs["U0"] = learn_spec(parent["policy"])
    for k in CHAINS:
        base = LIB / path.name / k
        selected = read(base / "U1.json")
        if (
            selected != chains[k]["selected"]
            or sha(base / "experience.jsonl") != chains[k]["experience"]
        ):
            raise ValueError("chain mismatch")
        specs[k] = learn_spec(selected)
    shutil.copytree(LIB / path.name, path / "knowledge")
    src = path / "source"
    src.mkdir()
    for f in SOURCE.glob("*.py"):
        shutil.copyfile(f, src / f.name)
    shutil.copyfile(SOURCE / "recount.py", path / "recount.py")
    code = {p.name: sha(p) for p in src.glob("*.py")}
    if any(code[k] != h for k, h in parent["code"].items()):
        raise ValueError("change after parent freeze")
    prereqs = [
        "manifest.json",
        "parent.json",
        "stage2_lineage.json",
        "stage2_parent_child_diffs.json",
        "pilot_freeze.json",
        "pilot_gate.json",
        "supplement.json",
        "confirmation.json",
        "reference.json",
        "legacy_gate.json",
        "old_skill_regression.csv",
        "cold.json",
        "recount.py",
    ]
    pre = {f: sha(path / f) for f in prereqs}
    ledger = {
        f: dict(size=(path / f).stat().st_size, sha256=sha(path / f))
        for f in ("episodes.jsonl", "decisions.jsonl")
    }
    write(
        path / "freeze.json",
        dict(
            specs=specs,
            code=code,
            pre=pre,
            ledger=ledger,
            library=library(path),
            time=now(),
        ),
    )


def check_freeze(path):
    obj = read(path / "freeze.json")
    if obj["library"] != library(path) or any(
        sha(path / "knowledge" / f) != h for f, h in obj["library"].items()
    ):
        raise ValueError("writeback")
    for base, records in [
        (SOURCE, obj["code"]),
        (path / "source", obj["code"]),
        (path, obj["pre"]),
    ]:
        if any(sha(base / k) != v for k, v in records.items()):
            raise ValueError("freeze invalid")


def load_lines(path):
    with path.open() as f:
        return list(map(json.loads, f))


def seal(path, workers):
    if not (path / "freeze.json").exists():
        freeze(path)
    cases = unseal(path)
    specs = read(path / "freeze.json")["specs"]
    jobs = [("sealed", c, a, s) for c in cases for a, s in specs.items()]
    out = batch(path, jobs, workers)
    check_freeze(path)
    rows = load_lines(path / "episodes.jsonl")
    decisions = load_lines(path / "decisions.jsonl")
    finalize(path, out, rows, decisions)
    from .figures import plot
    plot(path)
    write(
        path / "receipt.json",
        dict(
            time=now(),
            library=library(path),
            cases=[c["case"] for c in cases],
            hashes={
                p.name: sha(p)
                for p in path.iterdir()
                if p.is_file() and not p.name.startswith("pytest-")
            },
        ),
    )
    protected(path)


def audit(path):
    protected(path)
    check_freeze(path)
    verify_plan(path)
    name = f"opened-{SEALED}.json"
    if not (read(LOG / name) == read(LIB / name) == read(path / name)):
        raise ValueError("lock mismatch")
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(path / "recount.py")], text=True
        )
    )


def run(path, stage, workers):
    if stage in ("all", "seal") and any(
        (root / f"opened-{SEALED}.json").exists() for root in (LOG, LIB, path)
    ):
        raise FileExistsError(
            "sealed split consumed; use audit, replay, or independent Dev only"
        )
    if stage in ("all", "dev"):
        register(path)
        stage1(path, workers)
        confirm(path, workers)
    if stage in ("all", "evolve"):
        lineage(path, workers)
        regress(path, workers)
        demonstrate(path)
        reference_check(path)
    if stage in ("all", "seal"):
        seal(path, workers)
        print(audit(path))
