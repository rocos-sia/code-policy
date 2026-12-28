"""Content-pinned knowledge. Deploy a fresh policy and run one old physical case."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from ..v7_1.baseline import read, sha, write, digest
from .protocol import LIB, old_cases, CHAINS


def hashes(root):
    return {
        str(f.relative_to(root)): sha(f) for f in sorted(root.rglob("*")) if f.is_file()
    }


def load(path, arm):
    if arm not in ["U0", *CHAINS]:
        raise ValueError("unpublished policy")
    freeze = read(path / "freeze.json")
    root = LIB / path.name
    if (
        hashes(root) != freeze["library"]
        or hashes(path / "knowledge") != freeze["library"]
    ):
        raise ValueError("changed deployment library")
    policy = read(root / ("U0.json" if arm == "U0" else f"{arm}/U1.json"))
    if policy != freeze["arms"][arm]["policy"]:
        raise ValueError("unmatched published program")
    return policy


def cold(path, arm):
    """Reinstantiate a deployed policy in a new process on a nonsealed case."""
    from .host import job

    policy = load(path, arm)
    case = next(old_cases())
    with tempfile.TemporaryDirectory(dir=path) as root:
        (Path(root) / "traces").mkdir()
        rows, d = job((Path(root), "old", case, arm, dict(mode="learn", policy=policy)))
    with (path / "decisions.jsonl").open() as f:
        ref = next(
            r
            for r in map(json.loads, f)
            if r["split"] == "old" and r["arm"] == arm and r["case"] == case["case"]
        )
    if any(d[k] != ref[k] for k in ("final", "metrics", "decision", "episode_ids")):
        raise ValueError("cold decision drift")
    return dict(
        pid=os.getpid(),
        arm=arm,
        policy=digest(policy),
        metrics=d["metrics"],
        signatures=[[r["reason"], r["steps"], r["peak_n"], r["error_m"]] for r in rows],
    )


def demonstrate(path):
    history = []
    for i, arm in enumerate(["U0", *CHAINS, "U0"]):
        # Append-only journal. Resolve the latest published head through a new process.
        write(path / f"head-{i}.json", dict(arm=arm, pin=digest(load(path, arm))))
        head = read(path / f"head-{i}.json")
        record = json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-m",
                    "franka_rsi.rsi.v7_2",
                    "cold-check",
                    "--run-id",
                    path.name,
                    "--arm",
                    head["arm"],
                ],
                text=True,
            )
        )
        if record["pid"] == os.getpid() or record["policy"] != head["pin"]:
            raise ValueError("cold read")
        history.append(record)
    if history[0]["signatures"] != history[-1]["signatures"]:
        raise ValueError("rollback mismatch")
    write(
        path / "cold.json",
        dict(
            history=history,
            rollback=True,
            extra_steps=sum(r["metrics"]["total"] for r in history),
        ),
    )
