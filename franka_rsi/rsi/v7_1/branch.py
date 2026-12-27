"""Append-only independent Dev branch. Readers receive detached immutable bytes."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from .baseline import LIB, read, digest, write, sha
from .protocol import development, scene
from .host import prior, observe, append, archive, engine
from .motion import Controller


@dataclass(frozen=True)
class Deployment:
    data: bytes

    @classmethod
    def load(cls, path, pin):
        data = path.read_bytes()
        if digest(json.loads(data)) != pin:
            raise ValueError("knowledge pin")
        return cls(data)

    def lookup(self, x):
        for e in json.loads(self.data):
            if e["tau"] == x["tau"] and abs(e["distance"] - x["distance"]) < 0.003:
                return e
        return None

    def publish(self, *args):
        raise PermissionError("read-only deployment")


def cold(path, pin, x):
    store = Deployment.load(LIB / path.name / "sandbox" / (pin + ".json"), pin)
    return dict(pid=os.getpid(), record=store.lookup(x), pin=pin)


def run_child(path, pin, x):
    raw = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "franka_rsi.rsi.v7_1",
            "cold-check",
            "--run-id",
            path.name,
            "--pin",
            pin,
            "--query",
            json.dumps(x),
        ],
        text=True,
    )
    return json.loads(raw)


def demonstrate(path):
    home = LIB / path.name / "sandbox"
    home.mkdir()
    with (path / "decisions.jsonl").open() as f:
        d = next(
            r
            for r in map(json.loads, f)
            if r["split"] == "dev/chain-1"
            and r["inputs"]["tau"]
            and r["metrics"]["passed"]
        )
    x = d["inputs"]
    # Separate layout on a new configuration, matched only by public calibration.
    c = next(
        c
        for c in development("dev", "chain-1")
        if prior(c["robot"])[0]["tau"] == x["tau"] and c["case"] != d["case"]
    )
    layout = scene(c, 0)
    query = dict(prior(c["robot"])[0], **observe(layout))
    row = dict(
        tau=x["tau"],
        distance=x["distance"],
        program=d["final"],
        evidence=d["episode_ids"],
        source=d["case"],
    )
    pins = [digest([]), digest([row])]
    for pin, records in zip(pins, [[], [row]]):
        write(home / (pin + ".json"), records)
    before = {p.name: sha(p) for p in home.glob("*.json")}
    readers = []
    for step, pin in enumerate([*pins, pins[0]]):
        write(home / f"{step}.head", dict(pin=pin))
        reader = run_child(path, read(home / f"{step}.head")["pin"], query)
        if reader["pid"] == os.getpid() or reader["record"] != (
            row if step == 1 else None
        ):
            raise ValueError("cold or rollback failed")
        readers.append(reader)
    if before != {p.name: sha(p) for p in home.glob("*.json")}:
        raise ValueError("deployment mutation")
    p = readers[1]["record"]["program"]
    ctrl = Controller(p)
    result = engine(c["kind"]).run(layout, ctrl)
    tags = dict(
        split="cold",
        kind=c["kind"],
        case=c["case"],
        seed=c["seed"],
        stratum=c["stratum"],
        arm="cold",
        role="reuse",
        index=0,
    )
    r = archive(path, tags, layout, p, result, ctrl)
    with (path / "episodes.jsonl").open("a") as f:
        append(f, r)
    write(
        path / "cold.json",
        dict(
            parent=os.getpid(),
            query=query,
            readers=readers,
            hashes=before,
            target=c["case"],
            executed=r["id"],
            outcome=r["reason"],
            rollback=pins[0],
        ),
    )
