"""Public-input policies, schema checks and immutable snapshots."""

from hashlib import sha256
import json
import os
import re

from .host import LIB, LOG, encode, sha
from .evolve import PARENT
from .composer import Composer


def run_path(run_id):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", run_id):
        raise ValueError("invalid run id")
    return LOG / run_id


def save(path, obj):
    with path.open("x") as f:
        f.write(encode(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o444)


def read(path):
    return json.loads(path.read_text())


def write_snapshots(root, k, policies):
    dest = LIB / root.name
    dest.mkdir(parents=True, exist_ok=False)
    for name, p in policies.items():
        save(
            dest / (name + ".json"),
            dict(
                schema=9,
                policy=p,
                knowledge=k,
                primitive="public_contact_composer",
                teacher_steps=0,
            ),
        )
    return {p.name: sha(p) for p in sorted(dest.iterdir())}


def load(path, expected):
    if sha(path) != expected:
        raise ValueError("snapshot digest")
    obj = read(path)
    if (
        obj["schema"] != 9
        or obj["teacher_steps"]
        or obj["primitive"] != "public_contact_composer"
        or set(obj["policy"]) != set(PARENT)
        or len(obj["knowledge"]["theta"]) != 4
    ):
        raise ValueError("invalid skill snapshot")
    return Composer(obj["policy"], obj["knowledge"], "U1")


def cold(root):
    freeze = read(root / "freeze.json")
    bank = LIB / root.name
    hashes = freeze["snapshots"]
    scores = []
    # Replay a disjoint engineering challenge, then return to the exact parent.
    from . import interlock_chain_env as env

    for name in ["U0", *(f"chain-{n}" for n in range(1, 6)), "U0"]:
        f = name + ".json"
        ctrl = load(bank / f, hashes[f])
        ep, t = env.roll(env.scene(9681, "nominal"), ctrl)
        scores.append(
            dict(
                name=name,
                reason=ep["reason"],
                steps=ep["steps"],
                actions=sha256(t["action"].tobytes()).hexdigest(),
            )
        )
    if scores[0] != scores[-1] or hashes != {f: sha(bank / f) for f in hashes}:
        raise ValueError("rollback mismatch")
    return dict(verified=True, rollback=True, checks=scores)
