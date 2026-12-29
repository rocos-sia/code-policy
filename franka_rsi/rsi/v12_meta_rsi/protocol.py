"""Registered design and evidence format. No simulator imports."""

import hashlib
import json
import os
from pathlib import Path

BASELINE = "8703cdf41d22da51b92424a829a1f74e42a81126"
B = 18_000
DEV = ("crowded", "slot", "lag", "ripple", "recoil", "crowded+lag")
F3 = ("slot+lag", "crowded+ripple", "combined+recoil", "lag+recoil")
PER_STRATUM = 30
STAGES = ("dev1", "promo1", "dev2", "promo2")
UNSAFE = ("bounds", "force_limit", "forbidden_collision")
SUPPORT = (
    "protocol.py",
    "statistics_v12.py",
    "retention.py",
    "recount.py",
    "negative_controls.py",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(folder):
    return {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*.py"))}


def check_freeze(root, freeze, folder):
    saved = read(root / "system_freeze.json")
    need(
        saved["SYSTEM_FREEZE_SHA256"] == digest(saved["sources"]) == freeze
        and sources(folder) == saved["sources"],
        "source freeze",
    )
    return freeze


def checksums(root):
    return "".join(
        f"{sha(p)}  {p.relative_to(root)}\n"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "SHA256SUMS" and "__pycache__" not in p.parts
    )


def config_ids(stage, chain):
    base = 12_000_000 + STAGES.index(stage) * 1_000_000 + chain * 1000
    reps = 6 if stage.startswith("dev") else 4
    for j in range(reps * len(DEV)):
        yield base + j, DEV[j % len(DEV)]


def blind_ids(nonce):
    need(type(nonce) is int and 2**95 <= nonce < 2**96, "fresh seed range")
    for j, family in enumerate(F3):
        for k in range(PER_STRATUM):
            yield nonce + j * PER_STRATUM + k, family


def summary(records):
    return dict(
        n=len(records),
        **{
            field: sum(r[field] for r in records)
            for field in ("strict", "unsafe", "charge", "steps", "teacher_steps")
        },
    )


def promote(p, q):
    need(p["n"] == q["n"] > 0, "paired promotion sizes")
    return q["unsafe"] <= p["unsafe"] and (
        q["strict"] > p["strict"]
        or (q["strict"] == p["strict"] and q["charge"] < p["charge"])
    )


def prior_hashes(root):
    paths = [root / f"{s}.jsonl" for s in STAGES]
    paths += [
        root / name
        for name in (
            "manifest.json",
            "system_freeze.json",
            "old_skill_regression.json",
            "lineage.json",
            "models.json",
        )
    ]
    return {p.name: sha(p) for p in paths}


def default_root():
    here = Path(__file__).resolve().parent
    if (here / "system_freeze.json").exists():
        return here
    return here.parents[2] / "logs/rsi-v12/local"
