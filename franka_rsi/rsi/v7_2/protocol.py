"""Registered sampling frame. Only the host owns layout and split identities."""

from pathlib import Path
from ..v7_1.protocol import (
    _sample,
    scene as previous_scene,
    DEVICES,
    STRATA,
    RANGES as OLD_RANGES,
    STROKES,
    SPEEDS as SPEEDS,
)
from ..v7 import protocol as prior
import numpy as np

LOG = Path("logs/rsi-v7-2")
LIB = Path("skill_library/v7_2")
SOURCE = Path(__file__).resolve().parent
B = 12800
CHAINS = [f"chain-{i}" for i in range(1, 6)]
KINDS = ["drawer", "cup", "latch", "cam_detent"]
RANGES = {**OLD_RANGES, "cam_detent": OLD_RANGES["latch"]}
SEEDS = dict(
    grid=7217000,
    dev={a: 7220000 + 1000 * i for i, a in enumerate(CHAINS)},
    promo={a: 7230000 + 1000 * i for i, a in enumerate(CHAINS)},
    old=7240000,
    sealed=7250000,
)
BOOT = 720401


def cases(base, reps):
    if abs(base - SEEDS["sealed"]) < 1000:
        raise PermissionError("reserved")
    yield from _sample(base, KINDS[:3], reps)


def unseal(path, freeze_sha):
    claim(path, freeze_sha)
    base, reps = SEEDS["sealed"], 8
    yield from _sample(base, KINDS[:3], reps)
    for i, (group, delays) in enumerate(STRATA.items()):
        for rep in range(reps):
            seed = base + 300 + 10 * i + rep
            rng = np.random.default_rng(seed)
            robot = DEVICES[rep % 3] if group != "unfamiliar" else f"unseen-{seed}"
            values = [float(rng.uniform(*b)) for b in RANGES["cam_detent"]]
            yield dict(
                prior.make_case(
                    "cam_detent", seed, delays[rep % 3], *values, robot=robot
                ),
                stratum=group,
            )


def scene(c, j):
    if c["kind"] != "cam_detent":
        return previous_scene(c, j)
    from . import cam_detent_env

    return cam_detent_env.layout(
        c["seed"],
        c["seed"] * 100 + j,
        c["delay"],
        c["mass"],
        c["friction"],
        c["damping"],
        STROKES[j],
    )


def old_cases():
    for i, kind in enumerate(("slide", "lever", "cup")):
        for rep in range(3):
            yield dict(
                prior.make_case(
                    kind,
                    SEEDS["old"] + 100 * i + rep,
                    1,
                    0.16,
                    0.22,
                    0.2 if kind == "cup" else 2.5,
                    robot=DEVICES[0],
                ),
                stratum="old",
            )


def claim(path, freeze_sha, *, log=LOG, library=LIB):
    """Global split guard. O_EXCL even after crashes. Never recover by deleting."""
    import os
    from ..v7_1.baseline import write, now

    seed = SEEDS["sealed"]
    name = f"opened-{seed}.json"
    lock = dict(run=path.name, split=seed, freeze_sha=freeze_sha, time=now())
    for root, file in [(log, name), (library, name), (path, "sealed_lock.json")]:
        root.mkdir(exist_ok=True, parents=True)
        write(root / file, lock)
        with (root / file).open("rb") as f:
            os.fsync(f.fileno())
        fd = os.open(root, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return lock
