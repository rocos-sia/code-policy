"""Standalone evaluation fixture. No control or labels exported to learner."""

from .baseline import write, now, digest
from .host import archive, append


def reference_check(path):
    from . import latch_env as env

    summary = {}
    for mode in ("success", "early", "late", "slow"):
        layout, result = env.demo(mode)
        tags = dict(
            split="fixture",
            kind="latch",
            case=digest(layout),
            seed=layout["seed"],
            stratum="independent",
            arm=mode,
            role="reference",
            index=layout["index"],
        )
        r = archive(path, tags, layout, {}, result)
        with (path / "episodes.jsonl").open("a") as f:
            append(f, r)
        summary[mode] = {
            k: r[k]
            for k in (
                "id",
                "reason",
                "steps",
                "stable_steps",
                "first_crossing",
                "peak_n",
                "error_m",
            )
        }
    if not (
        summary["success"]["stable_steps"] >= 60
        and summary["early"]["error_m"] < -0.05
        and summary["late"]["peak_n"] > 15
        and summary["slow"]["reason"] == "timeout"
        and summary["slow"]["steps"] == 1600
    ):
        raise ValueError("fixture unsolved")
    write(path / "reference.json", dict(time=now(), results=summary))
