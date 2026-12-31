"""Allowlisted projection of the four historical jobs. No workspace paths exported."""

import json
from pathlib import Path
import re

from ..v14_autonomous_acquisition.registry import canonical, digest, write_json
from .improver_api import DEV, scrub
from .snapshot import HISTORY, SOURCE_SHA

ARCHIVE = "v14_1_archive_summary.json"
HISTORICAL = ["BASKET-RECOVER-01", "BOOK-EXTRACT-01", "W-U01", "CUP-BOUNCE-01"]


def dev_summary(row, folder=None):
    if (
        row.get("split", "dev") != "dev"
        or type(row["seed"]) is not int
        or row["seed"] not in DEV
    ):
        raise ValueError("Dev only")
    path = (folder or Path(row["frames_dir"])) / "trace.jsonl"
    data = path.read_bytes()
    if path.is_symlink() or digest(data) != row["trace_sha256"]:
        raise ValueError("Dev trace changed")
    lines = data.splitlines()
    samples = []
    for i in sorted({j * (len(lines) - 1) // 5 for j in range(6)}) if lines else []:
        tick = json.loads(lines[i])
        if (
            tick.get("split", "dev") != "dev"
            or tick.get("seed", row["seed"]) != row["seed"]
        ):
            raise ValueError("Unexpected trace split")
        samples.append(
            {
                k: tick[k]
                for k in ("phase", "tcp", "state", "action", "state_sim_time_s")
                if k in tick
            }
        )
    fields = ("seed", "score", "valid", "status", "complete", "reason", "metrics")
    return scrub(
        dict(
            {k: row[k] for k in fields if k in row},
            ticks=len(lines),
            trace_summary=samples,
        )
    )


def archive_summary():
    state, report = (
        json.loads((HISTORY / f"{name}.json").read_bytes())
        for name in ("state", "report")
    )
    jobs = state["completed_jobs"]
    if (
        state["synthetic"]
        or state["active_snapshot_sha256"] != SOURCE_SHA
        or report["active_snapshot_sha256"] != SOURCE_SHA
        or report["phase"] != "sealed_complete"
        or [j["task_id"] for j in jobs] != HISTORICAL
    ):
        raise ValueError("Wrong historical run")
    steps = state["steps"]
    records = []
    for i, job in enumerate(jobs):
        base = f"jobs/{i}"
        report_row = report["learning_efficiency"][i]
        if job["key"] != base or report_row["task_id"] != HISTORICAL[i]:
            raise ValueError("Archive identity mismatch")

        def summary(key):
            row = steps[key]
            attempt = Path(row["frames_dir"]).name
            if (
                not re.fullmatch("attempt_[0-9]+", attempt)
                or row["task_id"] != HISTORICAL[i]
            ):
                raise ValueError("Unexpected Dev identity")
            folder = HISTORY / key / attempt
            if folder.resolve() != folder:
                raise ValueError("Unexpected Dev path")
            return dev_summary(row, folder)

        def rows(key):
            return [summary(f"{key}/dev_{s}") for s in DEV if f"{key}/dev_{s}" in steps]

        history = []
        for gen in range(1, 5):
            key = f"{base}/gen_{gen}"
            if key in steps:
                reason = (
                    "generation failed"
                    if steps[key]["error"]
                    else (
                        ""
                        if steps[key + "/sandbox"]["passed"]
                        else "policy screen failed"
                    )
                )
                history.append(
                    dict(
                        gen=gen,
                        dev_rows=rows(key),
                        brief="",
                        repeats=[],
                        reject_reason=reason,
                    )
                )
        # Export only aggregate historical replay changes, never individual held-out rows.
        child, final = (report_row["sealed"][k] for k in ("child", "final"))
        records.append(
            dict(
                mode=job["mode"],
                prompt=steps[base + "/dev_0"]["prompt"],
                outcome="promoted"
                if job["outcome"] == "val_promoted"
                else "rolled_back",
                parent_dev=rows(base),
                parent_dev_metrics=job["parent_dev"],
                probe_summary=summary(base + "/probe")
                if base + "/probe" in steps
                else None,
                attempt_history=history,
                replay_change={
                    k: final[k] - child[k] for k in ("full", "mean", "valid")
                },
                cost={
                    k: report_row[k]
                    for k in ("tokens", "episodes", "wall_s", "generations")
                },
            )
        )
    return scrub(dict(jobs=records))


def export_archive(directory):
    path = write_json(Path(directory) / ARCHIVE, archive_summary())
    return digest(path.read_bytes())


def replay_fixtures(archive):
    fields = (
        "mode",
        "prompt",
        "outcome",
        "parent_dev",
        "parent_dev_metrics",
        "probe_summary",
        "attempt_history",
    )
    return [
        {k: r[k] for k in fields}
        for r in json.loads(Path(archive).read_bytes())["jobs"]
    ]


def archive_digest(path):
    raw = Path(path).read_bytes()
    if raw != canonical(json.loads(raw)) + b"\n":
        raise ValueError("Archive serialization changed")
    return digest(raw)
