"""Wrap native RUABench reports without ever accepting equivalent-benchmark rows."""

import itertools
import json
import math
import statistics
import sys
import zipfile
from pathlib import Path
from .official import REV, load

PILOT = (
    "C-TR-01",
    "W-U07",
    "W-U17",
    "D-LEAK-02",
    "TRACK-PACK-01",
    "W-U12",
    "BALL-REFLECT-01",
)
TIERS = ("offline", "low", "medium", "realtime")
DISCLOSURE = dict(
    method="Franka RSI V10",
    category="programmatic VLA worker with RSI priors",
    zero_shot=False,
    prior_tasks=["V9.1 stream", "T5"],
    diagnostics=["T6", "M1", "M2", "M3", "M4", "M5"],
    prior_v91_charged_steps=dict(
        anchor=76574, dev=3817508, gate=4949889, promo=9696002
    ),
    v10_local_evaluation_steps=1866524,
    official_training_tasks=[],
    official_training_steps=0,
    hardware="1 x RTX 5080 16 GB (target)",
    concurrency=1,
    brain="deterministic",
    transfer="V8.1 and V9.1 guards. Chain-1 knowledge is used in local M5 only.",
    reference=REV,
)


def read(p):
    return json.loads(p.read_text())


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(top, metrics, mode):
    from ruabench.runner.evaluation.metrics.anytime import verify_progress
    from ruabench.runner.evaluation.run.speeds import resolve_tier

    tier = resolve_tier(mode)
    check(
        "backend" not in metrics
        and "backend" not in top
        and top["versions"]["isaacsim"] == "5.1.0"
        and metrics["environment"] == "ruabench"
        and not metrics["manual_intervention"]
        and metrics["method_kind"] == "vla",
        "expected native Isaac results",
    )
    check(
        not top["infrastructure_error"] and metrics["status"] in ("success", "failure"),
        "invalid trial",
    )
    ex = metrics["execution"]
    check(
        (ex["physics_hz"], ex["control_hz"], ex["num_envs"]) == (200, 20, 1),
        "rates/concurrency",
    )
    check(top["difficulty"]["preset"] == mode and top["mode"] == tier["mode"], "clock")
    check(
        math.isclose(top["rtf"], top["sim_time_s"] / top["wall_time_s"], rel_tol=1e-5),
        "RTF",
    )
    verify_progress(metrics, tier)
    score = metrics["task_score"]["total"]
    check(
        0 <= score <= 100 and (score == 100) == (metrics["status"] == "success"),
        "native score",
    )
    row = dict(
        SR=int(metrics["status"] == "success"),
        Score=score,
        AT_Score=metrics["anytime_progress"]["at_score"],
        RTF=top["rtf"],
        clock_lag=top["max_lag_s"],
        frame_age=top["image_age_s"]["max"],
    )
    check(
        all(
            type(x) in (int, float) and math.isfinite(x) and x >= 0
            for x in row.values()
        )
        and row["RTF"] > 0
        and row["AT_Score"] <= 100,
        "missing timing or metric",
    )
    if mode != "offline":
        guard = top["realtime_timing"]
        for name, budget in [
            ("clock", ex["max_lag_s"]),
            ("image", ex["max_image_age_s"]),
        ]:
            item = guard[name]
            check(
                item["warning_s"] == budget
                and item["hard_s"] == budget + guard["grace_s"]
                and 0 <= item["peak_s"] <= item["hard_s"]
                and all(
                    e["outcome"] in ("recovered", "episode_ended")
                    for e in item["incidents"]
                ),
                name + " overrun",
            )
    return row


def episode(directory, mode):
    files = list((directory / "env_0/episodes").glob("*/episode_metrics.json"))
    check(len(files) == 1, "expected one episode")
    return validate(read(directory / "result.json"), read(files[0]), mode)


def coverage(rows, tasks):
    cells = {(r["task"], r["scene"], r["layout_index"]) for r in rows}
    check(
        len(rows) == 630
        and cells
        == set(itertools.product(tasks, ["warehouse", "home", "laboratory"], range(5))),
        "42 × 15 frozen layouts required",
    )


def suite_check(path):
    from .protocol import catalogue
    from .spec import META
    from ruabench.runner.evaluation.run.layouts import (
        load_layout_source,
        select_trials,
        check_layout,
    )

    _, _, table, fetch = load_layout_source(
        local_layouts=path, embodiment="panda_gripper"
    )
    rows, _ = select_trials(table)
    coverage(rows, catalogue(load()))
    for r in rows:
        check_layout(
            fetch("embodiments/panda_gripper/" + r["path"]),
            r,
            contract_metadata=META,
            expected_embodiment="panda_gripper",
        )


def report(root, pilot=False):
    from .protocol import catalogue

    official = load()
    tasks = catalogue(official)
    out = {}
    pins = set()
    for mode in TIERS:
        if pilot:
            rows = [episode(root / mode / k, mode) for k in PILOT]
        else:
            base = root / "panda_gripper"
            doc = read(base / mode / "summary.json")
            scope = doc["scope"]
            check(
                scope["policy"] == "franka_rsi_v10"
                and scope["difficulty"] == mode
                and scope["completed"] == scope["admitted"] == 630,
                "scope",
            )
            pins.add((scope["manifest_sha256"], scope["checkpoint"]))
            coverage(doc["trial_records"], tasks)
            rows = []
            for record in doc["trial_records"]:
                path = base / record["trial_id"] / mode
                check(
                    path.resolve().is_relative_to(base.resolve())
                    and (path / "completed.json").is_file(),
                    "receipt",
                )
                row = episode(path / "environment", mode)
                check(
                    (row["Score"], row["AT_Score"])
                    == (record["score"], record["at_score"]),
                    "inconsistent scores",
                )
                rows.append(row)
        out[mode] = {k: statistics.mean(r[k] for r in rows) for k in rows[0]}
        out[mode].update(
            n=len(rows),
            max_clock_lag=max(r["clock_lag"] for r in rows),
            max_frame_age=max(r["frame_age"] for r in rows),
        )
        if not pilot:
            perf = doc["performance"]
            check(
                len(pins) == 1
                and math.isclose(out[mode]["SR"], perf["native_sr_macro"])
                and math.isclose(out[mode]["Score"], perf["mean_score"])
                and math.isclose(
                    out[mode]["AT_Score"], doc["anytime_progress"]["mean_at_score"]
                ),
                "inconsistent suite",
            )
    name = "pilot" if pilot else "panda42"
    (root / "rsi_report.json").write_text(
        json.dumps(dict(scope=name, metrics=out, disclosure=DISCLOSURE), indent=2)
    )
    lines = [
        "# Franka RSI V10 · Isaac Sim · " + name,
        "",
        "|Tier|N|SR|Score|AT-Score|RTF|Worst lag (s)|Worst frame age (s)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, v in out.items():
        lines.append(
            "|"
            + mode
            + "|{n}|{SR:.2%}|{Score:.2f}|{AT_Score:.2f}|{RTF:.3f}|{max_clock_lag:.3f}|{max_frame_age:.3f}|".format(
                **v
            )
        )
    lines += [
        "",
        "## RSI disclosure",
        "",
        "```json",
        json.dumps(DISCLOSURE, indent=2),
        "```",
    ]
    (root / "rsi_report.md").write_text("\n".join(lines) + "\n")
    if not pilot:
        with zipfile.ZipFile(root / "submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in root.rglob("*"):
                if p.is_file() and p.suffix in {
                    ".json",
                    ".jsonl",
                    ".tsv",
                    ".md",
                    ".csv",
                }:
                    z.write(p, p.relative_to(root))


if __name__ == "__main__":
    load()
    op, path = sys.argv[1:3]
    if op == "preflight":
        suite_check(Path(path))
    elif op == "gate":
        print(episode(Path(path), sys.argv[3]))
    elif op in ("pilot", "suite"):
        report(Path(path), op == "pilot")
    else:
        raise ValueError(op)
