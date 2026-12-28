"""Descriptive post-seal analysis. Read existing records, never integrate."""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

import numpy as np


def load(root, row):
    raw = (root / row["trace"]).read_bytes()
    if sha256(raw).hexdigest() != row["trace_sha256"]:
        raise ValueError("trace hash")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return dict(z)


def tables(root):
    stops, failures, rebounds = [], [], []
    with (root / "decisions.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            if "trace" not in d:
                continue
            key = {
                k: d[k]
                for k in (
                    "stage",
                    "config",
                    "perturbation",
                    "task",
                    "method",
                    "chain",
                    "reason",
                    "steps",
                    "peak_n",
                    "trace",
                )
            }
            events = d["events"]
            arm = d["stage"] == "sealed" and d["method"] == "U1"
            if not arm and not d["hard_overload"]:
                continue
            trace = load(root, d)
            proposal = sum(e["event"] == "proposal" for e in events)
            if d["hard_overload"]:
                active = next(
                    (e for e in reversed(events) if e["event"] == "select"), {}
                )
                labels = ["target", *sorted(set(d["scene"]["pos"]) - {"target"})]
                body = int(trace["contacts"][-1])
                if trace["totals"][-1] != d["peak_n"] or d["peak_n"] < 15:
                    raise ValueError("unexpected force stop")
                stops.append(
                    dict(
                        **key,
                        mode=active.get("mode", "reference"),
                        selected=active.get("mech", ""),
                        touched=labels[body] if body >= 0 else "",
                        prior_n=trace["force"][-2],
                        tip_n=trace["tip_force"][-1],
                        terminal_ms=((d["steps"] - 1) % 10 + 1) * 5,
                        dx_mm=trace["action"][-1, 0] * 1000,
                        dy_mm=trace["action"][-1, 1] * 1000,
                        dz_mm=trace["action"][-1, 2] * 1000,
                        previous_dz_mm=trace["action"][-2, 2] * 1000,
                        proposals=proposal,
                        recontact_hard=d["recontact_hard"],
                    )
                )
            if not arm:
                continue
            if not d["strict"]:
                jam = next(
                    (e for e in reversed(events) if e["event"] in ("barrier", "block")),
                    {},
                )
                failures.append(
                    dict(
                        **key,
                        order=d["order_correct"],
                        decoy_steps=d["distractor_steps"],
                        proposals=proposal,
                        last_event=events[-1]["event"],
                        last_diagnosis=jam.get("event", ""),
                        measured_mm=jam.get("progress", 0) * 1000,
                        measured_n=jam.get("force", 0),
                        target_mm=trace["travel"][-1] * 1000,
                    )
                )
            if d["task"] == "T7":
                for i, (gate, face) in enumerate(
                    zip(trace["gates"].T, d["scene"]["vault"]["catches"]), 1
                ):
                    gap = int(gate.argmax()) + 1 if gate.any() else 0
                    loaded = np.flatnonzero(
                        (trace["contacts"][gap:] == 0)
                        & (trace["tip_force"][gap:] >= 0.25)
                    )
                    new = int(gap + loaded[0] + 1) if gap and len(loaded) else 0
                    if d["strict"] and not new:
                        raise ValueError("missing renewal")
                    rebounds.append(
                        dict(
                            **key,
                            catch=i,
                            face_mm=face * 1000,
                            proposals=proposal,
                            unloaded_step=gap or "",
                            recontact_step=new or "",
                            tip_n=trace["tip_force"][new - 1] if new else "",
                        )
                    )
    return {
        "hard_stops.csv": stops,
        "u1_failures.csv": failures,
        "t7_rebounds.csv": rebounds,
    }


def produce(root, verify=False):
    result = tables(root)
    for name, rows in result.items():
        buf = io.StringIO(newline="")
        if rows:
            w = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        data = buf.getvalue().encode()
        if verify:
            if (root / name).read_bytes() != data:
                raise ValueError(name)
        else:
            (root / name).write_bytes(data)
    return {k: len(v) for k, v in result.items()}


def impact_figure(root):
    """Plot the worst guarded route transfer, if present, without simulating it."""
    from matplotlib.figure import Figure

    with (root / "decisions.jsonl").open() as book:
        rows = [
            d
            for d in map(json.loads, book)
            if d["stage"] == "sealed"
            and d["method"] in ("U1", "v9_legacy_no_guard")
            and d.get("trace")
            and d["hard_overload"]
        ]
    fail = max(
        (r for r in rows if r["method"] == "U1"),
        key=lambda r: r["peak_n"],
        default=None,
    )
    if not fail:
        return
    pair = next(
        (
            r
            for r in rows
            if r["method"] == "v9_legacy_no_guard"
            and r["config"] == fail["config"]
            and r["chain"] == fail["chain"]
        ),
        None,
    )
    t = load(root, fail)
    hit = int(t["contacts"][-1])
    name = (
        ["target", *sorted(set(fail["scene"]["pos"]) - {"target"})][hit]
        if hit >= 0
        else "other"
    )
    focus = next(e["mech"] for e in reversed(fail["events"]) if e["event"] == "select")
    red, blue, ink, grid = "#A22939", "#236795", "#122F41", "#D7E1E6"
    fig = Figure(figsize=(12.5, 4.95), dpi=160)
    fig.text(
        0.055, 0.884, "Largest guarded force stop", size=21, weight="bold", color=ink
    )
    fig.text(
        0.055,
        0.807,
        f"{fail['task']}   /   {fail['perturbation']}   /   seed {fail['config']}   /   chain {fail['chain']}      •      Selected {focus}, finger contact on {name}",
        size=12,
        color=ink,
    )
    ax = fig.add_axes([0.078, 0.207, 0.545, 0.525])
    for row, col, label in [(pair, blue, "Legacy"), (fail, red, "Guarded")]:
        if not row:
            continue
        data = load(root, row)
        k = (row["steps"] - 1) // 10 * 10
        times = (np.arange(1, row["steps"] + 1) - k) * 5
        ax.plot(
            times[-22:],
            data["totals"][-22:],
            "-o",
            color=col,
            markersize=4,
            lw=1.6,
            label=label,
        )
        ax.annotate(
            f"{row['peak_n']:.3f} N",
            (times[-1], row["peak_n"]),
            xytext=(-53, -1),
            textcoords="offset points",
            ha="right",
            color=col,
            weight="bold",
        )
    ax.axvline(0, ls=":", lw=1.4, color=ink)
    ax.axhline(15, color=red, lw=1.2, ls="--")
    ax.text(-98, 16.8, "15 N veto", color=red, size=10)
    ax.set(
        xlim=(-101, 14),
        ylim=(-1.8, 52),
        xlabel="Time from final command (ms)",
        ylabel="Total force (N)",
    )
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.tick_params(length=0, pad=6, labelcolor=ink)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.682, 0.692, "Guarded trace", weight="bold", size=14, color=ink)
    values = [
        ("Previous vertical command", f"{1000 * t['action'][-2, 2]:+.3f} mm"),
        ("Previous window tip peak", f"{t['force'][-2]:.3f} N"),
        ("Final axial command", f"{1000 * t['action'][-1, 0]:+.3f} mm"),
        ("Time to veto", f"{(fail['steps'] - 1) % 10 * 5 + 5} ms"),
    ]
    for i, (key, value) in enumerate(values):
        y = 0.585 - 0.105 * i
        fig.text(0.682, y, key, color=ink, size=10)
        fig.text(
            0.954,
            y,
            value,
            color=red if i == 3 else blue,
            ha="right",
            size=11,
            weight="bold",
        )
    fig.text(
        0.055,
        0.047,
        "200 Hz   /   Each trace ends at the first hard stop. Time zero marks the final command in each run.",
        color=ink,
        size=10,
    )
    fig.savefig(root / "transfer_impact.png", facecolor="white")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(produce(folder, verify=True)))
