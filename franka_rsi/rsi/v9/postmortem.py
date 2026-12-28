"""Exploratory read-only analysis of held-out logs after sealing, no simulation."""

from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np


def inspect(root):
    failures = []
    with (root / "decisions.jsonl").open() as f:
        for line in f:
            d = json.loads(line)
            if (
                d["stage"] != "sealed"
                or d["task"] == "stream"
                or not d["hard_overload"]
            ):
                continue
            path = root / d["trace"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != d["trace_sha256"]:
                raise ValueError("trace integrity")
            with np.load(path, allow_pickle=False) as t:
                force = t["totals"]
                index = int(force.argmax())
                before = index // 10
                if index != len(force) - 1 or force[index] < 15:
                    raise ValueError("terminal force")
                events = d["events"]
                act = next(e for e in reversed(events) if e["event"] == "select")
                failures.append(
                    dict(
                        task=d["task"],
                        config=d["config"],
                        method=d["method"],
                        chain=d["chain"],
                        step=index + 1,
                        within_window=1 + index % 10,
                        mech=act["mech"],
                        mode=act["mode"],
                        proposals=sum(e["event"] == "proposal" for e in events),
                        target_mm=t["qpos"][-1, 9] * 1000,
                        prior_tool_n=t["obs"][before, 3],
                        command_x_mm=t["action"][before, 0] * 1000,
                        terminal_tool_n=t["force"][-1],
                        peak_n=force[index],
                        trace=d["trace"],
                    )
                )
    return failures


def draw(root, rows):
    from matplotlib.figure import Figure

    focus = [r for r in rows if r["method"] == "U1" and r["task"] == "T6"]
    if not focus:
        return
    base, blue, red = "#123347", "#1d6387", "#b93b26"
    fig = Figure(figsize=(12, 4.5), dpi=145)
    fig.text(
        0.065,
        0.9,
        "Vault failures at renewed contact",
        weight="bold",
        size=19,
        color=base,
    )
    fig.text(
        0.065,
        0.83,
        f"Post hoc   /   {len(focus)} U₁ hard stops   /   final 50 ms commands aligned at issue time",
        size=11,
        color=blue,
    )
    ax = fig.add_axes([0.07, 0.18, 0.48, 0.52])
    ax2 = fig.add_axes([0.645, 0.18, 0.32, 0.52])
    for i, r in enumerate(focus):
        with np.load(root / r["trace"], allow_pickle=False) as t:
            n = r["within_window"]
            ys = t["totals"][-(n + 10) :]
            ax.plot(5 * np.arange(-9, n + 1), ys, color=blue, alpha=0.19, lw=0.9)
            ax.scatter(n * 5, ys[-1], color=red, s=14, alpha=0.4)
        ax2.scatter(
            r["target_mm"],
            r["peak_n"],
            s=24,
            alpha=0.54,
            color=red,
            edgecolor="white",
            lw=0.4,
        )
    for panel in (ax, ax2):
        panel.spines[:].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#dbe5eb")
        panel.tick_params(length=0, labelcolor=base, pad=6)
        panel.axhline(15, ls="--", color=red, lw=1)
    ax.set_title(
        "Total contact force (N)", loc="left", weight="bold", color=base, pad=10
    )
    ax2.set_title("Terminal peak (N)", loc="left", weight="bold", color=base, pad=10)
    ax.set_xlabel("Time relative to last command (ms)", color=base, labelpad=8)
    ax2.set_xlabel("Target travel (mm)", color=base, labelpad=8)
    ax.set_ylim(-0.6, 17.5)
    ax.set_yticks([0, 5, 10, 15])
    ax2.set_ylim(14.94, max(r["peak_n"] for r in focus) + 0.08)
    ax.axvline(0, color=base, ls=":", lw=1)
    ax.text(-42, 13.4, "15 N veto", color=red, size=10)
    fig.savefig(root / "vault_failures.png", facecolor="white")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    records = inspect(path)
    with (path / "hard_stops.csv").open() as stream:
        expected = [{k: str(v) for k, v in row.items()} for row in records]
        if list(csv.DictReader(stream)) != expected:
            raise ValueError("changed failure record")
    print(json.dumps(dict(combo_hard_stops=len(records), verified=True)))
