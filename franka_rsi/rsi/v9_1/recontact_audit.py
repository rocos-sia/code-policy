"""Standalone audit of all archived combination traces. Python + NumPy only.

A 20 Hz event requires a prior unloaded window and a new peak on a previously
loaded body. A separate 200 Hz table retains even sub-window interruptions.
Indices of physical steps are one-based. Never pad a partial final command.
"""

from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np


def require(condition, error):
    if not condition:
        raise ValueError(error)


def verify_witnesses(row, t):
    n = row["steps"]
    force, tip, total, contact = (
        t[k] for k in ("force", "tip_force", "totals", "contacts")
    )
    require(
        n > 0 and all(v.shape == (n,) for v in (tip, total, contact, t["clock"])),
        "sampling",
    )
    require(
        np.allclose(t["clock"], np.arange(1, n + 1) / 200, rtol=0, atol=1e-8), "clock"
    )
    reconstructed = np.r_[0.0, np.maximum.reduceat(tip, np.arange(0, n, 10))]
    require(
        np.array_equal(force, reconstructed)
        and np.array_equal(t["obs"][: len(t["action"]), 3], force[:-1]),
        "peak telemetry",
    )
    require(
        np.all((0 <= tip) & (tip <= total + 1e-8)) and total.max() == row["peak_n"],
        "total force",
    )
    require(
        not np.any(total[:-1] >= 15)
        and (total[-1] >= 15) == bool(row["hard_overload"]),
        "late veto",
    )
    record = t["guard"]
    require(
        record.shape == (len(force) - 1, 8) and np.isfinite(record).all(), "guard size"
    )
    applied = record.any(axis=1)
    g = record[applied]
    if row["method"] == "reference":
        require(not applied.any(), "reference is isolated")
    else:
        enabled = row["method"] != "v9_legacy_no_guard"
        require(
            np.all(g[:, 0] == int(enabled))
            and np.array_equal(g[:, 2], force[:-1][applied]),
            "guard source",
        )
        require(
            np.all(g[g[:, 2] < 0.25, 1] == 1) and np.all(g[g[:, 1] == 1, 7] == 0),
            "arm state",
        )
        require(
            np.allclose(
                g[:, 5],
                np.minimum(g[:, 4], g[:, 6]) if enabled else g[:, 4],
                rtol=0,
                atol=1e-12,
            ),
            "projection",
        )
        if enabled:
            require(np.all(g[g[:, 1] == 1, 5] <= 0.00170000001), "recontact speed")
        # Resolve the active public axis by the recorded route, not by qpos.
        axes = np.zeros_like(t["action"])
        for e in row["events"]:
            if e["event"] == "select":
                axes[e["step"] // 10 :] = row["scene"]["axes"][e["mech"]]
        actual = (axes * t["action"]).sum(axis=1)
        require(
            np.allclose(actual[applied], g[:, 5], atol=1e-10, rtol=0), "unexecuted feed"
        )
    if row["task"] == "T7":
        v = row["scene"]["vault"]
        marks = []
        for column, face in zip(t["gates"].T, v["catches"]):
            if not column.any():
                continue
            k = int(column.argmax())
            require(
                k >= 9 and column[k:].all() and np.all(contact[k - 9 : k + 1] < 0),
                "interrupted gap",
            )
            history = t["travel"][: k + 1]
            high = int(history.argmax())
            require(
                history[high] >= face + 0.001
                and history[high] - history[high:].min() >= v["unseat"] - 1e-10,
                "spring did not recoil",
            )
            marks.append(k)
        if row["strict"]:
            require(
                len(marks) == 2 and marks[1] > marks[0] + 10 and all(row["renewed"]),
                "missing recoil",
            )
            for a, b in zip(marks, [marks[1], n]):
                require(
                    np.any((contact[a:b] == 0) & (tip[a:b] >= 0.25)),
                    "no renewed target load",
                )
    return int(np.sum((g[:, 0] > 0) & (g[:, 4] > g[:, 5])))


def events(row, t, stride):
    """All transitions through the detach threshold, by body and sample rate."""
    tip, total, contact = t["tip_force"], t["totals"], t["contacts"]
    n = len(tip)
    f = t["force"][1:] if stride == 10 else tip
    on = f >= 0.25
    first = np.flatnonzero(on & ~np.r_[False, on[:-1]])
    after = np.flatnonzero(on & ~np.r_[on[1:], False]) + 1
    loaded = np.flatnonzero(tip >= 0.25)
    prior = {
        k: int(loaded[np.argmax(contact[loaded] == k)])
        for k in np.unique(contact[loaded])
    }
    for ix, end in zip(first, after):
        a, b = int(ix * stride), min(int((ix + 1) * stride), n)
        c = min(int(end * stride), n)
        body = int(contact[a + int(tip[a:b].argmax())])
        if prior[body] >= a:
            continue
        peak = a + int(total[a:b].argmax())
        tick = a // 10
        active, armed, _, _, request, out, _, _ = t["guard"][tick]
        yield dict(
            stage=row["stage"],
            task=row["task"],
            config=row["config"],
            method=row["method"],
            chain=row["chain"],
            hz=200 // stride,
            body=body,
            first_step=a + 1,
            window_end=b,
            peak_step=peak + 1,
            prior_n=float(f[ix - 1]),
            tool_n=float(f[ix]),
            peak_n=float(total[peak]),
            loaded_end=c,
            loaded_peak_n=float(total[a:c].max()),
            travel_mm=float(t["travel"][peak] * 1000),
            guard=int(active),
            armed=int(armed),
            requested_mm=float(request * 1000),
            executed_mm=float(out * 1000),
            hard=int(total[peak] >= 15),
            trace=row["trace"],
        )


def produce(root, verify=False):
    root = Path(root).resolve()
    receipt = json.loads((root / "receipt.json").read_text())
    book = root / "decisions.jsonl"
    require(
        hashlib.sha256(book.read_bytes()).hexdigest() == receipt["ledger"][book.name],
        "decision receipt",
    )
    counts = Counter()
    outputs = {10: io.StringIO(), 1: io.StringIO()}
    writers = {}
    with book.open() as ledger:
        for line in ledger:
            row = json.loads(line)
            if row["task"] == "stream" or row["stage"] not in {
                "sealed",
                "reference",
                "diagnostic",
            }:
                continue
            path = (root / row["trace"]).resolve()
            require(path.is_relative_to(root), "unsafe path")
            raw = path.read_bytes()
            require(
                hashlib.sha256(raw).hexdigest() == row["trace_sha256"], "changed trace"
            )
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                t = dict(z)
            counts["limited_ticks"] += verify_witnesses(row, t)
            counts[row["stage"]] += 1
            for stride in outputs:
                hard = 0
                for event in events(row, t, stride):
                    if stride not in writers:
                        writers[stride] = csv.DictWriter(
                            outputs[stride],
                            fieldnames=event.keys(),
                            lineterminator="\n",
                        )
                        writers[stride].writeheader()
                    writers[stride].writerow(event)
                    counts[f"events_{event['hz']}Hz"] += 1
                    hard += event["hard"]
                if stride == 10:
                    require(hard == row["recontact_hard"], "recontact verdict")
                    counts["recontact_hard"] += hard
    require(
        [counts[k] for k in ("sealed", "diagnostic", "reference")] == [1200, 40, 60],
        "incomplete traces",
    )
    for stride, buf in outputs.items():
        path = root / f"recontact_{200 // stride}hz.csv"
        content = buf.getvalue().encode()
        if verify:
            require(path.read_bytes() == content, "altered event table")
        else:
            path.write_bytes(content)
    return dict(verified=True, **counts)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    print(json.dumps(produce(path, verify=True)))
