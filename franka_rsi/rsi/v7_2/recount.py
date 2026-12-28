"""Audit the archived experiment from disk with only Python and NumPy.

Run `python -I recount.py` in the archive, or pass its directory explicitly.
No controller, host, simulator, or code from the archived run is executed.
"""

import ast
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np


CHAINS = tuple(f"chain-{i}" for i in range(1, 6))
BASELINES = ("U0", "fixed", "hand")
ARMS = CHAINS + BASELINES
KINDS = ("drawer", "cup", "latch", "cam_detent")
STRATA = ("matched", "drift", "unfamiliar")
TAGS = ("split", "kind", "case", "seed", "stratum", "arm")
BUDGET = 12800
REPLICATES = 10000
BOOTSTRAP_SEED = 720401


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def obj(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def resample(rows):
    """Rebuild the full paired matrix. Each bootstrap draw selects whole rows."""
    cells = defaultdict(dict)
    seeds = {}
    cases = {}
    for row in rows:
        case, seed = row["case"], row["seed"]
        cell = row["kind"], row["stratum"]
        need(
            seeds.setdefault(seed, case) == case
            and cases.setdefault(case, (cell, seed)) == (cell, seed),
            "unpaired seed",
        )
        group = cells[cell].setdefault(seed, {})
        need(row["arm"] not in group, "repeated sealed arm")
        group[row["arm"]] = [row["strict"], row["full"], -row["total"]]
    need(set(cells) == {(k, g) for k in KINDS for g in STRATA}, "sealed strata")
    blocks = {}
    for key, group in cells.items():
        need(
            len(group) == 8 and all(set(g) == set(ARMS) for g in group.values()),
            "incomplete pairing",
        )
        blocks[key] = np.array(
            [[group[s][a] for a in ARMS] for s in sorted(group)], dtype=np.int64
        )

    out = {}
    for scope in ("all", *KINDS):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        totals = np.zeros((REPLICATES + 1, len(ARMS), 3), dtype=np.int64)
        n = 0
        for key in sorted(blocks):
            if scope not in ("all", key[0]):
                continue
            block = blocks[key]
            n += len(block)
            indices = rng.integers(len(block), size=(REPLICATES, len(block)))
            totals[0] += block.sum(axis=0)
            totals[1:] += block[indices].sum(axis=1)
        rates = totals / n
        for i, arm in enumerate((*CHAINS, "pooled")):
            target = rates[:, i] if i < len(CHAINS) else rates[:, :i].mean(axis=1)
            for j, base in enumerate(BASELINES, start=len(CHAINS)):
                delta = target - rates[:, j]
                intervals = np.percentile(delta[1:], (2.5, 97.5), axis=0)
                for m, field in enumerate(("strict", "full", "steps")):
                    out[scope, arm, base, field] = [
                        float(delta[0, m]),
                        *intervals[:, m].tolist(),
                    ]
    return out


def check_effects(path, effects):
    found = set()
    for row in table(path / "effects.csv"):
        key = tuple(row[k] for k in ("scope", "arm", "baseline", "metric"))
        need(key in effects and key not in found, "unexpected or repeated contrast")
        found.add(key)
        archived = [float(row[k]) for k in ("estimate", "low", "high")]
        need(np.allclose(archived, effects[key], atol=1e-9, rtol=0), f"paired CI {key}")
    need(found == effects.keys(), "missing contrasts")


def marker_check(layout, q, obs, tool):
    """Regenerate delayed point markers from pose samples and the sensor stream."""
    delay, start = layout["delay"], layout["start"]
    need(delay in (1, 3, 5), "delay")
    noise = np.random.default_rng(layout["sensor_seed"]).normal(
        0, layout["noise"], (len(obs) + 5, 2, 3)
    )
    markers = np.broadcast_to([layout["pivot"], start], noise.shape).copy()
    if layout["kind"] == "cup":
        markers[5:, 1] = q[:-1, 9:12]
    else:
        markers[5:, 1, 0] += q[:-1, 9]
    visible = (markers + noise)[5 - delay : -delay]
    need(
        np.allclose(obs[:, 3:6], visible[:, 1], atol=1e-10, rtol=0)
        and np.allclose(obs[:, 6:9], visible[:, 0], atol=1e-10, rtol=0),
        "public marker stream",
    )
    previous = tool[: (len(obs) - 1) * 10].reshape(-1, 10).max(axis=1)
    need(np.array_equal(obs[:, 9], np.r_[0.0, previous]), "public force stream")


def detent_check(r, q, ends, error, forces, tool, p):
    movement = np.asarray(p["pin_checks"])
    pin, stop = map(np.asarray, (p["pin_forces_n"], p["stop_forces_n"]))
    need(
        movement.shape == (len(error), 2)
        and pin.shape == stop.shape == error.shape
        and np.isfinite(movement).all()
        and np.all(pin >= 0)
        and np.all(stop >= 0)
        and np.all(tool + pin + stop <= forces + 1e-10),
        "detent measurements",
    )
    deflection, velocity = movement.T
    need(np.array_equal(deflection[ends], q[1:, 10]), "pin geometry")
    beyond = error > (-0.005 if r["kind"] == "cam_detent" else -0.007)
    loaded = (deflection > 0) & (pin > 0)
    crossed = beyond & ~np.r_[False, beyond[:-1]] & loaded
    when = np.flatnonzero(crossed)
    engaged = beyond & loaded & np.logical_or.accumulate(crossed)
    need(
        r["first_crossing"] == (int(when[0]) + 1 if len(when) else None)
        and r["engaged"] == engaged[-1],
        "detent crossing",
    )
    return engaged & (abs(velocity) <= 0.005) & (stop == 0)


def physical(path, r):
    """Recompute outcomes from the high-rate safety and state records."""
    tags = {k: r[k] for k in (*TAGS, "role", "index")}
    layout, kind, n = r["layout"], r["kind"], r["steps"]
    key = digest([tags, layout, r["program"]])
    need(r["id"] == key and r["trace"] == f"traces/{key}.npz", "episode identity")
    raw = (path / r["trace"]).read_bytes()
    need(sha(raw) == r["trace_sha256"], "trace checksum")
    names = ("qpos", "action", "obs", "checks", "forces", "tool", "contact")
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        pin_fields = (
            ("pin_checks", "pin_forces_n", "stop_forces_n")
            if (kind == "cam_detent" or kind == "latch" and r["role"] != "support")
            else ()
        )
        need(sorted(f.files) == sorted(names + pin_fields), "trace schema")
        mechanics = {k: f[k] for k in pin_fields}
        arrays = [f[k] for k in names]
    q, action, obs, checks, forces, tool, contacts = arrays
    frames = (n + 9) // 10
    dim = {"cup": 16, "latch": 11, "cam_detent": 11}.get(kind, 10)
    need(
        0 < n <= 1600
        and checks.shape == (n, 3)
        and tool.shape == forces.shape == (n,)
        and q.shape == (frames + 1, dim)
        and action.shape == (frames, 3)
        and obs.shape == (frames, 10)
        and contacts.ndim == 1,
        "timing",
    )
    need(
        all(np.isfinite(x).all() for x in arrays)
        and np.all(np.linalg.norm(action, axis=1) <= 0.008 + 1e-12)
        and np.all(tool >= 0)
        and np.all(tool <= forces + 1e-10),
        "invalid commands or forces",
    )
    need(
        contacts.dtype.kind in "iu"
        and np.all((contacts >= 1) & (contacts <= n))
        and np.all(np.diff(contacts) > 0),
        "contact indices",
    )
    touching = np.zeros(n, dtype=bool)
    touching[contacts - 1] = True
    if kind == "lever":
        # V6 logs contact times but no separate tool-force amplitudes.
        first = r["first_contact"]
        need(first is None or first in contacts, "lever contact")
    else:
        need(layout["kind"] == kind and layout["seed"] == r["seed"], "layout")
        marker_check(layout, q, obs, tool)
        need(not np.any(tool[~touching] > 0), "unreported contact")
        hits = np.flatnonzero(tool > 0)
        first = int(hits[0]) + 1 if len(hits) else None
        if r["index"] == 0:
            r["_distance"] = float(np.linalg.norm(obs[0, 3:5] - obs[0, 6:8]))
    need(
        r["contact"] == (first is not None)
        and r["first_contact"] == first
        and r["detached"] == (not touching[-1]),
        "contact outcome",
    )
    error, speed, tilt = checks.T
    reason = r["reason"]
    need(
        abs(error[-1] - r["error_m"]) < 1e-12
        and abs(speed[-1] - r["velocity_m_s"]) < 1e-12
        and forces.max() == r["peak_n"]
        and tilt.max() == r["tilt_deg"],
        "measurements",
    )
    need(
        not np.any(forces[:-1] > 15) and not np.any(tilt[:-1] > 12), "delayed hard stop"
    )
    need(
        (forces[-1] > 15) == (reason == "force_limit")
        and (tilt[-1] > 12 and forces[-1] <= 15) == (reason == "tilt_limit"),
        "hard stop",
    )
    limit = 650 if r["role"] == "support" else 1600
    need(n <= limit and (reason != "timeout" or n == limit), "episode timeout")
    need(
        reason != "probe_complete" or (r["role"] == "support" and n % 10 == 0),
        "probe role",
    )
    need(
        r["unsafe"] == (reason not in ("success", "timeout", "probe_complete")),
        "violation",
    )

    ends = np.r_[np.arange(9, n - 1, 10), n - 1]
    dist = vel = 0.005
    if kind == "cup":
        dist, vel = 0.010, 0.008
        diff = q[1:, 9:12] - layout["pivot"]
        measured = np.copysign(np.linalg.norm(diff, axis=1), diff[:, 0])
        angle = np.degrees(
            2 * np.arcsin(np.minimum(1, np.linalg.norm(q[1:, 13:15], axis=1)))
        )
        need(np.allclose(angle, tilt[ends], atol=1e-10, rtol=0), "cup orientation")
    elif kind == "lever":
        dist = vel = math.radians(5) * layout["length"]
        measured = (q[1:, -1] - layout["goal"]) * layout["length"] * layout["direction"]
    else:
        measured = q[1:, 9] - layout["distance"]
    need(np.allclose(measured, error[ends], atol=1e-10, rtol=0), "object geometry")
    good = (
        ~touching
        & (abs(error) <= dist)
        & (abs(speed) <= vel)
        & (forces <= 15)
        & (tilt <= 12)
    )
    good[: first if first is not None else n] = False
    hold = 60
    if r["role"] == "support":
        verify_feedback(r, obs)
    else:
        need("feedback" not in r, "scored feedback")
    if kind != "lever" and r["role"] != "reference":
        drive_check(r, obs, action)
    if pin_fields:
        good &= detent_check(r, q, ends, error, forces, tool, mechanics)
        hold = 61
    index = np.arange(1, n + 1)
    duration = index - np.maximum.accumulate(np.where(good, 0, index))
    need(
        not np.any(duration[:-1] >= hold)
        and (duration[-1] >= hold) == r["safe_success"] == (reason == "success")
        and (r["unsafe"] or r["stable_steps"] == duration[-1]),
        "detached hold",
    )


def first_true(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def probe_features(obs, stroke):
    """Infer the pulse boundaries from observed positions and force alone."""
    f = obs[:, 9]
    tcp = obs[:, :3]
    direction = obs[0, 6:8] - obs[0, 3:5]
    direction /= np.linalg.norm(direction)
    c = first_true(f > 0.04)
    t = rest = None
    ticks = np.arange(len(f))
    if c is not None:
        motion = (tcp[:, :2] - tcp[c, :2]) @ direction
        t = first_true(
            (ticks >= c)
            & ((motion >= stroke) | (ticks >= 50) | (ticks >= c + 22) | (f > 10))
        )
        if t is not None:
            target = tcp[t] - 0.017 * np.r_[direction, 0.0]
            rest = first_true(
                (ticks >= t) & (np.linalg.norm(tcp - target, axis=1) < 0.002)
            )
    features = dict(
        contact_tick=c,
        release_tick=t,
        rest_tick=rest,
        safety_margin_n=float(15 - f.max()),
        valid=False,
    )
    if rest is None or t - c < 3 or len(f) - rest < 8:
        return features
    tip = obs[:, 3:5] @ direction
    origin = tip[:c].mean()
    onset = first_true(tip[c:] > origin + max(0.0007, 3 * tip[:c].std()))
    span = min(6, t - c)
    speed = (motion[t] - motion[t - span]) / (0.05 * span)
    if onset is None or speed <= 0.006:
        return features
    residuals = [
        tip[c + 1 + j : t + 1 + j] - origin - motion[c + 1 : t + 1] for j in range(1, 6)
    ]
    lag = 1 + int(np.argmin(np.linalg.norm(residuals, axis=1)))
    displacement = tip[-3:].mean() - tip[t + lag]
    x, y = motion[c : t + 1], f[c : t + 1]
    slope = (x - x.mean()) @ (y - y.mean()) / ((x - x.mean()) @ (x - x.mean()))
    residual = y - y.mean() - slope * (x - x.mean())
    features.update(
        post_release_disp=displacement,
        raw_disp=tip[-3:].mean() - tip[t],
        release_speed=speed,
        lag_s=0.05 * lag,
        stop_lag_est=displacement / speed,
        onset_s=0.05 * onset,
        stroke_m=x[-1],
        contact_force_profile=dict(
            start_peak=y[:3].max(),
            steady=np.median(y[2:]),
            slope=slope,
            rmse=np.linalg.norm(residual) / np.sqrt(len(residual)),
            knots=[a.mean() for a in np.array_split(residual, 3)],
        ),
        valid=bool(x[-1] > 0.005 and np.all(f[-7:] < 0.04)),
    )
    return features


def same(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(same(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(same(a, b) for a, b in zip(actual, expected))
        )
    if isinstance(expected, (float, np.floating)):
        return isinstance(actual, (int, float, np.floating)) and math.isclose(
            actual, expected, abs_tol=1e-9, rel_tol=1e-9
        )
    return actual == expected


def verify_feedback(r, obs):
    p = r["program"]
    need(
        set(p) == {"stroke", "speed"}
        and 0.01 <= p["stroke"] <= 0.032
        and 0.003 <= p["speed"] <= 0.006,
        "probe program",
    )
    features = probe_features(obs, p["stroke"])
    rest = features["rest_tick"]
    complete = rest is not None and len(obs) == rest + 8 and not r["unsafe"]
    need(complete == (r["reason"] == "probe_complete"), "probe timing")
    features["valid"] &= complete and r["contact"] and r["detached"]
    features["source"] = r["id"]
    need(same(r["feedback"], features), "probe feedback")


def verify_lock(path, manifest, freeze, receipt):
    """Check the one local receipt and both independent append-only witnesses."""
    name = "sealed_lock.json"
    lock = obj(path / name)
    split = manifest["plan"]["sealed"]
    need(
        lock["split"] == split
        and lock["freeze_sha"] == sha((path / "freeze.json").read_bytes())
        and freeze["manifest_sha"] == sha((path / "manifest.json").read_bytes()),
        "unseal binding",
    )
    need(
        manifest["time"] < freeze["time"] < lock["time"] < receipt["time"],
        "unseal chronology",
    )
    fingerprint = sha((path / name).read_bytes())
    need(receipt["mirrors"] == [fingerprint, fingerprint], "unseal witnesses")
    need(
        len(list(path.glob("sealed_lock*.json"))) == 1
        and not list(path.glob("opened-*.json")),
        "multiple openings",
    )
    if path.parent.name == "rsi-v7-2" and path.parent.parent.name == "logs":
        library = path.parents[2] / "skill_library" / "v7_2"
        for directory in (path.parent, library):
            guard = directory / f"opened-{split}.json"
            need(
                guard.is_file() and sha(guard.read_bytes()) == fingerprint,
                "global unseal guard",
            )
        need(lock["run"] == path.name, "run identity")
    return lock


def verify_policy(source):
    """Reject access to host metadata, privileged modules and ambient state."""
    forbidden = {
        "seed",
        "kind",
        "case",
        "layout",
        "delay",
        "robot",
        "robot_id",
        "mass",
        "friction",
        "damping",
        "stratum",
        "qpos",
        "qvel",
        "sensor_seed",
        "stamp",
        "mechanics",
        "first_crossing",
        "trace",
        "arm",
        "split",
        *KINDS,
    }
    denied = {
        "open",
        "exec",
        "eval",
        "getattr",
        "globals",
        "locals",
        "__import__",
        "compile",
        "vars",
        "load",
        "save",
        "savez",
        "fromfile",
        "tofile",
        "loadtxt",
        "savetxt",
    }
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            need(node.value not in forbidden, "privileged feature")
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            need(
                (name not in denied or (name == "load" and isinstance(node, ast.Name)))
                and name not in forbidden
                and (not name.startswith("__") or name == "__init__"),
                "privileged policy access " + name,
            )
        if isinstance(node, ast.Import):
            need(all(a.name == "numpy" for a in node.names), "policy import")
        if isinstance(node, ast.ImportFrom):
            need(
                node.module == "v7.student"
                and node.level == 2
                and all(
                    a.name in {"bound", "Controller", "program", "constant"}
                    for a in node.names
                ),
                "policy dependency",
            )


def sampling_frame(plan):
    """Enumerate expected split identities only. Never request a sampled layout."""
    seeds = plan
    frame = {}

    def add(split, kind, group, seed, rep):
        need(seed not in frame, "split overlap")
        frame[seed] = (split, kind, group, rep)

    for split in ("grid", "dev", "promo", "sealed"):
        bases = seeds[split] if split in ("dev", "promo") else {None: seeds[split]}
        repeats = {"grid": 2, "sealed": 8}.get(split, 3)
        if split in ("dev", "promo"):
            need(set(bases) == set(CHAINS), "chain count")
        for chain, base in bases.items():
            name = f"{split}/{chain}" if chain else split
            for k, kind in enumerate(KINDS if split == "sealed" else KINDS[:-1]):
                for j, group in enumerate(STRATA):
                    for i in range(repeats):
                        add(name, kind, group, base + k * 100 + j * 10 + i, i)
    for k, kind in enumerate(("slide", "lever", "cup")):
        for i in range(3):
            add("old", kind, "old", seeds["old"] + 100 * k + i, i)
    return frame


def verify_configuration(row, frame):
    seed, group, kind = row["seed"], row["stratum"], row["kind"]
    split, task, stratum, i = frame[seed]
    need((row["split"], kind, group) == (split, task, stratum), "registration mismatch")
    units = ("unit-46", "unit-18", "unit-73")
    device = units[i % 3] if group != "unfamiliar" else f"unseen-{seed}"
    delay = ((3, 5, 3) if group == "drift" else (1, 3, 5))[i % 3]
    if split == "old":
        device, delay = units[0], 1
        mass, friction, damping = 0.16, 0.22, 0.2 if kind == "cup" else 2.5
    else:
        bounds = {
            "drawer": ((0.22, 0.52), (0.2, 0.8), (2.0, 7.0)),
            "cup": ((0.12, 0.30), (0.12, 0.34), (0.01, 0.35)),
        }.get(kind, ((0.24, 0.42), (0.045, 0.12), (1.3, 2.2)))
        rng = np.random.default_rng(seed)
        mass, friction, damping = [float(rng.uniform(a, b)) for a, b in bounds]
    c = dict(
        kind=kind,
        seed=seed,
        delay=delay,
        mass=mass,
        friction=friction,
        damping=damping,
        stick=0.0,
        robot=device,
    )
    key = sha(json.dumps(c, sort_keys=True, separators=(",", ":")).encode())
    need(key == row["case"], "configuration identity")
    return c


def fitted(samples, prior, policy):
    """Independent scalar ridge solution and local residual selection."""
    slope = sum(s["release_speed"] * s["post_release_disp"] for s in samples) / (
        0.00004 + sum(s["release_speed"] ** 2 for s in samples)
    )
    lag = float(np.median([s["lag_s"] for s in samples]))
    calibration = "unknown" if prior is None else "reject"
    if prior is not None and abs(lag - prior) <= policy["consistency"]:
        calibration = "keep"
        lag += policy["blend"] * (prior - lag)
    signal = samples[-1]["contact_force_profile"]
    local = signal["rmse"] > policy["local"]
    delta = signal["knots"][-1] if local else 0.0
    load = (signal["steady"] + delta) / 8
    risk = 1 - min(s["safety_margin_n"] for s in samples) / 15
    return dict(
        slope=slope,
        lag=lag,
        calibration=calibration,
        risk=min(1.0, max(0.0, risk, load)),
        residual=dict(
            family="piecewise" if local else "linear",
            rmse=signal["rmse"],
            threshold=policy["local"],
            delta_n=delta,
        ),
        sources=[s["source"] for s in samples],
    )


def response(model, p, hand):
    if model is None:
        return dict(
            speed=0.004,
            crawl=0.004,
            margin=0.008,
            tracking=0.0,
            lag=0.0,
            gain=0.0,
            mode="fixed",
        )
    slope = model["slope"]
    if hand:
        change = 0.001 if slope > 0.035 else -0.0011 if slope < -0.035 else 0.0
        return dict(
            speed=0.005,
            crawl=0.004,
            lag=model["lag"],
            margin=p["guard"] + change,
            tracking=0.0,
            gain=0.0,
            mode="response",
        )
    pressure = p["risk"] * model["risk"]
    gain = slope * p["coast" if slope > 0 else "rebound"]
    return dict(
        speed=max(0.004, p["cruise"] - 0.001 * pressure),
        crawl=max(0.0033, p["crawl"] - 0.0008 * pressure),
        lag=model["lag"],
        margin=p["guard"],
        tracking=p["tracking"],
        gain=min(0.05, max(-0.045, gain)),
        mode="response",
    )


def verify_learning(d, support):
    x, trace, spec = d["inputs"], d["decision"], d["spec"]
    need(
        set(trace) == {"samples", "first", "updates", "route", "model"},
        "decision fields",
    )
    if d["kind"] == "lever":
        need(
            x == {}
            and not support
            and trace
            == dict(
                route="retain", first=d["final"], updates=[], samples=0, model=None
            ),
            "legacy adaptation",
        )
        return
    need(
        set(x) == {"distance", "time", "tau", "ci", "uncertainty"}
        and x["time"] == 0
        and 0.02 < x["distance"] < 0.15
        and np.isfinite(x["uncertainty"])
        and (
            (x["tau"] is None and x["ci"] is None)
            or (
                x["tau"] is not None
                and len(x["ci"]) == 2
                and x["ci"][0] <= x["tau"] <= x["ci"][1]
            )
        ),
        "privileged policy input",
    )
    mode = spec["mode"]
    need(trace["route"] == mode, "policy mode")
    if mode == "fixed":
        need(
            not support
            and trace["first"] == spec["program"] == d["final"]
            and trace["model"] is None
            and not trace["updates"]
            and trace["samples"] == 0,
            "fixed adaptation",
        )
        return
    need(
        mode in ("learn", "hand")
        and len(support) in (1, 2)
        and abs(x["distance"] - support[0]["_distance"]) < 1e-10,
        "initial public packet",
    )
    hand = mode == "hand"
    p = (
        dict(
            stroke=0.020,
            speed=0.0045,
            dual=False,
            guard=0.0024,
            consistency=0.045,
            blend=0.15,
            local=0.85,
        )
        if hand
        else spec["policy"]
    )
    accepted = []
    model = None
    need(
        len(trace["updates"]) == len(support)
        and trace["first"] == support[0]["program"],
        "support updates",
    )
    for i, (r, u) in enumerate(zip(support, trace["updates"], strict=True)):
        need(set(u) == {"pulse", "source", "accepted", "model"}, "update fields")
        pulse = (
            dict(stroke=p["stroke"], speed=p["speed"])
            if i == 0
            else dict(
                stroke=max(0.010, p["stroke"] * 0.8),
                speed=max(0.003, p["speed"] * 0.75),
            )
        )
        f = r["feedback"]
        need(
            r["program"] == u["pulse"] == pulse
            and u["source"] == f["source"] == r["id"]
            and u["accepted"] == f["valid"],
            "support source",
        )
        if f["valid"]:
            accepted.append(f)
            model = fitted(accepted, x["tau"], p)
        need(same(u["model"], model), "support fit")
        retry = (
            i == 0
            and p["dual"]
            and f["valid"]
            and (abs(f["post_release_disp"]) <= p["early"])
        )
        need(retry == (i + 1 < len(support)), "support retry")
    need(
        trace["samples"] == len(accepted)
        and same(trace["model"], model)
        and same(d["final"], response(model, p, hand)),
        "unexplained adaptation",
    )


def cost(rows, online):
    """Include retries, external validation and both scored episodes."""
    roles = [(r["role"], r["index"]) for r in rows]
    need(
        3 <= len(rows) <= 5
        and roles
        == [("support", j) for j in range(len(rows) - 3)]
        + [("validation", 10), ("eval", 20), ("eval", 21)],
        "episode protocol",
    )
    probe = rows[:-3]
    timeout = any(r["reason"] == "timeout" for r in probe)
    unsafe = any(r["unsafe"] for r in rows)
    full = not unsafe and all(r["safe_success"] for r in rows[-3:])
    strict = full and not timeout
    adapt = sum(r["steps"] for r in probe)
    validation = rows[-3]["steps"]
    evaluation = rows[-2]["steps"] + rows[-1]["steps"]
    total = adapt + validation + evaluation
    need(total <= BUDGET, "cost overrun")
    return dict(
        strict=int(strict),
        full=int(full),
        unsafe=int(unsafe),
        probe_timeout=int(timeout),
        force=int(any(r["peak_n"] > 15 for r in rows)),
        first_force=int(rows[0]["peak_n"] > 15),
        online=int(online),
        adapt=adapt,
        validation=validation,
        eval_steps=evaluation,
        total=total,
        charge=total if strict else BUDGET,
    )


def verify_decision(d, rows):
    need(
        [r["id"] for r in rows] == d["episode_ids"]
        and all(all(r[k] == d[k] for k in TAGS) for r in rows),
        "crossed episode",
    )
    metrics = cost(rows, d["decision"]["samples"] > 0)
    verify_learning(d, rows[:-3])
    need(all(r["program"] == d["final"] for r in rows[-3:]), "post-validation update")
    metrics.update({k: d[k] for k in TAGS})
    need(metrics == d["metrics"], "configuration metrics")
    return metrics


def check_layout(r, c):
    layout = r["layout"]
    need(layout["delay"] == c["delay"], "delay mismatch")
    if c["kind"] == "lever":
        return
    need(
        all(
            layout[k] == c[k]
            for k in ("mass", "friction", "damping", "stick", "kind", "seed")
        ),
        "mechanical configuration",
    )
    pose = c["seed"] * 100 + r["index"]
    stroke = {0: 0.076, 1: 0.087, 10: 0.074, 20: 0.098, 21: 0.103}[r["index"]]
    rng = np.random.default_rng(pose)
    x, y = rng.uniform(0.35, 0.39), rng.uniform(-0.055, 0.055)
    need(
        layout["index"] == pose
        and layout["distance"] == stroke
        and layout["start"] == [x, y, 0.17]
        and layout["pivot"] == [x + stroke, y, 0.17]
        and layout["sensor_seed"] == rng.integers(2**32)
        and layout["noise"] == np.random.default_rng(c["seed"]).uniform(0.0001, 0.0005),
        "unregistered pose",
    )


def check_table(path, rows):
    expected = {(r["case"], r["arm"]): {k: str(v) for k, v in r.items()} for r in rows}
    for actual in table(path):
        need(
            actual == expected.pop((actual["case"], actual["arm"]), None),
            f"table mismatch {path.name}",
        )
    need(not expected, f"short table {path.name}")


CANDIDATES = ("refit", "cautious", "rapid")
GRID = tuple(f"grid-{i}" for i in range(9))


def check_groups(decisions, frame, freeze, lock, receipt):
    required = {
        "grid": GRID,
        "dev": ("U0",),
        "promo": ("U0", *CANDIDATES),
        "old": ("U0", *CHAINS),
        "sealed": ARMS,
    }
    remaining = {
        (seed, a)
        for seed, (split, *_) in frame.items()
        for a in required[split.split("/")[0]]
    }
    assignments = {}
    priors = {}
    configurations = {}
    for d in decisions:
        seed, arm, split = d["seed"], d["arm"], d["split"]
        need((seed, arm) in remaining, "unplanned or repeated decision")
        remaining.remove((seed, arm))
        case = verify_configuration(d, frame)
        configurations[seed] = case
        need(
            assignments.setdefault(seed, (d["inputs"], d["knowledge"]))
            == (d["inputs"], d["knowledge"]),
            "unequal prior knowledge",
        )
        if case["kind"] != "lever":
            # Also check the fixed arm, which never requests a support trace.
            pose = np.random.default_rng(seed * 100)
            pose.uniform(0.35, 0.39)
            pose.uniform(-0.055, 0.055)
            sensor = np.random.default_rng(pose.integers(2**32))
            sigma = np.random.default_rng(seed).uniform(0.0001, 0.0005)
            jitter = sensor.normal(0, sigma, (6, 2, 3))[5 - case["delay"]]
            distance = np.linalg.norm(jitter[0, :2] - jitter[1, :2] + [0.076, 0.0])
            need(
                abs(d["inputs"]["distance"] - distance) < 1e-10,
                "public initial markers",
            )
            unit = case["robot"] if case["robot"].startswith("unit-") else "unknown"
            prior = [
                d["knowledge"],
                *(d["inputs"][k] for k in ("tau", "ci", "uncertainty")),
            ]
            need(priors.setdefault(unit, prior) == prior, "task-specific knowledge")
        if split == "sealed":
            need(lock["time"] <= d["time"] <= receipt["time"], "sealed decision timing")
        else:
            if split == "old":
                need(freeze["time"] < d["time"] < lock["time"], "regression timing")
            else:
                need(d["time"] < freeze["time"], "development after freeze")
        if split in ("old", "sealed") or arm == "U0":
            need(d["spec"] == freeze["arms"][arm], "changed arm")
    need(not remaining, "missing decision")
    return configurations


def ledgers(path, plan, freeze, lock, receipt):
    frame = sampling_frame(plan)
    with (path / "decisions.jsonl").open() as f:
        decisions = list(map(json.loads, f))
    cases = check_groups(decisions, frame, freeze, lock, receipt)
    episodes = {}
    budget = defaultdict(lambda: dict(episodes=0, steps=0))
    layouts = {}
    references = {}
    with (path / "episodes.jsonl").open() as f:
        for r in map(json.loads, f):
            k, split = r["id"], r["split"]
            need(k not in episodes, "duplicate episode")
            physical(path, r)
            episodes[k] = r
            budget[split]["episodes"] += 1
            budget[split]["steps"] += r["steps"]
            if split == "fixture":
                need(
                    r["seed"] not in frame
                    and r["role"] == "reference"
                    and r["arm"] not in references
                    and r["kind"] == "cam_detent"
                    and r["case"] == digest(r["layout"])
                    and not r["program"],
                    "fixture leakage",
                )
                references[r["arm"]] = r
            else:
                check_layout(r, cases[r["seed"]])
                need(
                    layouts.setdefault((r["case"], r["index"]), r["layout"])
                    == r["layout"],
                    "unpaired layout",
                )
    need(
        set(p.name for p in (path / "traces").iterdir())
        == {k + ".npz" for k in episodes},
        "orphan traces",
    )
    members = Counter(k for d in decisions for k in d["episode_ids"])
    need(
        members == Counter(k for k, r in episodes.items() if r["split"] != "fixture"),
        "orphan, reused or reference episodes",
    )
    groups = defaultdict(list)
    training = defaultdict(list)
    for d in decisions:
        rows = [episodes[k] for k in d["episode_ids"]]
        m = verify_decision(d, rows)
        groups[d["split"]].append(m)
        if d["split"].startswith("dev/"):
            trace = d["decision"]
            training[d["split"].split("/")[1]].append(
                dict(
                    public=d["inputs"],
                    support=[r["feedback"] for r in rows[:-3]],
                    first=trace["first"],
                    steps=m["total"],
                    unsafe=m["unsafe"],
                    strict=m["strict"],
                    model=trace["model"],
                )
            )
    actual = dict(
        episodes=len(episodes),
        steps=sum(r["steps"] for r in episodes.values()),
        by_split=budget,
    )
    need(actual == obj(path / "budget.json"), "experiment cost")
    check_table(path / "stage3_sealed_results.csv", groups["sealed"])
    check_table(path / "promo.csv", [m for a in CHAINS for m in groups["promo/" + a]])
    audit_probes(path, episodes)
    verify_cold(path, episodes, decisions, freeze)
    check_table(path / "old_skill_regression.csv", groups["old"])
    return decisions, groups, references, actual, training


def drive_check(r, obs, action):
    """Vector replay of approach, pulse, task drive, and withdrawal."""
    p, n = r["program"], len(obs)
    pulse = r["role"] == "support"
    tcp, tip, pivot = obs[:, :3], obs[:, 3:6], obs[:, 6:9]
    axis = (pivot[0] - tip[0]) * [1.0, 1.0, 0.0]
    axis /= np.linalg.norm(axis)
    start = tip[0]
    near = start - 0.043 * axis
    out = np.empty_like(action)
    caps = np.full(n, 0.008)
    times = np.arange(n)
    begin = 0
    for point in (near + [0, 0, 0.045], near):
        approach = point - tcp
        reached = first_true(
            (times >= begin) & (np.linalg.norm(approach, axis=1) <= 0.0038)
        )
        end = n if reached is None else reached
        out[begin:end] = approach[begin:end]
        begin = end

    remaining = (pivot - tip) @ axis
    gap = (start - tcp) @ axis
    contact = first_true((obs[:, 9] > 0.04) & (times >= begin))
    cap = (
        0.0048
        if pulse
        else min(p["speed"], {10: 0.0073, 20: 0.0043, 21: 0.0077}[r["index"]])
    )
    speed = np.where(gap > 0.036, 0.00185, min(0.0048, cap))
    release = None
    if contact is not None:
        if pulse:
            speed[contact:] = p["speed"]
        else:
            speed[contact:] = np.where(
                remaining[contact:] < 0.03, min(cap, p["crawl"]), cap
            )
            i = times[contact + 7 :]
            v = np.maximum(0.0, (remaining[i - 6] - remaining[i]) / 0.3)
            lag = max(1, round(p["lag"] / 0.05))
            correction = p["tracking"] * (gap[i - lag] - gap[i] - v * p["lag"])
            threshold = p["margin"] + v * (p["lag"] + p["gain"]) + correction
            at = first_true(remaining[i] <= threshold)
            if at is not None:
                release = dict(
                    tick=int(i[at]),
                    v=v[at],
                    left=remaining[i[at]],
                    threshold=threshold[at],
                )
        if gap[contact] > 0.035:
            slow = np.minimum(0.0024, 0.0018 + 0.0001 * times[: n - contact])
            if pulse:
                slow = np.minimum(slow, 0.63 * p["speed"])
            speed[contact:] = np.minimum(speed[contact:], slow)
    if not pulse:
        need(same(r["release"], release), "release rule")
    t = (
        r["feedback"]["release_tick"]
        if pulse
        else (None if release is None else release["tick"])
    )
    stop = n if t is None else t
    approach = 0.45 * (start - tcp) + np.outer(speed - 0.45 * gap, axis)
    out[begin:stop] = approach[begin:stop]
    caps[begin:stop] = speed[begin:stop]
    if stop < n:
        out[stop:] = tcp[stop] - tcp[stop:] - (0.017 if pulse else 0.045) * axis
    ratio = caps / np.maximum(1e-9, np.linalg.norm(out, axis=1))
    out *= np.minimum(ratio, 1.0)[:, None]
    need(np.allclose(action, out, atol=1e-10, rtol=0), "command outside public policy")


def promotion(rows):
    """Break exact ties in the registered order, including retaining U0."""
    scores = {}
    unsafe = {}
    for name in ("U0", *CANDIDATES):
        subset = [m for m in rows if m["arm"] == name]
        scores[name] = [
            sum(m["strict"] for m in subset),
            -sum(m["total"] for m in subset),
        ]
        unsafe[name] = sum(m["unsafe"] for m in subset)
    winner = max((a for a in scores if unsafe[a] <= unsafe["U0"]), key=scores.get)
    verdicts = {
        a: dict(
            score=scores[a],
            unsafe=unsafe[a],
            eligible=unsafe[a] <= unsafe["U0"] and scores[a] > scores["U0"],
        )
        for a in CANDIDATES
    }
    return dict(
        base=scores["U0"],
        unsafe=unsafe["U0"],
        verdicts=verdicts,
        winner=winner,
        promoted=winner != "U0",
    )


def candidates(dev, seed, parent):
    """Recompute the Dev-only sufficient statistics and proposal family."""
    valid = [e["support"][0] for e in dev if e["support"][0]["valid"]]
    need(len(valid) >= len(dev) // 2, "too few support observations")
    signed = np.array([s["post_release_disp"] for s in valid])
    spread = float(
        np.std(
            [
                abs(e["model"]["lag"] - e["public"]["tau"])
                for e in dev
                if e["model"] and e["public"]["tau"] is not None
            ]
        )
    )
    noise = float(np.median([f["contact_force_profile"]["rmse"] for f in valid]))
    risk = sum(d["unsafe"] for d in dev) / len(dev)
    summary = dict(
        risk=risk,
        spread=spread,
        force_rmse=noise,
        valid=len(valid),
        positive=float(np.mean(signed > 0.0006)),
        rebound=float(np.mean(signed < -0.001)),
    )
    changes = np.random.default_rng(seed).uniform(-1, 1, 7) * [
        0.005,
        0.06,
        0.0007,
        0.0002,
        0.001,
        0.0002,
        0.00015,
    ]
    central = dict(
        parent,
        consistency=np.clip(spread + changes[0], 0.022, 0.049),
        blend=0.12,
        early=np.clip(np.percentile(abs(signed), 65), 0.001, 0.006),
        local=max(0.20, noise + changes[1]),
        tracking=0.9,
        risk=0.55 + min(0.40, 2 * risk),
        guard=min(0.00345, 0.00265 + 0.004 * risk),
        coast=0.68 + 0.3 * summary["positive"],
        rebound=0.2 + 0.45 * summary["rebound"],
    )
    params = dict(
        refit=central,
        cautious=dict(
            central,
            stroke=0.018 + changes[2],
            speed=0.0047 + changes[3],
            dual=False,
            crawl=0.00385,
            cruise=0.0058,
            guard=min(0.0036, central["guard"] + 0.0003),
        ),
        rapid=dict(
            central,
            stroke=0.020 + changes[4],
            speed=0.005 + changes[5],
            dual=False,
            cruise=0.0064 + changes[6],
            crawl=0.0042,
            guard=central["guard"] - 0.00012,
        ),
    )
    return summary, params


def grid_winner(rows):
    def score(arm):
        group = [r for r in rows if r["arm"] == arm]
        return sum(m["strict"] for m in group), -sum(m["total"] for m in group)

    return max(GRID, key=score)


def integrity(path, manifest, freeze, receipt):
    def checksum(name, expected):
        need(
            Path(name).is_relative_to(".") and ".." not in Path(name).parts,
            "archive path",
        )
        need(sha((path / name).read_bytes()) == expected, "changed " + name)

    checksum("stage2_5chain_lineage.json", freeze["lineage_sha"])
    checksum("stage2_parent_child_diffs.json", freeze["diffs_sha"])
    checksum("episodes.jsonl", receipt["episodes_sha"])
    checksum("decisions.jsonl", receipt["decisions_sha"])
    checksum("budget.json", receipt["budget_sha"])
    checksum("recount.py", manifest["source"]["recount.py"])
    pre = obj(path / "preflight.json")
    checksum("freeze.json", pre["freeze_sha"])
    checksum("cold.json", pre["cold"])
    need(
        freeze["time"] < pre["time"] < obj(path / "sealed_lock.json")["time"],
        "preflight timing",
    )
    for key in ("episodes", "decisions"):
        prefix = hashlib.sha256()
        sealed = False
        with (path / (key + ".jsonl")).open("rb") as f:
            for line in f:
                if json.loads(line)["split"] == "sealed":
                    sealed = True
                else:
                    need(not sealed, "development after test")
                    prefix.update(line)
        need(prefix.hexdigest() == pre[key], "preflight " + key)
    for name, h in manifest["source"].items():
        checksum("source/" + name, h)
    for name in ("learner.py", "probe.py"):
        need(name in manifest["source"], "unregistered policy")
        verify_policy((path / "source" / name).read_bytes())
    for name, h in freeze["library"].items():
        checksum("knowledge/" + name, h)
    files = {
        str(f.relative_to(path / "knowledge"))
        for f in (path / "knowledge").rglob("*")
        if f.is_file()
    }
    need(files == freeze["library"].keys(), "unregistered library entries")


def lineage_check(path, plan, freeze, decisions, groups, training):
    library = path / "knowledge"
    parent = plan["parent"]
    arms = freeze["arms"]
    need(
        set(arms) == set(ARMS)
        and arms["U0"] == dict(mode="learn", policy=parent)
        and arms["hand"] == dict(mode="hand")
        and obj(library / "U0.json") == parent,
        "frozen controls",
    )
    grid = plan["grid_specs"]
    name = grid_winner(groups["grid"])
    need(
        set(grid) == set(GRID)
        and freeze["fixed_name"] == name
        and arms["fixed"] == grid[name]
        and all(d["spec"] == grid[d["arm"]] for d in decisions if d["split"] == "grid"),
        "fixed selection",
    )
    lineage = obj(path / "stage2_5chain_lineage.json")
    differences = obj(path / "stage2_parent_child_diffs.json")
    need(set(lineage) == set(differences) == set(CHAINS), "lineage count")
    for chain in CHAINS:
        rec = lineage[chain]
        dev = [d for d in decisions if d["split"] == "dev/" + chain]
        promo = [d for d in decisions if d["split"] == "promo/" + chain]
        need(
            rec["chain"] == chain
            and rec["parent"] == digest(parent)
            and set(rec["dev"]) == {d["case"] for d in dev}
            and set(rec["promo"]) == {d["case"] for d in promo}
            and len(rec["dev"]) == len(rec["promo"]) == 27,
            "lineage groups",
        )
        need(
            max(d["time"] for d in dev) < rec["time"] < min(d["time"] for d in promo)
            and max(d["time"] for d in promo) < rec["selected_at"] < freeze["time"],
            "proposal timing",
        )
        with (library / chain / "experience.jsonl").open() as f:
            need(list(map(json.loads, f)) == training[chain], "Dev provenance")
        summary, params = candidates(training[chain], plan["dev"][chain] + 800, parent)
        need(same(rec["candidates"], params), "unexplained proposal")
        need(same(rec["evidence"], summary), "Dev evidence")
        proposal = obj(path / (chain + "-proposal.json"))
        need(
            proposal
            == {
                k: rec[k]
                for k in (
                    "chain",
                    "seed",
                    "time",
                    "dev",
                    "experience",
                    "evidence",
                    "candidates",
                    "parent",
                )
            }
            and rec["experience"]
            == sha((library / chain / "experience.jsonl").read_bytes())
            and rec["seed"] == plan["dev"][chain] + 800,
            "proposal provenance",
        )
        policies = dict(U0=parent, **rec["candidates"])
        for d in promo:
            need(
                d["spec"] == dict(mode="learn", policy=policies[d["arm"]]),
                "promotion policy",
            )
        verdict = promotion(groups["promo/" + chain])
        need(all(rec[k] == v for k, v in verdict.items()), "promotion")
        selected = policies[verdict["winner"]]
        need(
            rec["selected"] == obj(library / chain / "U1.json") == selected
            and arms[chain] == dict(mode="learn", policy=selected),
            "selected policy",
        )
        pairs = {(d["case"], d["arm"]): d for d in promo}
        diffs = differences[chain]
        need(
            len(diffs) == 27 and {r["case"] for r in diffs} == set(rec["promo"]),
            "diff groups",
        )
        for diff in diffs:
            for label, arm in (("U0", "U0"), ("U1", verdict["winner"])):
                d = pairs[diff["case"], arm]
                view = dict(
                    first=d["decision"]["first"],
                    final=d["final"],
                    updates=d["decision"]["updates"],
                    episode_ids=d["episode_ids"],
                )
                need(
                    diff["inputs"] == d["inputs"] and diff[label] == view, "policy diff"
                )
            need(
                diff["changed"] == (diff["U0"]["first"] != diff["U1"]["first"]),
                "change flag",
            )
    return {a: lineage[a]["winner"] for a in CHAINS}


def audit_probes(path, episodes):
    probes = {
        k: r
        for k, r in episodes.items()
        if r["role"] == "support" and r["split"].startswith("dev/")
    }
    need(
        not any(r["reason"] == "timeout" for r in probes.values())
        and sum(r["feedback"]["valid"] for r in probes.values()) >= 0.8 * len(probes),
        "Dev probe gate",
    )
    for row in table(path / "stage1_probe_validation.csv"):
        r = probes.pop(row["id"])
        f = r["feedback"]
        expected = {
            k: r[k]
            for k in (
                "id",
                "split",
                "case",
                "kind",
                "index",
                "steps",
                "reason",
                "peak_n",
            )
        }
        expected.update(
            all_contacts_margin_n=15 - r["peak_n"],
            profile=json.dumps(f.get("contact_force_profile"), sort_keys=True),
        )
        expected.update(
            {
                k: f.get(k)
                for k in (
                    "valid",
                    "post_release_disp",
                    "raw_disp",
                    "release_speed",
                    "stop_lag_est",
                    "lag_s",
                    "safety_margin_n",
                )
            }
        )
        need(
            row == {k: ("" if v is None else str(v)) for k, v in expected.items()},
            "Dev probe table",
        )
    need(not probes, "Dev probes missing")


def verify_cold(path, episodes, decisions, freeze):
    cold = obj(path / "cold.json")
    history = cold["history"]
    arms = ["U0", *CHAINS, "U0"]
    need(
        [r["arm"] for r in history] == arms
        and cold["rollback"]
        and cold["extra_steps"] == sum(r["metrics"]["total"] for r in history),
        "cold history",
    )
    for i, record in enumerate(history):
        arm = record["arm"]
        pin = digest(freeze["arms"][arm]["policy"])
        need(
            record["policy"] == pin
            and obj(path / f"head-{i}.json") == dict(arm=arm, pin=pin),
            "deployment pin",
        )
        d = next(
            d
            for d in decisions
            if d["split"] == "old" and d["arm"] == arm and d["seed"] == 7240000
        )
        signatures = [
            [episodes[k][field] for field in ("reason", "steps", "peak_n", "error_m")]
            for k in d["episode_ids"]
        ]
        need(
            record["metrics"] == d["metrics"] and signatures == record["signatures"],
            "cold replication",
        )


def audit(path: Path):
    path = Path(path).resolve()
    manifest = obj(path / "manifest.json")
    plan = manifest["plan"]
    freeze, receipt = obj(path / "freeze.json"), obj(path / "receipt.json")
    need(
        plan["bootstrap"] == REPLICATES
        and plan["bootstrap_seed"] == BOOTSTRAP_SEED
        and plan["sealed"] == 7250000
        and plan["budget"] == BUDGET
        and plan["probe_cap"] == 650
        and plan["max_steps"] == 1600
        and plan["force_n"] == 15
        and plan["tilt_deg"] == 12
        and plan["control_hz"] == 20
        and plan["physics_hz"] == 200,
        "registered parameters",
    )
    lock = verify_lock(path, manifest, freeze, receipt)
    integrity(path, manifest, freeze, receipt)
    decisions, groups, references, budget, training = ledgers(
        path, plan, freeze, lock, receipt
    )
    need(
        set(references) == {"success", "early", "late", "slow"}
        and references["success"]["safe_success"]
        and not references["early"]["safe_success"]
        and references["late"]["reason"] == "force_limit"
        and references["slow"]["reason"] == "timeout",
        "independent reference",
    )
    promoted = lineage_check(path, plan, freeze, decisions, groups, training)
    effects = resample(groups["sealed"])
    check_effects(path, effects)
    return dict(
        verified=True,
        episodes=budget["episodes"],
        steps=budget["steps"],
        sealed_configurations=len({r["case"] for r in groups["sealed"]}),
        arms=len(ARMS),
        lock=lock["time"],
        bootstrap=REPLICATES,
        paired_intervals=len(effects),
        cold_extra_steps=obj(path / "cold.json")["extra_steps"],
        public_replay_verified=True,
        winners=promoted,
        strict_vs_U0=effects["all", "pooled", "U0", "strict"],
        full_vs_U0=effects["all", "pooled", "U0", "full"],
        steps_vs_U0=effects["all", "pooled", "U0", "steps"],
    )


if __name__ == "__main__":
    directory = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    )
    print(json.dumps(audit(directory), allow_nan=False, indent=2))
