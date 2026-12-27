"""Portable archive auditor. Requires Python 3.10+ and NumPy only."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import math
from statistics import mean
import numpy as np


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def account(rows):
    def bill(group):
        return dict(
            episodes=len(group),
            steps=sum(r["steps"] for r in group),
            overloads=sum(r["peak_n"] > 15 for r in group),
            tilts=sum(r["tilt_deg"] > 12 for r in group),
            reasons=dict(Counter(r["reason"] for r in group)),
        )

    return dict(
        bill(rows),
        by_phase={
            k: bill([r for r in rows if r["phase"] == k])
            for k in sorted({r["phase"] for r in rows})
        },
        teacher_steps=0,
    )


def verify_physics(path, r):
    trace = path / r["trace"]
    need(
        trace.parent == path / "traces" and sha(trace) == r["trace_sha256"],
        "trace hash",
    )
    with np.load(trace, allow_pickle=False) as f:
        force = f["forces"]
        contacts = f["contact"]
        checks = f["checks"]
        q = f["qpos"]
        action = f["action"]
    n = r["steps"]
    need(
        len(force) == n
        and checks.shape == (n, 3)
        and len(q) == len(action) + 1
        and len(action) == math.ceil(n / 10)
        and 0 < n <= 1600,
        "sample count",
    )
    need(
        np.isfinite(checks).all()
        and np.isfinite(q).all()
        and np.linalg.norm(action, axis=1).max() <= 0.008000000001,
        "nonfinite or invalid action",
    )
    error, speed, tilt = checks.T
    need(
        np.isclose(error[-1], r["error_m"])
        and np.isclose(speed[-1], r["velocity_m_s"])
        and tilt.max() == r["tilt_deg"]
        and force.max() == r["peak_n"],
        "terminal measurements",
    )
    need(
        bool(len(contacts)) == r["contact"] and (n not in contacts) == r["detached"],
        "contact mismatch",
    )
    need(not (force[:-1] > 15).any() and not (tilt[:-1] > 12).any(), "missed hard stop")
    need((force[-1] > 15) == (r["reason"] == "force_limit"), "force termination")
    if tilt[-1] > 12 and force[-1] <= 15:
        need(r["reason"] == "tilt_limit", "tilt termination")
    a = b = 0.005
    if r["kind"] == "lever":
        a = b = math.radians(5) * r["layout"]["length"]
    if r["kind"] == "cup":
        a, b = 0.010, 0.008
        need(
            np.isclose(
                abs(error[-1]), np.linalg.norm(q[-1, 9:12] - r["layout"]["pivot"])
            ),
            "cup target",
        )
    if r["kind"] in ("drawer", "slide"):
        need(np.isclose(error[-1], q[-1, 9] - r["layout"]["distance"]), "rail target")
    stable = (np.abs(error) <= a) & (np.abs(speed) <= b) & (force <= 15) & (tilt <= 12)
    stable[contacts - 1] = False
    stable[: contacts[0] if len(contacts) else n] = False
    times = np.arange(1, n + 1)
    streak = times - np.maximum.accumulate(np.where(stable, 0, times))
    win = bool(streak[-1] >= 60)
    need(
        not (streak[:-1] >= 60).any()
        and win == r["safe_success"] == (r["reason"] == "success"),
        f"independent judge mismatch {r['id']}",
    )
    if win:
        need(r["stable_steps"] == 60, "stability count")


def stats(group):
    return dict(
        n=len(group),
        wins=sum(r["safe_success"] for r in group),
        sr=mean(r["safe_success"] for r in group),
        steps=sum(r["steps"] for r in group),
        mae_mm=1000 * mean(abs(r["error_m"]) for r in group),
        peak_n=max(r["peak_n"] for r in group),
        tilt_deg=max(r["tilt_deg"] for r in group),
        overloads=sum(r["peak_n"] > 15 for r in group),
        tilts=sum(r["tilt_deg"] > 12 for r in group),
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["role"] != "eval":
            continue
        group = r["kind"]
        if r["phase"] == "backward" and group == "slide" and r["layout"]["delay"] == 1:
            group = "unrelated"
        key = f"{r['day']}/{r['phase']}/{group}/{r['arm']}"
        groups[key].append(r)
    return {k: stats(g) for k, g in groups.items()}


def paired(rows, results, spec):
    held = [r for r in rows if r["phase"] == "heldout" and r["role"] == "eval"]
    cells = defaultdict(list)
    strata = defaultdict(set)
    for r in held:
        cells[r["case"], r["arm"]].append(r)
        strata[r["kind"], r["layout"]["delay"]].add(r["case"])
    arms = sorted({r["arm"] for r in held})
    need(
        len(strata) == 4 and all(len(v) == 6 for v in strata.values()),
        "incorrect strata",
    )
    for cases in strata.values():
        for c in cases:
            layouts = [digest([r["layout"] for r in cells[c, a]]) for a in arms]
            need(
                len(set(layouts)) == 1 and len(cells[c, arms[0]]) == 2,
                "unpaired layouts",
            )
            hashes = {
                results["heldout", c, a]["knowledge"]
                for a in arms
                if a in ("P0+K", "P1", "P2", "frozen")
            }
            need(len(hashes) == 1, "non-identical knowledge")
    estimates = {}
    for task in ("drawer", "cup", "pooled"):
        rng = np.random.default_rng(spec["bootstrap_seed"])
        cases = []
        samples = []
        for (kind, delay), keys in sorted(strata.items()):
            if task in ("pooled", kind):
                samples.append(
                    len(cases)
                    + rng.integers(len(keys), size=(spec["bootstrap"], len(keys)))
                )
                cases.extend(sorted(keys))
        indices = np.concatenate(samples, axis=1)

        def values(a):
            return np.array(
                [
                    [
                        mean(results["heldout", c, a]["success"]),
                        results["heldout", c, a]["charge"],
                        results["heldout", c, a]["steps"],
                        results["heldout", c, a]["met"],
                    ]
                    for c in cases
                ],
                float,
            )

        data = {a: values(a) for a in arms}
        table = {
            a: dict(zip(["sr", "cost", "used", "target_rate"], v.mean(axis=0).tolist()))
            for a, v in data.items()
        }
        pairs = [
            ("P0", "prior"),
            ("P0+L1", "P0"),
            ("P0+K", "P0+L1"),
            ("P0+K", "P0"),
            ("P1", "P0+K"),
            ("P1", "prior"),
        ]
        if "P2" in arms:
            pairs.extend([("P2", "P0+K"), ("P2", "P1"), ("P2", "prior")])
        effects = {}
        for a, b in pairs:
            delta = (data[a] - data[b]) * [100, -1, -1, 100]
            ci = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975], axis=0)
            effects[f"{a} minus {b}"] = {
                k: [float(v), *ci[:, j].tolist()]
                for j, (k, v) in enumerate(
                    zip(
                        ("sr_pp", "cost_saved", "actual_saved", "target_pp"),
                        delta.mean(axis=0),
                    )
                )
            }
        estimates[task] = dict(arms=table, contrasts=effects)
    return estimates


def validate_adapt(rows, decisions, spec):
    group = defaultdict(list)
    for r in rows:
        group[r["phase"], r["case"], r["arm"]].append(r)
    records = {}
    for event in decisions:
        if event["category"] != "adapt_job":
            continue
        d = event["data"]
        key = d["phase"], d["case"], d["arm"]
        trials = group[key]
        need(
            key not in records
            and trials
            and trials[-1]["id"] == event["after_episode"],
            "adapt ledger",
        )
        records[key] = d
        training = [r for r in trials if r["role"] != "eval"]
        final = [r for r in trials if r["role"] == "eval"]
        val = [r for r in trials if r["role"] == "validation"]
        success = [r["safe_success"] for r in final]
        used = sum(r["steps"] for r in training)
        unsafe = sum(r["peak_n"] > 15 or r["tilt_deg"] > 12 for r in trials)
        need(
            len(final) == 2
            and trials == training + final
            and len({r["index"] for r in trials}) == len(trials),
            "unseparated support, validation or evaluation",
        )
        need(
            all(r["index"] < 10 for r in training if r["role"] == "support")
            and all(10 <= r["index"] < 15 for r in val)
            and [r["index"] for r in final] == [20, 21],
            "split",
        )
        need(not d["policy"] or val, "missing validation")
        if d["policy"]:
            for r in final:
                need(
                    {**d["student"], "speed": r["speed"]} == r["program"],
                    "student changed",
                )
            need(
                [r["source"] for r in val] == d["details"]["validation"],
                "unpaid validation",
            )
        met = all(success) and all(r["safe_success"] for r in val) and not unsafe
        need(
            (success, used, unsafe, met)
            == (d["success"], d["steps"], d["unsafe"], d["met"])
            and d["charge"] == (used if met else spec["budget"])
            and used <= spec["budget"],
            "cost",
        )
    need(
        all(
            k in records
            for k in group
            if k[0] in ("heldout", "gate1", "gate2", "compound", "development")
        ),
        "missing learner result",
    )
    return records


def verify_lineage(rows, decisions, records, experiences, lineage):
    heldout = {r["case"] for r in rows if r["day"] == 5}
    seals = [d for d in decisions if d["category"] == "seal"]
    (freeze,) = [d for d in decisions if d["category"] == "freeze"]
    need(
        len(seals) == 2
        and seals[0]["after_episode"]
        < seals[1]["after_episode"]
        == freeze["after_episode"]
        and all((r["id"] > freeze["after_episode"]) == (r["day"] == 5) for r in rows),
        "chronology",
    )
    need(
        [digest(p) for p in lineage["programs"]]
        == lineage["hashes"]
        == freeze["data"]["hashes"],
        "program seals",
    )
    need(
        all(c not in json.dumps([lineage, experiences]) for c in heldout),
        "heldout hash leak",
    )
    source = {r["source"]: r for r in rows}
    need(len(source) == len(rows), "duplicate trace identifiers")
    previous = set()
    out = []
    for i, g in enumerate(lineage["gates"]):
        need(
            g["parent"] == lineage["hashes"][i]
            and g["child"] == lineage["hashes"][i + 1]
            and digest(g) == seals[i]["data"]["record"],
            "generation mismatch",
        )
        days = (1, 2, 3) if i == 0 else (4,)
        inputs = [r for r in experiences if r["day"] in days]
        need(
            inputs
            and [digest(r) for r in inputs] == g["inputs"]
            and [r["case"] for r in inputs] == g["cases"],
            "experience membership",
        )
        keys = g["gate_ids"]
        need(
            not set(keys) & (previous | {r["case"] for r in experiences} | heldout),
            "overlapping gate",
        )
        previous.update(keys)
        phase = f"gate{i + 1}"
        start = min(r["id"] for r in rows if r["phase"] == phase)
        for x in inputs:
            need(
                x["parent"] == g["parent"]
                and all(
                    source[k]["case"] == x["case"]
                    and source[k]["day"] == x["day"]
                    and source[k]["id"] < start
                    and (not i or source[k]["id"] > seals[0]["after_episode"])
                    for k in x["sources"]
                ),
                "L4 leak",
            )

        def scores(arm, items):
            need([r["case"] for r in items] == keys, "gate pairing")
            for item in items:
                result = records[phase, item["case"], arm]
                need(
                    result["policy"] == arm
                    and all(result[k] == v for k, v in item.items()),
                    "gate arithmetic",
                )
            return [
                sum(sum(r["success"]) for r in items),
                -sum(r["charge"] for r in items),
            ]

        base = scores(g["parent"], g["baseline"])
        valid = []
        for candidate in g["candidates"]:
            h = candidate["sha"]
            need(h == digest(candidate["program"]), "mutated program")
            result = candidate["results"]
            score = scores(h, result)
            keep = all(
                not x or y
                for a, b in zip(g["baseline"], result)
                for x, y in zip(a["success"], b["success"])
            )
            if keep and score > base and not any(b["unsafe"] for b in result):
                valid.append((score, h))
        top, chosen = max(valid) if valid else (base, g["parent"])
        need(
            chosen == g["child"] and g["promoted"] == (chosen != g["parent"]),
            "promotion decision",
        )
        out.append(
            dict(
                before=base,
                after=top,
                promoted=g["promoted"],
                n=len(keys) * 2,
                candidates=len(g["candidates"]),
                eligible=len(valid),
            )
        )
    need(
        len(out) == 2 and sum(x["promoted"] for x in out) == lineage["promotions"],
        "lineage length",
    )
    return out


def discovery(path, rows, decisions):
    table = list(csv.DictReader((path / "day3_disentanglement.csv").open()))
    data = {
        d["data"]["case"]: d["data"]
        for d in decisions
        if d["category"] == "acquisition"
    }
    src = {r["source"]: r["features"] for r in rows}

    def estimate(m, v):
        x = v / 0.1
        phi = [x**k for k in m["powers"]] + [
            math.exp(-0.5 * ((x - k) / 0.16) ** 2) for k in m["radial"]
        ]
        return sum(a * b for a, b in zip(m["coef"], phi))

    for r in table:
        evals = [
            x
            for x in rows
            if x["day"] == 3
            and x["phase"] == "discovery"
            and x["role"] == "eval"
            and x["case"] == r["case"]
        ]
        for arm in {x["arm"] for x in evals}:
            need(
                mean(x["safe_success"] for x in evals if x["arm"] == arm)
                == float(r[arm + "_sr"]),
                "Day 3 Safe-SR",
            )
    groups = {}
    for channel in ("all", "onset", "coast", "load"):
        cases = [r for r in table if channel in ("all", r["truth"])]
        errors = defaultdict(list)
        for r in cases:
            f = data[r["case"]]
            for k in ("active", "law", "residual", "constant", "passive", "prior"):
                m = {
                    "active": f["law"],
                    "law": f["plain"],
                    "residual": f["local"],
                    "constant": f["constant"],
                }.get(k)
                values = []
                for key in f["test_sources"]:
                    z = src[key]
                    v = (
                        estimate(m, z["v"])
                        if m
                        else (0.00764 if k == "prior" else f["passive_offset"])
                    )
                    values.append(abs(v - z["travel"]) * 1000)
                need(
                    math.isclose(mean(values), float(r[k + "_mae_mm"]), abs_tol=1e-7),
                    "MAE",
                )
                errors[k].extend(values)
        groups[channel] = dict(
            n=len(cases),
            correct=sum(r["diagnosis"] == r["truth"] for r in cases),
            passive=sum(r["passive"] == r["truth"] for r in cases),
            local=sum(int(r["local"]) for r in cases),
            mae_mm={k: mean(v) for k, v in errors.items()},
            predictions=len(errors["active"]),
            sr={
                k: mean(float(r[k + "_sr"]) for r in cases)
                for k in (
                    "prior",
                    "fixed11",
                    "passive",
                    "constant",
                    "law",
                    "residual",
                    "active",
                )
            },
        )
    return groups


def verify_splits(rows, decisions, records, lineage, layers):
    (frozen,) = [x for x in decisions if x["category"] == "freeze"]
    (test,) = [x for x in decisions if x["category"] == "heldout"]
    need(
        decisions.index(frozen) < decisions.index(test)
        and frozen["after_episode"] == test["after_episode"],
        "early test generation",
    )
    sources = {r["source"]: r for r in rows}
    for layer in layers:
        for rec in layer:
            keys = rec["sources"] + rec.get("verification", [])
            need(
                keys
                and all(
                    sources[k]["day"] < 5 and sources[k]["role"] in ("probe", "predict")
                    for k in keys
                ),
                "unearned knowledge",
            )
    cases = {c["case"]: c for c in test["data"]}
    need(
        len(cases) == 24
        and all(
            k == digest({f: v for f, v in c.items() if f != "case"})
            for k, c in cases.items()
        ),
        "heldout ids",
    )
    need(
        not any(
            r["case"] in cases or r["kind"] in ("drawer", "cup")
            for r in rows[: frozen["after_episode"]]
        ),
        "test physics before freeze",
    )
    need(
        set(cases) == {r["case"] for r in rows if r["phase"] == "heldout"},
        "test membership",
    )
    for r in rows:
        if r["phase"] != "heldout":
            continue
        c = cases[r["case"]]
        need(
            all(
                r["layout"][k] == c[k]
                for k in (
                    "delay",
                    "mass",
                    "kind",
                    "stick",
                    "seed",
                    "damping",
                    "friction",
                )
            ),
            "heldout layout substitution",
        )
        if r["arm"] in ("prior", "fixed11"):
            expected = 0.00764 if r["arm"] == "prior" else 0.01117
            need(
                r["role"] == "eval"
                and r["program"]["model"]
                == dict(coef=[expected], powers=[0], radial=[]),
                "prior changed",
            )
        elif r["arm"].startswith("P"):
            index = int(r["arm"][1])
            need(
                records["heldout", r["case"], r["arm"]]["policy"]
                == lineage["hashes"][index],
                "policy not sealed",
            )
    for c in cases:
        frozen_model = next(
            r["program"]["model"]
            for r in rows
            if r["case"] == c and r["arm"] == "frozen"
        )
        skill = layers[0][0]["program"]
        need(
            any(
                law["verified"]
                and law["scope"] == [cases[c]["robot"], "marker-loop-v1"]
                and law["model"] == frozen_model
                for law in layers[2]
            ),
            "unverified retrieval",
        )
        for arm, inputs in [
            ("P0", [None, None]),
            ("P0+L1", [skill, None]),
            ("P0+K", [skill, frozen_model]),
        ]:
            need(
                records["heldout", c, arm]["knowledge"] == digest(inputs),
                "arm crossover",
            )
    for phase in ("gate1", "gate2", "heldout"):
        pairing = defaultdict(set)
        for r in rows:
            if r["phase"] == phase:
                pairing[r["case"], r["index"]].add(digest(r["layout"]))
        need(all(len(h) == 1 for h in pairing.values()), "unpaired support")
    return True


def verify_csv(path, rows, records):
    for phase, name in (
        ("backward", "day4_backward_transfer.csv"),
        ("heldout", "day5_4arm_comparison.csv"),
    ):
        expected = [r for r in rows if r["phase"] == phase and r["role"] == "eval"]
        with (path / name).open() as stream:
            for r, l in zip(expected, csv.DictReader(stream), strict=True):
                fields = set(l) & set(r)
                need(
                    all(str(r[k]) == l[k] for k in fields)
                    and int(l["delay"]) == r["layout"]["delay"],
                    "unmatched CSV",
                )
                if phase == "heldout":
                    d = records[phase, r["case"], r["arm"]]
                    need(
                        int(l["charge"]) == d["charge"]
                        and int(l["support_validation_steps"]) == d["steps"],
                        "CSV budget",
                    )
    return True


def audit(path):
    path = Path(path)
    read = lambda f: json.loads((path / f).read_text())
    lines = lambda f: [json.loads(t) for t in (path / f).read_text().splitlines()]
    spec = read("manifest.json")
    for f, h in spec["files"].items():
        need(sha(path / f) == h, "file integrity " + f)
    pin = read("knowledge.json")
    need(pin.pop("root") == spec["root"] == digest(pin), "knowledge root")
    need(all(sha(path / k) == v for k, v in pin["files"].items()), "knowledge digest")
    rows = lines("episodes.jsonl")
    decisions = lines("decisions.jsonl")
    for i, r in enumerate(rows, 1):
        need(i == r["id"], "sequence")
        verify_physics(path, r)
    need(account(rows) == read("budget.json"), "budget")
    records = validate_adapt(rows, decisions, spec)
    lineage = verify_lineage(
        rows,
        decisions,
        records,
        lines("l4_experience.jsonl"),
        read("l5_meta_lineage.json"),
    )
    verify_splits(
        rows,
        decisions,
        records,
        read("l5_meta_lineage.json"),
        [read("l1_skills.json"), read("l2_body.json"), read("l3_physics_laws.json")],
    )
    verify_csv(path, rows, records)
    result = dict(
        budget=account(rows),
        safe=summarize(rows),
        gates=lineage,
        day3=discovery(path, rows, decisions),
        day5=paired(rows, records, spec),
    )
    if (path / "results.json").exists():
        need(result == read("results.json"), "reported aggregate mismatch")
    if (path / "replay.json").exists():
        sidecar = read("replay.json")
        need(
            sidecar["episodes_sha256"] == sha(path / "episodes.jsonl")
            and all(
                rows[x["id"] - 1]["trace_sha256"] == x["trace_sha256"]
                for x in sidecar["clips"]
            )
            and sha(path / "replay.mp4") == sidecar["sha256"]
            and sha(path / "replay-preview.png") == sidecar["preview_sha256"],
            "media",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", type=Path, nargs="?", default=Path(__file__).resolve().parent
    )
    print(json.dumps(audit(parser.parse_args().directory), indent=2, sort_keys=True))
