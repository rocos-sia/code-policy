"""Standalone, NumPy only. Run from the unpacked study directory."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def sources(path):
    return {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*.py"))}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def csvfile(path, items):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def metrics(records):
    arms = ["frozen_no_learning", "U0", "hand_tool_selector"] + [
        f"chain-{i}" for i in range(1, 6)
    ]
    effects = []
    matrix = []
    data = {}
    rng = np.random.default_rng(11011)
    ids = np.concatenate(
        [rng.integers(20, size=(10000, 20)) + k * 20 for k in range(3)], axis=1
    )

    def add(arm, key, x):
        lo, hi = np.percentile(x[ids].mean(1), [2.5, 97.5])
        effects.append(
            dict(
                method=arm,
                metric=key,
                mean=float(x.mean()),
                lower=float(lo),
                upper=float(hi),
            )
        )

    for arm in arms:
        rr = sorted([r for r in records if r["arm"] == arm], key=lambda r: r["seed"])
        need(
            len(rr) == 60 and [r["seed"] for r in rr] == list(range(119000, 119060)),
            "sealed coverage",
        )
        data[arm] = np.array(
            [
                [
                    r["strict"],
                    r["charge"],
                    r["steps"],
                    r["first_hit"],
                    r["teacher_steps"],
                    r["unsafe"],
                ]
                for r in rr
            ],
            float,
        ).T
        for k in sorted(set(r["family"] for r in rr)):
            group = [r for r in rr if r["family"] == k]
            for tool in sorted(set(r["first"] for r in group)):
                a = [r for r in group if r["first"] == tool]
                matrix.append(
                    dict(
                        arm=arm,
                        family=k,
                        first_tool=tool,
                        n=len(a),
                        first_hit=sum(r["first_hit"] for r in a),
                        strict=sum(r["strict"] for r in a),
                    )
                )
    data["U1"] = np.mean([data[a] for a in arms[3:]], axis=0)
    for arm, x in data.items():
        for name, v in zip(
            ["strict", "charge", "steps", "first_hit", "teacher_steps", "unsafe"], x
        ):
            add(arm, name, v)
        add(arm, "R_strict", x[0] - data["U0"][0])
        add(arm, "R_steps", data["U0"][1] - x[1])
        add(arm, "R_first_hit", x[3] - data["U0"][3])
    return effects, matrix


def verify_episode(e, t):
    forces = t["totals"]
    need(
        len(forces) == e["steps"] > 0
        and np.isfinite(forces).all()
        and forces.min() >= 0,
        "step count",
    )
    need(
        float(forces.max()) == e["peak_n"]
        and not (forces[:-1] >= 15).any()
        and (forces[-1] >= 15) == (e["reason"] == "force_limit"),
        "force limit",
    )
    checks = t["checks"]
    need(len(checks) == len(forces), "checks")
    good = (
        checks[:, 3] > 0
        if checks.shape[1] == 4
        else (
            (abs(checks[:, 0]) < 0.004) & (abs(checks[:, 1]) < 0.005) & (forces < 0.01)
        )
    )
    need((len(good) >= 61 and good[-61:].all()) == (e["reason"] == "success"), "judge")
    need(e["teacher_steps"] == (e["steps"] if e["role"] == "teacher" else 0), "teacher")


def verify_decision(d, ep):
    need(sum(e["steps"] for e in ep) == d["steps"] <= d["budget"], "budget")
    need(
        sum(e["teacher_steps"] for e in ep) == d["teacher_steps"] <= 1800, "teacher cap"
    )
    unsafe = any(
        e["reason"] in ("force_limit", "bounds", "forbidden_collision") for e in ep
    )
    valid = (
        len(ep) >= 3
        and [r["rep"] for r in ep[-3:]] == [0, 1, 2]
        and all(
            r["reason"] == "success" and r["policy"] == d["policy"] for r in ep[-3:]
        )
    )
    need(d["unsafe"] == unsafe and d["strict"] == int(valid and not unsafe), "strict")
    need(d["charge"] == (d["steps"] if d["strict"] else d["budget"]), "charge")
    first = next((e["tool"] for e in ep if e["role"] == "candidate"), "none")
    need(
        d["first"] == first
        and d["first_hit"] == int(d["strict"] and first == d["winner"]),
        "selection",
    )


def audit(root, full=True):
    lock = read(root / "system_freeze.json")
    freeze = lock["SYSTEM_FREEZE_SHA256"]
    need(
        digest(sources(root / "frozen")) == freeze == digest(lock["sources"]), "freeze"
    )
    need(read(root / "sealed_lock.json")["freeze"] == freeze, "seal")
    if full:
        for line in (root / "SHA256SUMS").read_text().splitlines():
            h, p = line.split("  ", 1)
            need(sha(root / p) == h, p)
    groups = defaultdict(list)
    total = 0
    for e in rows(root / "episodes.jsonl"):
        need(e["freeze"] == freeze, "episode source")
        with np.load(root / e["file"], allow_pickle=False) as t:
            verify_episode(e, t)
        total += e["steps"]
        groups[e["key"]].append(e)
    decisions = list(rows(root / "decisions.jsonl"))
    for d in decisions:
        need(d["freeze"] == freeze and d["after"] == freeze, "source changed")
        verify_decision(d, groups.pop(d["key"]))
    need(not groups and total == read(root / "budget.json")["physics_steps"], "ledger")
    sealed = [d for d in decisions if d["split"] == "sealed"]
    need(len(sealed) == 480, "pairs")
    import itertools

    prior = hashlib.sha256()
    with (root / "decisions.jsonl").open("rb") as f:
        for line in itertools.takewhile(
            lambda line: json.loads(line)["split"] != "sealed", f
        ):
            prior.update(line)
    seal = read(root / "sealed_lock.json")
    lineage = read(root / "stage2_5chain_lineage.json")
    need(
        prior.hexdigest() == seal["prior"] and digest(lineage) == seal["lineage"],
        "post-selection edits",
    )
    manifest = read(root / "manifest.json")
    for r in sealed:
        expected = (
            lineage[r["arm"]]["selector"]
            if r["arm"] in lineage
            else digest(manifest["hand" if r["arm"] == "hand_tool_selector" else "U0"])
        )
        need(
            r["selector"] == expected
            and r["budget"] == 18000
            and r["knowledge"] == digest(manifest["K_start"])
            and r["tools"] == digest(manifest["tools"]),
            "selector",
        )
    need(
        len(set(r["scene"]["seed"] for r in decisions if r["split"] == "dev")) == 120,
        "dev",
    )
    with (root / "old_skill_regression.csv").open() as f:
        old = list(csv.DictReader(f))
        need(len(old) == 56 and all(r["retained"] == "1" for r in old), "legacy")
    for seed in range(119000, 119060):
        need(
            len(
                {
                    digest([r["scene"], r["knowledge"], r["tools"], r["budget"]])
                    for r in sealed
                    if r["seed"] == seed
                }
            )
            == 1,
            "unmatched",
        )
    effects, matrix = metrics(sealed)
    for filename, items in [
        ("effects.csv", effects),
        ("tool_selection_matrix.csv", matrix),
    ]:
        with (root / filename).open() as f:
            need(
                list(csv.DictReader(f))
                == [{k: str(v) for k, v in r.items()} for r in items],
                filename,
            )
    print(
        json.dumps(
            dict(
                freeze=freeze,
                decisions=len(decisions),
                physics_steps=total,
                sealed=len(sealed),
                effects=[r for r in effects if r["method"] == "U1"],
            )
        )
    )


if __name__ == "__main__":
    audit(Path(__file__).resolve().parent)
