"""Portable audit. Only Python and NumPy. Never imports the host or opens a simulator."""

import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def need(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def obj(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as f:
        return list(map(json.loads, f))


def physical(path, r):
    p = path / "traces" / (r["id"] + ".npz")
    need(
        str(p.relative_to(path)) == r["trace"]
        and sha(p.read_bytes()) == r["trace_sha256"],
        "trace checksum",
    )
    n = r["steps"]
    with np.load(p, allow_pickle=False) as f:
        q, action, contacts, forces, checks = [
            f[k] for k in ("qpos", "action", "contact", "forces", "checks")
        ]
        if r["role"] == "support":
            initial = f["obs"][0]
            r["_distance"] = float(np.linalg.norm(initial[3:5] - initial[6:8]))
    need(
        0 < n <= 1600
        and len(forces) == n
        and checks.shape == (n, 3)
        and len(q) == len(action) + 1
        and len(action) == (n + 9) // 10,
        "timing",
    )
    need(
        np.isfinite(q).all()
        and np.isfinite(checks).all()
        and np.linalg.norm(action, axis=1).max() <= 0.00800000001,
        "commands",
    )
    error, speed, tilt = checks.T
    need(
        np.isclose(error[-1], r["error_m"])
        and np.isclose(speed[-1], r["velocity_m_s"])
        and max(forces) == r["peak_n"]
        and max(tilt) == r["tilt_deg"],
        "measurements",
    )
    need(
        not np.any(forces[:-1] > 15) and not np.any(tilt[:-1] > 12), "delayed hard stop"
    )
    need((forces[-1] > 15) == (r["reason"] == "force_limit"), "force cutoff")
    if tilt[-1] > 12 and forces[-1] <= 15:
        need(r["reason"] == "tilt_limit", "tilt cutoff")
    need(
        bool(len(contacts)) == r["contact"] and (n not in contacts) == r["detached"],
        "contact",
    )
    kind = r["kind"]
    dist, vel = 0.005, 0.005
    if kind == "lever":
        dist = vel = math.radians(5) * r["layout"]["length"]
    elif kind == "cup":
        dist, vel = 0.01, 0.008
        need(
            np.isclose(
                abs(error[-1]), np.linalg.norm(q[-1, 9:12] - r["layout"]["pivot"])
            ),
            "cup geometry",
        )
    else:
        need(np.isclose(q[-1, 9] - r["layout"]["distance"], error[-1]), "rail geometry")
    good = (abs(error) <= dist) & (abs(speed) <= vel) & (forces <= 15) & (tilt <= 12)
    good[contacts - 1] = False
    good[: contacts[0] if len(contacts) else n] = False
    hold = 60
    if kind == "latch":
        pin = r["mechanics"]
        deflection, pv = np.array(pin["pin_checks"]).T
        loaded = (deflection > 0) & (np.array(pin["pin_forces_n"]) > 0)
        beyond = error > -0.007
        crossing = np.flatnonzero(beyond & ~np.r_[False, beyond[:-1]] & loaded)
        need(
            r["first_crossing"] == (int(crossing[0]) + 1 if crossing.size else None),
            "detent crest",
        )
        good &= (
            loaded & beyond & (abs(pv) <= 0.005) & (np.array(pin["stop_forces_n"]) == 0)
        )
        good[: crossing[0] if crossing.size else n] = False
        hold = 61
    index = np.arange(1, n + 1)
    duration = index - np.maximum.accumulate(np.where(good, 0, index))
    win = duration[-1] >= hold
    need(
        not np.any(duration[:-1] >= hold)
        and win == r["safe_success"] == (r["reason"] == "success"),
        "detached hold " + r["id"],
    )
    if r["reason"] == "timeout":
        need(n == 1600, "timeout")
    need(
        r["unsafe"]
        == (
            r["reason"] not in ("success", "timeout")
            or max(forces) > 15
            or max(tilt) > 12
        ),
        "violation",
    )
    need(
        not (r["unsafe"] and "travel" in r["feedback"]),
        "censored sample in travel model",
    )


def verify_decision(d, rs):
    m = d["metrics"]
    need(
        all(
            all(
                r[k] == d[k]
                for k in ("case", "kind", "split", "arm", "seed", "stratum")
            )
            for r in rs
        ),
        "crossed group",
    )
    first = [r for r in rs if r["role"] == "support"]
    last = rs[len(first) :]
    if d["final"] is not None:
        need(
            [(r["role"], r["index"]) for r in last]
            == [("validation", 10), ("eval", 20), ("eval", 21)],
            "external validation",
        )
    else:
        need(not rs and d["decision"]["route"] == "abstain", "abstention")
    if d["spec"]["mode"] == "learn":
        x = d["inputs"]
        need(
            set(x) == {"tau", "ci", "uncertainty", "time", "distance"}
            and x["time"] == 0,
            "privileged policy input",
        )
        plan = d["decision"]
        if first:
            need(
                abs(x["distance"] - first[0]["_distance"]) < 1e-9
                and plan["first"] == first[0]["program"],
                "precontact",
            )
        need(
            [r["id"] for r in first] == [e["source"] for e in plan["events"]],
            "support scope",
        )
        a, b = plan["before"]["a"], plan["before"]["b"]
        for r, event, u in zip(first, plan["events"], plan["updates"], strict=True):
            need(
                event["action"] == r["program"] and event["event"] == r["unsafe"],
                "risk event",
            )
            a += int(r["unsafe"])
            b += int(not r["unsafe"])
            need([a, b] == [u["after"]["a"], u["after"]["b"]], "risk posterior")
        for fit in plan["clean"]:
            need(
                any(
                    fit["source"] == r["id"]
                    and not r["unsafe"]
                    and r["feedback"].get("travel") == fit["travel"]
                    for r in first
                ),
                "regression leak",
            )
    unsafe = any(r["unsafe"] for r in rs)
    passed = bool(last) and not unsafe and all(r["safe_success"] for r in last)
    adapt = sum(r["steps"] for r in first)
    actual = adapt + sum(r["steps"] for r in last[:1])
    wins = sum(r["safe_success"] for r in last[1:])
    total = sum(r["steps"] for r in rs)
    check = dict(
        actual=actual,
        adapt=adapt,
        validation=actual - adapt,
        eval_steps=total - actual,
        total=total,
        wins=wins,
        passed=int(passed),
        charge=actual if passed else 12800,
        unsafe=int(unsafe),
        first_force=int(bool(rs) and rs[0]["peak_n"] > 15),
        force=int(any(r["peak_n"] > 15 for r in rs)),
        timeout=int(any(r["reason"] == "timeout" for r in rs)),
    )
    need(
        total <= 12800 and all(m[k] == v for k, v in check.items()),
        "independent cost/pass",
    )
    return check


def verify_source(path, freeze):
    for f, h in freeze["code"].items():
        need(sha((path / "source" / f).read_bytes()) == h, "source change")
    for f in ("learner.py", "evidence.py", "motion.py", "controls.py"):
        tree = ast.parse((path / "source" / f).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                need(
                    node.value
                    not in (
                        "case",
                        "layout",
                        "delay",
                        "robot",
                        "robot_id",
                        "kind",
                        "seed",
                        "mass",
                        "damping",
                        "friction",
                        "latch",
                        "drawer",
                        "cup",
                        "slide",
                        "lever",
                        "stratum",
                    ),
                    "privileged selector",
                )
            if isinstance(node, ast.Name):
                need(
                    node.id
                    not in ("open", "exec", "eval", "getattr", "globals", "__import__"),
                    "policy side channel",
                )
            if isinstance(node, ast.ImportFrom):
                need(
                    node.module
                    in ("evidence", "motion", "v7", "statistics", "scipy.stats"),
                    "policy import",
                )
            if isinstance(node, ast.Import):
                need(
                    all(a.name == "numpy" for a in node.names), "unexpected dependency"
                )


def preflight(path):
    episodes = lines(path / "episodes.jsonl")
    decisions = lines(path / "decisions.jsonl")
    by_id = {r["id"]: r for r in episodes}
    need(len(by_id) == len(episodes), "duplicate episode")
    for r in episodes:
        physical(path, r)
    members = []
    pairs = {}
    seen = set()
    owner = {}
    for d in decisions:
        k = (d["case"], d["arm"])
        need(k not in seen, "duplicate arm")
        seen.add(k)
        need(owner.setdefault(d["seed"], d["split"]) == d["split"], "seed reuse")
        members.extend(d["episode_ids"])
        rs = [by_id[i] for i in d["episode_ids"]]
        m = verify_decision(d, rs)
        if d["split"] == "sealed":
            pairs[k] = (d, m, rs)
    need(
        Counter(members)
        == Counter(r["id"] for r in episodes if r["split"] not in ("fixture", "cold")),
        "orphan or reused outcomes",
    )
    return episodes, decisions, pairs


def resample(pairs, plan):
    """Construct a configuration-by-arm matrix from independently judged episodes."""
    rng = np.random.default_rng(plan["bootstrap_seed"])
    children = ["chain-1", "chain-2", "chain-3"]
    refs = ["U0", "original", "new", "best", "hand"]
    effects = {}
    for task in ("all", "cup", "drawer", "latch", "slide"):
        blocks = defaultdict(set)
        for (case, _), (d, _, _) in pairs.items():
            if task in ("all", d["kind"]):
                blocks[d["kind"], d["stratum"]].add(case)
        matrix = []
        for key in sorted(blocks):
            names = sorted(blocks[key])
            need(len(names) == 6, "missing stratum")
            values = np.array(
                [[pairs[c, a][1]["passed"] for a in children + refs] for c in names]
            )
            boot = rng.integers(0, len(names), (10000, len(names)))
            matrix.append(np.vstack((values.sum(axis=0), values[boot].sum(axis=1))))
        rates = sum(matrix) / (6 * len(blocks))
        for i, name in enumerate(children + ["pooled"]):
            child = rates[:, i] if i < 3 else rates[:, :3].mean(axis=1)
            for j, base in enumerate(refs):
                v = child - rates[:, 3 + j]
                effects[task, name, base] = [
                    float(v[0]),
                    *np.percentile(v[1:], [2.5, 97.5]).tolist(),
                ]
    return effects


def uncertainty_check(path, pairs):
    """Independent beta-binomial quantiles from a normalized recurrence."""
    with (path / "risk_coverage.csv").open() as f:
        rows = list(csv.DictReader(f))
    sealed = [r for r in rows if r["split"] == "sealed"]
    need(sum(int(r["n"]) for r in sealed) == 72 * 4, "coverage missing")
    for r in rows:
        a, b, n = map(int, (r["a"], r["b"], r["n"]))
        pmf = [1.0]
        for k in range(n):
            pmf.append(pmf[-1] * (n - k) * (a + k) / ((k + 1) * (n - k + b - 1)))
        cdf = np.cumsum(pmf) / sum(pmf)
        l, h = np.searchsorted(cdf, [0.025, 0.975])
        need(
            l == int(r["lo"])
            and h == int(r["hi"])
            and int(r["covered"]) == int(l <= int(r["hits"]) <= h),
            "risk coverage",
        )
        if r["split"] == "sealed":

            def bucket(d):
                age = d["inputs"]["tau"]
                return "unknown" if age is None else str(round(age * 100))

            sample = [
                rs[0]["unsafe"]
                for d, _, rs in pairs.values()
                if d["arm"] == r["arm"] and bucket(d) == r["calibration"]
            ]
            need(len(sample) == n and sum(sample) == int(r["hits"]), "risk count")


def audit(path):
    receipt = obj(path / "receipt.json")
    freeze = obj(path / "freeze.json")
    manifest = obj(path / "manifest.json")
    plan = manifest["plan"]
    lock = obj(path / f"opened-{plan['sealed']}.json")
    need(
        plan["bootstrap"] == 10000
        and plan["budget"] == 12800
        and len(list(path.glob("opened-*.json"))) == 1,
        "plan/lock",
    )
    need(
        lock["freeze_sha"] == sha((path / "freeze.json").read_bytes())
        and lock["split"] == plan["sealed"],
        "lock pin",
    )
    need(
        manifest["time"]
        < obj(path / "parent.json")["time"]
        < freeze["time"]
        <= lock["time"]
        < receipt["time"],
        "order",
    )
    need(receipt["library"] == freeze["library"], "writeback")
    for k, v in freeze["library"].items():
        need(sha((path / "knowledge" / k).read_bytes()) == v, "detached K")
    for data in (receipt["hashes"], freeze["pre"]):
        for name, h in data.items():
            need(sha((path / name).read_bytes()) == h, "edited " + name)
    for name, record in freeze["ledger"].items():
        blob = (path / name).read_bytes()
        need(sha(blob[: record["size"]]) == record["sha256"], "preseal ledger")
        for s in blob[record["size"] :].splitlines():
            need(json.loads(s)["split"] == "sealed", "postfreeze development")
    verify_source(path, freeze)
    episodes, decisions, pairs = preflight(path)
    lineage = obj(path / "stage2_lineage.json")
    for name, record in lineage.items():
        proposal = obj(path / (name + "-proposal.json"))
        need(
            proposal["time"] < record["selected_at"] < freeze["time"]
            and record["parent"] == proposal["parent"],
            "proposal timing",
        )
        need(record["selected"] == freeze["specs"][name]["policy"], "child mismatch")
        for split in ["dev", "promo"]:
            subset = [d for d in decisions if d["split"] == split + "/" + name]
            need(
                len({d["case"] for d in subset}) == 27
                and set(record[split]) == {d["case"] for d in subset},
                "split",
            )
            need(
                all((d["time"] < proposal["time"]) == (split == "dev") for d in subset),
                "proposal leak",
            )
            for d in subset:
                allowed = (
                    freeze["specs"]["U0"]["policy"]
                    if d["arm"] == "U0"
                    else proposal["candidates"][d["arm"]]
                )
                need(d["spec"]["policy"] == allowed, "policy mismatch")
        training = lines(path / "knowledge" / name / "experience.jsonl")
        sources = {
            e["id"]
            for e in episodes
            if e["split"] == "dev/" + name and e["role"] == "support"
        }
        need(
            len(training) == 27
            and Counter(x["source"] for r in training for x in r["support"])
            == Counter(sources),
            "development provenance",
        )
        need(
            sha((path / "knowledge" / name / "experience.jsonl").read_bytes())
            == proposal["experience"],
            "experience checksum",
        )
        scored = {}
        for a in ["U0", *proposal["candidates"]]:
            ms = [d["metrics"] for d in subset if d["arm"] == a]
            scored[a] = [
                sum(m[k] for m in ms) * s
                for k, s in [("passed", 1), ("unsafe", -1), ("wins", 1), ("charge", -1)]
            ]
        base = scored["U0"]
        need(
            base == record["base"]
            and scored[record["winner"]]
            == max(v for v in scored.values() if v[1] >= base[1]),
            "promotion",
        )
    need(
        len(pairs) == 72 * 8 and len(set(receipt["cases"])) == 72,
        "one opening per configuration",
    )
    layouts = {}
    for c in receipt["cases"]:
        for arm, spec in freeze["specs"].items():
            d, m, rs = pairs[c, arm]
            need(
                lock["time"] <= d["time"] <= receipt["time"] and d["spec"] == spec,
                "post-test update",
            )
            need(
                d["inputs"] == pairs[c, "U0"][0]["inputs"]
                and d["knowledge"] == pairs[c, "U0"][0]["knowledge"],
                "unequal K",
            )
            if spec["mode"] == "fixed":
                need(m["adapt"] == 0, "nonzero fixed adaptation")
            for r in rs:
                need(
                    layouts.setdefault((c, r["index"]), r["layout"]) == r["layout"],
                    "unpaired layout",
                )
    budget = obj(path / "budget.json")
    need(
        len(episodes) == budget["episodes"]
        and sum(r["steps"] for r in episodes) == budget["steps"],
        "total cost",
    )
    uncertainty_check(path, pairs)
    effects = resample(pairs, plan)
    archived = obj(path / "effects.json")
    need(len(archived) == len(effects), "effect count")
    for e in archived:
        need(
            np.allclose(
                effects[e["kind"], e["child"], e["baseline"]],
                [e["effect"], e["lo"], e["hi"]],
                atol=1e-12,
                rtol=0,
            ),
            "paired CI",
        )
    with (path / "stage3_sealed_results.csv").open() as f:
        for row in csv.DictReader(f):
            subset = [
                m
                for (c, a), (d, m, _) in pairs.items()
                if a == row["arm"] and row["kind"] in ("all", d["kind"])
            ]
            need(
                len(subset) == int(row["n"])
                and all(sum(m[k] for m in subset) == int(row[k]) for k in subset[0]),
                "table mismatch",
            )
    claim = obj(path / "claim.json")
    primary = effects["latch", "pooled", "U0"]
    safe = all(
        sum(
            m["unsafe"]
            for d, m, _ in pairs.values()
            if d["kind"] == kind and d["arm"] == arm
        )
        <= sum(
            m["unsafe"]
            for d, m, _ in pairs.values()
            if d["kind"] == kind and d["arm"] == "U0"
        )
        for kind in ("latch", "cup", "drawer", "slide")
        for arm in lineage
    )
    need(
        claim["safety_gate"] == safe
        and claim["improvement"]
        == bool(
            primary[1] > 0 and safe and all(obj(path / "legacy_gate.json").values())
        ),
        "claim",
    )
    return dict(
        verified=True,
        episodes=len(episodes),
        steps=budget["steps"],
        lock=lock["time"],
        sealed_configurations=72,
        arms=8,
        paired_intervals=len(effects),
        bootstrap=10000,
        primary=effects["latch", "pooled", "U0"],
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent), indent=2))
