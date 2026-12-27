"""Standard-library audit of all Phase 2 assignments, lineage, metrics and independent budgets."""

from collections import Counter, defaultdict
from hashlib import sha256


def require(value, message):
    if not value:
        raise ValueError(message)


def run(root, status, manifest, episodes, groups, batches, stats, load, digest):
    def obj(name):
        return load(root / name)

    def file(name):
        return sha256((root / name).read_bytes()).hexdigest()

    design = obj("phase2-design.json")
    sets = design["groups"]
    meta = obj("meta-lock.json")
    require(
        design["meta_lock"] == file("meta-lock.json")
        and meta == obj("improver_lineage.json")
        and digest(meta) == status["improver"]
        and meta["lineage"]
        == manifest["phase2"]["lineage"]
        == digest({k: v for k, v in meta.items() if k != "lineage"}),
        "lineage changed",
    )
    require(
        design["preregistered"] == manifest["phase2"]
        and design["seed"] == int(manifest["seed_commitment"][:16], 16)
        and digest(obj("meta-evidence.json")) == meta["training"],
        "meta data changed",
    )
    for n, h in meta["source"].items():
        require(
            h == manifest["host"]["files"][f"franka_rsi/rsi/v6/{n}.py"],
            "learner changed",
        )
    events = load(root / "ledger.jsonl", lines=True)
    registered = set()
    for e in events:
        if e["action"] == "reserve":
            label = e["state"]["pending"]["label"]
            if not label.startswith("meta-") and label.startswith(
                ("b-", "retain-", "adapt", "coupled", "score", "calibration-")
            ):
                require(e["utc"] >= status["sealed_at"], "pre-seal data")
            registered.add(label)
    inventory = {}
    physical = set()
    seeds = set()
    geometry = set()
    allsets = list(sets.values()) + list(obj("meta-design.json")["sets"].values())
    allsets += [obj(f"splits/{tag}.json") for tag in manifest["splits"]]
    for cycle in obj("curriculum.json"):
        counts = Counter(c["family"] for c in cycle["cases"])
        require(
            counts == cycle["family"]
            and all(n * 2 <= len(cycle["cases"]) for n in counts.values()),
            "curriculum concentration",
        )
        allsets.append(cycle["cases"])
    for values in allsets:
        keys = set()
        for c in values:
            require(c["id"] not in inventory, "case alias")
            inventory[c["id"]] = c
            if "layout" not in c:
                continue
            k = c["config_seed"]
            seed = c["layout_seed"]
            signature = digest(
                {k: v for k, v in c["layout"].items() if "seed" not in k}
            )
            require(
                k not in physical and seed not in seeds and signature not in geometry,
                "overlapping splits",
            )
            seeds.add(seed)
            keys.add(k)
            geometry.add(signature)
        physical.update(keys)
    require(not physical & seeds, "cross-split seed")
    account = defaultdict(Counter)
    for label, rr in batches.items():
        if not rr[0].get("p2"):
            continue
        require(label in registered, "no reservation")
        unit = rr[0]["unit"]
        if unit:
            a = account[unit]
            a["calls"] += 1
            a["wall_seconds"] += rr[0]["wall_seconds"]
        for r in rr:
            spec = inventory[r["case"]]
            if r["split"].startswith("bench-neutral"):
                spec = spec | dict(
                    layout=spec["layout"] | dict(marker_bias=[0.0, 0.0, 0.0])
                )
            require(
                spec == r["case_spec"]
                and unit == r["unit"]
                and r["steps"] <= spec.get("max_steps", 1600),
                "unregistered problem",
            )
            if unit:
                a["steps"] += r["steps"]
                a["samples"] += (r["steps"] + 9) // 10
                a["teacher"] += r["teacher_steps"]
    require(
        account == obj("accounts.json")
        and all(
            a["calls"] <= 12 and a["steps"] <= 120000 and a["teacher"] <= 30000
            for a in account.values()
        ),
        "acquisition ledger",
    )
    legacy = obj("legacy.json")
    for item in legacy["batches"]:
        require(
            item["sha256"] == digest({k: v for k, v in item.items() if k != "sha256"}),
            "legacy experiment",
        )
        batches[item["label"]] = [
            dict(steps=item["steps"], support=False, teacher_steps=0)
        ]
    require(
        sum(t["steps"] for t in legacy["batches"]) == legacy["steps"], "legacy cost"
    )

    def assigned(split, arm, ids):
        rr = groups[split, arm]
        require(
            [r["case"] for r in rr] == [c["id"] for c in ids],
            f"missing or reordered {split}/{arm}",
        )
        return rr

    lock = obj("students.lock")
    require(
        file("students.lock") == status["students"]
        and lock["methods"] == meta["methods"]
        and lock["design"] == file("phase2-design.json")
        and lock["start"] == file("common-start.json"),
        "endpoint freeze",
    )
    pairs = []
    costs = {}
    for arm, key in lock["methods"].items():
        costs[arm] = Counter()
        for i in range(10):
            unit = f"adapt{i}-{arm}"
            fit = obj(unit + ".json")
            require(
                file(unit + ".json") == lock["objects"][unit]
                and fit["improver"] == key
                and fit["costs"] == account[unit]
                and fit["start"] == digest(obj("common-start.json")),
                "inconsistent starts",
            )
            costs[arm].update(account[unit])
            cases = sets[f"score{i}"]
            require(
                len(cases) == 3 and len({c["config_seed"] for c in cases}) == 1,
                "layout block",
            )
            a, z = [
                assigned(f"score{i}", arm + "-" + tag, cases)
                for tag in ("initial", "final")
            ]
            for rr, student in [(a, lock["initial"]), (z, fit["student"])]:
                require(
                    all(
                        r["contract"] == digest([cases, student, None, False])
                        for r in rr
                    ),
                    "unfrozen student",
                )
            for c, x, y in zip(cases, a, z, strict=True):
                pairs.append(
                    dict(
                        seed=0,
                        family="B",
                        arm=arm,
                        config=c["config_seed"],
                        layout=c["layout_seed"],
                        initial=x["safe_success"],
                        final=y["safe_success"],
                        overload=y["overload"],
                    )
                )
            success = all(r["safe_success"] for r in z) and fit["met"]
            costs[arm]["failed"] += int(not success)
            costs[arm]["cost_to_goal"] += account[unit]["steps"] if success else 120000
    recomputed = stats.analyze(pairs)
    require(recomputed == obj("paired.json"), "paired result mismatch")
    versions = obj("skill_lineage.json")
    losses = {}
    for tag, cases in [
        ("old", obj("splits/regression.json")),
        ("A", sets["retainA"]),
        ("B", sets["retainB"]),
    ]:
        rr = [assigned("retain-" + tag, arm, cases) for arm in ("K0", "K1", "K2")]
        losses[tag] = [
            x["case"]
            for x, y in zip(rr[1], rr[2])
            if x["safe_success"] and not y["safe_success"]
        ]
    r = obj("b-gate.json")
    release = {
        arm: assigned("b-release", arm, sets["release"])
        for arm in ("old", "generic", "pursuit", "gentle", "directA", "candidate")
    }
    wins = {k: sum(x["safe_success"] for x in rr) for k, rr in release.items()}
    n = wins.pop("candidate")
    require(
        len(sets["release"]) == 30
        and n / 30 == r["safe_sr"]
        and abs((n - max(wins.values())) * 100 / 30 - r["gain_pp"]) < 1e-8,
        "B release",
    )
    new = assigned("b-cold", "new", sets["restart"])
    masked = assigned("b-cold", "masked", sets["restart"])
    for x in new:
        proof = x["retrieval"]
        require(
            proof["selected"]
            == versions["K2"]["published"].get("translate_and_release")
            and proof["training_tripwire_verified"]
            and proof["readonly"]
            and proof["empty_cwd"]
            and proof["write_probe_denied"]
            and (not proof["selected"] or proof["action"] == x["first_action"]),
            "cold B isolation",
        )
    require(all(not x["retrieval"]["selected"] for x in masked), "mask B")
    if r["passed"]:
        require(
            n >= 24
            and n - max(wins.values()) >= 6
            and not losses["old"]
            and not losses["A"]
            and not any(x["overload"] for x in release["candidate"])
            and r["screen"]["safe_sr"] >= 0.8
            and all(x["retrieval"]["selected"] for x in new),
            "false B publication",
        )
    assigned("coupled", "default", sets["coupled"])
    assigned("coupled", "blocked", sets["coupled"])
    return dict(
        calls=sum(a["calls"] for a in account.values()),
        legacy_steps=legacy["steps"],
        retention_losses=losses,
        cold_gain=sum(
            x["safe_success"] - y["safe_success"] for x, y in zip(new, masked)
        )
        / len(new),
        paired=recomputed,
        costs=costs,
        legacy=legacy["summary"],
    )
