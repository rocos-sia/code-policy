"""Independent read-only evidence checks. The log copy needs only NumPy."""

import csv
import json

import numpy as np

if __package__:
    from . import protocol as p, statistics_v12 as stats, retention
else:
    import protocol as p
    import statistics_v12 as stats
    import retention

need = p.need
FIELDS = (
    "arm",
    "family",
    "seed",
    "strict",
    "unsafe",
    "charge",
    "steps",
    "teacher_steps",
    "first",
    "first_hit",
    "winner",
)


def verify_episode(e, force, checks, public):
    n = e["steps"]
    need(
        0 < n <= (660 if e["role"] == "probe" else 1800)
        and force.shape == (n,)
        and checks.shape == (n, 3)
        and np.isfinite(checks).all()
        and np.array_equal(force, checks[:, 2])
        and force.min() >= 0,
        "physics steps",
    )
    need(
        public.shape == (e["samples"], 8)
        and np.isfinite(public).all()
        and public[:, 4].max() == e["public_peak"],
        "public telemetry",
    )
    need(
        force.max() == e["peak_n"]
        and not (force[:-1] >= 15).any()
        and (force[-1] >= 15) == (e["reason"] == "force_limit"),
        "force termination",
    )
    good = (
        (np.abs(checks[:, 0]) < 0.004) & (np.abs(checks[:, 1]) < 0.005) & (force < 0.01)
    )
    runs = np.arange(1, n + 1) - np.maximum.accumulate(
        np.where(good, 0, np.arange(1, n + 1))
    )
    need(
        not (runs[:-1] >= 61).any() and (runs[-1] == 61) == (e["reason"] == "success"),
        "stability",
    )
    need(
        e["reason"]
        in ("released", "success", "probe", "timeout", "bounds", "force_limit"),
        "unknown termination",
    )


def verify_trace(root, d):
    path = root / d["trace"]
    need(
        d["trace"] == f"traces/{d['key']}.npz" and p.sha(path) == d["sha256"],
        "trace binding",
    )
    with np.load(path, allow_pickle=False) as z:
        force, checks, public = z["totals"], z["checks"], z["public"]
        qpos, action = z["qpos"], z["action"]
    need(
        len(qpos) == sum(e["positions"] for e in d["episodes"])
        and len(action) == sum(e["commands"] for e in d["episodes"])
        and np.isfinite(qpos).all()
        and np.isfinite(action).all()
        and (np.linalg.norm(action, axis=1) <= 0.008001).all(),
        "command envelope",
    )
    start = offset = 0
    for e in d["episodes"]:
        end, stop = start + e["steps"], offset + e["samples"]
        verify_episode(e, force[start:end], checks[start:end], public[offset:stop])
        start, offset = end, stop
    need(start == len(force) == len(checks) and offset == len(public), "trailing data")


def verify_decision(d):
    ep = d["episodes"]
    need(ep and ep[0]["role"] == "initial" and ep[0]["tool"] is None, "initial")
    need(sum(e["steps"] for e in ep) == d["steps"] <= d["budget"] == p.B, "step budget")
    need(
        sum(e["steps"] for e in ep if e["role"] == "teacher")
        == d["teacher_steps"]
        <= 1800,
        "teacher budget",
    )
    for role in ("teacher", "probe"):
        need(sum(e["role"] == role for e in ep) <= 1, "support")
    need(not any(e["reason"] in p.UNSAFE for e in ep[:-1]), "continued after unsafe")
    unsafe = int(ep[-1]["reason"] in p.UNSAFE)
    candidates = [e for e in ep if e["role"] == "candidate"]
    first = candidates[0]["tool"] if candidates else "none"
    need(d["first"] == first and len(candidates) == len(d["choices"]), "selection")
    if "plan" in d:
        q = d["plan"]["quota"]
        need(
            len(q) == 5
            and min(q) >= 2
            and sum(q) == 18
            and sorted(d["plan"]["order"]) == list(range(5)),
            "allocations",
        )
    solved = False
    margin = 0.0
    j = 0
    for i, e in enumerate(ep):
        need(not solved, "continued after strict pass")
        if e["role"] == "validation":
            prev = ep[i - 1]
            need(
                e["rep"] in (1, 2)
                and prev["rep"] == e["rep"] - 1
                and prev["role"] in ("initial", "candidate", "validation")
                and e["policy"] == prev["policy"]
                and e["tool"] == prev["tool"]
                and prev["reason"] == "success",
                "validation binding",
            )
            if e["rep"] == 2:
                need(prev["public_peak"] < 15 - margin, "first margin")
                solved = e["reason"] == "success" and e["public_peak"] < 15 - margin
        else:
            need(
                e["rep"] == 0
                and (i == 0 or e["role"] in ("candidate", "probe", "teacher")),
                "roles",
            )
            if e["role"] == "candidate":
                choice = d["choices"][j]
                j += 1
                margin = choice["margin"]
                need(
                    choice["tool"] == e["tool"]
                    and choice["ok"] == (e["reason"] == "success")
                    and choice["risk"] == (e["public_peak"] >= 15)
                    and 0 <= margin <= 1,
                    "candidate",
                )
    need(
        d["policy"] == (ep[-1]["policy"] if solved else None)
        and d["winner"] == (ep[-1]["tool"] if solved else None),
        "verified policy",
    )
    need(d["unsafe"] == unsafe and d["strict"] == int(solved and not unsafe), "strict")
    need(d["charge"] == (d["steps"] if d["strict"] else p.B), "billed steps")
    need(d["first_hit"] == int(d["strict"] and first == d["winner"]), "first hit")
    if d["arm"] == "frozen_no_learning":
        need(all(e["role"] in ("initial", "validation") for e in ep), "frozen search")


def verify_batch(root, frozen, stage, schedule, start, stop):
    manifest = p.read(root / "manifest.json")
    it = p.rows(root / f"{stage}.jsonl")
    out = []
    for seed, family, arms in schedule:
        reference = None
        for a, selector in arms.items():
            d = next(it, None)
            need(
                d
                and (d["split"], d["seed"], d["arm"], d["family"])
                == (stage, seed, a, family)
                and d["key"] == f"{stage}-{a}-{seed}",
                "pairing",
            )
            need(
                d["freeze"] == d["after"] == frozen
                and start <= d["started"] <= d["ended"]
                and (stop is None or d["ended"] <= stop),
                "timing or freeze",
            )
            need(
                d["scene"]["seed"] == seed
                and d["knowledge"] == p.digest(manifest["K_start"])
                and d["episodes"][0]["policy"] == manifest["K_start"]["policy"]
                and d["tools"] == p.digest(manifest["tools"])
                and d["selector"] == selector,
                "selector or initial knowledge",
            )
            pair = (d["scene"], d["diagnosis"], d["episodes"][0])
            if reference is None:
                reference = pair
            need(reference == pair, "unmatched initial conditions")
            verify_decision(d)
            for i, tool in enumerate(manifest["tools"]):
                if d["choices"]:
                    need(
                        sum(c["tool"] == tool for c in d["choices"])
                        <= d["plan"]["quota"][i],
                        "tool quota",
                    )
            verify_trace(root, d)
            out.append(d)
    need(next(it, None) is None, "unexpected rows")
    return out


def verify_prior(root, frozen, stop=None):
    p.check_freeze(root, frozen, root / "frozen")
    for name in p.SUPPORT:
        need(p.sha(root / name) == p.sha(root / "frozen" / name), "audit sources")
    manifest = p.read(root / "manifest.json")
    need(
        manifest["baseline"] == p.BASELINE
        and manifest["freeze"] == frozen
        and manifest["B"] == p.B
        and manifest["blind"] == list(p.F3)
        and manifest["dev"] == list(p.DEV)
        and manifest["per_stratum"] == p.PER_STRATUM
        and manifest["arms"] == list(stats.ARMS)
        and manifest["bootstrap"] == 10000
        and manifest["bootstrap_seed"] == stats.BOOTSTRAP_SEED,
        "design",
    )
    models = p.read(root / "models.json")
    need(
        models["U0"] == manifest["U0"] == models["frozen_no_learning"]
        and models["hand_tool_selector"] == manifest["hand"],
        "controls",
    )
    ids = {a: p.digest(m) for a, m in models.items()}
    lineage = p.read(root / "lineage.json")
    need(set(lineage) == set(stats.ARMS[3:]), "lineage coverage")
    start = p.read(root / "system_freeze.json")["time_ns"]
    for g in (1, 2):
        dev, promo = f"dev{g}", f"promo{g}"
        train, test = [], []
        for i in range(1, 6):
            arm = f"U{g}-{i}"
            parent = ids["U0" if g == 1 else f"U1-{i}"]
            child = ids[f"proposal-{arm}"]
            train += [(s, f, {str(i): parent}) for s, f in p.config_ids(dev, i)]
            test += [
                (s, f, {f"p{i}": parent, f"c{i}": child})
                for s, f in p.config_ids(promo, i)
            ]
        dr = verify_batch(root, frozen, dev, train, start, stop)
        start = max(d["ended"] for d in dr)
        pr = verify_batch(root, frozen, promo, test, start, stop)
        start = max(d["ended"] for d in pr)
        for i in range(1, 6):
            arm = f"U{g}-{i}"
            before, proposed = [
                p.summary([d for d in pr if d["arm"] == f"{role}{i}"])
                for role in ("p", "c")
            ]
            # Re-derive the strict lexicographic gate from each paired ledger.
            accept = proposed["unsafe"] <= before["unsafe"] and (
                proposed["strict"],
                -proposed["charge"],
            ) > (before["strict"], -before["charge"])
            parent = ids["U0" if g == 1 else f"U1-{i}"]
            child = ids[f"proposal-{arm}"]
            need(
                lineage[arm]
                == dict(
                    parent=parent,
                    child=child,
                    dev=p.summary([d for d in dr if d["arm"] == str(i)]),
                    before=before,
                    proposed=proposed,
                    promoted=accept,
                    selector=ids[arm],
                )
                and ids[arm] == (child if accept else parent),
                "deployment gate",
            )
    legacy = retention.verify_old(root, {a: ids[a] for a in stats.ARMS[2:]}, frozen)
    return {a: ids[a] for a in stats.ARMS}, legacy


def tables(records):
    effects, matrix = stats.metrics(records)
    return {
        "effects.csv": effects,
        "tool_selection_matrix.csv": matrix,
        "sealed_results.csv": [{k: d[k] for k in FIELDS} for d in records],
    }


def budget(root, sealed):
    by_stage = {s: p.summary(list(p.rows(root / f"{s}.jsonl"))) for s in p.STAGES}
    by_stage["F3"] = p.summary(sealed)
    return dict(
        B=p.B,
        by_stage=by_stage,
        physics_steps=sum(r["steps"] for r in by_stage.values()),
        teacher_steps=sum(r["teacher_steps"] for r in by_stage.values()),
        legacy_steps=sum(r["steps"] for r in p.read(root / retention.REPORT)),
    )


def export(root, sealed):
    for name, items in tables(sealed).items():
        with (root / name).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    p.write(root / "budget.json", budget(root, sealed))


def verify_lock(root, lock, frozen, draw):
    need(
        lock["freeze"] == frozen
        and lock["prior"] == p.prior_hashes(root)
        and lock["time_ns"] < draw["time_ns"],
        "pre-unsealing evidence",
    )


def audit(root):
    frozen = p.read(root / "system_freeze.json")["SYSTEM_FREEZE_SHA256"]
    p.check_freeze(root, frozen, root / "frozen")
    need((root / "SHA256SUMS").read_text() == p.checksums(root), "checksum inventory")
    lock, draw = p.read(root / "sealed_lock.json"), p.read(root / "draw.json")
    verify_lock(root, lock, frozen, draw)
    arms, legacy = verify_prior(root, frozen, lock["time_ns"])
    schedule = [(s, f, arms) for s, f in p.blind_ids(draw["nonce"])]
    sealed = verify_batch(root, frozen, "F3", schedule, draw["time_ns"], None)
    computed = budget(root, sealed)
    need(
        computed == p.read(root / "budget.json") and legacy == computed["legacy_steps"],
        "budget",
    )
    results = tables(sealed)
    for name, data in results.items():
        with (root / name).open(newline="") as f:
            need(
                list(csv.DictReader(f))
                == [
                    {k: str(v) if v is not None else "" for k, v in r.items()}
                    for r in data
                ],
                name,
            )
    p.check_freeze(root, frozen, root / "frozen")
    print(
        json.dumps(
            dict(
                freeze=frozen,
                legacy=legacy,
                decisions=sum(r["n"] for r in computed["by_stage"].values()),
                physics_steps=computed["physics_steps"],
                F3=len(sealed),
                contrasts=[
                    r
                    for r in results["effects.csv"]
                    if r["method"] in ("U1", "U2") and r["metric"].startswith("R_")
                ],
            )
        )
    )


if __name__ == "__main__":
    audit(p.default_root())
