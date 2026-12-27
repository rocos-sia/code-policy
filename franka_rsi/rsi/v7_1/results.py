"""Paired configuration effects. No resampling of individual layouts or arms."""

from collections import defaultdict
from statistics import mean
import numpy as np
from .baseline import write, read
from .evidence import forecast, bucket
from .host import csv_out
from .protocol import CHAINS
from .pilot import summary


def bootstrap(table, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    data = defaultdict(dict)
    for r in table:
        data[(r["kind"], r["stratum"], r["case"])][r["arm"]] = r["passed"]
    result = []
    for kind in ["all", "cup", "drawer", "latch", "slide"]:
        keys = sorted(k for k in data if kind in ("all", k[0]))
        values = {a: np.array([data[k][a] for k in keys], float) for a in data[keys[0]]}
        values["pooled"] = np.mean([values[a] for a in CHAINS], axis=0)
        blocks = sorted(set(k[:2] for k in keys))
        ids = []
        for block in blocks:
            idx = [i for i, k in enumerate(keys) if k[:2] == block]
            ids.append(rng.choice(idx, (plan["bootstrap"], len(idx))))
        picks = np.column_stack(ids)
        for child in CHAINS + ["pooled"]:
            for baseline in ["U0", "original", "new", "best", "hand"]:
                delta = values[child] - values[baseline]
                lo, hi = np.quantile(delta[picks].mean(axis=1), [0.025, 0.975])
                result.append(
                    dict(
                        kind=kind,
                        child=child,
                        baseline=baseline,
                        n=len(keys),
                        effect=float(delta.mean()),
                        lo=float(lo),
                        hi=float(hi),
                    )
                )
    return result


def uncertainty(decisions, episodes):
    adverse = {r["id"]: r["unsafe"] for r in episodes}
    groups = defaultdict(list)
    for d in decisions:
        if d["spec"]["mode"] != "learn" or not d["split"].startswith(
            ("promo/", "sealed")
        ):
            continue
        pred = d["decision"]["before"]
        key = (d["split"], d["arm"], bucket(d["inputs"]), pred["a"], pred["b"])
        groups[key].append(int(adverse[d["episode_ids"][0]]))
    table = []
    for (split, arm, key, a, b), items in groups.items():
        n = len(items)
        f = forecast(a, b, n)
        l, h = f["count_interval"]
        table.append(
            dict(
                split=split,
                arm=arm,
                calibration=key,
                a=a,
                b=b,
                n=n,
                hits=sum(items),
                pred=f["prob"],
                lo=l,
                hi=h,
                covered=int(l <= sum(items) <= h),
                width=h - l,
                brier=mean((i - f["prob"]) ** 2 for i in items),
            )
        )
    return table


def accounting(rows):
    def bill(group):
        return dict(
            episodes=len(group),
            steps=sum(r["steps"] for r in group),
            force=sum(r["peak_n"] > 15 for r in group),
            timeout=sum(r["reason"] == "timeout" for r in group),
            unsafe=sum(r["unsafe"] for r in group),
        )

    return dict(
        **bill(rows),
        by_phase={
            phase: bill([r for r in rows if r["split"] == phase])
            for phase in sorted({r["split"] for r in rows})
        },
    )


def finalize(path, results, episodes, decisions):
    table = [d["metrics"] for _, d in results]
    csv_out(path / "sealed_paired.csv", table)
    csv_out(path / "stage3_sealed_results.csv", summary(results))
    effects = bootstrap(table, read(path / "manifest.json")["plan"])
    csv_out(path / "effects.csv", effects)
    csv_out(path / "risk_coverage.csv", uncertainty(decisions, episodes))
    write(path / "budget.json", accounting(episodes))
    parent = {d["case"]: (rs, d) for rs, d in results if d["arm"] == "U0"}
    pairs = []
    for rs, d in results:
        if d["arm"] not in CHAINS:
            continue
        pr, pd = parent[d["case"]]
        if (
            not pr
            or not rs
            or pr[0]["layout"] != rs[0]["layout"]
            or pr[0]["program"] == rs[0]["program"]
        ):
            continue
        pairs.append((pr[0], rs[0], pd, d))
    if pairs:
        # Illustrative post hoc selection, never used in the estimates.
        a, b, _, _ = max(
            pairs,
            key=lambda t: (
                t[0]["reason"] != t[1]["reason"],
                t[0]["kind"] == "latch",
                t[2]["metrics"]["passed"] != t[3]["metrics"]["passed"],
            ),
        )
        refs = [
            next(r for r in episodes if r["split"] == "fixture" and r["arm"] == m)
            for m in ("success", "early", "late")
        ]
        fields = [
            "id",
            "layout",
            "trace",
            "trace_sha256",
            "peak_n",
            "reason",
            "steps",
            "first_contact",
            "program",
            "arm",
            "case",
        ]
        write(
            path / "replay_input.json",
            [{k: r[k] for k in fields} for r in [*refs, a, b]],
        )
    write(path / "effects.json", effects)
    old = read(path / "legacy_gate.json")
    safety = {}
    for arm in ["U0", *CHAINS]:
        safety[arm] = {
            k: sum(r["unsafe"] for r in table if r["kind"] == k and r["arm"] == arm)
            for k in ["drawer", "cup", "slide", "latch"]
        }
    safe = all(safety[a][k] <= v for a in CHAINS for k, v in safety["U0"].items())
    primary = next(
        e
        for e in effects
        if (e["kind"], e["child"], e["baseline"]) == ("latch", "pooled", "U0")
    )
    write(
        path / "claim.json",
        dict(
            safety=safety,
            safety_gate=safe,
            old=old,
            primary=primary,
            improvement=bool(primary["lo"] > 0 and safe and all(old.values())),
        ),
    )
