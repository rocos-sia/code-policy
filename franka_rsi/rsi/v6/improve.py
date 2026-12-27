"""A-only meta training and physical selection, with immutable Level 2 artifacts."""

from collections import defaultdict
import json
import time

from ..boundary import BoundaryEnforcer
from . import learner, lever_env
from .batches import Trial, pin
from .evaluate import metrics
from .protocol import (
    ARCHIVE,
    LOG,
    ROOT,
    HERE,
    append,
    check_splits,
    digest,
    encode,
    read,
    save,
    sha,
)
from .retention import core_cases, run_core, retrieve_core
from .runtime import Controller

ENGINE = (
    "learner",
    "acquire",
    "trainer",
    "channels",
    "runtime",
    "baselines",
    "improve",
)


def immutable(folder, value):
    key = digest(value)
    path = HERE.parent / folder / (key + ".json")
    BoundaryEnforcer(ROOT).assert_write_allowed("level2", path.relative_to(ROOT))
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with path.open("x") as f:
            f.write(encode(value))
        path.chmod(0o444)
    if sha(path) != key:
        raise PermissionError("level 2 object mismatch")
    return key


def engine():
    return {n: sha(HERE / f"{n}.py") for n in ENGINE}


def historical():
    """Host strips all scenario keys before delivering paired development summaries."""
    if not all((ARCHIVE / f).is_file() for f in ["U3.json", "contact.json"]):
        return dict(missing=True)
    branches = []
    for key, v in read(ARCHIVE / "U3.json").items():
        h = v["history"]["entries"]
        if h[-1]["decision"]["tool_name"] == "sim_branch_search":
            branches.append(
                dict(
                    source=key,
                    stage="contact",
                    wrench="fz" in h[-1]["decision"]["observation_keys"],
                    support=[r["evaluation"]["sr_independent"] for r in h[-2:]],
                    n=h[-1]["evaluation"]["n_trials"],
                    overloads=v["overloads"],
                    safe=v["safe_sr"],
                    extra_steps=h[-1]["budget_spent"],
                )
            )
    pairs = []
    for key, v in read(ARCHIVE / "contact.json")["results"].items():
        for a, b in zip(v["U3_contact"], v["compliant_search"], strict=True):
            if a["trial_index"] != b["trial_index"]:
                raise ValueError("unpaired contact controls")
            pairs.append(
                dict(
                    source=key,
                    stage="handoff",
                    residual=a["safe_success"],
                    compliant=b["safe_success"],
                    delta_steps=b["steps"] - a["steps"],
                )
            )
    return dict(
        branches=branches,
        pairs=pairs,
        source={n: sha(ARCHIVE / n) for n in ("U3.json", "contact.json")},
    )


def training():
    # Only the contiguous support prefix. Never consume release or cold results.
    root = LOG / "v6-20261227-201002"
    trials = defaultdict(dict)
    with (root / "episodes.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["split"] != "train":
                break
            trials[r["arm"]][r["case"]] = r

    def feedback(sample):
        traces = []
        for r in sample.values():
            p = root / r["trace"]
            if sha(p) != r["trace_sha256"] or p.parent != root / "traces":
                raise ValueError("training evidence")
            traces.append([{"obs": e["obs"]} for e in read(p)])
        return learner.describe(traces)

    state = feedback(trials["generic"]) | dict(
        baseline=metrics(list(trials["generic"].values()))["safe_sr"],
        overloads=sum(r["overload"] for r in trials["generic"].values()),
    )
    history = []
    for a in ("p0-probe", "p1-program", "p2-program", "diagnostic-bc"):
        sample = trials[a]
        prev = trials["p1-program" if a == "p2-program" else "generic"]
        history.append(
            dict(
                route=a.split("-")[-1],
                **metrics(list(sample.values())),
                **feedback(sample),
                paired_gain=sum(
                    r["safe_success"] - prev[k]["safe_success"]
                    for k, r in sample.items()
                )
                / len(sample),
                trace_ids=[r["trace_sha256"] for r in sample.values()],
            )
        )
    return dict(state=state, history=history, split="train", source=root.name)


def update(parent, records, old):
    """Estimate paired effects within observable strata. Never match domain names."""
    groups = defaultdict(list)
    for r in records:
        if r["split"] != "train":
            raise PermissionError("inadmissible update")
        groups[tuple(learner.condition(r["state"]))].append(r)
    estimates, candidates = [], []
    for features, group in groups.items():
        actions = defaultdict(list)
        for g in group:
            prior = g["state"]["baseline"]
            for h in g["history"]:
                if h.get("refused"):
                    continue
                action = h["route"]
                if action == "program" and prior == 1:
                    action = "repeat"
                actions[action].append(
                    dict(
                        gain=h.get("paired_gain", h["safe_sr"] - prior),
                        cost=h["steps"],
                        n=h["n"],
                        risk=h["overloads"],
                        sr=h["safe_sr"],
                    )
                )
                if h["route"] == "program":
                    prior = h["safe_sr"]
        estimates_by_action = {
            k: {m: sum(t[m] for t in v) / len(v) for m in v[0]}
            for k, v in actions.items()
        }
        if not {"probe", "program", "repeat"} <= actions.keys():
            continue
        p, q, r = [estimates_by_action[k] for k in ("probe", "program", "repeat")]
        estimates.append(
            dict(
                condition=list(features),
                probe_gain=p["gain"],
                effects=estimates_by_action,
            )
        )
        # Branch search can overfit even a perfect support score. Retain an
        # independent check, never promote on the training gain alone.
        if (
            p["n"] >= 2
            and p["gain"] <= 0 < q["gain"]
            and q["sr"] == 1
            and not q["risk"]
            and r["gain"] <= 0
            and r["cost"] > 0
        ):
            child = dict(
                parent, condition=list(features), probe=False, minimum_structures=1
            )
            if child != parent:
                candidates.append(child)
    risky = [
        b
        for b in old.get("branches", [])
        if b["support"][1] > b["support"][0] and b["overloads"]
    ]
    pairs = old.get("pairs", [])
    diagnostics = dict(
        overfit_cases=len(risky),
        paired_n=len(pairs),
        residual_wins=sum(p["residual"] and not p["compliant"] for p in pairs),
        compliant_wins=sum(p["compliant"] and not p["residual"] for p in pairs),
        mean_extra_steps=sum(p["delta_steps"] for p in pairs) / max(1, len(pairs)),
        proposed_tests=(
            ["repeat under held-out perturbations before accepting support improvement"]
            if risky
            else []
        )
        + (
            [
                "pair residual and force feedback at fixed grasp error, stratify by observable wrench"
            ]
            if pairs
            else []
        ),
    )
    return candidates[:3], estimates, diagnostics


def choose(parent, children):
    if len(children) > 3:
        raise ValueError("candidate cap")
    rejected = []
    good = []
    for key, row in children.items():
        reasons = []
        if (
            parent["core_success"] - row["core_success"]
            or row["core_overloads"] - parent["core_overloads"]
        ):
            reasons.append("core regression")
        if row["overloads"] or row["adapt_overloads"] - parent["adapt_overloads"]:
            reasons.append("unsafe")
        if (row["safe_sr"], -row["cost"]) <= (parent["safe_sr"], -parent["cost"]):
            reasons.append("no strict lexicographic gain")
        if reasons:
            rejected.append(dict(candidate=key, reasons=reasons))
        else:
            good.append((row["safe_sr"], -row["cost"], key))
    return max(good)[2] if good else "P0", rejected


def develop(batches):
    exp = batches.exp
    path = exp.path
    source = engine()
    parent = immutable(
        "improvers", dict(params=learner.PARENT, source=source, parent=None)
    )
    train = training()
    old = historical()
    pin(path / "meta-evidence.json", dict(trajectory=train, legacy=old))
    sanitized = {
        k: [{a: x for a, x in item.items() if a != "source"} for item in old.get(k, [])]
        for k in ("branches", "pairs")
    }
    proposals, history, risk = update(learner.PARENT, [train], sanitized)
    methods = {
        "P0": learner.PARENT,
        "fixed1": learner.FIXED | dict(minimum_structures=1),
        "fixed2": learner.FIXED,
    }
    methods.update({f"child{i}": p for i, p in enumerate(proposals)})
    ids = {
        k: immutable(
            "improvers",
            dict(
                params=v,
                source=source,
                parent=parent if k.startswith("child") else None,
            ),
        )
        for k, v in methods.items()
    }
    # Fixed, fresh A-only development seeds. Disjoint from Phase 1 and M1.
    sets = {}
    for tag, start, n in [("train", 0, 6), ("valid", 6, 2), ("gate", 8, 8)]:
        sets[tag] = [
            dict(
                id=f"meta-{i}",
                family="A",
                config_seed=2100000000 + i,
                layout_seed=2200000000 + i,
                layout=lever_env.make_layout(2100000000 + i, 2200000000 + i),
            )
            for i in range(start, start + n)
        ]
    check_splits(sets)
    pin(
        path / "meta-design.json",
        dict(
            methods=ids,
            sets=sets,
            selection="safe_sr then acquisition steps",
            old=core_cases(),
        ),
    )
    results = {}
    for k, rule in methods.items():
        unit = "meta-" + k
        trial = Trial(batches, unit, sets["train"], sets["valid"], lever_env.run)
        fit = learner.learn(rule, trial)
        pin(path / (unit + ".json"), fit)
        score = batches.physical(
            "meta-gate",
            k,
            sets["gate"],
            lever_env.run,
            lambda: Controller(**fit["student"]),
            student=fit["student"],
        )
        core = batches.batch(
            "meta-core", k, core_cases(), lambda c: run_core(c, retrieve_core)
        )
        results[k] = dict(
            **metrics(score),
            cost=batches.costs[unit]["steps"],
            adapt_overloads={
                (r["case"], r["arm"].split("-")[-1])
                for label, rr in batches.by_batch.items()
                if label.startswith(unit + "-")
                for r in rr
                if r["overload"] and r["arm"] != "initial"
            },
            core_success={r["case"] for r in core if r["safe_success"]},
            core_overloads={r["case"] for r in core if r["overload"]},
        )
    selected, rejected = choose(
        results["P0"], {k: v for k, v in results.items() if k.startswith("child")}
    )
    best = max(
        ("fixed1", "fixed2"),
        key=lambda k: (
            -results[k]["overloads"],
            results[k]["safe_sr"],
            -results[k]["cost"],
        ),
    )
    for r in rejected:
        append(path / "rejections.jsonl", dict(reason="development gate", **r))
    methods_used = {"P0": "P0", "history": "P0", "strong": best}
    if selected != "P0":
        methods_used["P1"] = selected
    versions = {k: ids[v] for k, v in methods_used.items()}
    picked = methods[selected]
    decisions = []
    for n in (0, 2):
        states = train["history"][:n]
        left = dict(steps=60000, calls=6, teacher=20000)
        decisions.append(
            dict(
                state=train["state"],
                history=states,
                before=learner.decide(
                    learner.PARENT, train["state"], states, left
                ).export(),
                after=learner.decide(picked, train["state"], states, left).export(),
            )
        )
    freeze = dict(
        source=source,
        methods=versions,
        proposals=ids,
        selected=selected,
        strong=best,
        training=digest(read(path / "meta-evidence.json")),
        history=history,
        old=risk,
        diff={
            k: [learner.PARENT[k], v]
            for k, v in picked.items()
            if v != learner.PARENT[k]
        },
        decisions=decisions,
        rejected=rejected,
        rollback=parent,
        promotions=int(selected != "P0"),
        scope="A training and old counterexamples only",
        gate={
            k: {a: sorted(b) if isinstance(b, set) else b for a, b in r.items()}
            for k, r in results.items()
        },
    )
    if engine() != source:
        raise PermissionError("learner changed")
    lineage = immutable("lineage", freeze)
    record = dict(freeze, lineage=lineage)
    pin(path / "meta-lock.json", record)
    save(path / "improver_lineage.json", record)
    exp.mark("meta-locked", improver=digest(record), sealed_at=time.time())
    return record


def verify(record):
    if (
        engine() != record["source"]
        or sha(HERE.parent / "lineage" / (record["lineage"] + ".json"))
        != record["lineage"]
        or digest({k: v for k, v in record.items() if k != "lineage"})
        != record["lineage"]
    ):
        raise PermissionError("unsealed lineage")
    methods = {}
    for k, v in record["methods"].items():
        p = HERE.parent / "improvers" / (v + ".json")
        if sha(p) != v or read(p)["source"] != record["source"]:
            raise PermissionError("changed improver")
        methods[k] = read(p)["params"]
    return methods
