"""Public failure-driven curriculum with a separate trusted layout factory."""

from collections import Counter
import numpy as np

from . import lever_env, slider_env
from .baselines import GOAL, SeedPush
from .continual import default_actor
from .batches import pin
from .protocol import check_splits, digest, rows

FACTORIES = {"A": lever_env, "B": slider_env}


def propose(evidence, seed):
    rng = np.random.default_rng(seed)
    errors = {
        family: sum(not ok for f, ok in evidence if f == family)
        / max(1, sum(f == family for f, _ in evidence))
        for family in sorted(FACTORIES)
    }
    weak = max(errors, key=errors.get)
    risk = min(errors, key=errors.get)
    if risk == weak:
        risk = next(f for f in sorted(FACTORIES) if f != weak)
    return [(risk, "forgetting"), (weak, "weakness")] + [
        (f, "uniform") for f in rng.permutation(sorted(FACTORIES)).tolist()
    ]


def approve(ideas, seed, used):
    rng = np.random.default_rng(seed)
    count = Counter()
    accepted = []
    for family, reason in ideas:
        if (
            family not in FACTORIES
            or reason not in ("forgetting", "weakness", "uniform")
            or count[family] >= len(ideas) // 2
        ):
            continue
        config = int(rng.integers(4100000000, 5200000000))
        layout = int(rng.integers(5200000000, 6300000000))
        case = dict(
            id=f"expand-{layout}",
            family=family,
            config_seed=config,
            layout_seed=layout,
            layout=FACTORIES[family].make_layout(config, layout),
            reason=reason,
        )
        check_splits(dict(used, expansion=accepted + [case]))
        accepted.append(case)
        count[family] += 1
    while count and max(count.values()) > len(accepted) / 2:
        family = count.most_common(1)[0][0]
        accepted.remove(next(r for r in reversed(accepted) if r["family"] == family))
        count[family] -= 1
    return accepted


def run(b, sets):
    # Training outcomes only. No development, release, regression or scoring feedback.
    data = [
        ("A" if r["split"] == "train" else "B", r["safe_success"])
        for r in rows(b.root / "episodes.jsonl")
        if (r["split"] == "train" and r["arm"] == "generic")
        or r["split"] == "b-acquire-train"
    ]
    used = sets.copy()
    archive = []
    for cycle in range(2):
        seed = int(digest([b.root.name, cycle])[:16], 16)
        ideas = propose(data, seed)
        cases = approve(ideas, seed, used)
        used[f"cycle{cycle}"] = cases
        record = dict(
            ideas=ideas,
            cases=cases,
            shortfall=len(ideas) - len(cases),
            family=Counter(c["family"] for c in cases),
            counts=dict(
                new_seed=len(cases),
                new_physics=len(cases),
                new_goal=len(cases),
                new_family=0,
            ),
        )
        pin(b.root / f"expansion-{cycle}.json", record)
        archive.append(record)
        for family, env in FACTORIES.items():
            goal = GOAL if family == "A" else slider_env.GOAL
            make = (
                default_actor(b.exp.store, goal)
                if goal in b.exp.store.snapshot()["published"]
                else SeedPush
            )
            batch = [c for c in cases if c["family"] == family]
            if batch:
                result = b.physical(
                    f"expand{cycle}-train",
                    family,
                    batch,
                    env.run,
                    make,
                    unit="curriculum",
                )
                data.extend((family, r["safe_success"]) for r in result)
    pin(b.root / "curriculum.json", archive)
