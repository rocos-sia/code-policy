"""Paired SafeSR estimates for V6 §5.3. Also importable from a run directory."""

from collections.abc import Iterable, Mapping
from random import Random
from statistics import fmean, quantiles


_BASELINES = ("P0", "strong", "history")
_ARMS = _BASELINES + ("P1",)
_DRAWS = 10_000
_RNG_SEED = 0


def _group(rows):
    pairs = {}
    for row in rows:
        if not isinstance(row, Mapping) or any(
            type(row.get(k)) is not int for k in ("seed", "config", "layout")
        ):
            raise ValueError("expected integer seed, config and layout")
        if not isinstance(row.get("family"), str) or not row["family"].strip():
            raise ValueError("expected non-empty family")
        key = (row["seed"], row["family"], row["config"], row["layout"])
        arm = row.get("arm")
        if arm not in _ARMS:
            raise ValueError(f"unknown arm {arm!r} at {key}")
        if any(type(row.get(k)) is not bool for k in ("initial", "final", "overload")):
            raise ValueError(f"expected boolean outcomes at {key}")
        if row["final"] and row["overload"]:
            raise ValueError(f"overload cannot count as SafeSuccess at {key}")
        pair = pairs.setdefault(key, {})
        if arm in pair:
            raise ValueError(f"duplicate arm {arm} at {key}")
        pair[arm] = row

    if not pairs:
        raise ValueError("no paired observations")
    arms = _ARMS if any("P1" in pair for pair in pairs.values()) else _BASELINES
    grouped = {}
    # Canonical order makes bootstrap draws invariant to log order.
    for key, pair in sorted(pairs.items()):
        if pair.keys() != set(arms):
            raise ValueError(f"incomplete pair at {key}, missing {sorted(set(arms) - pair.keys())}")
        if len({r["initial"] for r in pair.values()}) != 1:
            raise ValueError(f"initial outcome differs between arms at {key}")
        seed, family, config, _ = key
        configs = grouped.setdefault(seed, {}).setdefault(family, {})
        configs.setdefault(config, []).append(pair)
    if len({tuple(families) for families in grouped.values()}) != 1:
        raise ValueError("incomplete family coverage across seeds")
    return grouped, arms


def _rates(layouts, arms):
    """Compute contrasts as integer count differences before normalizing."""
    n = len(layouts)
    initial = sum(pair["P0"]["initial"] for pair in layouts)
    final = {a: sum(pair[a]["final"] for pair in layouts) for a in arms}
    rates = {"initial": initial / n}
    for arm in arms:
        rates[arm] = final[arm] / n
        rates[arm + "-initial"] = (final[arm] - initial) / n
    if "P1" in arms:
        for arm in _BASELINES:
            rates["P1-" + arm] = (final["P1"] - final[arm]) / n
    return rates


def _mean(scores):
    return {key: fmean(s[key] for s in scores) for key in scores[0]}


def _intervals(strata):
    rng = Random(_RNG_SEED)
    samples = {}
    for _ in range(_DRAWS):
        # Each resampled seed retains every family. Each configuration vector
        # holds all layouts and arms, including their paired differences.
        draw = [
            _mean(rng.choices(configs, k=len(configs)))
            for seed in rng.choices(strata, k=len(strata))
            for configs in seed
        ]
        for key, value in _mean(draw).items():
            samples.setdefault(key, []).append(value)
    result = {}
    for key, values in samples.items():
        cuts = quantiles(values, n=40, method="inclusive")
        result[key] = [cuts[0], cuts[-1]]
    return result


def _summary(configs, rates, arms):
    layouts = [pair for config in configs for pair in config]
    initial = sum(pair["P0"]["initial"] for pair in layouts)
    return {
        "configs": len(configs),
        "min_layouts_per_config": min(map(len, configs)),
        "arms": {
            arm: {
                "n": len(layouts),
                "initial_successes": initial,
                "final_successes": sum(pair[arm]["final"] for pair in layouts),
                "overloads": sum(pair[arm]["overload"] for pair in layouts),
                "initial_sr": rates["initial"],
                "final_sr": rates[arm],
                "delta": rates[arm + "-initial"],
            }
            for arm in arms
        },
        "comparisons": {
            "P1-" + arm: {"mean": rates["P1-" + arm]} for arm in _BASELINES
        } if "P1" in arms else {},
    }


def analyze(rows: Iterable[Mapping]) -> dict:
    """Return JSON-ready point estimates, raw counts and paired percentile CIs.

    Each row identifies one seed, family, config, layout and arm. Outcomes
    initial and final are SafeSuccess flags. P1 may be absent from the entire
    study. Callers must check the observed layouts against the sealed manifest
    separately, as a layout absent from every arm cannot be inferred here.
    """
    grouped, arms = _group(rows)
    strata, all_configs, seed_rates, per_seed = [], [], [], {}
    for seed, families in grouped.items():
        by_family, seed_configs, family_rates, blocks = {}, [], [], []
        for family, indexed in families.items():
            configs = list(indexed.values())
            scores = [_rates(layouts, arms) for layouts in configs]
            rates = _mean(scores)
            by_family[family] = _summary(configs, rates, arms)
            seed_configs.extend(configs)
            family_rates.append(rates)
            blocks.append(scores)
        rates = _mean(family_rates)
        per_seed[str(seed)] = {**_summary(seed_configs, rates, arms), "families": by_family}
        all_configs.extend(seed_configs)
        seed_rates.append(rates)
        strata.append(blocks)

    result = _summary(all_configs, _mean(seed_rates), arms)
    result["per_seed"] = per_seed
    result["bootstrap"] = {
        "replicates": _DRAWS, "seed": _RNG_SEED,
        "method": "paired percentile 95%, seeds then configurations within each family",
    }
    ci = _intervals(strata)
    config_rates = [s for seed in strata for family in seed for s in family]
    for arm, stats in result["arms"].items():
        key = arm + "-initial"
        stats["initial_sr_ci95"] = ci["initial"]
        stats["final_sr_ci95"] = ci[arm]
        stats["delta_ci95"] = ci[key]
        stats["worst_seed_delta"] = min(s[key] for s in seed_rates)
        stats["worst_config_delta"] = min(s[key] for s in config_rates)
    for key, stats in result["comparisons"].items():
        stats["ci95"] = ci[key]
        stats["worst_seed"] = min(s[key] for s in seed_rates)
        stats["worst_config"] = min(s[key] for s in config_rates)
    return result
