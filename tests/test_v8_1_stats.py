"""Synthetic configuration pairs only. No simulator or benchmark data."""

import numpy as np
import pytest

from franka_rsi.rsi.v8_1 import stats


@pytest.fixture(scope="module")
def rows():
    records = []
    for i, task in enumerate("ABCD"):
        for j, perturbation in enumerate(("drift", "new")):
            for k in range(10):
                config = 100 * i + 10 * j + k
                for method in stats.METHODS:
                    child = method == "chain-1"
                    hold = method == "hold-1"
                    strict = int(child or (hold and k >= 2) or k % 2 == 0)
                    failed = int((child or hold or method == "U0") and k < 2)
                    switched = int(failed and not hold and (child or k == 0))
                    records.append(
                        dict(
                            method=method,
                            task=task,
                            perturbation=perturbation,
                            config=config,
                            initial="parametric_law",
                            final="safe_residual_rl" if switched else "parametric_law",
                            strict=strict,
                            safe_sr=(1 + strict) / 2,
                            steps=6200
                            + config
                            - 250 * (child or hold)
                            - 300 * hold * failed,
                            teacher_steps=0,
                            shield_abort=0,
                            hard_overload=0,
                            timeout=1 - strict,
                            failed=failed,
                            switched=switched,
                            rescued=switched * strict,
                        )
                    )
    np.random.default_rng(101).shuffle(records)
    return records


@pytest.fixture(scope="module")
def effects(rows):
    return stats.compute(rows)


def test_stratified_config_pairs(effects):
    index = {(r["scope"], r["method"], r["baseline"], r["metric"]): r for r in effects}
    assert len(index) == len(effects) == 6 * (8 + 2 * 5) * 11

    def interval(scope, method, baseline, metric):
        row = index[scope, method, baseline, metric]
        return [row[k] for k in ("estimate", "low", "high")]

    # A common configuration-specific cost cancels in every paired draw.
    assert interval("all", "pooled", "always_safe_rl", "steps") == pytest.approx(
        [50] * 3
    )
    assert interval("CD", "chain-1", "U0", "steps") == pytest.approx([250] * 3)
    # Exactly one of five chains gains on odd configurations. Replicate the
    # two independent strata by sampling their ten paired effects directly.
    rng = np.random.default_rng(810401)
    gains = sum((rng.integers(10, size=(10_000, 10)) % 2).sum(axis=1) for _ in range(2))
    expected = np.array([50, *np.percentile(100 * gains / 20, [2.5, 97.5])])
    assert interval("D", "chain-1", "U0", "strict") == pytest.approx(expected)
    assert interval("D", "pooled", "oracle_bc_ref", "strict") == pytest.approx(
        expected / 5
    )
    assert interval("D", "pooled", "U0", "safe_sr") == pytest.approx(expected / 10)
    assert interval("D", "pooled", "U0", "timeout") == pytest.approx(
        -expected[[0, 2, 1]] / 500
    )


def test_matched_switch_ablation(effects):
    rows = {
        (r["method"], r["baseline"], r["metric"]): r
        for r in effects
        if r["scope"] == "CD"
    }
    for i in range(1, 6):
        effect = rows[f"chain-{i}", f"hold-{i}", "strict"]
        assert effect["estimate"] == (10 if i == 1 else 0)
    for metric, expected in (("steps", -12), ("strict", 2), ("rescue_rate", 100)):
        pooled = rows["pooled", "matched_hold", metric]
        assert pooled["estimate"] == pytest.approx(expected)
        if metric != "rescue_rate":
            single = rows["chain-1", "hold-1", metric]
            for key in ("low", "high"):
                assert pooled[key] == pytest.approx(single[key] / 5)


def test_conditional_rescue_and_empty_denominators(effects):
    subset = {
        (r["baseline"], r["metric"]): r
        for r in effects
        if r["scope"] == "D" and r["method"] == "pooled"
    }
    assert subset["U0", "rescued"]["estimate"] == pytest.approx(-6)
    rate = subset["U0", "rescue_rate"]
    assert (rate["value"], rate["base_value"], rate["estimate"]) == (100, 50, 50)
    rng = np.random.default_rng(810401)
    failures = sum(
        (rng.integers(10, size=(10_000, 10)) < 2).sum(axis=1) for _ in range(2)
    )
    assert rate["valid_draws"] == np.count_nonzero(failures)
    missing = subset["always_parametric", "rescue_rate"]
    assert missing["value"] == 100 and missing["valid_draws"] == 0
    assert all(missing[k] == "NA" for k in ("base_value", "estimate", "low", "high"))


def test_route_switch_matrix(rows):
    matrix = stats.matrix(rows)
    for scope in stats.SCOPES:
        for method in (*stats.METHODS, "pooled", "matched_hold"):
            group = [r for r in matrix if r["scope"] == scope and r["method"] == method]
            assert sum(r["fraction"] for r in group) == pytest.approx(1)
            assert sum(r["count"] for r in group) == group[0]["configs"]
            if method == "matched_hold":
                assert all(r["switched"] == r["rescued"] == 0 for r in group)
                assert sum(r["failed"] for r in group) == group[0]["configs"] / 25
    switched = next(
        r
        for r in matrix
        if r["method"] == "pooled" and r["scope"] == "CD" and r["initial"] != r["final"]
    )
    assert switched["count"] == switched["rescued"] == switched["switched"] == 8 / 5


def test_incomplete_pairs_rejected(rows):
    with pytest.raises(ValueError, match="duplicate"):
        stats.compute(rows + rows[:1])
    with pytest.raises(ValueError, match="incomplete"):
        stats.compute(rows[1:])
    with pytest.raises(ValueError, match="cross-stratum"):
        stats.compute([*rows[:-1], dict(rows[-1], task="invalid")])
    for changes in ({"failed": 1}, {"switched": 1}, {"initial": "safe_residual_rl"}):
        with pytest.raises(ValueError, match="matched hold"):
            stats.compute(
                [dict(r, **changes) if r["method"] == "hold-2" else r for r in rows]
            )


def test_plot_from_paired_estimates(tmp_path, rows, effects):
    stats.plot(tmp_path, rows, effects)
    assert (tmp_path / "effects.png").read_bytes().startswith(b"\x89PNG")
