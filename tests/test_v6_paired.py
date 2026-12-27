"""Small synthetic fixtures for the standalone paired estimator."""

import json

import pytest

from franka_rsi.rsi.v6.paired import analyze


def _pair(seed, family, config, layout, initial, successful, overloaded=()):
    return [
        dict(seed=seed, family=family, config=config, layout=layout, arm=arm,
             initial=initial, final=arm in successful, overload=arm in overloaded)
        for arm in ("P0", "strong", "history", "P1")
    ]


def test_equal_weight_per_config_family_and_seed_with_unbalanced_counts():
    rows = _pair(1, "alpha", 1, 0, False, ("P1", "strong"), ("P0",))
    for layout in range(3):
        rows += _pair(1, "alpha", 2, layout, True, ("P0", "history"))
    rows += _pair(1, "beta", 1, 0, False, ("P1", "strong", "history"))
    for family in ("alpha", "beta"):
        rows += _pair(2, family, 1, 0, True, ("P0",))

    result = analyze(rows)
    assert json.loads(json.dumps(result, allow_nan=False)) == analyze(reversed(rows))
    assert result["bootstrap"]["replicates"] == 10_000
    first = result["per_seed"]["1"]
    assert first["families"]["alpha"]["arms"]["P1"]["final_sr"] == 0.5
    assert first["arms"]["P1"]["final_sr"] == 0.75
    assert first["comparisons"]["P1-P0"]["mean"] == 0.5
    child = result["arms"]["P1"]
    assert (child["initial_successes"], child["final_successes"], child["n"]) == (5, 2, 7)
    assert child["initial_sr"] == 0.625
    assert child["final_sr"] == 0.375
    assert child["delta"] == -0.25
    assert child["worst_seed_delta"] == child["worst_config_delta"] == -1
    assert result["arms"]["P0"]["overloads"] == 1
    comparisons = result["comparisons"]
    assert comparisons["P1-P0"] == {
        "mean": -0.25, "ci95": [-1, 0.75], "worst_seed": -1, "worst_config": -1,
    }
    # Identical arm trajectories must yield a zero-width paired interval.
    assert comparisons["P1-strong"]["ci95"] == [0, 0]
    # Equal mean, different trajectories.
    assert comparisons["P1-history"]["mean"] == 0
    low, high = comparisons["P1-history"]["ci95"]
    assert low < 0 < high


def test_layouts_stay_in_config_blocks():
    rows = []
    for config in range(2):
        rows += _pair(0, "alpha", config, 0, False, ("P1",))
        rows += _pair(0, "alpha", config, 1, False, ())
    result = analyze(rows)
    assert result["arms"]["P1"]["delta_ci95"] == [0.5, 0.5]
    assert result["comparisons"]["P1-P0"]["ci95"] == [0.5, 0.5]


def test_no_child_has_no_child_estimates():
    rows = _pair(0, "alpha", 0, 0, True, ("strong",))[:-1]
    result = analyze(rows)
    assert set(result["arms"]) == {"P0", "strong", "history"}
    assert result["comparisons"] == {}
    assert result["arms"]["P0"]["delta_ci95"] == [-1, -1]


def test_reject_duplicate_incomplete_or_inconsistent_pairs():
    rows = _pair(0, "alpha", 0, 0, True, ())
    with pytest.raises(ValueError, match="no paired"):
        analyze([])
    with pytest.raises(ValueError, match="duplicate"):
        analyze(rows * 2)
    with pytest.raises(ValueError, match="incomplete pair"):
        analyze(rows[1:])
    with pytest.raises(ValueError, match="incomplete pair"):
        analyze(rows + _pair(0, "alpha", 0, 1, False, ())[:-1])
    with pytest.raises(ValueError, match="family coverage"):
        analyze(rows + _pair(1, "beta", 0, 0, False, ()))
    with pytest.raises(ValueError, match="initial outcome"):
        analyze([dict(rows[0], initial=False), *rows[1:]])


@pytest.mark.parametrize("change", [
    {"arm": "other"}, {"family": ""}, {"config": True}, {"layout": "1"},
    {"initial": 1}, {"final": "false"}, {"overload": None}, {"final": True, "overload": True},
])
def test_reject_malformed_rows(change):
    rows = _pair(0, "alpha", 0, 0, False, ())
    with pytest.raises(ValueError):
        analyze([dict(rows[0], **change), *rows[1:]])
