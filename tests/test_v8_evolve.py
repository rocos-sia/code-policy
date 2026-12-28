"""Pure synthetic Dev and Promo fixtures. No simulator or study data."""

import copy
import json

import pytest

from franka_rsi.rsi.v8 import evolve


def example(route, disp=0.0):
    signature = dict(
        disp=disp, lag=0.0, nonlinear=0.2, jitter=0.1, margin=0.8, load=0.1, side=0.0
    )
    outcomes = {
        r: dict(strict=int(r == route), steps=3000 + cost, teacher_steps=cost)
        for r, cost in zip(evolve.ROUTES, [0, 1000, 2200, 0])
    }
    return dict(signature=signature, outcomes=outcomes)


@pytest.mark.parametrize("route", evolve.ROUTES[1:])
def test_public_split_is_learned_from_paired_outcomes(route):
    # All four route names are eligible. Flipping the observed outcomes must
    # reverse the prediction for identical public features and proposal seed.
    law = evolve.ROUTES[0]
    for left, right in [(law, route), (route, law)]:
        dev = [example(left, -0.1), example(right, 0.1)] * 5
        frozen = copy.deepcopy(dev)
        proposals = evolve.proposals(dev, 902)
        assert tuple(proposals) == evolve.CANDIDATES
        for p in json.loads(json.dumps(proposals, allow_nan=False)).values():
            assert evolve.select(p, dev[0]["signature"]) == left
            assert evolve.select(p, dev[1]["signature"]) == right
            assert p["fallback"] == "keep" and p["fit"]["misses"] == 0
        assert frozen == dev


def test_independent_reproducible_seeds_and_bounded_budgets():
    dev = [example(r, i * 0.1) for i, r in enumerate(evolve.ROUTES)] * 4
    chains = [evolve.proposals(dev, seed) for seed in range(5)]
    assert len({json.dumps(p) for p in chains}) == 5
    assert evolve.proposals(dev, 2) == chains[2]
    for chain in chains:
        for p in chain.values():
            assert 0.016 <= p["travel"] <= 0.024
            assert 0.003 <= p["speed"] <= 0.004
            assert 1000 <= p["bc_steps"] <= 1500 and p["bc_steps"] % 10 == 0
            assert p["dagger_rounds"] in (2, 3)
            assert 1000 <= p["dagger_steps"] <= 1400 and p["dagger_steps"] % 10 == 0
            assert p["dagger_rounds"] * p["dagger_steps"] <= 3200


def test_probe_budget_and_retry_depend_on_dev():
    law, bc, dagger, _ = evolve.ROUTES
    easy = example(law)
    for r in (bc, dagger):
        easy["outcomes"][r]["strict"] = 1
    # No public evidence distinguishes the one exceptional case. BC can
    # recover it, but using BC alone would be worse on the other cases.
    hard = [example(law) for _ in range(9)] + [example(bc)]
    for row in hard:
        row["signature"].update(margin=0.1, jitter=0.6)
    a = evolve.proposals([easy] * 10, 5)["compact"]
    b = evolve.proposals(hard, 5)["compact"]
    assert a["fallback"] == "keep" and b["fallback"] == bc
    assert b["fit"]["misses"] == b["fit"]["rescued"] == 1
    assert a["travel"] > b["travel"] and a["speed"] > b["speed"]
    assert a["bc_steps"] < b["bc_steps"]
    assert a["dagger_rounds"] == 2 and b["dagger_rounds"] == 3


@pytest.mark.parametrize("field", ["task", "config", "delay", "fault", "mass", "seed"])
def test_no_privileged_inputs(field):
    row = example("residual_bc")
    policy = evolve.proposals([row], 24)["compact"]
    bad = dict(row["signature"], **{field: 1})
    with pytest.raises(ValueError):
        evolve.select(policy, bad)
    with pytest.raises(ValueError):
        evolve.proposals([dict(row, signature=bad)], 24)
    with pytest.raises(ValueError):
        evolve.proposals([dict(row, **{field: 1})], 24)
    row["outcomes"]["residual_bc"][field] = 1
    with pytest.raises(ValueError):
        evolve.proposals([row], 24)


def test_invalid_dev_data():
    with pytest.raises(ValueError):
        evolve.proposals([], 4)
    with pytest.raises(ValueError):
        evolve.proposals([example("residual_bc", float("nan"))], 4)
    row = example("residual_dagger")
    row["outcomes"].pop("residual_bc")
    with pytest.raises(ValueError):
        evolve.proposals([row], 4)


def promo(config):
    return [
        dict(
            config=config,
            method=method,
            route=route,
            signature=example(route)["signature"],
            strict=1,
            steps=4000,
            teacher_steps=500,
        )
        for method, route in zip(("U0", *evolve.CANDIDATES), evolve.ROUTES)
    ]


def test_promotion_priority_and_explicit_rejection_reasons():
    rows = promo(2)
    rows[0].update(strict=0, steps=500, teacher_steps=0)
    rows[1].update(steps=4001, teacher_steps=0)
    rows[3].update(teacher_steps=499)
    verdict = evolve.gate(rows)
    assert verdict["promoted"] and verdict["winner"] == "cautious"
    v = verdict["verdicts"]
    assert v["U0"]["reason"] == "lower_strict"
    assert v["compact"]["reason"] == "higher_steps"
    assert v["balanced"]["reason"] == "higher_teacher_steps"
    assert v["cautious"]["reason"] == "higher_strict"
    assert all(v[k]["beats_parent"] for k in evolve.CANDIDATES)


def test_ties_and_paired_decisions_are_independent_of_input_order():
    a, b = promo(10), promo(11)
    assert not evolve.gate(a + b)["promoted"]
    a[0]["steps"] += 1
    b[1]["travel"] = 0.02
    rows = a[::2] + b[::-1] + a[1::2]
    verdict = evolve.gate(rows)
    assert verdict["winner"] == "compact"
    assert verdict["verdicts"]["balanced"]["reason"] == "tie_candidate_order"
    pairs = evolve.compare(rows, verdict["winner"])
    assert len(pairs) == 6
    assert {p["candidate"] for p in pairs if p["selected"]} == {"compact"}
    assert all(p["changed"] for p in pairs)
    for pair in pairs:
        assert pair["delta_steps"] == (-1 if pair["config"] == 10 else 0)
        assert ("travel" in pair["changes"]) == (
            pair["config"] == 11 and pair["selected"]
        )


def test_reject_partial_duplicate_and_invalid_promotion_outcomes():
    rows = promo(8)
    for bad in ([], rows[:-1], rows + rows, rows[:-1] + promo(9)[-1:]):
        with pytest.raises(ValueError):
            evolve.gate(bad)
    for change in (dict(strict=2), dict(steps=0), dict(teacher_steps=3201)):
        with pytest.raises(ValueError):
            evolve.gate([dict(rows[0], **change), *rows[1:]])
