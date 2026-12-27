from dataclasses import asdict
import json
import numpy as np
import pytest
from franka_rsi.rsi.v7 import student as s, physics
from franka_rsi.rsi.v7.meta_evolve import MetaImprover, evolve
from franka_rsi.rsi.v7.stores import digest


def experience(parent, case, day):
    return dict(
        case=case,
        day=day,
        parent=parent.sha,
        constant_mae=0.005,
        law_mae=0.001,
        validated=True,
        redundancy=0.5,
        gain=0.2,
        known=True,
        state=s.signature(
            [dict(error=0.007, peak=3.0, tilt=0.0, lag=0.1, load=2.0, speed=0.006)]
        ),
    )


def gate(key, block=False):
    def score(pool):
        return [
            [
                dict(
                    case=key,
                    success=[True, True],
                    unsafe=int(block and i > 0),
                    charge=4500 - i * 180,
                )
            ]
            for i, _ in enumerate(pool)
        ]

    return score


def test_two_seals_and_full_rejection():
    p = MetaImprover()
    for day in (3, 4):
        case, key = digest(day), digest(["gate", day])
        args = dict(allowed={case: [day]}, gate_ids=[key])
        rows = [experience(p, case, day)]
        keep, record = evolve(p, rows, gate(key, True), **args)
        assert keep == p and all(c["reasons"] for c in record["candidates"])
        next_p, r = evolve(p, rows, gate(key), **args)
        assert len(r["candidates"]) >= 2 and r["promoted"]
        assert (
            next_p.sha != p.sha
            and r["counterfactual"][0]["before"] != r["counterfactual"][0]["after"]
        )
        p = MetaImprover(**json.loads(json.dumps(asdict(next_p))))


@pytest.mark.parametrize("bad", ["test", "gate", "wrong_day", "parent"])
def test_firewall(bad):
    p = MetaImprover()
    r = experience(p, "train", 3)
    if bad == "wrong_day":
        r["day"] = 5
    elif bad == "parent":
        r["parent"] = "different"
    else:
        r["case"] = bad
    with pytest.raises(ValueError):
        evolve(
            p,
            [r],
            lambda _: pytest.fail("gate executed"),
            allowed={"train": [3]},
            gate_ids=["gate"],
        )


def test_discovery_and_local_layer():
    x = np.linspace(0.01, 0.095, 24)
    for values, expect_local in [
        (x * 0.2, False),
        (x * 0.2 + 0.004 * np.sin(82 * x), True),
    ]:
        model = s.fit([dict(v=v, travel=y) for v, y in zip(x, values)])
        assert bool(model["radial"]) == expect_local
        assert np.mean(np.abs(s.predict(model, x) - values)) < 0.0015


def test_real_unlabelled_probe_disentanglement():
    def observe(delay, mass, friction, damping, stick):
        samples = []
        for j, a in enumerate([0.003, 0.005, 0.007, 0.008]):
            layout = physics.layout(
                "slide", 621 + j, j, delay, mass, friction, damping, 0.091, stick=stick
            )
            ctrl = s.Controller(s.program(s.constant(0.01117), a))
            r = physics.run(layout, ctrl)
            assert all(
                "stamp" not in t["obs"] and "delay" not in t["obs"] for t in r["trace"]
            )
            samples.append(
                dict(
                    s.measure(r["trace"], ctrl.release, r["error_m"]),
                    error=r["error_m"],
                    peak=r["peak_n"],
                    tilt=0.0,
                    speed=a,
                )
            )
        return samples

    ref = observe(1, 0.12, 0.30, 2.5, 0)
    assert s.diagnose(observe(5, 0.12, 0.30, 2.5, 0), ref) == "onset"
    assert s.diagnose(observe(1, 0.45, 0.04, 0.25, 0), ref) == "coast"
    assert s.diagnose(observe(1, 0.21, 1.6, 3, 1.4), ref) == "load"
