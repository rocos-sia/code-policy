"""Independent checks of support physics, exposure, metrics and promotion gates."""

import copy

import pytest
from franka_rsi.rsi.v7_2 import (
    probe,
    probe_host,
    protocol,
    learner,
    evolve,
    host,
    effects,
)
from franka_rsi.rsi.v7_1.baseline import read
from franka_rsi.rsi.v7_1.protocol import _sample


@pytest.mark.parametrize("kind", ["drawer", "latch", "cup"])
@pytest.mark.parametrize("delay", [1, 3, 5])
def test_pulse(kind, delay):
    c = next(c for c in _sample(7213000, [kind], 3) if c["delay"] == delay)
    p = probe.ActiveShortProbe(0.020, 0.0048)
    r = probe_host.run(protocol.scene(c, 0), p)
    s = p.features()
    assert 350 <= r["steps"] <= 650
    assert r["detached"] and r["reason"] == "probe_complete"
    assert r["steps"] == (s["rest_tick"] + 8) * 10
    assert s["valid"] and s["release_speed"] > 0.006
    assert s["safety_margin_n"] > 0 and s["contact_force_profile"]["start_peak"] > 0
    assert s["release_tick"] - s["contact_tick"] <= 22
    assert s["stop_lag_est"] * s["release_speed"] == pytest.approx(
        s["post_release_disp"]
    )


@pytest.mark.parametrize(
    "stroke,speed", [(0.009, 0.003), (0.040, 0.005), (0.01, 0.009), (0.03, 0.001)]
)
def test_pulse_limits(stroke, speed):
    with pytest.raises(ValueError):
        probe.ActiveShortProbe(stroke, speed)


def test_gate_strict_then_steps():
    def pair(strict, total, unsafe=0):
        return [dict(case="A", strict=strict, total=total, unsafe=unsafe)]

    g = dict(
        U0=pair(0, 1500),
        refit=pair(1, 3000),
        cautious=pair(1, 2000),
        rapid=pair(1, 1000, 1),
    )
    assert evolve.gate(g)["winner"] == "cautious"
    g.update(U0=pair(1, 2000))
    assert not evolve.gate(g)["promoted"]
    g["rapid"][0]["case"] = "B"
    with pytest.raises(ValueError):
        evolve.gate(g)


def test_no_reopen_across_run_names(tmp_path):
    opts = dict(log=tmp_path / "log", library=tmp_path / "library")
    token = protocol.claim(tmp_path / "a", "digest", **opts)
    with pytest.raises(FileExistsError):
        protocol.claim(tmp_path / "b", "other", **opts)
    assert read(tmp_path / "a" / "sealed_lock.json") == token
    assert not (tmp_path / "b").exists()
    with pytest.raises(PermissionError):
        list(protocol.cases(protocol.SEEDS["sealed"], 8))


def test_strict_charges_and_unsafe():
    d = dict(
        arm="A",
        kind="foo",
        split="test",
        case="A",
        seed=1,
        stratum="matched",
        decision=dict(samples=0),
    )
    rows = [
        dict(
            role=role,
            steps=100,
            unsafe=False,
            reason="success",
            index=j,
            safe_success=True,
            peak_n=2,
        )
        for j, role in [(0, "support"), (10, "validation"), (20, "eval"), (21, "eval")]
    ]
    rows[0].update(reason="timeout", safe_success=False)
    a = host.metrics(rows, d)
    assert (
        a["strict"] == 0
        and a["full"] == 1
        and a["charge"] == 12800
        and a["total"] == 400
    )
    rows[0].update(reason="force_limit", peak_n=16, unsafe=True)
    b = host.metrics(rows, d)
    assert b["first_force"] == b["force"] == 1 and not b["full"]
    with pytest.raises(ValueError):
        host.metrics(rows[:-1], d)
    rows[0]["steps"] = 13000
    with pytest.raises(ValueError):
        host.metrics(rows, d)


@pytest.mark.parametrize(
    "field", ["seed", "case", "delay", "mass", "kind", "score", "friction", "qpos"]
)
def test_no_privileged_inputs(field):
    x = dict(tau=None, ci=None, distance=0.076, time=0.0, uncertainty=0.01)
    x[field] = 0
    with pytest.raises(ValueError):
        learner.decide(x, None, dict(mode="hand"))


def test_dev_samples_and_fixed_cost(tmp_path):
    (tmp_path / "traces").mkdir()
    c = next(protocol.cases(7213000, 1))
    policy = copy.deepcopy(learner.PARENT)
    specs = [
        dict(mode="learn", policy=policy),
        dict(mode="hand"),
        dict(mode="fixed", program=learner.fixed(0.0043, 0.007)),
    ]
    for spec in specs:
        rows, d = host.job((tmp_path, "pilot", c, spec["mode"], spec))
        cost = d["metrics"]
        assert cost["online"] == int(spec["mode"] != "fixed")
        assert (cost["adapt"] == 0) == (spec["mode"] == "fixed")
        assert cost["total"] == cost["adapt"] + cost["validation"] + cost["eval_steps"]
        assert [x["index"] for x in rows[-3:]] == [10, 20, 21]
    assert policy == learner.PARENT


def test_local_residual_and_censored_measurement():
    a = dict(rmse=0.6, knots=[0.0, -0.2, 0.5])
    assert learner.residual(a, 0.5)["delta_n"] == 0.5
    assert learner.residual(a, 0.8)["family"] == "linear"
    assert not probe.measure([dict(force=2)], None, None, None)["valid"]


def test_stratification_failure():
    with pytest.raises(ValueError):
        effects.effects([])


def test_no_cam_or_overlap_in_development():
    seen = set()
    for phase in ["dev", "promo"]:
        for name in protocol.CHAINS:
            batch = list(protocol.cases(protocol.SEEDS[phase][name], 3))
            assert not any(
                c["kind"] == "cam_detent" or c["seed"] in seen for c in batch
            )
            seen.update(c["seed"] for c in batch)
    assert len(seen) == 270
