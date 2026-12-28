"""Public signal unit tests and isolated engineering checks. Never replay physics on Sealed."""

import inspect
import json

import numpy as np
import pytest

from franka_rsi.rsi.v9 import evolve
from franka_rsi.rsi.v9_1 import host, library, recount, recontact_audit, study
from franka_rsi.rsi.v9_1.composer import Composer
from franka_rsi.rsi.v9_1.interlock_chain_env import End
from franka_rsi.rsi.v9_1.multi_recontact_vault_env import TwinCatch
from franka_rsi.rsi.v9_1.recontact_guard import RecontactGuard


def test_guard_api_and_ramp():
    g = RecontactGuard()
    assert list(inspect.signature(g.project).parameters) == [
        "force",
        "tcp_x",
        "request",
        "retreat",
    ]
    output = []
    for i in range(7):
        a, record = g.project(1.0, 0.4 + i * 0.0002, 0.00479)
        output.append(a)
        assert record[1] == (i < 2)
    assert np.all(np.diff(output) >= 0)
    assert output[2] == g.step and output[-1] == 0.00479
    for i in range(5):
        assert g.project(1.0, 0.42, 0.00479)[0] == 0.00479


@pytest.mark.parametrize("loss", [0.0, 0.001, 0.249999])
def test_rearm_after_long_travel(loss):
    g = RecontactGuard()
    for j in range(100):
        g.project(0.9, 0.3 + 0.001 * j, 0.00479)
    assert not g.recontact_armed
    assert g.project(loss, 0.4, 0.00479)[0] <= 0.0017 and g.recontact_armed
    assert g.project(4.0, 0.401, 0.00479)[0] < 0.0017
    assert g.project(0.9, 0.401, 0.00479)[0] <= 0.0017 and g.recontact_armed


def test_spike_requires_fresh_settling_and_retreat_preserved():
    g = RecontactGuard()
    for f in [1.0, 1.0, 5.5, 1.0, 1.0, 1.0]:
        limited, state = g.project(f, 0.4, 0.004)
        assert state[1] and limited <= g.step
    for _ in range(6):
        g.project(1.0, 0.4, 0.004)
    assert not g.recontact_armed
    assert g.project(1.0, 0.4, -0.004, retreat=True)[0] == -0.004 and g.recontact_armed
    g.reset(0.408)
    assert g.project(0.0, 0.406, 0.005)[0] <= 0.0005


@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_feedback_fails_closed(value):
    with pytest.raises(ValueError):
        RecontactGuard().project(value, 0.36, 0.003)


def test_same_primitive_for_all_and_only_one_ablation():
    for method in {*recount.SHARED, "U1", recount.BLIND, recount.GUARD, recount.LEGACY}:
        agent = Composer(evolve.HAND, {}, method)
        assert type(agent.limiter) is RecontactGuard
        a, _ = agent.limiter.project(0.0, 0.44, 0.00479)
        assert a == (0.00479 if method == recount.LEGACY else 0.0017)


def test_two_independent_springs_need_compression_and_recoil():
    c = TwinCatch(dict(catches=[0.034, 0.055], rate=3000.0, unseat=0.0005))
    assert c.load(0.032, 0.0) == 0
    assert c.load(0.0348, 0.0) < 0 and c.load(0.032, 0.0) == 0 and not any(c.open)
    for j, x in enumerate((0.034, 0.055)):
        assert c.load(x + 0.002, 0.0) == pytest.approx(-6.0)
        assert c.load(x + 0.0017, -0.01) < 0 and not c.open[j]
        assert c.load(x + 0.0014, 0.0) == 0 and c.open[j]
    assert c.load(0.076, 0.0) == 0 and all(c.open)


@pytest.mark.parametrize("stage", ["dev", "promo", "anchor", "gate"])
@pytest.mark.parametrize("task", ["T6", "T7"])
def test_no_vault_training(stage, task):
    with pytest.raises(ValueError):
        host.deploy(
            (
                None,
                dict(stage=stage, task=task, config=9320000),
                [("U1", 1, "U1", {}, {})],
            )
        )
    with pytest.raises(ValueError):
        evolve.mutate([dict(stage=stage, task=task)], 9390999)


def test_schedule_and_exclusive_reservation(tmp_path):
    s = study.schedule()
    cases = [
        *s["gate"],
        *s["anchor"],
        *(v for stage in s["dev"] + s["promo"] for v in stage),
    ]
    assert {x["task"] for x in cases} == {"stream", "T5"}
    cases.extend(s["diagnostic"] + s["reference"])
    assert len(cases) == len({x["config"] for x in cases})
    assert all(9300000 <= x["config"] < 9370000 for x in cases)
    assert len(recount.ARMS) == 20 and sum(recount.PER_STRATUM.values()) == 40
    lock = tmp_path / "global"
    study.reserve(tmp_path, [lock], dict(state="spent"))
    assert library.read(lock) == library.read(tmp_path / "sealed_lock.json")
    with pytest.raises(FileExistsError):
        study.reserve(tmp_path, [lock], {})


def test_short_terminal_tick_and_multiple_touch_scales():
    tip = np.zeros(23)
    tip[[1, 7, 21]] = [0.8, 0.9, 15.3]
    t = dict(
        tip_force=tip,
        totals=tip,
        contacts=np.where(tip > 0, 0, -1),
        force=np.array([0, 0.9, 0, 15.3]),
        travel=np.zeros(23),
        guard=np.zeros((3, 8)),
    )
    row = dict(
        stage="diagnostic",
        task="T6",
        config=0,
        method=recount.LEGACY,
        chain=0,
        trace="unit",
    )
    (one,) = recontact_audit.events(row, t, 10)
    assert one["peak_step"] == 22 and one["window_end"] == 23 and one["hard"]
    assert len(list(recontact_audit.events(row, t, 1))) == 2
    t["contacts"][21] = 1
    assert not list(recontact_audit.events(row, t, 10))


def test_t5_reproducible_by_public_input_alone():
    k = dict(lag_s=0.05, stop_m=0.0025, theta=[-1.16, 0.2, 0.0, 0.0])
    d, (ep,), t = host.compose(9392001, "nominal", "T5", evolve.HAND, k, "U1")
    assert not ep["teacher_steps"] and not d["hard_overload"]
    row = dict(d, method="U1", task="T5")
    recount.verify_physics(dict(ep, suite="T5"), t)
    recount.check_composition(row, ep, t)
    assert recontact_audit.verify_witnesses(row, t) > 0
    scene = d["scene"]
    keys = ["target", *sorted(set(scene["pos"]) - {"target"})]

    def packet(i):
        frame = t["obs"][i]
        return dict(
            time=i * 0.05,
            goal=scene["goal"],
            tcp=frame[:3].tolist(),
            force=frame[3],
            vector=frame[4:7].tolist(),
            poses={
                key: dict(pos=v.tolist(), axis=scene["axes"][key])
                for key, v in zip(keys, frame[7:].reshape(-1, 3))
            },
        )

    calls = iter(enumerate(t["action"]))

    def feed(a):
        i, b = next(calls)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        if i + 1 == len(t["action"]):
            raise End
        return packet(i + 1)

    replay = Composer(evolve.HAND, k, "U1")
    with pytest.raises(End):
        replay.execute(packet(0), feed)
    assert json.loads(host.encode(replay.events)) == json.loads(
        host.encode(d["events"])
    )
    np.testing.assert_allclose(replay.guard_log, t["guard"], atol=1e-12)
