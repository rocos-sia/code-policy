"""Use only engineering A/B/C fixtures, never a held-out or promotional seed."""

import json
import numpy as np
import pytest
from franka_rsi.rsi.v8_1 import evolve, host, learner as L, study, world
from franka_rsi.rsi.v8_1.deceptive_barrier_env import resistance


def case(task="C", i=1):
    return dict(
        stage="engineering",
        chain=0,
        task=task,
        config=8102000 + i,
        perturbation="new",
        device="unknown",
        delay=(1, 3, 5)[i % 3],
    )


@pytest.mark.parametrize(
    "warn,abort", [(8.49, 12.0), (11.81, 13.0), (9.0, 11.9), (10.0, 13.51)]
)
def test_limits(warn, abort):
    with pytest.raises(ValueError):
        L.CompliantSafetyShield(warn, abort)


def packet(f, t=0):
    return dict(force=f, vector=[f, 0.0, 0.0], time=t, tcp=[0.37, 0.0, 0.17])


def test_active_unloading():
    s = L.CompliantSafetyShield(11.8, 13.5)
    commands = [
        s.project(packet(13.5 if not i else 0, i / 20), [0.006, 0, 0]) for i in range(9)
    ]
    assert all(a[0] < 0 for a in commands[:4])
    assert all(not any(a) for a in commands[4:])
    assert (
        s.finished
        and s.event["peak"] == 13.5
        and s.event["peak_tcp"] == [0.37, 0.0, 0.17]
    )
    assert s.abort_requested and s.termination == "shield_abort"


def test_vector_and_warning_slow():
    s = L.CompliantSafetyShield(9.0, 13.5)
    a = s.project(dict(packet(1), vector=[2, 8.7, 0]), [0.006, 0, 0])
    assert a[0] < 0.002 and s.warnings and not s.finished


@pytest.mark.parametrize("i", [1, 2, 4])
def test_indistinguishable(i):
    def run(k):
        c = world.scene(case(k, i), 0)
        out, t = world.roll(c, L.ActiveShortProbe(), limit=650)
        assert (
            out["reason"] == "probe_complete"
            and max(row[0] for row in t["checks"]) < 0.022
        )
        assert world.model_for(c).opt.timestep == 0.005
        return t

    a, c = run("A"), run("C")
    for k in ("obs", "action", "tool", "forces"):
        assert np.array_equal(a[k], c[k])


def test_friction_relief():
    c = world.scene(case(), 0)
    for q in [0.0, 0.01, 0.022]:
        assert resistance(c, q, 0.02, 0) == (0, c["friction"])
    x = c["lobes"][1]
    assert resistance(c, x, 0.02, 0)[1] > resistance(c, x, 0.02, -0.0002)[1] + 10


def test_residual_is_local_and_force_dependent():
    x = np.zeros(11)
    theta = np.array([-1.0, 0.2, 0.3, 0.2])
    assert not L.residual(theta, x).any()
    x[0] = 0.6
    assert not L.residual(np.zeros(4), x).any()
    dx = L.residual(theta, x)
    x[2] = 1
    assert L.residual(theta, x)[0] < dx[0] and dx[1] < 0


def test_power_budget_and_zero_teacher(monkeypatch):
    def forbidden(*a):
        pytest.fail("teacher leak")

    monkeypatch.setattr(host.teacher, "label", forbidden)
    method = "always_safe_rl"
    ep, r = host.job((None, case(), method, evolve.ARMS[method]))
    assert r["teacher_steps"] == 0 and r["strict"] and r["hard_overload"] == 0
    assert r["steps"] == sum(e["steps"] for e in ep) <= 18000
    assert r["fit"][0]["theta"] == [0.0] * 4 and any(r["theta"])
    assert all(e["peak_n"] < 15 for e in ep)
    assert r["train_abort"] >= 1
    assert [e["layout"] for e in ep[-2:]] == [20, 21]


def test_oracle_billing():
    ep, r = host.job((None, case("B"), L.BC, evolve.ARMS[L.BC]))
    assert (
        r["teacher_steps"] == sum(e["steps"] for e in ep if e["phase"] == "train") > 0
    )
    assert r["teacher_steps"] < r["steps"]


def test_effect_of_switch():
    p = dict(
        evolve.DEFAULT,
        rule="tree",
        threshold=4.0,
        tight=12.0,
        rebound=0.005,
        min_motion=0.012,
        stalled=0.9,
        residual=2.0,
        slope=40.0,
    )
    _, a = host.job((None, case(), "test", p))
    _, b = host.job((None, case(), "test", dict(p, disable_switch=True)))
    assert a["signature"] == b["signature"] and a["initial"] == b["initial"] == L.PARAM
    assert a["rescued"] and b["failed"] and not b["strict"]
    assert not b["switched"] and not b["hard_overload"]


def test_roll_back_and_radius():
    data = np.zeros((10, 13))
    data[:, 6] = 0.08

    def run(event):
        opt = L.SafeResidualRL(dict(evolve.DEFAULT, generations=2))
        best, records = opt.fit(lambda *a: (data, event))
        best["theta"][0] = 3.0
        assert opt.rollback()[0]["theta"][0] != 3.0
        return [r["sigma"] for r in records]

    good = run(None)
    bad = run({"t": 1})
    assert good[-1] > good[0] and bad[-1] < bad[0]


@pytest.mark.parametrize("stage", ["dev", "promo"])
def test_splits(stage):
    ids = set()
    for i in range(1, 6):
        rows = study.configs(stage, i)
        assert {r["task"] for r in rows} == set("ABC")
        assert len(rows) == 18
        for r in rows:
            assert r["config"] not in ids
            ids.add(r["config"])


def test_seal_denied_without_registered_run():
    with pytest.raises(PermissionError):
        study.configs("sealed")


def test_lock_is_exclusive(tmp_path):
    p = tmp_path / "lock.json"
    study.witness(p, {"trial": 1})
    with pytest.raises(FileExistsError):
        study.witness(p, {"trial": 2})
    assert json.loads(p.read_text()) == {"trial": 1}


def test_reject_object_weights(tmp_path):
    with pytest.raises(TypeError):
        host.save_npz(tmp_path / "bad.npz", dict(theta=[object()]))


def test_promotion_lexicographic():
    rows = [
        dict(
            method=m,
            strict=int(i != 0 or m != "p1"),
            steps=steps,
            switched=0,
            rescued=0,
            hard_overload=0,
            timeout=0,
            shield_abort=0,
        )
        for i in range(18)
        for m, steps in [("U0", 4), ("p1", 1), ("p2", 3), ("p3", 4)]
    ]
    assert evolve.promote(rows)["winner"] == "p2"
    for d in rows:
        d["steps"] = 4
    assert evolve.promote(rows)["winner"] == "U0"
