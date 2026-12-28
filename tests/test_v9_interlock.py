"""Only engineering T5, never the independent positive controls or sealed jobs."""

import json

import mujoco as mj
import numpy as np
import pytest

from franka_rsi.rsi.v9 import (
    evolve,
    host,
    interlock_chain_env as env,
    library,
    recount,
    study,
)
from franka_rsi.rsi.v9.composer import Composer, signature

K = dict(lag_s=0.05, stop_m=0.0025, theta=[-1.4, 0.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def observed():
    return host.compose(1, "nominal", "T5", evolve.HAND, K, "U1")


def test_only_public_telemetry_and_real_stops():
    class Passenger:
        aborts = 0

        def execute(self, o, advance):
            for i in range(5):
                assert set(o) == {
                    "tcp",
                    "time",
                    "q",
                    "goal",
                    "poses",
                    "force",
                    "vector",
                }
                assert o["time"] == i / 20 and len(o["q"]) == 9
                for k, v in o["poses"].items():
                    assert set(v) == {"pos", "axis"}
                    assert k == "target" or k.startswith("mech_")
                    v["pos"][0] += 1
                o = advance([0, 0, 0])
                assert o["poses"]["target"]["pos"][0] < 0.5

    c = env.scene(1, "drift")
    m = env.model_for(c)
    assert m.opt.timestep == 0.005 and m.nu == 8 and m.npair == len(c["bolts"]) == 2
    assert (m.jnt_type[9:] == mj.mjtJoint.mjJNT_SLIDE).all()
    ep, t = env.roll(c, Passenger())
    assert ep["steps"] == 50 and not np.any(t["qpos"][:, 9:])


def test_physical_order(observed):
    d, (ep,), t = observed
    assert d["strict"] and d["order_correct"] and d["distractor_skip"]
    assert d["committed"] == d["scene"]["bolts"][::-1]
    blocks = [e for e in d["events"] if e["event"] == "block"]
    assert len(blocks) == ep["shield_abort"] == 2
    assert blocks[0]["mech"] == "target"
    assert all(e["progress"] < 0.002 and e["slope"] > 10 for e in blocks)
    assert 0 < max(t["totals"]) < 15 and ep["stable_steps"] == 61
    assert t["qpos"][: blocks[1]["step"] // 10 + 1, 9].max() < 0.0015
    recount.verify_physics(dict(ep, suite="T5"), t)
    assert json.loads(host.encode(d))["teacher_steps"] == 0


def test_opposite_order_cannot_unlock():
    d, (ep,), t = host.compose(
        1, "nominal", "T5", evolve.HAND, K, "matched_blind_order"
    )
    keys = sorted(set(d["scene"]["pos"]) - {"target"})
    assert [e["mech"] for e in d["events"] if e["event"] == "select"][1:-1] == keys
    assert d["distractor_steps"] > 0 and not d["distractor_skip"]
    assert t["clock"][-1] == pytest.approx(ep["steps"] * 0.005)
    if not d["order_correct"]:
        assert not d["strict"]


def test_anonymous_and_permuted():
    cases = [env.scene(i, "nominal") for i in range(100)]
    assert {len(c["bolts"]) for c in cases} == {1, 2}
    assert len({tuple(c["bolts"]) for c in cases}) == 8
    assert len({tuple(c["pos"]["mech_0"]) for c in cases}) == 100


def test_classification_signature():
    x = np.zeros((4, 13))
    x[:, 9] = [0, 0.3, 1.0, 3.5]
    x[:, 3] = [0.3, 0.30025, 0.30046, 0.30068]
    a = signature(x, 0.3)
    x[-1, 3] = 0.34
    b = signature(x, 0.3)
    assert a["stiffness"] > 40 * b["stiffness"] and a["slope"] == 50


def test_no_world_dependency(observed):
    d, (ep,), trace = observed
    names = ["target", *sorted(set(d["scene"]["pos"]) - {"target"})]
    cfg = d["scene"]
    ctrl = Composer(evolve.HAND, K, "U1")

    def packet(i):
        row = trace["obs"][i]
        return dict(
            time=i / 20,
            tcp=row[:3].tolist(),
            force=row[3],
            vector=row[4:7].tolist(),
            poses={
                k: dict(pos=v.tolist(), axis=cfg["axes"][k])
                for k, v in zip(names, row[7:].reshape(-1, 3))
            },
            goal=cfg["goal"],
        )

    it = iter(enumerate(trace["action"]))

    def play(a):
        i, b = next(it)
        np.testing.assert_allclose(a, b, atol=1e-12)
        if i + 1 == len(trace["action"]):
            raise env.End
        return packet(i + 1)

    with pytest.raises(env.End):
        ctrl.execute(packet(0), play)
    assert ctrl.events == d["events"] and ep["reason"] == "success"


def test_no_teacher_or_t6_in_evolution():
    for stage, task in [("sealed", "stream"), ("dev", "T6"), ("promo", "T5")]:
        with pytest.raises(ValueError):
            evolve.mutate([dict(stage=stage, task=task)], 1)
    with pytest.raises(ValueError):
        host.deploy((None, dict(config=1, task="T6", stage="dev"), []))
    with pytest.raises(ValueError):
        host.deploy((None, dict(config=10000000, task="T5", stage="dev"), []))


def test_schedule_disjoint():
    p = study.schedule()
    cases = [
        *p["gate"],
        *p["anchor"],
        *(c for arm in (p["dev"] + p["promo"]) for c in arm),
    ]
    assert all(c["task"] != "T6" for c in cases)
    cases.extend(p["reference"])
    assert len(cases) == len({c["config"] for c in cases})
    assert all(c["config"] < 10000000 for c in cases)


def test_model_integrity(tmp_path):
    path = tmp_path / "k.json"
    library.save(
        path,
        dict(
            schema=9,
            teacher_steps=0,
            knowledge=K,
            policy=evolve.HAND,
            primitive="public_contact_composer",
        ),
    )
    assert library.load(path, host.sha(path)).p == evolve.HAND
    with pytest.raises(ValueError):
        library.load(path, "0" * 64)
    with pytest.raises(ValueError):
        library.run_path("../unsafe")


def test_fail_closed_reservation(tmp_path):
    locations = [tmp_path / "a", tmp_path / "b"]
    study.reserve(tmp_path, locations, dict(state="spent"))
    for p in [*locations, tmp_path / "sealed_lock.json"]:
        assert p.stat().st_mode & 0o222 == 0 and library.read(p)["state"] == "spent"
    with pytest.raises(FileExistsError):
        study.reserve(tmp_path, locations, dict(state="spent"))
