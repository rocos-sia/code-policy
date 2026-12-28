"""Engineering-only configurations. No study splits or deployment files."""

import json

import numpy as np
import pytest

from franka_rsi.rsi.v9 import continual, stream_policy, stream_world


POLICY = dict(replay=0.4, tolerance=0.05, isolate=0.6, reuse=0.7)


@pytest.fixture(scope="module")
def paired():
    return {
        method: continual.run_stream(5, "drift", POLICY, method)
        for method in ("U1", "naive_continual", "flat_no_library")
    }


def test_public_interface_and_clock():
    class Audit(stream_policy.Controller):
        def __call__(self, o):
            assert set(o) == {"tcp", "tip", "pivot", "time", "force", "vector"}
            assert o["time"] == len(self.packets) / 20
            assert json.loads(json.dumps(o, allow_nan=False)) == o
            return super().__call__(o)

    for i, lag in enumerate((1, 3, 3, 5)):
        case = stream_world.scene(3, "nominal", i, 20)
        assert case["delay"] == lag
        model, _ = stream_world._reset(case)
        assert model.opt.timestep == 1 / 200
        assert model.nu == 8
        ep, obs = stream_world.roll(case, Audit([]))
        assert obs.shape == ((ep["steps"] + 9) // 10, 13)
        assert ep["teacher_steps"] == 0
        assert ep["peak_n"] < 15


def test_all_trials_and_matrix_are_accounted_for(paired):
    for row in paired.values():
        assert json.loads(json.dumps(row, allow_nan=False)) == row
        assert row["hard_overload"] == row["timeout"] == row["teacher_steps"] == 0
        episodes = row["episodes"]
        assert sum(e["steps"] for e in episodes) == row["steps"]
        assert all(0 < e["steps"] <= e["limit"] <= 1600 for e in episodes)
        assert all(e["peak_n"] < 15 and e["teacher_steps"] == 0 for e in episodes)
        assert all(
            (e["reason"] == "success") == (e["stable_steps"] >= 61) for e in episodes
        )
        assert row["shield_abort"] == sum(
            e["reason"] == "shield_abort" for e in episodes
        )
        tests = [e for e in episodes if e["phase"] in {"cold", "matrix"}]
        assert len(tests) == 20
        assert all((e in tests) == (e["layout"] == 20) for e in episodes)
        reconstructed = [[None] * 4 for _ in range(5)]
        for e in tests:
            i = e["checkpoint"]
            j = int(e["task"][1:]) - 1
            assert reconstructed[i][j] is None
            reconstructed[i][j] = int(e["reason"] == "success")
            if j >= 2 and reconstructed[i][j]:
                assert 0 < e["crossing"][0] < e["crossing"][1] < e["steps"]
        assert reconstructed == [row["cold"], *row["matrix"]]


def test_physical_interference_and_scoped_recovery(paired):
    protected, naive, flat = paired.values()
    assert protected["strict"] == 1
    assert naive["strict"] == flat["strict"] == 0
    assert naive["matrix"][2][2] == 1 and naive["matrix"][3][2] == 0
    assert naive["matrix"][0][0] == 1 and naive["matrix"][3][0] == 0
    assert protected["matrix"][-1] == [1, 1, 1, 1]
    assert protected["matrix"][0][1] > protected["cold"][1]
    k = protected["knowledge"]
    assert [len(x["entries"]) for x in k["history"]] == [0, 1, 2, 3, 4]
    assert k["theta"][0] < 0 < k["entries"][-1]["theta"][0]
    assert naive["knowledge"]["theta"][0] > 0
    assert flat["knowledge"]["entries"] == []
    assert flat["matrix"][0][1] == flat["cold"][1]
    for event in protected["events"][2:]:
        assert event["failure"] and event["fit"] and event["accepted"]
        assert any(
            step["theta"] == event["candidate"]["theta"] for step in event["fit"]
        )
    gate = protected["events"][-1]
    assert gate["action"] == "rollback_and_isolate"
    assert any(
        c["slot"] == 2 and c["loss"] > POLICY["tolerance"] for c in gate["comparisons"]
    )


def test_paired_memoization_preserves_costs_and_independence(paired):
    blind = continual.run_stream(5, "drift", POLICY, "matched_blind_order")
    assert blind == paired["U1"]
    blind["events"][1]["probe"]["valid"] = False
    blind["episodes"][0]["scope"]["gap_m"] = -1
    blind["knowledge"]["entries"][0]["theta"][0] = 9.0
    assert blind["knowledge"]["history"][1]["entries"][0]["theta"][0] == 0.0
    assert continual.run_stream(5, "drift", POLICY, "U1") == paired["U1"]


def test_gate_can_reject_share_and_isolate():
    gate = continual.ConsolidationGate(POLICY)
    old = dict(
        scope=dict(gap_m=0.03, lag_ticks=1.0, load_n=2.0),
        base=dict(lag=0.05, margin=0.003),
        theta=[0.0] * 4,
    )
    candidate = dict(old, theta=[0.01, 0.0, 0.0, 0.0])
    unchanged, log = gate.update([old], candidate, False, None)
    assert unchanged == [old] and log["action"] == "rollback"
    updated, log = gate.update([old], candidate, True, lambda *_: 1.0)
    assert log["action"] == "shared_update"
    assert updated[0]["theta"] == candidate["theta"]
    quality = iter((1.0, 0.25))
    isolated, log = gate.update([old], candidate, True, lambda *_: next(quality))
    assert isolated == [old, candidate] and log["action"] == "rollback_and_isolate"
    np.testing.assert_allclose(log["comparisons"][0]["loss"], 0.75)
