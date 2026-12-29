"""Synthetic checks only. No study execution, lock creation or simulator needed."""

from copy import deepcopy
from inspect import getsource

import numpy as np
import pytest

from franka_rsi.rsi.v12_meta_rsi import learner as l, protocol as p, recount, study
from franka_rsi.rsi.v12_meta_rsi import statistics_v12 as stats


def packet():
    return dict(
        samples=[
            [0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.065, 4.0, 0.0, 0.0, 1.0],
        ],
        goal=0.06,
        retreats=2,
        stage=1,
    )


def test_public_features():
    d = l.context(packet())
    assert tuple(d) == l.FEATURES
    assert d["lag"] == 2 and d["contact_rank"] == 3 and d["sustained"] == 3
    assert d["overshoot"] == pytest.approx(5)
    assert d["error_mm"] == pytest.approx(5)
    assert d["drag"] == 3 and d["peak"] == 4
    # "lag" is also a public feature.
    assert not any(f in getsource(l) for f in set(p.DEV + p.F3) - set(l.FEATURES))


@pytest.mark.parametrize("key", ["family", "seed", "mass", "delay", "reason", "scene"])
def test_no_host_fields(key):
    with pytest.raises(ValueError):
        l.context({**packet(), key: 0})
    with pytest.raises(ValueError):
        l.update(l.U0, [{**sample(), key: 1}])


def sample(strict=1, risk=0):
    def choice(i, v, gain):
        return dict(tool=l.TOOLS[i], variant=v, gain=gain, scale=1.3, risk=risk)

    return dict(
        diagnosis=l.context(packet()),
        strict=strict,
        choices=[choice(2, 4, 20), choice(0, 0, 0), choice(3, 0, 4)],
    )


def test_intermediate_and_pair_credit():
    record = sample()
    child = l.update(l.U0, [record])
    a, b, c = child["memory"][0]["trials"]
    assert a["unlock"] == 1 and a["to"] == 3 and a["win"] == 0
    assert b["unlock"] == b["win"] == 0
    assert c["win"] == 1 and c["unlock"] == 0
    d = record["diagnosis"]
    rule = l.plan(child, d, d, 2)
    assert rule["transitions"][2][3] == 1
    assert rule["variants"][2][0] == 4 and rule["sigma"] < 1.7
    assert rule["margin"] == 0
    assert l.U0 == {"memory": []}
    grandchild = l.update(child, [sample(0)])
    assert len(grandchild["memory"]) == 2 and len(child["memory"]) == 1
    assert not any(t["unlock"] or t["win"] for t in grandchild["memory"][1]["trials"])


def test_transition_changes_next_action():
    record = sample()
    # Equal direct evidence for two successors, only one follows tool 2.
    other = deepcopy(record)
    other["choices"][0]["tool"] = l.TOOLS[0]
    other["choices"][-1]["tool"] = l.TOOLS[1]
    child = l.update(l.U0, [record, other] * 10)
    d = record["diagnosis"]
    modified = deepcopy(child)
    for row in modified["memory"]:
        row["trials"][0]["to"] = 1
    assert l.plan(child, d, d, 2)["order"][0] == 3
    assert l.plan(modified, d, d, 2)["order"][0] == 1


def test_validation_and_floors():
    child = l.update(l.U0, [sample(0, 1)] * 50)
    d = l.context(packet())
    rule = l.plan(child, d, d)
    assert 0 < rule["margin"] <= 1
    distant = dict(d, error_mm=-120)
    assert l.plan(child, distant, distant)["margin"] == 0.0
    assert sum(rule["quota"]) == sum(l.QUOTA)
    assert all(x >= lo >= 2 for x, lo in zip(rule["quota"], l.FLOOR))
    assert rule["quota"][1] >= 3 and rule["quota"][3] >= 3


@pytest.mark.parametrize(
    "wins,bill,unsafe,accept",
    [
        (11, 501, 2, True),
        (10, 499, 2, True),
        (10, 500, 1, False),
        (9, 400, 0, False),
        (11, 499, 3, False),
        (10, 499, 3, False),
    ],
)
def test_strict_promotion(wins, bill, unsafe, accept):
    parent = dict(n=16, strict=10, charge=500, unsafe=2)
    assert (
        p.promote(parent, dict(n=16, strict=wins, charge=bill, unsafe=unsafe)) is accept
    )


def test_validation_has_two_reps_and_no_search_for_frozen():
    calls = []

    def evaluate(policy, role, name, rep=0):
        calls.append((role, rep))
        return packet(), rep != 2

    assert l.search(evaluate, l.U0, learn=False)["policy"] is None
    assert calls == [("initial", 0), ("validation", 1), ("validation", 2)]


def test_frozen_source_guard(monkeypatch):
    hashes = p.sources(study.SOURCE)
    h = p.digest(hashes)
    monkeypatch.setattr(
        p, "read", lambda _: dict(SYSTEM_FREEZE_SHA256=h, sources=hashes)
    )
    assert study.verify(h) == h
    monkeypatch.setattr(p, "sources", lambda _: dict(hashes, extra="file"))
    with pytest.raises(ValueError, match="source freeze"):
        study.verify(h)


def test_existing_lock_blocks_before_draw(monkeypatch):
    monkeypatch.setattr(study, "LOCK", study.SOURCE / "study.py")
    with pytest.raises(PermissionError):
        study.seal(1)


def test_write_exclusive(monkeypatch):
    def exists(path, mode):
        assert mode == "x"
        raise FileExistsError

    monkeypatch.setattr(p.Path, "open", exists)
    with pytest.raises(FileExistsError):
        p.write(study.LOCK, {})


def test_host_split_support_and_noise_disjoint():
    ids = [
        s for stage in p.STAGES for i in range(1, 6) for s, _ in p.config_ids(stage, i)
    ]
    assert len({s + rep * 100000 for s in ids for rep in range(3)}) == 3 * len(ids)
    assert not set(p.F3).intersection(p.DEV)
    assert len(p.F3) * p.PER_STRATUM >= 60


def test_stability_and_force_are_stepwise():
    e = dict(
        steps=61,
        peak_n=0.0,
        samples=1,
        public_peak=0.0,
        reason="success",
        role="candidate",
    )
    f, checks, public = np.zeros(61), np.zeros((61, 3)), np.zeros((1, 8))
    recount.verify_episode(e, f, checks, public)
    checks[3, 0] = 0.004
    with pytest.raises(ValueError, match="stability"):
        recount.verify_episode(e, f, checks, public)
    f[4] = checks[4, 2] = 15
    with pytest.raises(ValueError, match="force"):
        recount.verify_episode(dict(e, peak_n=15), f, checks, public)


def test_stratified_pairing_and_carry_forward():
    records = []
    for i in range(60):
        for a in stats.ARMS:
            win = int(a == "U2-1" and i < 20)
            records.append(
                dict(
                    arm=a,
                    seed=i,
                    family=str(i // 20),
                    strict=win,
                    charge=p.B - 100 * win,
                    steps=800,
                    first="none",
                    first_hit=0,
                    teacher_steps=0,
                    unsafe=0,
                )
            )
    effects, _ = stats.metrics(records[::-1])
    for key, x in [("R_strict", 1 / 15), ("R_steps", 100 / 15)]:
        row = next(r for r in effects if r["method"] == "U2" and r["metric"] == key)
        assert row["lower"] == row["mean"] == row["upper"] == pytest.approx(x)
    with pytest.raises(ValueError):
        stats.metrics(records[:-1])
    with pytest.raises(ValueError):
        stats.metrics(records + [records[-1]])
