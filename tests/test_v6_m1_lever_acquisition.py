"""Software fixtures only. No access to an experiment's publication layouts."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from franka_rsi.rsi.boundary import BoundaryEnforcer, compute_t0_manifest_hashes
from franka_rsi.rsi.v6 import acquire, protocol, trainer
from franka_rsi.rsi.v6.baselines import GOAL, planar_push
from franka_rsi.rsi.v6.channels import Channels
from franka_rsi.rsi.v6.cold import Cold
from franka_rsi.rsi.v6.evaluate import BASELINES, Experiment, gate
from franka_rsi.rsi.v6.lever_env import make_layout, run
from franka_rsi.rsi.v6.runtime import Controller, validate
from franka_rsi.rsi.v6.store import Store
from franka_rsi.rsi.v6.__main__ import evaluate_once, seal, study

SUMMARY = dict(
    baseline=0.0,
    progress=0.2,
    residual=1.0,
    lag=0.03,
    radius=0.12,
    excursion=1.8,
    separation=0.027,
    overloads=1,
)
COST = dict(steps=70000, teacher=12000, calls=7)
PROBE = dict(route="probe", progress=0.25)
OBS = dict(
    pivot=[0.4, 0.0, 0.17],
    tip=[0.52, 0.0, 0.17],
    tcp=[0.52, 0.0, 0.225],
    gripper=0.001,
    time=0.0,
    stamp=0.0,
    direction=1,
    frame="world",
    goal=1.1,
)


@pytest.fixture
def sealed():
    h = protocol.trusted()
    with BoundaryEnforcer().guarded_run(compute_t0_manifest_hashes(protocol.ROOT)):
        yield
        assert h == protocol.trusted()


def test_plan_switches_and_refuses_on_measured_evidence():
    decide = acquire.decide
    assert decide(SUMMARY, [], COST).route == "probe"
    assert decide(SUMMARY, [PROBE], COST).route == "program"
    assert decide(SUMMARY | dict(baseline=0.9), [], COST).stop
    assert decide(SUMMARY, [], COST | dict(calls=1)).stop
    data = SUMMARY | dict(separation=None)
    trials = [PROBE | dict(progress=1.6)]
    bc = decide(data, trials, COST)
    assert bc.route == "bc" and bc.teacher["disabled_during_eval"]
    trials.append(dict(route="bc", safe_sr=0.0, deviation=4.0))
    assert decide(data, trials, COST).route == "dagger"
    assert decide(data, trials, COST | dict(teacher=0)).route != "dagger"


def test_training_conflict_and_label_isolation():
    rows = [dict(x=[0.0] * 12, y=[y, 0.0, 0.0]) for y in (-0.008, 0.008)]
    verdict, p, w = trainer.fit(rows, 1.0, 0.0)
    assert not verdict.realizable and p is None and w is None
    with pytest.raises(PermissionError):
        trainer.samples([], source="publish")
    with pytest.raises(ValueError):
        trainer.samples([[dict(obs=OBS | dict(hinge=1.0), label=[0.0] * 3)]], source="train")
    with pytest.raises(ValueError):
        Controller(planar_push() | dict(teacher="privileged"))
    with pytest.raises(ValueError):
        validate({"states": planar_push()["states"] * 3})
    with pytest.raises(ValueError):
        Controller(planar_push())(OBS | dict(seed=9))


def test_real_bc_residual_and_dagger(sealed):
    layout = make_layout(992341, 991818)
    demo = run(layout, teacher=True)
    assert demo["teacher_steps"] > 0
    for nominal in (None, planar_push()):
        samples = trainer.samples([demo["trace"]], nominal, source="train")
        check, p, w = trainer.fit(samples, float(demo["safe_success"]), 0.0, nominal)
        assert check.realizable and p["model"] == ("bc" if nominal is None else "residual")
        student = run(make_layout(982332, 981123), Controller(p, w), dagger=True)
        assert student["steps"] > 0 and student["teacher_steps"] == student["steps"]
        assert trainer.deviation(w, student["trace"]) > 0
        more = trainer.samples([student["trace"]], nominal, source="train")
        verdict, revised, weights = trainer.fit(samples + more, 1.0, 0.0, nominal)
        if verdict.realizable:
            assert weights != w
            assert run(layout, Controller(revised, weights))["teacher_steps"] == 0


def test_task_id_seed_and_filename_invariance(sealed):
    layout = make_layout(982131, 982302)
    a = run(layout | dict(task_id="left", filename="a", hidden_seed=1), Controller(planar_push()))
    b = run(layout | dict(task_id="renamed", filename="b", hidden_seed=2), Controller(planar_push()))
    assert a == b
    assert all(set(t["obs"]) == set(Channels.standard().enabled) and "label" not in t for t in a["trace"])


def test_real_cold_sandbox_without_training_or_skill_id(tmp_path, sealed):
    # Synthetic storage ticket, never used as a publication result.
    store = Store(tmp_path, "software", Channels.standard())
    plan = acquire.decide(SUMMARY, [PROBE], COST)
    p, _ = acquire.synthesize(SUMMARY, plan.settings, [])
    v = store.propose(
        dict(
            goal=GOAL,
            program=p,
            source="engineered",
            kind="new_skill",
            trigger="software test",
            method="fixture",
            teacher_steps=0,
        )
    )
    store.publish(
        v,
        dict(
            passed=True,
            n=30,
            safe_sr=0.8,
            peak_n=15.0,
            lost_core=0,
            gain_pp=20,
            new_core_overloads=0,
            fixture=True,
        ),
    )
    folder = tmp_path / "deploy"
    folder.mkdir()
    exported = store.export_published(folder)
    with Cold(exported, GOAL) as worker:
        assert "--skill-id" not in worker.child.args
        episode = run(make_layout(721018, 731121), worker)
        assert worker.first["selected"] == v and worker.first["pid"] != os.getpid()
        assert worker.first["training_disabled"] and worker.first["readonly"]
        assert worker.first["abi"] >= 3 and episode["teacher_steps"] == 0
        assert episode["contact"] and episode["safe_success"]


def test_partition_rejects_overlap_and_seed_alias():
    a = dict(config_seed=2, layout_seed=3, layout=dict(length=0.1))
    for b in [a, a | dict(config_seed=5, layout_seed=4), a | dict(config_seed=3)]:
        with pytest.raises(ValueError):
            protocol.check_splits(dict(train=[a], dev=[b]))


def test_durable_budget_pending_reserve_and_reset(tmp_path):
    protocol.save(tmp_path / "manifest.json", {})
    (tmp_path / "ledger.jsonl").touch()
    ledger = protocol.Ledger(tmp_path, create=True)
    opening = protocol.read(ledger.path)
    with pytest.raises(PermissionError):
        ledger.reserve("denied", 30001, support=True, teacher=True)
    ledger.reserve("training", 1600, support=True, teacher=True)
    with pytest.raises(PermissionError):
        protocol.Ledger(tmp_path).reserve("retry", 1)
    with pytest.raises(PermissionError):
        protocol.Ledger(tmp_path, create=True)
    ledger.settle(521)
    ledger.reserve("score", 1600, final=True)
    ledger.settle(1300)
    new = protocol.Ledger(tmp_path)
    assert new.state["run"] == 1821 and new.state["teacher"] == new.state["support"] == 521
    assert new.state["calls"] == 1
    with pytest.raises(PermissionError):
        new.reserve("consume held back steps", new.left["run"])
    protocol.save(new.path, opening)
    with pytest.raises(PermissionError):
        protocol.Ledger(tmp_path)


def test_gate_paired_losses_safety_and_denominator():
    cases = [dict(id=i, config_seed=i // 3, layout_seed=i + 100) for i in range(30)]

    def trials(n):
        return [dict(case=i, safe_success=i < n, steps=100, overload=False, peak_n=2.0) for i in range(30)]

    before = trials(6)[:6]
    groups = {k: trials(18) for k in BASELINES}
    groups["candidate"] = trials(24)
    assert gate(groups, before, before, cases)["passed"]
    assert not gate(groups, before, before, cases[:-1])["passed"]
    assert not gate(groups | dict(gentle=trials(19)), before, before, cases)["passed"]
    assert not gate(groups, before, trials(5)[:6], cases)["passed"]
    after = deepcopy(before)
    after[0]["overload"] = True
    assert not gate(groups, before, after, cases)["passed"]
    groups["candidate"][29].update(overload=True, peak_n=17.0)
    assert not gate(groups, before, before, cases)["passed"]


def test_seal_denies_reopening_and_training(tmp_path, sealed, monkeypatch):
    # Keep all writes in the fixture, including the stable Level 1 branch.
    original = protocol.ROOT

    class TempStore(Store):
        def __init__(self, root, *args, **kwargs):
            super().__init__(tmp_path, *args, **kwargs)

    from franka_rsi.rsi.v6 import store

    monkeypatch.setattr(store, "Store", TempStore)
    directory = tmp_path / "seal-fixture"
    protocol.initialize(directory, "software")
    with pytest.raises(FileExistsError):
        protocol.initialize(directory, "software")
    lib = Store(tmp_path, "software", Channels.standard(), readonly=True)
    with protocol.guarded(directory, "software"):
        exp = Experiment(directory, lib)
        with pytest.raises(PermissionError):
            exp.batch("fixture", "teacher", exp.cases("fixture"), teacher=True)
        seal(exp)
        with pytest.raises(PermissionError):
            exp.pilot()
        with pytest.raises(FileExistsError):
            seal(exp)
        evaluate_once(exp)
        with pytest.raises(PermissionError):
            evaluate_once(exp)
        new = subprocess.check_output(
            [sys.executable, "-I", "-B", str(directory / "recount.py")], cwd=tmp_path
        )
        assert json.loads(new)["totals"]["n"] == 2
        assert protocol.ROOT == original
    assert not study()["fits"]
    bad = directory / "splits" / "train.json"
    protocol.save(bad, [])
    with pytest.raises(PermissionError):
        with protocol.guarded(directory, "software"):
            pytest.fail("changed split accepted")


def test_reject_all_cannot_publish(tmp_path):
    store = Store(tmp_path, "no-winner", Channels.standard())
    protocol.save(tmp_path / "manifest.json", dict(k0=store.snapshot()))
    protocol.save(tmp_path / "improver_lineage.json", {})
    protocol.save(
        tmp_path / "stage.json",
        dict(stage="running", snapshot=store.snapshot()["sha256"], improver=protocol.digest({})),
    )
    (tmp_path / "ledger.jsonl").touch()
    protocol.Ledger(tmp_path, create=True)
    ex = Experiment(tmp_path, store)
    ex.reject("no realizable candidate")
    assert not store.snapshot()["published"]
    assert ex.cold()["stage"] == "rejected"
    assert Path(ex.path, "rejections.jsonl").stat().st_size > 0
    assert math.isclose(ex.ledger.left["steps"], 120000)
