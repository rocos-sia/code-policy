"""Offline V7.1 policy contracts using synthetic feedback and temporary stores."""

import ast
from copy import deepcopy
import inspect
import math
import os
from pathlib import Path

import pytest

from franka_rsi.rsi.v7_1 import (
    baseline,
    branch,
    controls,
    evidence,
    evolve,
    learner,
    motion,
    protocol,
)


def packet(**changes):
    public = dict(tau=0.10, ci=[0.08, 0.12], uncertainty=0.0003, distance=0.08, time=0)
    return {**public, **changes}


def feedback(**changes):
    row = dict(
        source="support-0",
        lag=0.10,
        v=0.05,
        travel=0.008,
        error=0.001,
        unsafe=False,
        peak=4.0,
        tilt=0.0,
        ok=True,
        timeout=False,
    )
    return {**row, **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"seed": 42},
        {"robot": "unit"},
        {"kind": "slide"},
        {"stratum": "matched"},
        {"delay": 3},
        {"mass": 0.15},
        {"qpos": []},
        {"eval": True},
        {"extra": 0},
        {"time": 0.05},
        {"distance": math.nan},
        {"tau": None},
        {"ci": None},
    ],
)
def test_invalid_packet_rejected_before_support(changes):
    with pytest.raises(ValueError):
        learner.learn(
            packet(**changes), lambda *_: pytest.fail("started support"), learner.PARENT
        )


@pytest.mark.parametrize("module", [learner, evidence, controls, motion])
def test_policy_ast_excludes_hidden_labels_and_simulator_access(module):
    # Check aliases and lookup keys as well as direct names in branch conditions.
    forbidden = set(
        "kind family task case case_id seed robot robot_id device_id stratum split "
        "delay mass friction damping noise sensor_seed qpos layout drawer cup slide "
        "lever latch matched drift sealed eval validation host physics protocol "
        "mujoco latch_env open __import__".split()
    ) | set(protocol.DEVICES)
    tree = ast.parse(inspect.getsource(module))
    methods = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            key = node.id
        elif isinstance(node, ast.Attribute):
            if node.attr == "split" and node in methods:
                continue  # str.split() is used to parse control names.
            key = node.attr
        elif isinstance(node, ast.keyword):
            key = node.arg or ""
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            key = node.value
        elif isinstance(node, ast.ImportFrom):
            key = node.module or ""
        elif isinstance(node, ast.alias):
            key = node.name
        else:
            continue
        assert not forbidden.intersection(key.split(".")), (
            module.__name__,
            node.lineno,
            key,
        )


def test_drift_invalidates_calibration_while_unfamiliar_has_no_prior():
    x = packet()
    assert evidence.calibration(x, None) == "untested"
    for edge in x["ci"]:
        assert evidence.calibration(x, edge) == "consistent"
    _, audit = learner.learn(x, lambda *_: feedback(lag=0.25), learner.PARENT)
    assert audit["updates"][0]["calibration"] == "invalidate"
    assert audit["updates"][0]["action"] == "re-estimate"
    unknown = packet(tau=None, ci=None)
    assert evidence.calibration(unknown, 0.25) == "unfamiliar"
    assert evidence.bucket(unknown) != evidence.bucket(x)
    assert learner.first_action(unknown, learner.PARENT)[1]["amplitude"] is not None


def test_precontact_actions_and_factorial_controls():
    fast, slow = packet(), packet(tau=0.25, ci=[0.23, 0.27])
    for mode in ("fixed", "margin", "speed", "joint"):
        a, b = controls.probe(fast, mode), controls.probe(slow, mode)
        assert (a["speed"] != b["speed"]) == (mode in ("speed", "joint"))
        assert (a["margin"] != b["margin"]) == (mode in ("margin", "joint"))
    a, b = (learner.first_action(x, learner.PARENT)[1] for x in (fast, slow))
    assert a["speed"] > b["speed"] and a["margin"] < b["margin"]
    assert motion.limit(a, 0.004)["crawl"] == 0.004 < a["speed"]


@pytest.mark.parametrize(
    "change",
    [
        {"speed": 0.009},
        {"margin": -0.001},
        {"crawl": 0.007},
        {"zone": 0.08},
        {"amplitude": 0.001},
        {"retreat": "forward"},
    ],
)
def test_invalid_motion_rejected(change):
    with pytest.raises(ValueError):
        motion.motion(**{"speed": 0.006, "margin": 0.01, **change})


def test_crawl_and_micro_probe_use_public_contact_without_mutating_program():
    program = motion.motion(0.006, 0.01, crawl=0.003, zone=0.03, amplitude=0.004)
    original = deepcopy(program)
    ctrl = motion.Controller(program)

    def command(tip, force=0.0, height=0.0):
        return ctrl(
            dict(
                tip=[tip, 0, 0],
                tcp=[tip - program["clearance"], 0, height],
                pivot=[0.08, 0, 0],
                force=force,
            )
        )

    assert command(0, height=0.055)[2] < 0
    assert command(0)[0] == pytest.approx(0.006)
    assert command(0.053, force=0.1)[0] == pytest.approx(0.003)
    assert command(0.056, force=0.1)[0] == pytest.approx(0.003)
    assert command(0.059, force=0.1)[0] < 0
    assert ctrl.release is None
    assert ctrl.p == program == original


@pytest.mark.parametrize("counts,route", [([1, 100], "reuse"), ([100, 1], "abstain")])
def test_confident_route_skips_support(counts, route):
    x = packet()
    policy = dict(learner.PARENT, cells={evidence.bucket(x): counts})
    program, audit = learner.learn(x, lambda *_: pytest.fail("support"), policy)
    assert audit["route"] == route
    assert (program is None) == (route == "abstain")
    assert not audit["events"] and not audit["updates"]


def test_retry_uses_only_previous_support_and_stops_on_violation():
    x = packet()
    first = learner.first_action(x, learner.PARENT)[1]
    programs = []

    def trial(role, index, program):
        assert role == "support" and index == len(programs)
        programs.append(deepcopy(program))
        if index == 0:
            return feedback(ok=False, timeout=True, error=-0.004)
        return feedback(source="support-1", ok=False, unsafe=True, peak=15.1)

    final, audit = learner.learn(x, trial, dict(learner.PARENT, retries=2))
    assert programs == [first, audit["updates"][0]["program"]]
    assert programs[1] != first
    assert final["speed"] < programs[1]["speed"]
    assert final["margin"] > programs[1]["margin"]
    assert [e["event"] for e in audit["events"]] == [False, True]
    assert [e["source"] for e in audit["clean"]] == ["support-0"]


def test_censored_and_invalid_travel_never_fit_as_normal_release():
    book = evidence.Evidence([1, 1])
    action = motion.motion(0.006, 0.01)
    prior = book.fit(0.1, 0.002)
    for i, change in enumerate(
        [
            {"unsafe": True},
            {"peak": 15.1},
            {"tilt": 12.1},
            {"v": 0.0},
            {"travel": -0.01},
        ]
    ):
        post = book.update(feedback(source=str(i), **change), action)
    assert [e["event"] for e in book.events] == [True, True, True, False, False]
    assert (post["a"], post["b"]) == (4, 3)
    assert not book.clean and book.fit(0.1, 0.002) == prior
    book.update(feedback(peak=15, tilt=12), action)
    assert len(book.clean) == 1
    assert book.fit(0.1, 0.002)["coef"][1] > prior["coef"][1]


def test_predictive_intervals_have_analytic_beta_binomial_quantiles():
    # A uniform prior and a single event give Beta(2, 1), with CDF p**2.
    # For n=100 the count CDF is (k+1)(k+2)/(101*102).
    pred = evidence.forecast(2, 1, n=100)
    assert pred["prob"] == pytest.approx(2 / 3)
    assert pred["interval"] == pytest.approx([math.sqrt(0.025), math.sqrt(0.975)])
    assert pred["count_interval"] == [15, 99]


def test_chains_fit_independently_from_first_support_without_mutation():
    x = packet()
    parent = deepcopy(learner.PARENT)
    safe = feedback()
    unsafe = feedback(unsafe=True, ok=False, error=0.03)
    histories = [
        [dict(public=x, support=[safe, unsafe])],
        [dict(public=x, support=[unsafe, safe])],
        [dict(public=x, support=[])],
    ]
    original = deepcopy(histories)
    outcomes = [learner.proposals(parent, rows) for rows in histories]
    key = evidence.bucket(x)
    assert [info["cells"] for info, _ in outcomes] == [{key: [1, 6]}, {key: [2, 5]}, {}]
    assert [info["residual"] for info, _ in outcomes] == [safe["error"], 0, 0]
    assert histories == original and parent == learner.PARENT
    expected = deepcopy(outcomes)
    outcomes[0][1]["cautious"]["cells"][key][0] = 100
    assert outcomes[1:] == expected[1:]
    for i in (1, 2, 0):
        assert learner.proposals(parent, histories[i]) == expected[i]
    assert parent == learner.PARENT and histories == original


def test_experience_excludes_validation_and_eval_feedback():
    rows = [
        dict(role="support", feedback=feedback()),
        dict(role="validation", feedback=feedback(source="validation", error=0.04)),
        dict(role="eval", feedback=feedback(source="eval", unsafe=True)),
    ]
    decision = dict(
        inputs=packet(),
        decision=dict(first=motion.motion(0.004, 0.01), updates=[], route="probe"),
        metrics=dict(actual=1200, passed=0, force=1, timeout=0),
    )
    row = evolve.experience(rows, decision)
    assert row["support"] == [feedback()]
    info, _ = learner.proposals(learner.PARENT, [row])
    assert info["unsafe"] == 0
    assert info["residual"] == feedback()["error"]


def test_promotion_rejects_ties_and_unsafe_gains():
    def scores(*results):
        return [
            (
                [],
                dict(
                    metrics=dict(passed=passed, unsafe=unsafe, wins=wins, charge=charge)
                ),
            )
            for passed, unsafe, wins, charge in results
        ]

    failure = (0, 0, 1, protocol.B)
    base = scores(failure, failure)
    groups = dict(
        U0=base,
        tie=deepcopy(base),
        risky=scores((1, 0, 2, 1200), (0, 1, 0, protocol.B)),
    )
    result = evolve.gate(groups)
    assert result["winner"] == "U0" and not result["promoted"]
    assert "more unsafe configurations" in result["verdicts"]["risky"]["reasons"]
    assert "no strict lexicographic gain" in result["verdicts"]["tie"]["reasons"]
    groups["safe"] = scores((1, 0, 2, 1300), failure)
    promoted = evolve.gate(groups)
    assert promoted["winner"] == "safe" and promoted["promoted"]


def test_read_only_deployment_cold_check_and_rollback(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(root), prepend=os.pathsep)
    run = tmp_path / "test-run"
    folder = tmp_path / "skill_library" / "v7_1" / run.name / "sandbox"
    folder.mkdir(parents=True)
    x = packet()
    row = dict(
        tau=x["tau"], distance=x["distance"], program=motion.motion(0.005, 0.009)
    )
    empty, full = baseline.digest([]), baseline.digest([row])
    path = folder / f"{full}.json"
    baseline.write(path, [row])
    baseline.write(folder / f"{empty}.json", [])
    before = {p: p.read_bytes() for p in folder.iterdir()}
    store = branch.Deployment.load(path, full)
    with pytest.raises(ValueError, match="pin"):
        branch.Deployment.load(path, empty)
    with pytest.raises(PermissionError):
        store.publish(row)
    store.lookup(x)["program"]["speed"] = 0
    assert store.lookup(x) == row
    assert store.lookup(packet(tau=None, ci=None)) is None
    assert store.lookup(packet(distance=0.12)) is None
    for pin, expected in ((empty, None), (full, row), (empty, None)):
        reader = branch.run_child(run, pin, x)
        assert reader["pid"] != os.getpid()
        assert reader["pin"] == pin and reader["record"] == expected
    assert {p: p.read_bytes() for p in folder.iterdir()} == before


def test_exclusive_lock_blocks_different_run_ids_in_temporary_roots(tmp_path):
    log, library = tmp_path / "log", tmp_path / "library"
    first, second = log / "first", log / "second"
    lock = protocol.open_once(first, "first-pin", log=log, library=library)
    with pytest.raises(FileExistsError):
        protocol.open_once(second, "other-pin", log=log, library=library)
    assert not second.exists()
    for base in (log, library, first):
        assert baseline.read(base / f"opened-{protocol.SEALED}.json") == lock
