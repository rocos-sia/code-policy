from dataclasses import FrozenInstanceError, replace
import json

import mujoco
import numpy as np
import pytest

from franka_rsi.main import main
from franka_rsi.rsi import peg_in_hole_tools as tools
from franka_rsi.sim.peg_in_hole_env import (
    ACTION_LIMIT,
    DT,
    FORCE_LIMIT,
    MAX_STEPS,
    OBS_KEYS,
    TARGET_DEPTH,
    PegHoleSpec,
    PegInHoleEnv,
    heldout_peg_specs,
    train_peg_specs,
)

from franka_rsi.rsi import (
    ImprovementHistory,
    LearningDecision,
    LearningToolSpec,
    RealizabilityCheck,
    SkillEvaluation,
    SkillTuple,
    TeacherSpec,
)
from franka_rsi.rsi.boundary import T0_IMMUTABLE_PATHS

_SKILL = SkillTuple("P0", 0, "pure_code", "a" * 64, None, {"gain": 1.0}, (), "depth", ("z",))
_TEACHER = TeacherSpec("privileged_sim", True, "residual_delta")
_TOOL = LearningToolSpec("train_residual_bc", ("has_demos",), 1000)
_DECISION = LearningDecision("P0", None, "evaluate_skill", None, "Measure baseline", ("z",), 1200)
_CHECK = RealizabilityCheck(0.9, 0.4, 0.5, 0.003, False, ("lateral force",))
_EVAL = SkillEvaluation(0.9, 0.4, 0.5, 0.012, 3.0, 60.5, True, 10)
_HISTORY = ImprovementHistory().append(_DECISION, _EVAL, _CHECK, 600)


@pytest.mark.parametrize(
    "message",
    [_SKILL, _TEACHER, _TOOL, _DECISION, _CHECK, _EVAL, _HISTORY],
    ids=lambda obj: type(obj).__name__,
)
def test_toolbox_frozen_closed_messages(message):
    schema = type(message)
    wire = message.to_dict()
    restored = schema.from_dict(json.loads(json.dumps(wire, allow_nan=False)))
    assert restored == message and hash(restored) == hash(message)
    with pytest.raises(FrozenInstanceError):
        setattr(message, next(iter(wire)), None)
    with pytest.raises(ValueError):
        schema.from_dict({**wire, "extra": 1})
    for key, value in wire.items():
        with pytest.raises(ValueError):
            schema.from_dict({k: v for k, v in wire.items() if k != key})
        if type(value) in (int, float):
            for invalid in (True, float("nan"), float("inf"), "1", 10**400):
                with pytest.raises(ValueError):
                    schema.from_dict({**wire, key: invalid})


def test_toolbox_skill_owns_immutable_parameters_and_observations():
    raw = _SKILL.to_dict()
    skill = SkillTuple.from_dict(raw)
    raw["params"]["gain"] = 0
    raw["observation_keys"].append("other")
    assert skill == _SKILL
    with pytest.raises(TypeError):
        skill.params["gain"] = 0
    for invalid in (True, float("nan"), float("-inf"), "1"):
        with pytest.raises(ValueError):
            replace(skill, params={"gain": invalid})


@pytest.mark.parametrize(
    "message,changes",
    [
        (_SKILL, {"version": -1}),
        (_SKILL, {"code_sha256": "bad"}),
        (_SKILL, {"control_mode": "other"}),
        (_TEACHER, {"teacher_kind": "other"}),
        (_TEACHER, {"uses_privileged_state": 1}),
        (_TEACHER, {"output_type": "other"}),
        (_TEACHER, {"disabled_during_eval": False}),
        (_TOOL, {"tool_name": "other"}),
        (_TOOL, {"estimated_budget": -1}),
        (_DECISION, {"teacher_kind": "other"}),
        (_DECISION, {"budget_cap": 1.5}),
        (_CHECK, {"sr_gap": 0.4}),
        (_CHECK, {"student_action_std": -1}),
        (_CHECK, {"realizable": 1}),
        (_EVAL, {"sr_independent": 1.1}),
        (_EVAL, {"regression_passed": 1}),
        (_EVAL, {"n_trials": 0}),
    ],
)
def test_toolbox_rejects_invalid_values(message, changes):
    with pytest.raises(ValueError):
        replace(message, **changes)


def test_toolbox_history_uses_parent_sr_and_actual_cost():
    first = replace(_DECISION, decision_id="P1", parent_skill_id="P0", tool_name="modify_code")
    second = replace(first, decision_id="P2")
    history = _HISTORY.append(first, replace(_EVAL, sr_independent=0.8), None, 500)
    history = history.append(second, replace(_EVAL, sr_independent=0.2), _CHECK, 1000)
    assert len(_HISTORY.entries) == 1 and len(history.entries) == 3
    assert ImprovementHistory.from_json(history.to_json()) == history
    with pytest.raises(FrozenInstanceError):
        history.entries[0].budget_spent = 0
    rows = json.loads(json.dumps(history.summary_by_tool(), allow_nan=False))
    assert rows["evaluate_skill"]["sr_gain"] == 0
    assert rows["modify_code"] == pytest.approx(
        {
            "count": 2,
            "budget_spent": 1500,
            "sr_gain": 0.2,
            "gain_per_1000_steps": 0.2 / 1.5,
        }
    )
    orphan = replace(first, parent_skill_id="unknown")
    for decision, spent in ((first, 1201), (first, True), (_DECISION, 0), (orphan, 0)):
        with pytest.raises(ValueError):
            _HISTORY.append(decision, _EVAL, _CHECK, spent)
    raw = json.loads(history.to_json())
    raw["entries"][0]["realizability_check"]["extra"] = True
    with pytest.raises(ValueError):
        ImprovementHistory.from_json(json.dumps(raw))


def test_toolbox_peg_modules_are_frozen():
    assert {
        "franka_rsi/rsi/toolbox.py",
        "franka_rsi/sim/peg_in_hole_env.py",
        "franka_rsi/rsi/peg_in_hole_tools.py",
    } <= set(T0_IMMUTABLE_PATHS)


def test_unseen_layouts_and_no_privileged_observations():
    train, test = train_peg_specs(), heldout_peg_specs()
    assert train == train_peg_specs() and test == heldout_peg_specs()
    assert len(train) == len(test) == 12
    for field in ("layout_id", "hole_xy_m", "pos_error_xy_m"):
        assert {getattr(s, field) for s in train}.isdisjoint(getattr(s, field) for s in test)
    with pytest.raises(ValueError):
        PegHoleSpec(tilt_rad=float("nan"))
    with pytest.raises(ValueError):
        PegHoleSpec(clearance_m=True)
    with pytest.raises(ValueError):
        PegInHoleEnv(allow_privileged=1)
    env = PegInHoleEnv(test[0])
    with pytest.raises(PermissionError):
        env.privileged_state()
    with pytest.raises(PermissionError):
        env.fork()
    with pytest.raises(AttributeError):
        env.allow_privileged = True
    obs = env.student_obs()
    assert tuple(obs) == OBS_KEYS
    assert obs["history"].shape == (4, 9) and obs["velocity"].shape == (3,)
    assert abs(obs["rx"]) + abs(obs["ry"]) < 1e-6
    before = [obs[k] for k in OBS_KEYS[:9]]
    obs["history"][:] = 999
    after = env.step([0, 0, -0.001])
    assert np.array_equal(after["history"][-1], before)
    assert np.array_equal(env.reset()["history"][-1], before)
    assert np.array_equal(
        tools.student_features(obs, blind=True),
        tools.student_features({k: obs[k] for k in OBS_KEYS[:3]}, blind=True),
    )


def test_mujoco_contact_and_load_relief():
    env = PegInHoleEnv()
    model, data = env._model, env._data
    assert model.opt.timestep == DT
    assert tuple(model.sensor_type) == (mujoco.mjtSensor.mjSENS_FORCE, mujoco.mjtSensor.mjSENS_TORQUE)
    assert model.body("peg").jntnum[0] == 0
    assert model.body("socket").jntnum[0] == 0
    assert np.allclose(env.project_action([1, 1, 1]), ACTION_LIMIT)
    for bad in ([1, 2], [1, np.nan, 1], [np.inf, 0, 1], [True] * 3):
        with pytest.raises(ValueError):
            env.step(bad)
    guarded = False
    obs = env.student_obs()
    for _ in range(220):
        q = data.qpos[:7].copy()
        obs = env.step(tools.geometric_action(obs))
        assert np.max(np.abs(data.ctrl[:7] - q)) <= 0.04
        if obs["fz"] > FORCE_LIMIT:
            assert env.project_action([0, 0, -0.003])[2] > 0
            assert data.ncon > 0 and model.geom("pin").id in data.contact.geom
            assert np.linalg.norm(data.sensordata[3:]) > 0.01
            guarded = True
    result = env.result()
    assert data.time == pytest.approx(result.steps * DT)
    assert guarded and result.peak_force_n > FORCE_LIMIT
    assert result.contact_steps >= 12 and result.jammed
    assert not result.success and result.max_depth_m < 0.001


def test_sim_branch_teacher_restores_integrator_and_history(monkeypatch):
    env = PegInHoleEnv(PegHoleSpec(force_noise_std=0.03), allow_privileged=True)
    assert env.privileged_state()["tip_relative_m"][0] == pytest.approx(0.003, abs=1e-6)
    env.step([0, 0, -0.0001])
    original = env.fork()
    calls = []
    for name in ("mj_getState", "mj_setState"):
        function = getattr(mujoco, name)

        def spy(*args, f=function, key=name):
            calls.append(key)
            return f(*args)

        monkeypatch.setattr(mujoco, name, spy)
    actions = [(-0.001, 0, 0), (0.001, 0, 0), (0, 0.001, 0)]
    teacher = tools.SimBranchSearchTeacher(horizon=8)
    assert teacher(env, actions) == actions[0]
    assert teacher.steps == 24
    assert calls.count("mj_getState") and calls.count("mj_setState") >= 3
    assert env.result() == original.result()
    for _ in range(4):
        a = env.step(actions[0])
        b = original.step(actions[0])
        for key in OBS_KEYS:
            np.testing.assert_allclose(a[key], b[key], atol=1e-12)


def test_tool_invocation_checks_declarations_and_rollback():
    box = tools.PegToolbox()
    baseline, _, _, bc, _, rl, _ = box.benchmark_plan()
    with pytest.raises(ValueError, match="budget"):
        box.invoke(replace(baseline, budget_cap=1))
    box.invoke(baseline)
    with pytest.raises(ValueError, match="teacher"):
        box.invoke(replace(bc, teacher_kind=None))
    with pytest.raises(ValueError, match="observation"):
        box.invoke(replace(bc, observation_keys=("true_error",)))
    with pytest.raises(ValueError, match="teacher"):
        box.invoke(replace(rl, parent_skill_id="P0", teacher_kind="privileged_sim"))
    changed = box.invoke(
        replace(baseline, tool_name="modify_code", decision_id="alt", parent_skill_id="P0")
    )
    assert isinstance(changed.policy, tools.SpiralSearch)
    restored = box.invoke(
        replace(baseline, tool_name="rollback", decision_id="restored", parent_skill_id="alt")
    )
    assert restored.policy is tools.geometric_action


def test_teacher_off_in_evaluation_and_policy_search(monkeypatch):
    def forbidden(*args):
        pytest.fail("teacher queried on an independent rollout")

    monkeypatch.setattr(PegInHoleEnv, "privileged_state", forbidden)
    monkeypatch.setattr(tools, "PrivilegedTeacher", forbidden)
    spec = PegHoleSpec(pos_error_xy_m=(0, 0))
    obs = PegInHoleEnv(spec).student_obs()
    model = tools.ResidualMLP(len(tools.student_features(obs)))
    (trial,) = tools.evaluate_skill(tools.Candidate(tools.ResidualPolicy(model), []), [spec])
    assert trial.interventions == 0 and trial.result.success
    assert trial.result.depth_m >= TARGET_DEPTH
    _, logs = tools.train_residual_rl(model, [spec], rounds=1)
    assert logs[0]["interventions"] == 0


def test_full_cli_learning_probe_and_budget(tmp_path):
    assert main(["peg-in-hole-bench", "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    history = ImprovementHistory.from_json((tmp_path / "improvement_history.json").read_text())
    assert history.summary_by_tool() == report["tools"]
    assert "P5" in (tmp_path / "report.md").read_text()
    records = report["records"]
    assert list(records) == ["P0", "P1", "P2", "P3", "P4", "P5", "probe"]
    assert len(history.entries) == 7
    for entry in history.entries:
        key = entry.decision.decision_id
        run = records[key]
        assert entry.evaluation == SkillEvaluation.from_dict(report["evaluations"][key])
        assert run["independent"]["interventions"] == 0
        assert run["training_steps"] == sum(row["steps"] for row in run["training"])
        assert entry.budget_spent == run["training_steps"] + sum(
            t[mode]["result"]["steps"] for t in run["trials"] for mode in ("independent", "assisted")
        )
        assert entry.evaluation.n_trials == len(run["trials"]) == 12
        assert (
            entry.evaluation.sr_independent
            == sum(t["independent"]["result"]["success"] for t in run["trials"]) / 12
        )
        for trial in run["trials"]:
            assert 0 < trial["independent"]["result"]["steps"] <= MAX_STEPS
        skill = SkillTuple.from_dict(run["skill"])
        if skill.weights_path:
            model = tools.ResidualMLP.load(tmp_path / skill.weights_path)
            assert np.linalg.norm(model.w2) > 0
            replay = tools.Candidate(tools.ResidualPolicy(model, blind=key == "probe"), [])
            (trial,) = tools.evaluate_skill(replay, heldout_peg_specs()[:1])
            assert trial.result.steps == run["trials"][0]["independent"]["result"]["steps"]
            assert trial.result.peak_force_n == pytest.approx(
                run["trials"][0]["independent"]["result"]["peak_force_n"]
            )
    assert records["P0"]["independent"]["sr"] <= 0.25
    assert sum(t["independent"]["result"]["jammed"] for t in records["P0"]["trials"]) >= 9
    assert records["P2"]["assisted"]["sr"] >= 0.90
    assert records["P2"]["independent"] == records["P0"]["independent"]
    assert records["P3"]["training"][0]["sr"] >= 0.9
    rounds = records["P4"]["training"]
    assert len(rounds) >= 2 and sum(r["interventions"] for r in rounds) > 0
    assert rounds[-1]["dataset_size"] == records["P3"]["training_steps"] + records["P4"]["training_steps"]
    assert all(r["interventions"] == 0 and r["paired_returns"] for r in records["P5"]["training"])
    assert not np.array_equal(
        tools.ResidualMLP.load(tmp_path / "P4.npz").w2, tools.ResidualMLP.load(tmp_path / "P5.npz").w2
    )
    probe = RealizabilityCheck.from_dict(report["probe"])
    assert probe == history.entries[-1].realizability_check
    assert not probe.realizable and probe.sr_gap > 0.5 and probe.student_action_std > 0
    assert "force/torque" in probe.missing_observability_hints[0]
