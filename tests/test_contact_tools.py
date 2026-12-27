"""Physical checks for the contact learning transactions."""

from dataclasses import replace

import pytest

from franka_rsi.rsi import contact_tools as contact
from franka_rsi.rsi.toolbox import RealizabilityCheck
from franka_rsi.sim.peg_in_hole_env import OBS_KEYS, PegInHoleEnv


def test_branch_steps_and_independent_evaluation(monkeypatch):
    task = contact.ContactTask("T5", seed=93, n_train=2, n_val=1)
    steps = branches = 0
    step, fork = PegInHoleEnv.step, PegInHoleEnv.fork

    def count_step(env, action):
        nonlocal steps
        steps += 1
        return step(env, action)

    def count_branch(env):
        nonlocal branches
        branches += 1
        return fork(env)

    monkeypatch.setattr(PegInHoleEnv, "step", count_step)
    monkeypatch.setattr(PegInHoleEnv, "fork", count_branch)
    base = task.initial()
    skill, spent, info = task.apply("sim_branch_search", base)
    assert spent == steps and info["branch_steps"] > 0
    assert info["training_episodes"] == len(task.train) + branches > len(task.train)
    assert skill.branched and skill.demos
    assert spent == info["training"][0]["steps"] + info["branch_steps"]

    def forbidden(*_):
        pytest.fail("Independent policy attempted to use a teacher or branch")

    monkeypatch.setattr(PegInHoleEnv, "privileged_state", forbidden)
    monkeypatch.setattr(PegInHoleEnv, "fork", forbidden)
    result = task.evaluate(skill)
    assert spent + result["steps"] == steps <= task.bound("sim_branch_search", base)
    assert result["interventions"] == 0


def test_expand_preserves_blind_policy_and_retraining_uses_new_shape():
    task = contact.ContactTask("T6", seed=39, n_train=2, n_val=1)
    blind = task.initial()
    assert blind.keys == ("rx", "ry", "rz")
    with pytest.raises(ValueError):
        task.apply("sim_branch_search", blind)
    bc, _, _ = task.apply("train_residual_bc", blind)
    expanded, steps, _ = task.apply("expand_observations", bc)
    assert expanded.keys == OBS_KEYS and steps == 0
    assert expanded.policy is bc.policy and expanded.policy.blind
    assert task.evaluate(bc) == task.evaluate(expanded)
    for tool in ("train_residual_rl", "train_residual_dagger"):
        skill, spent, evidence = task.apply(tool, expanded)
        assert not skill.policy.blind
        assert skill.policy.model is not bc.policy.model
        assert spent + task.evaluate(skill)["steps"] <= task.bound(tool, expanded)
        if tool == "train_residual_dagger":
            rounds = evidence["training"][-2:]
            assert rounds[1]["dataset_size"] > rounds[0]["dataset_size"] > 0


def test_contact_probe_uses_separate_layouts_and_active_keys():
    task = contact.ContactTask("T7_contact", seed=43, n_train=2, n_val=1)
    all_specs = task.train + task.validation + task.probe
    assert len({s.hole_xy_m for s in all_specs}) == len(all_specs)
    for keys in (contact.peg.BLIND_KEYS, OBS_KEYS):
        skill = replace(task.initial(), keys=keys)
        old, spent, info = task.apply("check_realizability", skill)
        assert old is skill
        check = RealizabilityCheck.from_dict(info["realizability_check"])
        assert check.teacher_sr == info["teacher"]["sr"]
        assert check.student_sr == info["student"]["sr"]
        assert info["teacher"]["intervention_rate"] == 1
        assert info["student"]["intervention_rate"] == 0
        assert spent == info["teacher"]["steps"] + info["student"]["steps"] + info["training"][0]["steps"]
        if keys == OBS_KEYS:
            assert "Missing 6D" not in str(check.missing_observability_hints)
