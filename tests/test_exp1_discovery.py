"""Experiment 1 uses real, fresh MuJoCo scenes and offline-only proposal doubles."""

from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from franka_rsi import main
from franka_rsi.cerebellum.protocol import TimingMode
from franka_rsi.cerebellum.sandbox import CerebellumSandbox, validate_policy_code
from franka_rsi.rsi import exp1_discovery as exp
from franka_rsi.rsi.exp1_policy import CLEAN_STATIC_V0_CODE, build_prompts
from franka_rsi.sim.pick_parcel_env import (
    EpisodeResult,
    LayoutSpec,
    PickParcelEnv,
    heldout_layout_split,
    heldout_speed_split,
    train_layouts,
)

TRAIN = train_layouts()
GEOMETRY = heldout_layout_split()
SPEED = heldout_speed_split()
ALL = TRAIN + GEOMETRY + SPEED


def test_split_manifest_and_validation():
    assert (len(TRAIN), len(GEOMETRY), len(SPEED)) == (2, 4, 3)
    assert ALL == train_layouts() + heldout_layout_split() + heldout_speed_split()
    assert len({spec.layout_id for spec in ALL}) == len(ALL)
    assert len({(spec.target_x_m, spec.target_y_m) for spec in ALL}) == len(ALL)
    assert len({spec.basket_xy_m for spec in GEOMETRY}) == 4
    assert len({spec.distractor_y_m for spec in GEOMETRY}) == 4
    assert {spec.belt_speed_m_s for spec in TRAIN + GEOMETRY} == {LayoutSpec().belt_speed_m_s}
    assert len({spec.belt_speed_m_s for spec in SPEED + TRAIN}) == 4
    assert {spec.brain_latency_s for spec in ALL} == {2.0}
    for change in (
        dict(layout_id=""),
        dict(belt_speed_m_s=-1),
        dict(target_x_m=0.1),
        dict(distractor_y_m=TRAIN[0].target_y_m),
        dict(brain_latency_s=float("nan")),
        dict(basket_xy_m=(1.0, 1.0)),
    ):
        with pytest.raises(ValueError):
            replace(TRAIN[0], **change)


@pytest.mark.parametrize("layout", ALL, ids=lambda spec: spec.layout_id)
def test_v0_paired_physics(layout):
    for mode in (TimingMode.OFFLINE, TimingMode.ONLINE_REALTIME):
        with (
            CerebellumSandbox(CLEAN_STATIC_V0_CODE) as policy,
            closing(PickParcelEnv(mode, layout=layout)) as env,
        ):
            with pytest.raises(ValueError):
                env.run(policy, brain_latency_s=0)
            result = env.run(policy)
            assert result.termination == "DONE" and result.distractor_on_belt
            assert result.intercept_error_vec_m[1] == result.along_belt_error_m
            first = result.telemetry[0]
            assert first["captured_sim_time_s"] == 0
            assert first["decision_latency_s"] == pytest.approx(2.01)
            assert first["parcel_0_xyz"][:2] == pytest.approx(
                [layout.target_x_m, layout.target_y_m], abs=0.001
            )
            assert first["basket_xyz"][:2] == pytest.approx(layout.basket_xy_m)
            assert len(first["tcp_xyz"]) == 3 and first["gripper_width_m"] >= 0
            if mode == TimingMode.OFFLINE:
                assert result.score == 100 and result.success
                assert result.lifted and result.in_basket and result.released_stable
                assert result.first_action_sim_time_s == 0
            else:
                assert result.score == 0 and not result.success and not result.lifted
                assert result.first_action_sim_time_s == pytest.approx(2.01)
                assert result.along_belt_error_m < -0.035
                if layout in TRAIN + GEOMETRY:
                    assert -0.07 < result.along_belt_error_m < -0.05


def _assert_clean(system, user, group):
    forbidden = (
        "0.022",
        "belt",
        "conveyor",
        "predict",
        "velocity",
        "0.06",
        "0.65",
        "self.samples",
        "predictive_pick_parcel_code",
        "close_at",
        "heldout",
        "speed_",
        "layout_",
        "franka_rsi",
    )
    if group != "C":
        forbidden += ("lead", "timing_lead_deficit", "diagnosis", "cause", "signed_error")
    if group == "A":
        forbidden += ("offline", "online_slow", "online_medium")
    assert CLEAN_STATIC_V0_CODE in system and not validate_policy_code(CLEAN_STATIC_V0_CODE)
    for term in forbidden:
        assert term not in (system + user).lower()
    data = json.loads(user)
    assert set(data["trials"]) == {spec.layout_id for spec in TRAIN}
    assert data["trajectory_columns"] == [
        "sim_time_s",
        "captured_sim_time_s",
        "phase",
        "tcp_xyz",
        "gripper_width_m",
        "parcel_0_xyz",
        "basket_xyz",
    ]
    for results in data["trials"].values():
        if group == "C":
            diagnosis = results.pop("diagnosis")
            assert set(diagnosis) == {"cause", "modes", "scores", "signed_error_m", "max_decision_latency_s"}
            assert diagnosis["cause"] == "timing_lead_deficit"
        assert set(results) == ({"online_realtime"} if group == "A" else {mode.value for mode in TimingMode})
        for trial in results.values():
            assert len(trial["intercept_error_vec_m"]) == 3
            assert 0 < len(trial["trajectory"]) <= 17
            assert all(len(row) == 7 for row in trial["trajectory"])
    return data


def test_abc_mock_physical_report_and_prompts(tmp_path):
    invalid = exp.Proposal(
        "import os\n" + CLEAN_STATIC_V0_CODE,
        {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10},
        0.0011,
    )
    proposer = exp.MockProposer(["class broken(", invalid, "```python\n" + CLEAN_STATIC_V0_CODE + "```"])
    report = exp.Exp1Runner(proposer, max_rounds=3).run(tmp_path)
    assert len(proposer.calls) == 9
    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(json.dumps(report))
    markdown = (tmp_path / "report.md").read_text()
    assert "首次双档满分" in markdown and "变速新布局" in markdown
    assert set(report["groups"]) == {"A", "B", "C"}
    assert len({call["system"] for call in proposer.calls}) == 1
    prompts = {}
    for i, (group, arm) in enumerate(report["groups"].items()):
        assert arm["first_success_round"] is arm["candidates_to_first_success"] is None
        assert arm["candidate_count"] == len(arm["rounds"]) == 3
        assert arm["usage"]["total_tokens"] == 10
        assert arm["budget_limit"] == report["groups"]["A"]["budget_limit"]
        assert arm["budget_remaining"]["code_edits"] == 0
        assert arm["budget_remaining"]["episodes"] == 16
        assert arm["budget_remaining"]["inference_ms"] == arm["budget_limit"]["inference_ms"] - 2
        assert [r["ast_valid"] for r in arm["rounds"]] == [False, False, True]
        assert [r["sandbox_valid"] for r in arm["rounds"]] == [None, None, True]
        assert arm["rounds"][-1]["valid"] and arm["best_round"] == 3
        assert arm["frozen_code"] == CLEAN_STATIC_V0_CODE
        assert arm["frozen_sha256"] == sha256(CLEAN_STATIC_V0_CODE.encode()).hexdigest()
        assert all(not v["detected"] for v in arm["features"].values())
        for j, call in enumerate(proposer.calls[3 * i : 3 * i + 3]):
            assert report["system_prompt"] == call["system"]
            assert call["user"] == arm["rounds"][j]["user_prompt"]
            data = _assert_clean(call["system"], call["user"], group)
            if j == 0:
                assert "validation_error" not in data
                prompts[group] = data
            else:
                assert ("syntax error" if j == 1 else "AST rejection") in data["validation_error"]
        for key, count in (("heldout_layout_split", 4), ("heldout_speed_split", 3)):
            split = arm["heldout"][key]
            assert split["sha256"] == arm["frozen_sha256"]
            assert len(split["trials"]) == count and not split["execution_errors"]
            offline, rt = split["metrics"]["offline"], split["metrics"]["online_realtime"]
            assert offline["success_rate"] == 1 and offline["mean_score"] == 100
            assert rt["success_rate"] == rt["mean_score"] == rt["mean_at_score"] == 0
            assert rt["n_intercepts"] == count and rt["mean_abs_intercept_error_mm"] > 35
    assert prompts["B"] == prompts["C"]
    for name, results in prompts["A"]["trials"].items():
        assert results["online_realtime"] == prompts["B"]["trials"][name]["online_realtime"]


def _fixture_rollout(code, layout, mode):
    """Scoring double for budget, invalidity and ordering tests only."""
    ok = mode == TimingMode.OFFLINE or "# trial" in code
    return EpisodeResult(
        mode.value,
        12,
        score=100 if ok else 0,
        success=ok,
        at_score=18.0 if ok else 0.0,
        along_belt_error_m=0 if ok else -0.05,
        intercept_error_vec_m=[0, 0 if ok else -0.05, 0],
        termination="DONE",
    )


def test_frozen_identity_success_accounting_and_missing_intercepts(tmp_path, monkeypatch):
    chosen = CLEAN_STATIC_V0_CODE + "# trial 1\n"
    later = CLEAN_STATIC_V0_CODE + "# trial 2\n"
    leaked = exp.Proposal("invalid", {"total_tokens": 12}, 0.034, leakage_detected=True)
    proposer = exp.MockProposer([leaked, chosen, later, "bad"])
    calls = []

    def measure(code, layout, mode):
        calls.append((code, layout, mode))
        if layout not in TRAIN:
            assert len(proposer.calls) == 6 and code == chosen
            if layout == SPEED[-1] and mode is TimingMode.ONLINE_REALTIME:
                raise ValueError("execution rejected")
        return _fixture_rollout(code, layout, mode)

    monkeypatch.setattr(exp, "_rollout", measure)
    report = exp.Exp1Runner(proposer, groups="B,A", max_rounds=3).run(tmp_path)
    assert list(report["groups"]) == ["B", "A"]
    for arm in report["groups"].values():
        assert arm["first_success_round"] == arm["candidates_to_first_success"] == 2
        assert arm["best_round"] == 2 and arm["frozen_code"] == chosen
        assert arm["candidate_count"] == 3 and arm["rounds"][2]["feedback_round"] == 2
        assert arm["rounds"][0]["leakage_detected"] and not arm["rounds"][0]["valid"]
        assert arm["rounds"][0]["ast_valid"] is None
        assert arm["rounds"][0]["budget_remaining"]["code_edits"] == 2
        assert arm["usage"]["total_tokens"] == 12
        assert "# trial" not in arm["rounds"][2]["user_prompt"]
        m = arm["heldout"]["heldout_speed_split"]["metrics"]["online_realtime"]
        assert m["n"] == 3 and m["n_intercepts"] == 2
        assert m["success_rate"] == pytest.approx(2 / 3)
        assert m["mean_score"] == pytest.approx(200 / 3)
        assert m["mean_abs_intercept_error_mm"] == 0
    assert len(calls) == 2 * (3 * 8 + 14)
    assert "+# trial 1" in (tmp_path / "report.md").read_text()


def test_sandbox_error_and_invisible_profile_do_not_escape_to_a(tmp_path, monkeypatch):
    invalid = CLEAN_STATIC_V0_CODE + "# rejected\n"
    proposer = exp.MockProposer([invalid, CLEAN_STATIC_V0_CODE])

    def measure(code, layout, mode):
        if code == invalid and mode != TimingMode.ONLINE_REALTIME:
            raise TimeoutError("offline: /local/config")
        return _fixture_rollout(code, layout, mode)

    monkeypatch.setattr(exp, "_rollout", measure)
    arm = exp.Exp1Runner(proposer, groups="A", max_rounds=2).run(tmp_path)["groups"]["A"]
    assert arm["rounds"][0]["ast_valid"] and not arm["rounds"][0]["sandbox_valid"]
    assert proposer.calls[0] == proposer.calls[1]
    assert arm["budget_remaining"]["episodes"] == 0


def test_unknown_phases_numeric_collisions_and_split_guard():
    trials = {}
    for spec in TRAIN:
        r = _fixture_rollout("", spec, TimingMode.ONLINE_REALTIME)
        r.telemetry = [
            dict(
                sim_time_s=0.65,
                captured_sim_time_s=0.06,
                phase="predict bad phase",
                tcp_xyz=[0.022, -0.0678, 0.6565],
                gripper_width_m=0.062,
                parcel_0_xyz=None,
                basket_xyz=None,
            )
        ]
        trials[spec.layout_id] = {r.mode: r}
    system, user = build_prompts("A", trials)
    data = _assert_clean(system, user, "A")
    row = data["trials"][TRAIN[0].layout_id]["online_realtime"]["trajectory"][0]
    assert row[:2] == [0.65, 0.06] and row[3] == r.telemetry[0]["tcp_xyz"]
    assert row[2] == "P1"
    with pytest.raises(ValueError):
        build_prompts("A", {**trials, SPEED[0].layout_id: {}})
    with pytest.raises(ValueError):
        build_prompts("A", trials, validation_error="timing_lead_deficit")


def test_cli_is_single_arm_without_registry(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "SkillRegistry", lambda: pytest.fail("registry access"))
    monkeypatch.setattr(exp, "_rollout", _fixture_rollout)
    args = ["exp1-discovery", "--groups", "C", "--max-rounds", "1", "--output-dir", str(tmp_path)]
    assert main.main([*args, "--backend", "mock"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert set(info["groups"]) == {"C"}
    assert json.loads((tmp_path / "report.json").read_text())["backend"] == "mock"
    parsed = main.build_parser().parse_args(
        [*args, "--backend", "codex", "--reasoning-effort", "ultra", "--fast"]
    )
    assert parsed.fast and parsed.model == "gpt-6.3-astra" and parsed.reasoning_effort == "ultra"
    for option in (["--groups", ""], ["--groups", "A,A"], ["--groups", "D"], ["--max-rounds", "0"]):
        with pytest.raises(SystemExit):
            main.main([*args, *option])


def test_direct_environment_keywords_and_latency():
    spec = replace(SPEED[0], layout_id="custom", brain_latency_s=1.25, belt_speed_m_s=0.014)
    env = PickParcelEnv(TimingMode.ONLINE_REALTIME, **vars(spec))
    with closing(env), CerebellumSandbox(CLEAN_STATIC_V0_CODE) as policy:
        assert env.layout == spec
        assert env.run(policy).first_action_sim_time_s == pytest.approx(1.26)


def test_timeout_spends_budget_and_logs_no_invented_usage(tmp_path, monkeypatch):
    monkeypatch.setattr(exp, "_rollout", _fixture_rollout)
    response = exp.Proposal("", {}, 1200.2, error="timeout")
    proposer = exp.MockProposer([response])
    arm = exp.Exp1Runner(proposer, groups="B", max_rounds=2).run(tmp_path)["groups"]["B"]
    assert arm["budget_remaining"]["inference_ms"] == 0 and len(proposer.calls) == 1
    assert arm["candidate_count"] == 1 and arm["best_round"] == 0
    assert not arm["usage_complete"] and not arm["usage"]
    record = json.loads((tmp_path / "B-001.json").read_text())
    assert record["backend_error"] == "timeout" and record["rejection"] == "budget"
    assert arm["heldout"]["heldout_layout_split"]["sha256"] == arm["frozen_sha256"]
