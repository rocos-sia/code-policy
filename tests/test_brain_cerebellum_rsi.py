"""Clock, message and isolation contracts for the brain–cerebellum experiment."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from franka_rsi import main
from franka_rsi.agent.llm_client import MockLLMBackend
from franka_rsi.cerebellum import clock
from franka_rsi.cerebellum.cross_timing_rsi import (
    PREDICTIVE_PICK_PARCEL_CODE,
    STATIC_PICK_PARCEL_CODE,
    CerebellumEvolutionEngine,
    CrossTimingDiagnoser,
)
from franka_rsi.cerebellum.clock import SimulationClock
from franka_rsi.cerebellum.protocol import (
    BrainDirective,
    CerebellumObs,
    CerebellumStep,
    ShortActionChunk,
    TimingMode,
)
from franka_rsi.cerebellum.sandbox import CerebellumSandbox, validate_policy_code
from franka_rsi.sim.pick_parcel_env import BASKET, BOX_HALF, EpisodeResult, PickParcelEnv


@pytest.mark.parametrize(
    "mode, expected_m",
    [
        (TimingMode.OFFLINE, 0.0),
        (TimingMode.ONLINE_SLOW, 0.0055),
        (TimingMode.ONLINE_MEDIUM, 0.011),
        (TimingMode.ONLINE_REALTIME, 0.044),
    ],
)
def test_two_seconds_of_inference(mode, expected_m):
    timer = SimulationClock(mode)
    displacements = []
    timer.capture()
    timer.advance_wall(2.0, lambda: displacements.append(0.022 / 200))
    assert timer.wall_time_s == 2.0
    assert sum(displacements) == pytest.approx(expected_m)
    assert timer.frame_age_s * 0.022 == pytest.approx(expected_m)

    env = PickParcelEnv(mode)
    before = env.get_object_pos("parcel_0")
    captured = env.capture()
    env.clock.advance_wall(2, env.physics_step)
    assert env.data.time == pytest.approx(timer.sim_time_s)
    assert env.get_object_pos("parcel_0")[1] - before[1] == pytest.approx(expected_m, abs=1e-10)
    obs = env.observe(captured)
    assert obs.frame_age_s == timer.sim_time_s
    assert obs.objects == captured
    payload = json.loads(json.dumps(obs.to_dict()))
    assert CerebellumObs.from_dict(payload) == obs
    assert all(set(o) == {"object_id", "position_m"} for o in payload["objects"])
    payload["objects"][1]["velocity"] = [0, 1, 0]
    with pytest.raises(ValueError):
        CerebellumObs.from_dict(payload)
    env.close()


def test_fractional_ticks_survive_captures():
    timer = SimulationClock(TimingMode.ONLINE_REALTIME)
    for _ in range(5):
        timer.capture()
        timer.advance_wall(0.002)
    assert timer.sim_time_s == 0.010
    assert timer.frame_age_s == 0.005
    timer.advance_control()
    assert timer.sim_time_s == 0.060


def test_monotonic_clock_counts_elapsed_inference_and_callback_cost(monkeypatch):
    now_ns = 1_000_000_000

    def elapse(seconds):
        nonlocal now_ns
        now_ns += round(seconds * 1e9)

    monkeypatch.setattr(clock, "time", SimpleNamespace(monotonic_ns=lambda: now_ns, sleep=elapse))
    timer = SimulationClock(TimingMode.ONLINE_MEDIUM, virtual=False)
    elapse(0.08)
    timer.advance_wall(0)
    assert timer.sim_time_s == 0.02
    timer.advance_control(lambda: elapse(0.001))
    assert timer.sim_time_s == 0.07
    assert timer.wall_time_s == pytest.approx(0.281)


_OBS = CerebellumObs(0, 0, 0, (0,) * 7, (0,) * 7, (0, 0, 0, 1, 0, 0, 0), 0.08, ())


def test_messages_reject_hidden_state_and_invalid_actions():
    with pytest.raises(ValueError):
        CerebellumObs.from_dict({**_OBS.to_dict(), "contacts": []})
    with pytest.raises(ValueError):
        BrainDirective.from_dict({"reward": 1})
    with pytest.raises(ValueError):
        CerebellumStep.from_dict({"event": "RUNNING"})
    row = [0.4, 0, 0.2, 0.08]
    for horizon in (1, 2, 4):
        chunk = ShortActionChunk("tcp_abs", [row] * horizon)
        assert ShortActionChunk.from_dict(chunk.to_dict()) == chunk
    for actions in ([row] * 3, [[float("nan"), 0, 0, 0]], [[True, 0, 0, 0]], [[0, 0, 0, 1]]):
        with pytest.raises(ValueError):
            ShortActionChunk("tcp_abs", actions)


def _policy(body):
    return f"""import math
class CerebellumPolicy:
    def reset(self, directive):
        self.n = 0
    def tick(self, obs):
        self.n += 1
        {body}
"""


@pytest.mark.parametrize(
    "body",
    [
        "import os",
        "import subprocess",
        "import sys",
        "import socket",
        "import numpy",
        "open('x')",
        "eval('1')",
        "exec('pass')",
        "__import__('os')",
        "getattr(self, 'n')",
        "self.__class__",
        "self.safety",
    ],
)
def test_forbidden_policy_rejected_before_execution(body):
    assert validate_policy_code(_policy(body))
    with pytest.raises(ValueError):
        CerebellumSandbox(_policy(body))


def test_resident_policy_reset_and_close():
    code = _policy("return {'event': 'DONE', 'phase': str(math.floor(self.n))}")
    with CerebellumSandbox(code) as worker:
        pid = worker.pid
        assert pid != os.getpid() and worker.is_alive()
        for _ in range(2):
            worker.reset(BrainDirective())
            assert [worker.tick(_OBS).phase for _ in range(2)] == ["1", "2"]
            assert worker.pid == pid
    with pytest.raises(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


@pytest.mark.parametrize(
    "body, error, message",
    [
        ("while True: pass", TimeoutError, "timed out"),
        ("return {'event': 'DONE', 'reward': 1}", ValueError, "fields"),
        ("return {'event': 'DONE', 'phase': 'x' * 70000}", ValueError, "Oversized"),
        ("raise RuntimeError('broken')", ValueError, "broken"),
    ],
)
def test_failed_tick_reaps_worker_immediately(body, error, message):
    with CerebellumSandbox(_policy(body), timeout_s=0.1) as worker:
        worker.reset(BrainDirective())
        with pytest.raises(error, match=message):
            worker.tick(_OBS)
        with pytest.raises(ChildProcessError):
            os.waitpid(worker.pid, os.WNOHANG)
        assert not worker.is_alive()


def test_short_chunks_advance_ten_steps_per_row_and_estop_stays_latched():
    env = PickParcelEnv()
    env.execute_chunk(ShortActionChunk("joint_abs", [[*env.start_q.tolist(), 0.08]] * 4))
    env.execute_chunk(ShortActionChunk("tcp_delta", [[0, 0, 0.002, 0.08]] * 2))
    assert env.data.time == pytest.approx(60 / 200)
    assert env.clock.sim_time_s == 0.3
    with pytest.raises(ValueError, match="safety"):
        env.execute_chunk(ShortActionChunk("tcp_abs", [[0.45, 0, 0.001, 0]]))
    with pytest.raises(RuntimeError, match="E-STOP"):
        env.reset_episode()
    assert env.estop_latched
    env.close()


@pytest.mark.parametrize("mode", [TimingMode.OFFLINE, TimingMode.ONLINE_REALTIME])
def test_static_physical_intercept(mode):
    env = PickParcelEnv(mode)
    with CerebellumSandbox(STATIC_PICK_PARCEL_CODE) as policy:
        r = env.run(policy)
    assert r.first_action_sim_time_s == r.telemetry[0]["frame_age_s"]
    assert r.telemetry[0]["decision_latency_s"] == pytest.approx(2.01)
    assert r.first_action_sim_time_s < r.grasp_attempt_sim_time_s
    assert r.along_belt_error_m == r.intercept_error_vec_m[1]
    assert r.distractor_on_belt
    assert env.data.joint("parcel_1").qvel[1] == pytest.approx(0.022, abs=1e-4)
    assert np.all((env.data.qpos[env.finger_qpos_ids] >= 0) & (env.data.qpos[env.finger_qpos_ids] <= 0.04))
    if mode is TimingMode.OFFLINE:
        assert r.first_action_sim_time_s == 0
        assert r.lifted and r.released_stable and r.score >= 90
        assert r.success and list(r.milestones_wall_s) == [35, 60, 75, 90, 100]
        assert not env.holds_object("parcel_0")
        assert env.get_object_pos("parcel_0")[2] == pytest.approx(BASKET[2] + BOX_HALF[2], abs=0.001)
        assert np.linalg.norm(env.data.joint("parcel_0").qvel) < 0.001
        area = previous_t = previous_score = 0
        for score, t in r.milestones_wall_s.items():
            area += (t - previous_t) * previous_score
            previous_score, previous_t = score, t
        area += (r.wall_budget_s - previous_t) * previous_score
        assert r.at_score == pytest.approx(area / r.wall_budget_s)
    else:
        assert r.first_action_sim_time_s == pytest.approx(2.01)
        assert r.along_belt_error_m < -0.045
        assert not r.lifted and not r.success and r.score == r.at_score == 0
    env.close()


def test_evolution_proves_prediction_beyond_removing_delay(tmp_path):
    engine = CerebellumEvolutionEngine()
    report = engine.run(tmp_path)
    assert report["accepted"] and all(report["checks"].values())
    assert report["diagnosis"]["cause"] == "timing_lead_deficit"
    assert report["candidate_diagnosis"]["cause"] == "none"
    assert len(engine.llm.calls) == 1
    assert json.loads(engine.llm.calls[0]["user"])["diagnosis"] == report["diagnosis"]
    assert report["candidate_code"] != report["parent_code"]
    assert not validate_policy_code(report["candidate_code"])
    assert set(report["v0"]) == set(report["v1"]) == {m.value for m in TimingMode}
    for mode in TimingMode:
        trial = report["v1"][mode]
        assert trial["score"] >= report["v0"][mode]["score"]
        assert trial["success"] and trial["lifted"] and trial["released_stable"]
        assert trial["distractor_on_belt"] and abs(trial["along_belt_error_m"]) < 0.005
    base = report["v0"]["online_realtime"]
    new = report["v1"]["online_realtime"]
    assert base["score"] == 0 and new["score"] >= 90 and new["at_score"] > base["at_score"] + 25
    delayed = report["controls"]["v1_with_delay"]
    assert delayed["first_action_sim_time_s"] == base["first_action_sim_time_s"]
    assert delayed["success"] and abs(delayed["along_belt_error_m"]) < 0.005
    assert json.loads((tmp_path / "report.json").read_text())["accepted"]
    assert "timing_lead_deficit" in (tmp_path / "report.md").read_text()


def test_diagnosis_and_bad_proposal_fail_closed(tmp_path, monkeypatch):
    engine = CerebellumEvolutionEngine(MockLLMBackend(lambda *_: _policy("import os")))
    profile = {m.value: EpisodeResult(m.value, 12) for m in TimingMode}
    diagnose = CrossTimingDiagnoser.diagnose
    assert diagnose(profile)["cause"] == "geometry_logic_error"
    profile["offline"].lifted = True
    assert diagnose(profile)["cause"] == "contact_slip"
    profile["offline"].success = profile["offline"].released_stable = True
    assert diagnose(profile)["cause"] == "blocking_decision_overhead"
    monkeypatch.setattr(engine.diagnoser, "evaluate", lambda code: profile)
    report = engine.run(tmp_path)
    assert not report["accepted"] and report["v1"] == {} and "error" in report
    assert "REJECT" in (tmp_path / "report.md").read_text()


def test_incomplete_profile_is_reported_without_asking_brain(tmp_path, monkeypatch):
    def rejected(code):
        raise ValueError("unsafe joint goal")

    engine = CerebellumEvolutionEngine()
    monkeypatch.setattr(engine.diagnoser, "evaluate", rejected)
    report = engine.run(tmp_path)
    assert not report["accepted"] and not engine.llm.calls
    assert report["diagnosis"]["cause"] == "incomplete_profile"
    assert json.loads((tmp_path / "report.json").read_text())["error"] == "unsafe joint goal"


def test_predictor_tracks_a_different_speed_without_private_state():
    env = PickParcelEnv(TimingMode.ONLINE_REALTIME, belt_speed_m_s=0.026)
    with CerebellumSandbox(PREDICTIVE_PICK_PARCEL_CODE) as policy:
        result = env.run(policy, brain_latency_s=2.0)
    assert result.success and abs(result.along_belt_error_m) < 0.005
    assert result.final_speeds_m_s["parcel_0"] < 0.001
    assert result.final_speeds_m_s["parcel_1"] == pytest.approx(0.026, abs=1e-4)
    env.close()


def test_pick_parcel_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(main, "SkillRegistry", lambda: pytest.fail("must not access default registry"))
    assert main.main(["pick-parcel-rsi", "--backend", "mock", "--output-dir", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["accepted"]
    assert json.loads((tmp_path / "report.json").read_text())["backend"] == "mock"
    assert (tmp_path / "report.md").is_file()
