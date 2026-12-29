import json
import os
import subprocess
import sys
import threading
import time
import numpy as np
import pytest
from franka_rsi.rsi.v10_ruabench import ROOT
from franka_rsi.rsi.v10_ruabench.official import REFERENCE
from franka_rsi.rsi.v10_ruabench.http_server import Policy
from franka_rsi.rsi.v10_ruabench.leaderboard_report import coverage, PILOT


def test_native_http(tmp_path):
    if not os.environ.get("RUABENCH_ROOT") and not REFERENCE.is_dir():
        pytest.skip("read-only RUABench reference unavailable")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "franka_rsi.rsi.v10_ruabench",
            "check-protocol",
            "--output",
            str(tmp_path),
        ],
        check=True,
        timeout=60,
        cwd=ROOT,
    )
    r = json.loads((tmp_path / "protocol_check.json").read_text())
    assert (
        len(r["configs"]) == 42 and len({r["configs"][t]["axis"] for t in PILOT}) == 5
    )
    assert len(r["agent_tool_signatures"]) == 13 and len(r["dry_runs"]) == 4
    assert r["model_ms"]["p99"] < 5 and r["reset"] and r["moved_after_plan"]
    assert r["transport"] in ("HTTP_127.0.0.1", "HTTP_stdio_pipes_EPERM")


def test_reset_during_inference():
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args):
        entered.set()
        release.wait(2)
        return dict(skill="pick", lead=0.2)

    p = Policy(worker=blocked)
    img = np.zeros((32, 32, 3), np.uint8)
    img[:16, :, 0] = 255
    request = dict(
        main_rgb=img,
        wrist_rgb=img,
        prompt="pick",
        state=[0, 0, 0, -2, 0, 1, 0, 0.06],
        env_id=0,
        request_id=0,
        episode_id=1,
    )
    try:
        p(request)
        assert entered.wait(1)
        t = time.perf_counter()
        for i in range(100):
            a = p(dict(request, request_id=i))
            assert a["request_id"] == i and a["actions"] == [request["state"]]
        assert time.perf_counter() - t < 1.0
        p.reset()
        release.set()
        assert p.last is None
        with pytest.raises(ValueError):
            p(dict(request, state=[np.nan] * 8))
    finally:
        release.set()
        p.brain.send(None)


def test_panda_coverage():
    ids = list(map(str, range(42)))
    rows = [
        dict(task=k, scene=s, layout_index=i)
        for k in ids
        for s in ["home", "laboratory", "warehouse"]
        for i in range(5)
    ]
    coverage(rows, ids)
    with pytest.raises(ValueError):
        coverage(rows[:-1] + rows[:1], ids)


def test_scripts():
    for p in (ROOT / "scripts/ruabench_5080").glob("*.sh"):
        subprocess.run(["bash", "-n", str(p)], check=True)


def test_native_report_and_timing():
    # Build a synthetic record through upstream types. Never write it into measured results.
    if not os.environ.get("RUABENCH_ROOT") and not REFERENCE.is_dir():
        pytest.skip("read-only RUABench reference unavailable")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from franka_rsi.rsi.v10_ruabench.official import load
load()
from franka_rsi.rsi.v10_ruabench.leaderboard_report import validate
from franka_rsi.rsi.v10_ruabench.agent_adapter import chunk
from ruabench.runner.rollout import RealtimeGuard
from ruabench.runner.evaluation.metrics.episode_metrics import EpisodeMetrics
from ruabench.core.task_contract import TaskResult,TaskStatus
from ruabench.core.clock import SimulationClock
from ruabench.env.planner.actions import RobotAction
for kind,n in [('ee_delta',7),('joint_delta',8),('ee_abs',8)]:
    a=[0.]*n
    if kind=='ee_abs':a[3]=1.
    body=chunk([a,a],kind=kind)['arms']['panda']
    RobotAction(**body['actions'][0])
    if kind.endswith('delta'):assert body['delta_reference']=='chunk_start'
clock=SimulationClock(mode='realtime',time_scale=.125)
guard=RealtimeGuard(lag_warning_s=.25,image_warning_s=2.,grace_s=.25)
e=EpisodeMetrics(start=0.,stop=8.,drained=8.,first_success=8.,method_kind="vla",track_subtasks=True)
result=TaskResult(TaskStatus.SUCCESS)
e.observe_subtasks(result,1.,8.,{})
record=e.record(episode_id='synthetic',task='C-TR-01',scene='warehouse',seed=1,method='test',instruction='test',budget=dict(max_sim_time_s=2.,mode='realtime'),execution=dict(physics_hz=200,control_hz=20,num_envs=1,time_scale=.125,max_lag_s=.25,max_image_age_s=2.),result=result,outcome="success",valid=True,infrastructure_error=None,observed=8.)
record['timing'].update(terminal_sim_s=1.,success_sim_s=1.)
top=dict(versions={'isaacsim':'5.1.0'},infrastructure_error=None,difficulty=clock.difficulty(),mode='realtime',rtf=.125,sim_time_s=1.,wall_time_s=8.,max_lag_s=0.,image_age_s={'max':0.},realtime_timing=guard.report(0.,8.))
assert validate(top,record,'low')['AT_Score']==50
for bad in (dict(record,backend="mujoco_equiv_non_leaderboard"),dict(record,status="infra_invalid"),dict(record,anytime_progress=dict(record["anytime_progress"],at_score=0))):
    try:validate(top,bad,'low')
    except ValueError:continue
    raise AssertionError(bad)
top['realtime_timing']['image']['peak_s']=3.
try:validate(top,record,'low')
except ValueError:pass
else:raise AssertionError('late image not rejected')
""",
        ],
        check=True,
        cwd=ROOT,
    )
