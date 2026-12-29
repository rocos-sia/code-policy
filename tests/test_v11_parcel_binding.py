import itertools
import json
import subprocess
import sys
import numpy as np
import pytest
from franka_rsi.rsi.v11_ruabench_perception.parcel_binding import (
    Camera,
    Tracker,
    detect,
    target_number,
)
from franka_rsi.rsi.v11_ruabench_perception.http_server_v11 import Policy, kinematics
from franka_rsi.rsi.v11_ruabench_perception.fixtures import (
    PROMPT,
    Q,
    observation,
    frame,
)
from franka_rsi.rsi.v11_ruabench_perception.check import movement


@pytest.mark.parametrize(
    "s,n",
    [
        ("parcel 2", 2),
        ("#3", 3),
        ("box 1", 1),
        ("抓取 2 号包裹", 2),
        ("第六个包裹", 6),
        ("third package", 3),
        ("2nd box", 2),
        ("select package number 0", 0),
        ("parcel #９", 9),
    ],
)
def test_parse(s, n):
    assert target_number(s) == n


@pytest.mark.parametrize("s", ["parcel 12", "no label", "box 1 or package 3"])
def test_refuse_unclear(s):
    with pytest.raises(ValueError):
        target_number(s)


@pytest.mark.parametrize("digits", [(2, 3, 1), (3, 1, 2, 4), (4, 3, 6, 2, 1, 5)])
def test_distinct_actions(digits):
    rgb, d, c, truth = frame(digits)
    policy = Policy()
    targets = []
    actions = []
    try:
        for n in (1, 2, 3):
            request = observation(n, rgb, d, c)
            assert request["prompt"] == PROMPT.format(n)
            action = policy(request)["actions"][0]
            targets.append(policy.target.copy())
            assert np.linalg.norm(targets[-1] - truth[n]) < 0.015
            start = kinematics(Q[:7])[0]
            delta = kinematics(action[:7])[0] - start
            assert delta[:2] @ (truth[n] - start)[:2] > 0
            actions.append(action)
        assert (
            min(np.linalg.norm(a - b) for a, b in itertools.combinations(targets, 2))
            > 0.08
        )
        assert (
            min(
                np.linalg.norm(np.subtract(a, b))
                for a, b in itertools.combinations(actions, 2)
            )
            > 0.004
        )
        policy.reset()
        assert policy.target is None and not policy.tracker.history
    finally:
        policy.close()


@pytest.mark.parametrize("digits", [(1, 0, 2, 4, 3), (9, 8, 5, 6, 7)])
def test_perspective(digits):
    rgb, d, c, truth = frame(digits, perspective=True)
    parcels = detect(rgb, d, c)
    assert {p.number for p in parcels} == set(digits)
    assert all(np.linalg.norm(p.xyz - truth[p.number]) < 0.015 for p in parcels)


@pytest.mark.parametrize("speed", [0.022, 0.035])
def test_motion(speed):
    r = movement(speed)
    assert r["error_mm_s"] < 1 and r["max_after_half_s_mm"] < 2


def test_fail_closed():
    rgb, d, c, _ = frame([1, 1, 2])
    t = Tracker()
    assert t.bind("parcel 1", rgb, d, c) is None
    assert t.bind("parcel 3", rgb, d, c) is None
    assert t.bind("parcel 2", rgb, d, c) is not None
    assert t.bind("parcel 2", np.zeros_like(rgb), d, c) is None
    with pytest.raises(ValueError):
        detect(rgb, d[:3], c)
    with pytest.raises(ValueError):
        Camera(np.eye(3), np.zeros((4, 4)))


def test_official_transport_and_local_render(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "franka_rsi.rsi.v11_ruabench_perception",
            "self-test",
            "--output",
            str(tmp_path),
        ],
        check=True,
        timeout=60,
    )
    r = json.loads((tmp_path / "parcel_binding_report.json").read_text())
    for label in ["render_rgbd", "render_rgb"]:
        assert max(x["error_mm"] for x in r[label]) < 15
    for k in ["rgb_only", "extended"]:
        assert min(r["protocol"][k]["pair_l2_rad"]) > 0.004
        assert min(r["protocol"][k]["xy_cosines"]) > 0.92
