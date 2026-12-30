"""Pilot fixtures, Dev image replays and simulator-free feedback tests."""

from functools import lru_cache
import io
import json
from pathlib import Path
import time
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image
import pytest

from franka_rsi.rsi.v13_ruabench_multitask.__main__ import Backend
from franka_rsi.rsi.v13_ruabench_multitask.camera import project, unproject
from franka_rsi.rsi.v13_ruabench_multitask.kinematics import (
    Q_HI_SAFE,
    Q_INIT,
    Q_LO_SAFE,
    fk,
    solve_ik,
)
from franka_rsi.rsi.v13_ruabench_multitask.router import (
    SKILLS,
    SkillRouter,
    route_prompt,
)
from franka_rsi.rsi.v13_ruabench_multitask.skills import (
    bank_ball,
    hang_mug,
    match_rod,
    probe_buttons,
    stop_leak,
    track_pack,
)


ROOT = Path(__file__).resolve().parents[1] / "logs/rsi-v13/pilot6_seed0"
DIAG = ROOT.parent / "wave1_v0_diag"
WAVE1 = ("W-U12", "D-LEAK-02", "W-U17")
WAVE2 = ("W-U07", "TRACK-PACK-01", "BALL-REFLECT-01")


@lru_cache
def _frame(task, camera="review"):
    return _rgb(ROOT / task / f"frame0_{camera}.png")


def _rgb(path):
    if not path.is_file():
        pytest.skip(f"Missing optional capture {path}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@lru_cache
def _prompts(task):
    # Public instruction variants only. No task data is passed to the router.
    path = ROOT / task / "run.log"
    if not path.is_file():
        pytest.skip(f"Missing optional pilot log {path}")
    log = path.read_text()
    return json.JSONDecoder().raw_decode(log.split('"instructions": ', 1)[1])[0]


def _obs(task):
    return dict(
        env_id=0,
        episode_id=123,
        stream="pilot",
        request_id=0,
        first=True,
        state_sim_time_s=0.0,
        image_sim_time_s=0.0,
        state=np.r_[Q_INIT, 0.042],
        prompt=_prompts(task)[6],
        main_rgb=_frame(task),
        wrist_rgb=_frame(task, "wrist"),
    )


@pytest.mark.parametrize("task", WAVE1 + WAVE2)
def test_pilot_prompts(task):
    assert len(_prompts(task)) == 10
    for prompt in _prompts(task):
        assert route_prompt(prompt) == task


@pytest.mark.parametrize("task", WAVE2 + ("UNKNOWN",))
def test_fallback_preserves_arm_and_gripper(task):
    """Unknown prompts stay put. Wave 2 also holds for its first camera fix."""
    obs = _obs(task if task in WAVE2 else "W-U12")
    if task == "UNKNOWN":
        obs["prompt"] = "An unsupported instruction."
    policy = SkillRouter()
    result = policy(obs)
    assert policy.last_trace["skill"] == task
    assert policy.last_trace["phase"] == "HOLD"
    np.testing.assert_array_equal(result["actions"], [obs["state"]])


def test_seven_active_pilot_skills():
    assert set(SKILLS) == {"C-TR-01", *WAVE1, *WAVE2}
    for task, factory in SKILLS.items():
        assert callable(factory)
        assert route_prompt(task.lower()) == task


@pytest.mark.parametrize("task", WAVE2)
def test_wave2_router_starts_motion_and_isolates_episodes(task):
    router = SkillRouter()
    first = _obs(task)
    router(first)
    router(dict(first, stream="other"))
    second = dict(first, first=False, state_sim_time_s=0.05, request_id=1)
    reply = router(second)
    trace = router.last_trace
    assert trace["skill"] == task and trace["call"] == 2
    assert trace["phase"] != "HOLD" and trace["target"] is not None
    assert not np.allclose(reply["actions"][0][:7], Q_INIT)
    for new in (dict(second, stream="other"), dict(second, episode_id=124)):
        router(new)
        assert router.last_trace["call"] == (2 if new["stream"] == "other" else 1)


@pytest.mark.parametrize("task", WAVE2)
def test_wave2_blank_scene_cannot_trigger_pickup(task):
    obs = _obs(task)
    blank = np.zeros_like(obs["main_rgb"])
    router = SkillRouter()
    for i in range(12):
        obs["main_rgb"] = None if i < 3 else blank
        obs.update(first=i == 0, request_id=i, state_sim_time_s=i / 20)
        reply = router(obs)
        np.testing.assert_allclose(reply["actions"][0][:7], Q_INIT)
        assert router.last_trace["target"] is None


def test_pick_parcel_delegation():
    from franka_rsi.rsi.v12_ruabench_live.controller import CTr01Policy

    obs = _obs("W-U12")
    obs["prompt"] = (
        "Find package 3, move it into the basket, and put other inspected packages back on the conveyor."
    )
    assert route_prompt("Pick out parcel 2, place it in the basket.") == "C-TR-01"
    policy = SkillRouter()
    result = policy(obs)
    assert policy.last_trace["skill"] == "C-TR-01"
    np.testing.assert_allclose(result["actions"], CTr01Policy()(obs)["actions"])


def test_reset_and_interleaved_streams():
    router = SkillRouter()
    obs = _obs("W-U12")
    router(obs)
    router(dict(obs, stream="other"))
    router(dict(obs, first=False, request_id=1, state_sim_time_s=0.05))
    assert router.last_trace["call"] == 2
    router(dict(obs, episode_id=124, first=False))
    assert router.last_trace["call"] == 1
    router.reset()
    assert router.last_trace == {}
    with pytest.raises(ValueError):
        router(dict(obs, state=[0.0] * 7))
    with pytest.raises(ValueError):
        router(dict(obs, state=[float("nan")] * 8))


def test_camera_and_six_dof_ik():
    assert project(0.46, 0.29, -0.007) == pytest.approx((433, 322), abs=1)
    for xyz in ((0.41, -0.36, 0.32), (0.69, -0.23, 0.045), (0.31, 0, -0.034)):
        assert unproject(*project(*xyz), xyz[2]) == pytest.approx(xyz[:2])
        q = solve_ik(Q_INIT, xyz)
        tcp, hand, jac = fk(q)
        np.testing.assert_allclose(tcp, xyz, atol=0.001)
        np.testing.assert_allclose(hand, np.diag([1, -1, -1]), atol=0.002)
        for i, dq in enumerate(1e-6 * np.eye(7)):
            plus, rp, _ = fk(q + dq)
            minus, rm, _ = fk(q - dq)
            skew = (rp - rm) @ hand.T / 2e-6
            omega = skew[[2, 0, 1], [1, 2, 0]]
            np.testing.assert_allclose(
                jac[:, i], np.r_[(plus - minus) / 2e-6, omega], atol=1e-8
            )


def _deflected(tip_x):
    rgb = _frame("W-U12").copy()
    cv2.line(rgb, (320, 320), (tip_x, 298), (130, 130, 128), 2)
    return rgb


def test_button_frame_and_branch_sign():
    rgb = _frame("W-U12")
    scene = probe_buttons.detect_scene(rgb, _prompts("W-U12")[6])
    assert scene.target_side == 1
    assert probe_buttons.detect_scene(rgb, "Aim for the blue bin.").target_side == -1
    assert probe_buttons.detect_scene(rgb[:, ::-1]).target_side == -1
    np.testing.assert_allclose(scene.buttons, [[0.46, 0.29], [0.46, -0.29]], atol=0.005)
    assert probe_buttons.read_route(rgb, scene.baseline) == 0
    assert probe_buttons.read_route(_deflected(309), scene.baseline) == 1
    assert probe_buttons.read_route(_deflected(331), scene.baseline) == -1


def test_leak_frame_and_shifted_station():
    rgb = _frame("D-LEAK-02")
    scene = stop_leak.detect_scene(rgb)
    assert scene.faucet_y == pytest.approx(-0.272, abs=0.005)
    assert stop_leak.blade_visible(rgb, scene.faucet_y)
    assert scene.brown == pytest.approx((0.754, -0.033), abs=0.01)
    assert scene.pale == pytest.approx((0.639, -0.131), abs=0.01)
    assert scene.ivory == pytest.approx((0.304, -0.148), abs=0.01)
    assert scene.blue == pytest.approx((0.300, 0.059), abs=0.01)
    for y in (-0.28, -0.12, 0.02, 0.18):
        shift = round(
            project(0.48, y, 0.208)[0] - project(0.48, scene.faucet_y, 0.208)[0]
        )
        moved = np.roll(rgb, shift, axis=1)
        assert stop_leak.detect_faucet_y(moved) == pytest.approx(y, abs=0.005)


def test_faucet_centered_in_front_of_white_arm():
    # Keep the robot stationary this time. Its white silhouette joins both
    # sides of the upper column, so a shaft-width test at the hinge fails.
    rgb = _frame("D-LEAK-02")
    scene = rgb.copy()
    scene[150:350, 160:235] = rgb[150:350, 395:470]
    for row in range(166, 332):
        # The external camera has no roll. The projected vertical line is
        # straight even though its column number changes with height.
        col = round(203 + (row - 166) * 9 / 165)
        scene[row, 310:330] = rgb[row, col - 10 : col + 10]
    assert stop_leak.detect_faucet_y(scene) == pytest.approx(0, abs=0.005)


def test_rod_frame_and_carriers():
    rgb = _frame("W-U17")
    rods = match_rod.detect_rods(rgb)
    assert list(rods) == ["short", "medium", "long"]
    np.testing.assert_allclose(
        [r.length for r in rods.values()], [0.07, 0.11, 0.16], atol=0.015
    )
    np.testing.assert_allclose(
        [r.y for r in rods.values()], [0, -0.135, 0.155], atol=0.01
    )
    for rod in rods.values():
        assert abs(rod.x - 0.31) < 0.031
    ys = match_rod.detect_carriers(rgb)
    assert ys == pytest.approx([-0.645, -0.425, -0.213], abs=0.009)
    shifted = np.roll(rgb, 20, axis=1)
    assert match_rod.detect_carriers(shifted)[-1] == pytest.approx(
        ys[-1] + 0.043, abs=0.004
    )


def _rectangle(frame, y, length, width, z, color):
    points = np.int32(
        [
            project(0.69 + a * length / 2, y + b * width / 2, z)
            for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))
        ]
    )
    cv2.fillConvexPoly(frame, points, (color, color, color))


@pytest.mark.parametrize(
    "length,expected",
    [
        (0.07, "short"),
        (0.11, "medium"),
        (0.16, "long"),
        (0, None),
        (0.19, None),
    ],
)
def test_projected_slot_and_decoys(length, expected):
    frame = np.full((480, 640, 3), 190, dtype=np.uint8)
    if length:
        _rectangle(frame, -0.12, length, 0.13 if length > 0.16 else 0.04, 0.05, 30)
    assert match_rod.measure_slot(frame, -0.12) == expected


def _belt_frame(seen, opened, first_y=-0.211, lengths=(0.11, 0, 0.16, 0.19, 0.07)):
    # Five moving boxes, including a solid decoy and a broad empty opening.
    frame = np.full((480, 640, 3), 80, dtype=np.uint8)
    for i, length in enumerate(lengths):
        y = first_y - i * 0.22 + 0.009 * seen
        if not -0.75 < y < 0.75:
            continue
        if i >= opened:
            _rectangle(frame, y, 0.22, 0.172, 0.064, 215)
        else:
            _rectangle(frame, y, 0.22, 0.172, 0.05, 185)
            if length:
                _rectangle(frame, y, length, 0.13 if length > 0.16 else 0.04, 0.05, 30)
    return frame


def _replay(task, terminal, *, correct_first=False, valve_closed=False, lag=0.1):
    """Feed each joint target back as measured. Only time policy computation."""
    router = SkillRouter()
    obs = _obs(task)
    transitions = []
    samples = []
    cpu_s = 0.0
    opened = 0
    for i in range(2600):
        now = i / 20
        seen = max(0.0, now - lag)
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=now, image_sim_time_s=seen
        )
        if task == "W-U17" and i:
            obs["main_rgb"] = _belt_frame(seen, opened)
        start = time.process_time()
        result = router(obs)
        cpu_s += time.process_time() - start
        tr = router.last_trace
        assert tr["skill"] == task and "last_timeout" not in tr, tr
        assert result["model_inference_s"] >= 0.0
        for key in ("env_id", "episode_id", "request_id"):
            assert result[key] == obs[key]
        actions = np.asarray(result["actions"])
        assert actions.shape == (1, 8) and np.isfinite(actions).all()
        q = actions[0, :7]
        assert np.all((Q_LO_SAFE <= q) & (q <= Q_HI_SAFE))
        assert np.max(np.abs(q - obs["state"][:7])) <= 0.141
        assert 0 <= actions[0, 7] <= 0.08
        obs["state"] = actions[0]
        phase = tr["phase"]
        samples.append(tr)
        if not transitions or phase != transitions[-1]:
            transitions.append(phase)
            if phase == "RETRACT_0":
                obs["main_rgb"] = _deflected(309 if correct_first else 331)
            if phase == "RETRACT_1":
                obs["main_rgb"] = _deflected(309)
            if phase == "VALVE_RETRACT" and valve_closed:
                obs["main_rgb"] = obs["main_rgb"].copy()
                obs["main_rgb"][195:229, 168:195] = 160
            if phase == "PARK_HOVER":
                opened += 1
        if phase == terminal and (terminal != "WAIT_BALL" or np.allclose(q, Q_INIT)):
            break
    else:
        pytest.fail(f"Did not reach {terminal} at 20 Hz, transitions {transitions}")

    mean_ms = cpu_s * 1000 / len(samples)
    print(f"{task}  {len(samples)} calls  {mean_ms:.3f} ms mean CPU")
    assert mean_ms < 15
    return transitions, samples


@pytest.mark.parametrize("correct_first", [True, False])
def test_probe_feedback_and_latency(correct_first):
    phases, samples = _replay(
        "W-U12", "WAIT_BALL", correct_first=correct_first, lag=0.25
    )
    assert phases[:4] == ["APPROACH_0", "PRESS_0", "RETRACT_0", "VERIFY_0"]
    assert ("PRESS_1" in phases) == (not correct_first)
    assert samples[-1]["route"] == 1
    assert samples[-1]["t"] < 30
    held = [
        tr["t"] for tr in samples if tr["phase"] == "PRESS_0" and tr["tcp"][2] < -0.018
    ]
    assert held[-1] - held[0] >= 0.35 - 1e-8
    assert all(tr["grip"] == 0 for tr in samples)


@pytest.mark.parametrize("valve_closed", [False, True])
def test_valve_verification_deliveries_and_latency(valve_closed):
    phases, samples = _replay("D-LEAK-02", "HOLD", valve_closed=valve_closed, lag=0.9)
    assert phases.count("VALVE_SWEEP") == (1 if valve_closed else 2)
    assert ("VALVE_RETRY" in phases) == (not valve_closed)
    assert phases.index("VALVE_VERIFY") < phases.index("BROWN_HOVER")
    assert phases.index("BROWN_RELEASE") < phases.index("PALE_HOVER")
    for name, item, pad in [("BROWN", "brown", "ivory"), ("PALE", "pale", "blue")]:
        pick = next(tr for tr in samples if tr["phase"] == name + "_GRASP")
        drop = next(tr for tr in samples if tr["phase"] == name + "_RELEASE")
        assert pick["grip"] == 0 and drop["grip"] == 0.08
        assert pick["tcp"][:2] == pytest.approx(pick[item], abs=0.005)
        assert drop["tcp"][:2] == pytest.approx(drop[pad], abs=0.005)
    assert samples[-1]["tcp"][2] > 0.2


def test_moving_interception_matches_unused_rods_and_latency():
    phases, samples = _replay("W-U17", "DONE", lag=0.15)
    assert (
        phases.count("LID_GRASP")
        == phases.count("PARK_RELEASE")
        == phases.count("INSPECT")
        == 5
    )
    assert phases.count("ROD_GRASP") == phases.count("SLOT_RELEASE") == 3
    grabs = [tr for tr in samples if tr["phase"] == "ROD_GRASP"]
    assert list(dict.fromkeys(tr["slot"] for tr in grabs)) == [
        "medium",
        "long",
        "short",
    ]
    drops = [tr for tr in samples if tr["phase"] == "SLOT_RELEASE"]
    for tr in drops:
        i = {"medium": 0, "long": 2, "short": 4}[tr["slot"]]
        y = -0.211 - i * 0.22 + 0.009 * tr["t"]
        np.testing.assert_allclose(tr["tcp"], [0.69, y, 0.045], atol=0.005)
        assert tr["grip"] == 0.05


def test_trace_and_keyframes_in_memory(monkeypatch):
    directory = Mock(spec=Path)
    log = io.StringIO()
    directory.__truediv__ = (
        lambda self, name: Path(name) if name.endswith(".png") else self
    )
    directory.open.return_value = log
    images = {}
    save = Image.Image.save

    def save_png(image, filename, **kwargs):
        data = io.BytesIO()
        save(image, data, format="PNG", **kwargs)
        images[filename.name] = data.getvalue()

    monkeypatch.setattr(Image.Image, "save", save_png)
    backend = Backend(directory)
    obs = _obs("W-U12")
    try:
        for i in range(30):
            obs.update(request_id=i, state_sim_time_s=i / 20, first=i == 0)
            obs["state"] = backend(obs)["actions"][0]
        entries = [json.loads(line) for line in log.getvalue().splitlines()]
    finally:
        backend.close()
    changes = [tr for tr in entries if "keyframe" in tr]
    assert [tr["phase"] for tr in changes] == ["APPROACH_0", "PRESS_0"]
    assert len(images) == 4
    for tr in changes:
        assert tr["skill"] == "W-U12" and len(tr["tcp"]) == 3
        for name in ("main", "wrist"):
            png = images[tr["keyframe"] + "_" + name + ".png"]
            np.testing.assert_array_equal(
                Image.open(io.BytesIO(png)), obs[name + "_rgb"]
            )


@pytest.mark.parametrize(
    "task,waiting",
    [("W-U12", "FIND_BUTTONS"), ("D-LEAK-02", "FIND_VALVE"), ("W-U17", "WAIT")],
)
def test_no_unobserved_pickups(task, waiting):
    obs = _obs(task)
    obs["main_rgb"] = np.zeros_like(obs["main_rgb"])
    policy = SkillRouter()
    reply = policy(obs)
    assert policy.last_trace["phase"] == waiting
    np.testing.assert_allclose(reply["actions"][0][:7], Q_INIT)


def test_stalled_approach_cannot_trigger_descent():
    obs = _obs("W-U12")
    policy = SkillRouter()
    for stamp in (0, 0.05, 3.5, 5.0):
        policy(dict(obs, state_sim_time_s=stamp, first=stamp == 0))
        assert policy.last_trace["phase"] == "APPROACH_0"
    assert policy.last_trace["last_timeout"] == "APPROACH_0"


@pytest.mark.parametrize(
    "task,verify,after",
    [
        ("W-U12", "VERIFY_0", "WAIT_BALL"),
        ("D-LEAK-02", "VALVE_VERIFY", "VALVE_ALIGN"),
        ("W-U17", "INSPECT", "ROD_HOVER"),
    ],
)
def test_verify_waits_for_post_motion_image(task, verify, after):
    policy = SkillRouter()
    obs = _obs(task)
    start = None
    for i in range(290):
        now = i * 0.05
        fresh = start is not None and now - start > 2.5
        obs.update(
            request_id=i,
            first=i == 0,
            state_sim_time_s=now,
            image_sim_time_s=now if fresh else 0.0,
        )
        if fresh:
            if task == "W-U12":
                obs["main_rgb"] = _deflected(309)
            elif task == "W-U17":
                obs["main_rgb"] = _belt_frame(now, 1)
        obs["state"] = policy(obs)["actions"][0]
        phase = policy.last_trace["phase"]
        if start is None and phase == verify:
            start = now
        if start is not None and not fresh:
            assert phase == verify
        if fresh and phase == after:
            return
    pytest.fail(f"Expected transition from {verify} to {after}")


def test_graphite_rods_at_frame_edges():
    # Move the long rod far enough forward that the belt cuts off its end.
    # All three have the same finish, and the longest is now on the left.
    rgb = _frame("W-U17").copy()
    rgb[282:293, 233:407] = (104, 98, 88)
    rgb[293:324, 233:407] = (220, 219, 217)
    for x, y, length in [(0.339, -0.14, 0.16), (0.30, 0.0, 0.11), (0.32, 0.14, 0.065)]:
        points = np.int32(
            [
                project(x + i * length / 2, y + j * 0.014, z)
                for i in (-1, 1)
                for j in (-1, 1)
                for z in (-0.052, -0.016)
            ]
        )
        cv2.fillConvexPoly(rgb, cv2.convexHull(points), (60, 61, 63))
    rods = match_rod.detect_rods(rgb)
    assert rods["long"].x == pytest.approx(0.339, abs=0.01)
    assert rods["short"].y > rods["medium"].y > rods["long"].y


def _dev_pack(task, seed):
    path = DIAG / f"realtime_{task}_seed_{seed}"
    if not path.is_dir():
        pytest.skip(f"Missing optional Dev replay {path}")
    return path


def _keyframe(pack, pattern):
    (path,) = (pack / "frames").glob(pattern)
    return _rgb(path)


def _video(pack, number):
    return _rgb(pack / "video_frames" / f"v_{number:02d}.jpg")


@pytest.mark.parametrize("seed, target", [(0, 1), (1, -1)])
def test_dev_button_images_and_recorded_contact(seed, target):
    pack = _dev_pack("W-U12", seed)
    main = _keyframe(pack, "*APPROACH_0_main.png")
    prompt = json.loads((pack / "out_result.json").read_text())["instruction"]
    scene = probe_buttons.detect_scene(main, prompt)
    assert scene.target_side == target
    assert probe_buttons.read_route(main, scene.baseline) == 0
    np.testing.assert_allclose(scene.buttons, [[0.46, 0.29], [0.46, -0.29]], atol=0.005)
    # Both PRESS keyframes precede contact. Both videos then route to +Y.
    assert (
        probe_buttons.read_route(_keyframe(pack, "*PRESS_0_main.png"), scene.baseline)
        == 0
    )
    assert [
        probe_buttons.read_route(_video(pack, n), scene.baseline) for n in range(1, 5)
    ] == [0, 1, 1, 1]

    # Reconstruct measured poses from the trace, including the 16 mm skid.
    # v0 never commanded a retraction, so stop following it at that transition.
    policy = probe_buttons.ProbeButtonsPolicy()
    q = Q_INIT
    for line in (pack / "trace.jsonl").read_text().splitlines():
        tr = json.loads(line)
        q = solve_ik(q, tr["tcp"])
        policy(
            dict(
                state=np.r_[q, 0.0],
                prompt=prompt,
                main_rgb=main,
                env_id=0,
                episode_id=1,
                request_id=tr["call"],
                state_sim_time_s=tr["t"],
                image_sim_time_s=tr["t"],
            )
        )
        if policy.phase == "RETRACT_0":
            assert 6.2 < tr["t"] < 8.0
            break
    else:
        pytest.fail("No retraction on the measured button stop")


@pytest.mark.parametrize(
    "seed,station,centers,video_count",
    [
        (
            0,
            -0.272,
            [(0.754, -0.033), (0.638, -0.131), (0.304, -0.148), (0.300, 0.059)],
            2,
        ),
        (
            1,
            0.177,
            [(0.740, 0.137), (0.649, 0.388), (0.305, 0.211), (0.314, -0.023)],
            3,
        ),
    ],
)
def test_dev_leak_objects(seed, station, centers, video_count):
    # Approximate hand-labelled centers on the public planes, in base metres.
    pack = _dev_pack("D-LEAK-02", seed)
    main = _keyframe(pack, "*FIND_VALVE_main.png")
    for rgb in [main, *(_video(pack, i + 1) for i in range(video_count))]:
        scene = stop_leak.detect_scene(rgb)
        assert scene.faucet_y == pytest.approx(station, abs=0.005)
        assert stop_leak.blade_visible(rgb, scene.faucet_y)
        tip = project(
            stop_leak.LEVER_X, scene.faucet_y - 0.08, stop_leak.HINGE_Z + 0.08
        )
        assert tip == pytest.approx(((177, 205), (358, 205))[seed], abs=4)
        assert stop_leak.stream_visible(rgb, scene.faucet_y) == (rgb is not main)
        xy = np.array([scene.brown, scene.pale, scene.ivory, scene.blue])
        assert np.all(np.linalg.norm(xy - centers, axis=1) < 0.010), scene


@pytest.mark.parametrize(
    "seed,positions,leader",
    [
        (0, [(0.319, -0.002), (0.306, -0.134), (0.289, 0.155)], -0.211),
        (1, [(0.317, -0.123), (0.300, -0.004), (0.301, 0.135)], -0.226),
    ],
)
def test_dev_rod_sizes_and_first_lid(seed, positions, leader):
    pack = _dev_pack("W-U17", seed)
    main = _keyframe(pack, "*000001*main.png")
    assert match_rod.detect_carriers(main)[-1] == pytest.approx(leader, abs=0.01)
    # Measure every clear view independently. In two video frames the arm
    # or carried lid obscures a rod, so exercise the policy's cache there.
    clear = [_rgb(p) for p in sorted((pack / "frames").glob("*main.png"))]
    clear.extend(_video(pack, i) for i in range(1, 13) if seed == 1 or i not in (4, 7))
    for rgb in clear:
        rods = match_rod.detect_rods(rgb)
        for name, nominal, xy in zip(
            ("short", "medium", "long"), (0.065, 0.11, 0.16), positions
        ):
            rod = rods[name]
            assert rod.length == pytest.approx(nominal, abs=0.015)
            assert (rod.x, rod.y) == pytest.approx(xy, abs=0.015)
            assert abs(rod.yaw) < 0.45
    if seed == 0:
        policy = match_rod.MatchRodPolicy()
        obs = dict(env_id=0, episode_id=1, prompt="W-U17", state=np.r_[Q_INIT, 0.05])
        for i, image in enumerate([main, _video(pack, 4), _video(pack, 7)]):
            policy(dict(obs, request_id=i, main_rgb=image, state_sim_time_s=i * 0.25))
            assert policy.rods == match_rod.detect_rods(main)


def test_dev_open_channels_and_decoys():
    pack = _dev_pack("W-U17", 0)
    traces = (pack / "trace.jsonl").read_text().splitlines()
    # The wrist sees an open channel on the first and third carriers. The
    # second carrier is empty and the fourth has a solid insert.
    for call, x, y0, expected in [
        (158, 0.691, -0.212, "short"),
        (335, 0.687, -0.427, None),
        (571, 0.687, -0.650, "medium"),
        (747, 0.699, -0.870, None),
    ]:
        image = _keyframe(pack, f"*_{call:06}_*main.png")
        t = json.loads(traces[call - 1])["t"]
        assert match_rod.measure_slot(image, y0 + 0.009 * t, x) == expected
    # Approximately eight seconds between saved video samples. Revisit the
    # same openings at multiple positions across the camera field of view.
    for i in range(2, 13):
        rgb = _video(pack, i)
        dy = (i - 0.5) * 8 * 0.009
        assert match_rod.measure_slot(rgb, -0.212 + dy, 0.691) == "short"
        if i >= 5:
            assert match_rod.measure_slot(rgb, -0.427 + dy, 0.687) is None
        if i >= 7:
            assert match_rod.measure_slot(rgb, -0.650 + dy, 0.687) == "medium"
        if i >= 10:
            assert match_rod.measure_slot(rgb, -0.870 + dy, 0.699) is None


@pytest.mark.parametrize(
    "name,length", [("short", 0.065), ("medium", 0.11), ("long", 0.16)]
)
def test_slot_with_only_recessed_end_wall_visible(name, length):
    # The long channel is still covered in the last real Dev frame.
    rgb = np.full((480, 640, 3), 190, dtype=np.uint8)
    start = 0.69 - (length + 0.010) / 2
    for y in (-0.23, 0.02, 0.25):
        points = np.int32(
            [
                project(x, y + dy, 0.032)
                for x, dy in [
                    (start, -0.019),
                    (start, 0.019),
                    (start + 0.022, 0.019),
                    (start + 0.022, -0.019),
                ]
            ]
        )
        cv2.fillConvexPoly(rgb, points, (75, 55, 20))
        assert match_rod.measure_slot(rgb, y) == name


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("task", WAVE1)
def test_dev_delayed_feedback(task, seed):
    """Exercise the v1 motion queue at the observed ~100 ms request cadence.

    The preceding command's 45% response reproduces the v0 press time to
    roughly 0.1 s. Only the starting image and +Y deflection are recorded.
    Subsequent scenes are counterfactual. This is a timing and reach test.
    """
    pack = _dev_pack(task, seed)
    main = _keyframe(pack, "*000001*main.png")
    prompt = json.loads((pack / "out_result.json").read_text())["instruction"]
    obs = dict(env_id=0, episode_id=1, prompt=prompt, main_rgb=main)
    if task == "D-LEAK-02":
        closed = main.copy()
        u = round(project(0.41, stop_leak.detect_faucet_y(main) - 0.08, 0.288)[0])
        closed[193:238, u - 12 : u + 27] = 160
    if task == "W-U17":
        first_y = match_rod.detect_carriers(main)[-1]
        opened = 0
    router = SkillRouter()
    state = np.r_[Q_INIT, 0.04]
    previous = state
    phases = []
    elapsed = []
    terminal = {"W-U12": "WAIT_BALL", "D-LEAK-02": "HOLD", "W-U17": "DONE"}[task]
    for i in range(1400):
        now = i / 10
        seen = max(0, now - 0.05)
        if task == "W-U17" and i:
            obs["main_rgb"] = _belt_frame(
                seen, opened, first_y, (0.065, 0, 0.11, 0.19, 0.16)
            )
        reply = router(
            dict(
                obs,
                request_id=i,
                state=state,
                state_sim_time_s=now,
                image_sim_time_s=seen,
            )
        )
        elapsed.append(reply["model_inference_s"])
        tr = router.last_trace
        phase = tr["phase"]
        command = np.asarray(reply["actions"][0])
        assert np.all((Q_LO_SAFE <= command[:7]) & (command[:7] <= Q_HI_SAFE))
        assert np.max(abs(command[:7] - state[:7])) <= 0.180001
        state = state + 0.45 * (previous - state)
        previous = command
        if not phases or phases[-1][0] != phase:
            phases.append((phase, now))
            if phase == "RETRACT_0":
                obs["main_rgb"] = _video(pack, 2)
            if phase == "RETRACT_1":
                obs["main_rgb"] = _video(pack, 2)[:, ::-1]
            if phase == "VALVE_RETRACT":
                obs["main_rgb"] = closed
            if phase == "PARK_HOVER":
                opened += 1
            if phase == "SLOT_RELEASE":
                j = {"short": 0, "medium": 2, "long": 4}[tr["slot"]]
                y = first_y - 0.22 * j + 0.009 * now
                np.testing.assert_allclose(tr["tcp"], [0.69, y, 0.045], atol=0.009)
        if phase == terminal and (
            task != "W-U12" or np.max(abs(state[:7] - Q_INIT)) < 0.035
        ):
            break
    else:
        pytest.fail(f"Did not finish {task}: {phases}, {tr}")

    print(
        f"{task} Dev {seed}, mean {np.mean(elapsed) * 1000:.3f} ms, reached {terminal} by {now:.1f} s"
    )
    assert np.mean(elapsed) < 0.015
    names = [name for name, t in phases]
    if task == "W-U12":
        assert ("PRESS_1" in names) == bool(seed)
        assert tr["route"] == tr["target_side"]
        assert now < 24
    elif task == "D-LEAK-02":
        assert dict(phases)["VALVE_RETRACT"] < 5.5
        assert names.count("VALVE_SWEEP") == 1
        assert "BROWN_RELEASE" in names and "PALE_RELEASE" in names
        assert now < 70
    else:
        assert names.count("SLOT_RELEASE") == 3
        assert names.count("PARK_RELEASE") == 5
        assert now < 90


def test_press_stall_is_local_and_requires_continuous_contact():
    from franka_rsi.rsi.v13_ruabench_multitask.motion import _Move

    move = _Move(
        "PRESS",
        np.zeros(3),
        0,
        0,
        0.45,
        contact_z=0.024,
        stall_z=0.010,
        contact_xy=0.020,
    )
    assert not move.at_stop(np.array([0, 0, -0.050]), 0)
    assert not move.at_stop(np.array([0, 0, -0.050]), 2)
    # Reset the timer on downward motion or a lateral excursion.
    assert not move.at_stop(np.array([0, 0, -0.032]), 2.1)
    assert not move.at_stop(np.array([0, 0, -0.029]), 2.5)
    assert not move.at_stop(np.array([0.024, 0, -0.029]), 2.9)
    assert not move.at_stop(np.array([0, 0, -0.029]), 3.0)
    assert not move.at_stop(np.array([0, 0, -0.029]), 3.3)
    assert move.at_stop(np.array([0, 0, -0.029]), 3.35)
    assert move.at_stop(np.array([0.014, 0.007, -0.019]), 3.4)


def test_dev_partial_closure_retries_only_after_flow_tail():
    pack = _dev_pack("D-LEAK-02", 1)
    main = _keyframe(pack, "*FIND_VALVE_main.png")
    # Remove the open blade from the image but preserve the real jet.
    jet = _video(pack, 2).copy()
    jet[193:238, 347:386] = 160
    station = stop_leak.detect_faucet_y(main)
    assert not stop_leak.blade_visible(jet, station)
    assert stop_leak.stream_visible(jet, station)
    policy = stop_leak.StopLeakPolicy()
    state = np.r_[Q_INIT, 0.05]
    retracted = None
    for i in range(130):
        obs = dict(
            env_id=0,
            episode_id=1,
            request_id=i,
            prompt="D-LEAK-02",
            main_rgb=main if not i else jet,
            state=state,
            state_sim_time_s=i / 20,
        )
        state = policy(obs)["actions"][0]
        if policy.attempts == 2:
            assert retracted is not None
            assert i / 20 - retracted >= 2.45
            return
        if policy.phase == "VALVE_RETRACT" and retracted is None:
            retracted = i / 20
    pytest.fail("Persistent water jet did not trigger a second sweep")


def _v1_pack(task, seed):
    path = ROOT.parent / "wave1_v1_diag" / f"realtime_{task}_seed_{seed}"
    if not path.is_dir():
        pytest.skip(f"Missing optional Dev replay {path}")
    return path


@pytest.mark.parametrize("seed,stop", [(0, "BROWN_LIFT"), (1, "VALVE_SWEEP")])
def test_v1_leak_stop_and_loaded_delivery(seed, stop):
    pack = _v1_pack("D-LEAK-02", seed)
    main = _keyframe(pack, "*000001*main.png")
    closed = _video(pack, 3)
    station = stop_leak.detect_faucet_y(main)
    assert stop_leak.blade_visible(main, station)
    assert not stop_leak.blade_visible(closed, station)
    assert not stop_leak.stream_visible(closed, station)
    measured = [
        row
        for row in map(json.loads, (pack / "trace.jsonl").read_text().splitlines())
        if row["phase"] == stop
    ]
    # The traces contain TCP positions, not joint angles. Exercise the actual
    # position history with an adverse hand tilt on the mechanical stop.
    policy = stop_leak.StopLeakPolicy()
    state = previous = np.r_[Q_INIT, 0.04]
    phases = []
    elapsed = []
    sample = 0
    for i in range(650):
        now = i / 10
        if i and policy._moves and policy._moves[0].name == stop:
            xyz = measured[sample]["tcp"]
            tilt = 0.12 if seed and xyz[2] < 0.19 else 0.0
            q = solve_ik(state[:7], xyz, target_z=(tilt, 0, -1))
            state = previous = np.r_[q, 0.0 if seed else 0.06]
            sample += 1
            assert sample < 26
        result = policy(
            dict(
                env_id=0,
                episode_id=1,
                request_id=i,
                prompt="D-LEAK-02",
                main_rgb=closed if "VALVE_RETRACT" in phases else main,
                state=state,
                state_sim_time_s=now,
                image_sim_time_s=now - 0.05,
            )
        )
        phase = policy.phase
        elapsed.append(result["model_inference_s"])
        assert policy.last_trace["measured_width"] == state[7]
        if not phases or phase != phases[-1]:
            phases.append(phase)
        if phase == "HOLD":
            break
        state = state + 0.45 * (previous - state)
        previous = np.asarray(result["actions"][0])
    assert 10 <= sample < 26
    assert "last_timeout" not in policy.info
    assert phases.count("VALVE_SWEEP") == 1 and phases[-1] == "HOLD"
    for parcel in ("BROWN", "PALE"):
        assert phases.index(parcel + "_LIFT") < phases.index(parcel + "_RELEASE")
    assert now < 55
    print(
        f"D-LEAK-02 stop {seed}, HOLD {now:.2f}, mean {np.mean(elapsed) * 1000:.3f} ms"
    )
    assert np.mean(elapsed) < 0.015


@pytest.mark.parametrize(
    "seed,call,xy,size,groove_x",
    [
        (0, 176, (0.691, -0.051), "short", 0.689),
        (0, 559, (0.687, -0.135), "medium", 0.687),
        (0, 1015, (0.689, -0.147), "long", 0.688),
        (1, 121, (0.683, -0.116), "medium", 0.692),
        (1, 398, (0.687, -0.085), "long", 0.696),
        (1, 589, (0.689, -0.133), "short", 0.698),
    ],
)
def test_v1_open_groove_replaces_lid_pose(seed, call, xy, size, groove_x):
    # Manually measured far ends of the exposed channels on the insert plane.
    pack = _v1_pack("W-U17", seed)
    rgb = _keyframe(pack, f"*_{call:06}_*main.png")
    name, x, y = match_rod._slot(rgb, xy[1], xy[0])
    assert name == size
    assert x == pytest.approx(groove_x, abs=0.003)
    assert abs(y - xy[1]) < 0.009


def _servo_at(policy, xyz, now):
    q = solve_ik(Q_INIT, xyz)
    policy.now = now
    policy.tcp, hand, _ = fk(q)
    return policy._servo(q, hand, 0.1)[1]


def test_valve_deadline_retracts_even_outside_contact_band():
    policy = stop_leak.StopLeakPolicy()
    policy(_obs("D-LEAK-02"))
    while policy._moves[0].name != "VALVE_SWEEP":
        policy._moves.popleft()
    target = policy._moves[0].xyz
    for t in (0, 1.0, 2.0):
        _servo_at(policy, target + [0.03, 0, 0.08], t)
        assert policy._moves[0].name == "VALVE_SWEEP"
    _servo_at(policy, target + [0.03, 0, 0.08], 2.3)
    assert policy.info["last_timeout"] == "VALVE_SWEEP"
    assert [m.name for m in policy._moves] == ["VALVE_RETRACT", "VALVE_VERIFY"]


def test_stale_valve_images_have_a_bounded_retry():
    policy = stop_leak.StopLeakPolicy()
    obs = _obs("D-LEAK-02")
    for i in range(300):
        obs.update(first=i == 0, state_sim_time_s=i / 10, request_id=i)
        obs["state"] = policy(obs)["actions"][0]
        if policy.phase.endswith("_ALIGN") and not policy.phase.startswith("VALVE"):
            assert policy.attempts == 2 and not policy.info["fresh"]
            return
    pytest.fail("Frozen camera prevented progress after two sweeps")


@pytest.mark.parametrize("name,z", [("BROWN", -0.022), ("PALE", -0.030)])
def test_loaded_recovery_and_pad_contact(name, z):
    policy = stop_leak.StopLeakPolicy()
    policy(_obs("D-LEAK-02"))
    policy._moves.clear()
    policy._deliver(name, (0.68, -0.10), (0.30, -0.15), z)
    moves = list(policy._moves)
    lift, lower, release = moves[5], moves[9], moves[10]
    assert moves[4].xyz[2] == z and moves[4].grip == 0
    assert release.xyz[2] == pytest.approx(z + 0.014)
    assert release.grip == 0.08 and release.dwell >= 0.35
    while policy._moves[0] is not lift:
        policy._moves.popleft()
    # A low, obstructed lift must not start dragging the parcel.
    for t in (0, 3.1):
        assert _servo_at(policy, (*lift.xyz[:2], 0.01), t) == 0
    recovery = policy._moves[0]
    assert recovery.name == "RECOVER" and recovery.grip == 0
    _servo_at(policy, recovery.xyz, 4.0)
    assert policy._moves[0] is lift
    # Sufficient height, but outside the usual 12 mm free-space tolerance.
    for t in (4.1, 7.2):
        _servo_at(policy, (*lift.xyz[:2], 0.081), t)
    assert policy._moves[0].name == name + "_TRANSIT"
    while policy._moves[0] is not lower:
        policy._moves.popleft()
    for t in (8.0, 11.1):
        assert _servo_at(policy, lower.xyz + [0.04, 0, 0.009], t) == 0
    assert policy._moves[0].name == "RECOVER" and not policy.delivered
    _servo_at(policy, policy._moves[0].xyz, 12.0)
    for t in (12.1, 12.5):
        _servo_at(policy, lower.xyz + [0.002, 0, 0.008], t)
    assert policy._moves[0] is release


def test_v1_belt_decoys_and_upstream_lid():
    pack = _v1_pack("W-U17", 0)
    wait = _keyframe(pack, "*WAIT_main.png")
    assert match_rod.measure_slot(wait, -0.428 + 0.009 * 33.85, 0.687) is None
    assert match_rod.measure_slot(_video(pack, 9), -0.881 + 0.009 * 85, 0.699) is None
    # The third carrier was visible throughout the first v1 wait.
    policy = match_rod.MatchRodPolicy()
    obs = _obs("W-U17")
    policy(obs)
    policy._moves.clear()
    policy.inspected.append(match_rod.Carrier(0.687, -0.428))
    policy.phase = "INSPECT"
    policy.inspect_after = 33.25
    policy(
        dict(
            obs,
            main_rgb=wait,
            first=False,
            request_id=1,
            image_sim_time_s=33.85,
            state_sim_time_s=33.95,
        )
    )
    assert policy.phase == "LID_HOVER"
    assert policy.target[1] == pytest.approx(-0.34, abs=0.007)


def _wu17_v2(seed):
    pack = ROOT.parent / "wave1_v2_wu17_diag" / f"realtime_W-U17_seed_{seed}"
    if not pack.is_dir():
        pytest.skip(f"Missing optional Dev replay {pack}")
    return pack


@pytest.mark.parametrize("y,yaw", [(-0.40, -0.055), (0.15, 0.055), (0.15, 0.0)])
def test_rotated_rim_recovers_center_from_off_axis_end_wall(y, yaw):
    # Render the rim and the vertical end wall at subpixel resolution.
    rgb = np.full((480 * 4, 640 * 4, 3), 75, np.uint8)
    c, s = np.cos(yaw), np.sin(yaw)

    def draw(points, color):
        uv = [project(0.69 + c * i - s * j, y + s * i + c * j, z) for i, j, z in points]
        cv2.fillConvexPoly(
            rgb, np.rint(np.asarray(uv) * 4 - 0.5).astype(np.int32), color
        )

    draw(
        [
            (i * 0.105, j * 0.082, 0.050)
            for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1))
        ],
        (205, 205, 205),
    )
    draw(
        [
            (-0.085, j, z)
            for j, z in (
                (-0.019, 0.032),
                (0.019, 0.032),
                (0.019, 0.018),
                (-0.019, 0.018),
            )
        ],
        (80, 51, 25),
    )
    frame = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    name, cx, cy, angle = match_rod._slot_pose(frame, y, 0.69)
    assert name == "long"
    assert (cx, cy) == pytest.approx((0.69, y), abs=0.002)
    assert angle == pytest.approx(yaw, abs=0.006)


@pytest.mark.parametrize(
    "seed,frame,lid,size,center_y,yaw",
    [
        (0, 2, (0.691, -0.212), "short", -0.080, 0.006),
        (0, 5, (0.689, -0.6477), "medium", -0.247, 0.030),
        (0, 8, (0.692, -1.090), "long", -0.420, 0.041),
        (1, 2, (0.683, -0.22645), "medium", -0.093, 0.010),
        (1, 4, (0.687, -0.44805), "long", -0.134, 0.020),
        (1, 6, (0.691, -0.6694), "short", -0.175, 0.031),
    ],
)
def test_v2_insertion_follows_both_ends_of_open_groove(
    seed, frame, lid, size, center_y, yaw
):
    # Centers and slopes measured along the exposed rims, before contact.
    rgb = _video(_wu17_v2(seed), frame)
    policy = match_rod.MatchRodPolicy()
    policy(_obs("W-U17"))
    policy._moves.clear()
    policy.inspected.append(match_rod.Carrier(*lid))
    policy.inspecting = True
    policy.image_t = frame * 10 - 5
    policy.inspect_after = policy.image_t - 0.1
    policy.now = policy.image_t + 0.15
    policy.calls = 1 + int(policy.now * 10)
    policy.plan({"main_rgb": rgb}, policy.now)
    assert policy.info["slot"] == size
    assert policy._moves[0].yaw == policy.rods[size].yaw
    policy._refine_groove(rgb)
    moves = [move for move in policy._moves if move.name.startswith("SLOT_")]
    assert [move.name for move in moves] == [
        "SLOT_HOVER",
        "SLOT_ALIGN",
        "SLOT_LOWER",
        "SLOT_RELEASE",
        "SLOT_LIFT",
    ]
    for move in moves:
        assert move.yaw == pytest.approx(yaw, abs=0.012)
        assert move.vy == match_rod.BELT_VY
        for end in (-0.5, 0.5):
            x = end * match_rod.SIZES[size]
            # Include image age and the 10 Hz tracking lead exactly once.
            expected = center_y + (0.15 + 0.32) * move.vy + x * np.sin(yaw)
            assert move.xyz[1] + x * np.sin(move.yaw) == pytest.approx(
                expected, abs=0.002
            )


def _at_slot_lower(size, carrier):
    policy = match_rod.MatchRodPolicy()
    policy(_obs("W-U17"))
    policy._moves.clear()
    policy._insert(policy.rods[size], carrier, 0)
    while policy._moves[0].name != "SLOT_LOWER":
        policy._moves.popleft()
    return policy, policy._moves[0]


@pytest.mark.parametrize("seed,stuck", [(0, "long"), (1, "short")])
@pytest.mark.parametrize("size", match_rod.SIZES)
def test_v2_seating_releases_only_the_four_level_rods(seed, stuck, size):
    # Use the last uninterrupted descent for each rod. Seed 0's long rod
    # was already lifted once when the second high stop fooled v2.
    descent = []
    lines = (_wu17_v2(seed) / "trace.jsonl").read_text().splitlines()
    for d in map(json.loads, lines):
        if d.get("slot") == size and d["phase"] == "SLOT_LOWER":
            if descent and d["call"] != descent[-1]["call"] + 1:
                descent.clear()
            if d["tcp"][2] <= 0.066:
                descent.append(d)
    first, last = descent[0], descent[-1]
    policy, lower = _at_slot_lower(size, match_rod.Carrier(*first["target"][:2]))
    initial = lower.xyz.copy()
    # Keep the last measured error through the remaining dwell or timeout.
    for d in descent + [dict(last, t=last["t"] + dt) for dt in (0.15, 1.4)]:
        t = d["t"] - first["t"]
        tcp = initial + [0, 0.009 * t, 0] + np.subtract(d["tcp"], d["target"])
        assert _servo_at(policy, tcp, t) == 0
        if policy._moves[0] is not lower:
            break
    if size != stuck:
        assert policy._moves[0].name == "SLOT_RELEASE"
        assert policy.info["reseats"] == 0
        return
    assert policy._moves[0].name == "SLOT_RESEAT"
    assert 0.001 <= np.linalg.norm(lower.xyz[:2] - initial[:2]) <= 0.004
    assert lower.created == 0
    assert _servo_at(policy, (*policy.target[:2], 0.076), t + 0.1) == 0
    for dt in (0.2, 0.55):
        assert _servo_at(policy, lower.xyz + [0, 0.009 * (t + dt), 0], t + dt) == 0
    assert policy._moves[0].name == "SLOT_RELEASE"
    assert policy._moves[0].xyz == pytest.approx(lower.xyz)


def test_slot_seating_requires_continuous_depth_through_dwell():
    policy, lower = _at_slot_lower("medium", match_rod.Carrier(0.69, -0.12))
    for t, rise in ((0, 0), (0.15, 0.006), (0.3, 0.006), (0.4, 0), (0.7, 0)):
        assert policy._moves[0] is lower
        assert _servo_at(policy, lower.xyz + [0, 0.009 * t, rise], t) == 0
    assert policy._moves[0].name == "SLOT_RELEASE"


def test_persistent_lip_contact_brackets_refined_center_then_unloads():
    policy, lower = _at_slot_lower("long", match_rod.Carrier(0.694, -0.12, 0.035))
    center = lower.xyz.copy()
    for start, shift in ((0, -0.0025), (2, 0.0025), (4, 0)):
        for t in (start, start + 1.4):
            tcp = lower.xyz + [0.001, 0.009 * t, 0.010]
            assert _servo_at(policy, tcp, t) == 0
        recovery = policy._moves[0]
        assert recovery.name == ("SLOT_RESEAT" if shift else "SLOT_UNLOAD")
        assert recovery.yaw == pytest.approx(0.035)
        assert recovery.xyz[1] == pytest.approx(center[1] + 0.009 * t)
        assert policy._moves[1].xyz[0] == pytest.approx(center[0] + shift)
        assert _servo_at(policy, recovery.xyz + [0, 0.0009, 0], t + 0.1) == 0
    assert _servo_at(policy, recovery.xyz + [0, 0.0027, 0], t + 0.3) == 0
    release = policy._moves[0]
    assert release.name == "SLOT_RELEASE"
    assert release.xyz[:2] == pytest.approx(center[:2])
    assert release.vy == 0.009 and release.created == 0


def test_slot_lip_recovery_follows_belt_without_opening():
    policy = match_rod.MatchRodPolicy()
    policy(_obs("W-U17"))
    policy._moves.clear()
    policy._insert(policy.rods["long"], match_rod.Carrier(0.69, -0.12), 0.0)
    while policy._moves[0].name != "SLOT_LOWER":
        policy._moves.popleft()
    lower = policy._moves[0]
    for t in (0, 1, 3.1):
        assert _servo_at(policy, lower.xyz + [0, 0.009 * t, 0.016], t) == 0.0
    assert policy._moves[0].name == "SLOT_RESEAT"
    assert _servo_at(policy, (0.69, -0.12 + 0.009 * 3.5, 0.076), 3.5) == 0.0
    assert policy._moves[0] is lower
    for t in (3.6, 3.9):
        assert _servo_at(policy, lower.xyz + [0, 0.009 * t, 0.0], t) == 0.0
        assert policy.target[1] == pytest.approx(-0.12 + 0.009 * t)
    assert policy._moves[0].name == "SLOT_RELEASE"


def test_groove_refinement_preserves_belt_clock_and_rejects_decoy():
    pack = _v1_pack("W-U17", 1)
    policy = match_rod.MatchRodPolicy()
    policy(_obs("W-U17"))
    policy._moves.clear()
    policy.groove = match_rod.Carrier(0.690, -0.445)
    policy.info["slot"] = "long"
    policy._insert(policy.rods["long"], policy.groove, 0)
    policy.image_t = 40.35
    policy._refine_groove(_keyframe(pack, "*000398*main.png"))
    corrected = policy.groove
    assert 0.690 < corrected.x < 0.696 and -0.450 < corrected.y0 < -0.445
    for move in policy._moves:
        if move.name.startswith("SLOT_"):
            assert move.xyz[:2] == pytest.approx((corrected.x, corrected.y0))
            assert move.created == 0 and move.vy == 0.009
    policy._refine_groove(np.full((480, 640, 3), 185, dtype=np.uint8))
    assert policy.groove == corrected


@pytest.mark.parametrize(
    "seed,order,xs",
    [
        (
            0,
            ("short", None, "medium", None, "long"),
            (0.689, 0.687, 0.687, 0.699, 0.688),
        ),
        (1, ("medium", "long", "short"), (0.692, 0.696, 0.698)),
    ],
)
def test_v1_rod_order_tracking_and_budget(seed, order, xs):
    """Real image, request times and order. Simulate subsequent belt views and joint lag."""
    pack = _v1_pack("W-U17", seed)
    main = _keyframe(pack, "*000001*main.png")
    first = match_rod.detect_carriers(main)[-1]
    policy = match_rod.MatchRodPolicy()
    state = previous = np.r_[Q_INIT, 0.04]
    phases, releases, elapsed = [], [], []
    opened = 0
    for i, line in enumerate((pack / "trace.jsonl").read_text().splitlines()):
        now = json.loads(line)["t"]
        seen = max(0, now - 0.05)
        frame = _belt_frame(seen, opened, first, (0, 0, 0, 0.19, 0)) if i else main
        for j, size in enumerate(order[:opened]):
            if size is None:
                continue
            # Project the vertical amber end wall at the exposed insert,
            # with the lid and channel deliberately offset in X.
            y = first - j * 0.22 + 0.009 * seen
            edge = xs[j] - match_rod.SIZES[size] / 2 - 0.005
            corners = [
                project(edge, y + dy, z)
                for z, dy in (
                    (0.032, -0.019),
                    (0.032, 0.019),
                    (0.018, 0.019),
                    (0.018, -0.019),
                )
            ]
            cv2.fillConvexPoly(frame, np.int32(corners), (75, 50, 18))
        result = policy(
            dict(
                env_id=0,
                episode_id=1,
                prompt="W-U17",
                request_id=i,
                state_sim_time_s=now,
                image_sim_time_s=seen,
                main_rgb=frame,
                state=state,
            )
        )
        elapsed.append(result["model_inference_s"])
        tr = policy.last_trace
        assert "last_timeout" not in tr
        if not phases or phases[-1] != policy.phase:
            phases.append(policy.phase)
            if policy.phase == "PARK_HOVER":
                opened += 1
            if policy.phase == "ROD_GRASP":
                assert policy.target[2] == -0.030
            if policy.phase == "SLOT_RELEASE":
                releases.append(tr["slot"])
                released_at = now
            if policy.phase == "DONE":
                break
        if policy.phase == "SLOT_RELEASE":
            y = first - (opened - 1) * 0.22 + 0.009 * now
            assert tr["grip"] == 0.05
            assert abs(policy.tcp[0] - xs[opened - 1]) < 0.005
            assert abs(policy.tcp[1] - y) < 0.002
            assert abs(policy.tcp[2] - 0.042) < 0.002
            assert policy.target[1] - y > 0.0015
        state = state + 0.45 * (previous - state)
        previous = np.asarray(result["actions"][0])
    assert releases == [size for size in order if size]
    assert opened == len(order) and "WAIT" not in phases
    assert ("STAGE" in phases) == (seed == 0)
    assert phases[-1] == "DONE" and released_at + 0.5 < now < 90
    print(
        f"W-U17 v1 cadence {seed}, release {released_at:.2f}, DONE {now:.2f}, mean {np.mean(elapsed) * 1000:.3f} ms"
    )
    assert np.mean(elapsed) < 0.015


def test_mug_rim_peg_and_decoys():
    rgb = _frame("W-U07")
    mug = hang_mug.detect_mug(rgb)
    assert (mug.x, mug.y) == pytest.approx((0.354, 0.292), abs=0.009)
    assert 0.030 < mug.radius < mug.handle_offset < 0.060
    assert 0.06 < mug.height < 0.08
    rack = hang_mug.detect_rack(rgb)
    assert (rack.x, rack.y) == pytest.approx((0.74, -0.294), abs=0.01)
    assert project(*rack.tip) == pytest.approx((208, 281), abs=2)
    assert np.linalg.norm(rack.axis) == pytest.approx(1)
    assert rack.axis[1] > 0.9 and rack.axis[2] > 0.15
    moved = hang_mug.detect_rack(np.roll(rgb, 50, axis=1))
    assert moved.tip[1] - rack.tip[1] == pytest.approx(0.1, abs=0.005)
    decoys = rgb.copy()
    decoys[292:330, 408:447] = 204  # leave both small cups and the can
    assert hang_mug.detect_mug(decoys) is None
    decoys[332:405] = 77
    assert hang_mug.detect_rack(decoys) is None


def test_track_cargo_excludes_train_and_separates_compact_risks():
    rgb = _frame("TRACK-PACK-01")
    scene = track_pack.detect_scene(rgb)
    assert scene.carton == pytest.approx((0.265, 0.36), abs=0.016)
    assert scene.tray == pytest.approx((0.77, -0.4), abs=0.006)
    tall = [o for o in scene.obstacles if o.height >= 0.028]
    assert [o.slot for o in tall] == [0, 3, 7]
    np.testing.assert_allclose(
        [o.xy for o in tall],
        [(0.216, -0.327), (-0.054, -0.362), (0.166, -0.679)],
        atol=0.011,
    )
    remaining = rgb.copy()
    remaining[270:299, 199:219] = 84
    remaining[236:264, 198:219] = 84
    remaining[255:292, 86:100] = 84
    assert track_pack.detect_train(remaining) == pytest.approx((0.30, -0.49), abs=0.018)
    assert [o.slot for o in track_pack.detect_obstacles(remaining)] == [1, 2, 6]
    remaining[274:283, 219:235] = 84
    remaining[265:270, 222:230] = 84
    remaining[261:274, 98:114] = 84
    assert not track_pack.detect_obstacles(remaining)


@pytest.mark.parametrize("color", [(220, 220, 220), (26, 87, 160)])
def test_tray_after_both_rims_enter_view(color):
    rgb = _frame("TRACK-PACK-01").copy()
    for y in (-0.18, 0.0, 0.23):
        col = round(project(0.77, y, 0.035)[0])
        rgb[340:440] = 60
        rgb[340:440, col - 114 : col + 114] = color
        assert track_pack.detect_tray(rgb) == pytest.approx((0.77, y), abs=0.006)


def test_bank_scene_and_cleared_corridor():
    rgb = _frame("BALL-REFLECT-01")
    scene = bank_ball.detect_scene(rgb)
    assert scene.ramp == pytest.approx((0.41, -0.1), abs=0.01)
    assert scene.basket == pytest.approx((0.76, -0.19), abs=0.01)
    assert scene.clutter == pytest.approx((0.41, -0.19), abs=0.012)
    assert scene.board.xy == pytest.approx((0.555, 0.385), abs=0.015)
    assert scene.board.yaw == pytest.approx(-0.49, abs=0.06)
    assert 0.20 < scene.board.width < 0.25
    cleared = rgb.copy()
    cleared[300:340, 230:265] = 235
    assert bank_ball.detect_clutter(cleared, scene.rebound) is None
    cleared[292:369, 430:530] = 235
    assert bank_ball.detect_scene(cleared).board is None


@pytest.mark.parametrize("basket", [(0.76, -0.19), (0.80, -0.33), (0.55, 0.0)])
def test_specular_bank_normal(basket):
    bounce = (0.41, -0.19)
    normal, yaw = bank_ball.reflection((0.41, -0.1), bounce, basket)
    np.testing.assert_allclose([np.cos(yaw), np.sin(yaw)], normal)
    incident = np.array([0.0, -1.0])
    expected = np.subtract(basket, bounce)
    reflected = incident - 2 * (incident @ normal) * np.array(normal)
    np.testing.assert_allclose(
        reflected, expected / np.linalg.norm(expected), atol=1e-9
    )
    with pytest.raises(ValueError):
        bank_ball.reflection(bounce, bounce, basket)


@pytest.mark.parametrize("task", WAVE2)
def test_wave2_stalled_arm_exits_before_descent(task):
    router = SkillRouter()
    obs = _obs(task)
    for i in range(121):
        obs.update(first=i == 0, request_id=i, state_sim_time_s=i / 10)
        router(obs)
        tr = router.last_trace
        assert tr["target"] is None or tr["target"][2] > 0.1
        if "last_timeout" in tr and tr["phase"] in {"STOPPED", "DONE", "WAIT_BALL"}:
            return
    pytest.fail(f"Still commanding a stalled arm: {tr}")


def _wave2_replay(
    task,
    delayed,
    *,
    frame=None,
    frozen_camera=False,
    after_sweep=None,
    camera_frames=(),
):
    """Replay the captured scene with joint feedback, without simulating contact.

    With delayed feedback, the previous request takes effect at 45% gain
    at 10 Hz. Retaining the initial RGB also exercises bounded retries.
    """
    obs = _obs(task)
    if frame is not None:
        obs["main_rgb"] = frame
    router = SkillRouter()
    dt = 0.1 if delayed else 0.05
    previous = obs["state"]
    terminal = "WAIT_BALL" if task == "BALL-REFLECT-01" else "DONE"
    samples, phases, elapsed = [], [], []
    cpu = 0.0
    for i in range(int(160 / dt)):
        now = i * dt
        obs.update(
            first=i == 0,
            request_id=i,
            state_sim_time_s=now,
            image_sim_time_s=0.0 if frozen_camera else max(now - 0.2, 0),
        )
        if camera_frames:
            stamp, rgb = next(
                pair for pair in reversed(camera_frames) if pair[0] <= now
            )
            obs.update(image_sim_time_s=stamp, main_rgb=rgb)
        start = time.process_time()
        reply = router(obs)
        cpu += time.process_time() - start
        elapsed.append(reply["model_inference_s"])
        for key in ("env_id", "episode_id", "request_id"):
            assert reply[key] == obs[key]
        action = np.asarray(reply["actions"])
        assert action.shape == (1, 8) and np.isfinite(action).all()
        q = action[0, :7]
        assert np.all((Q_LO_SAFE <= q) & (q <= Q_HI_SAFE))
        assert np.max(abs(q - obs["state"][:7])) <= min(0.18, 2.8 * dt) + 1e-8
        assert 0 <= action[0, 7] <= 0.08
        state = obs["state"]
        obs["state"] = state + 0.45 * (previous - state) if delayed else action[0]
        previous = action[0]
        tr = router.last_trace
        assert tr["skill"] == task and "last_timeout" not in tr, tr
        samples.append(tr)
        if after_sweep is not None and tr["phase"] == "CHECK_CLEAR":
            obs["main_rgb"] = after_sweep
        if not phases or phases[-1] != tr["phase"]:
            json.dumps(tr, allow_nan=False)
            phases.append(tr["phase"])
        if tr["phase"] == terminal:
            break
    else:
        pytest.fail(f"{task} unfinished after {now:.1f} s, phases {phases}")
    print(
        f"{task} {1 / dt:g} Hz, {len(samples)} calls, {now:.2f} s, "
        f"mean CPU {1000 * cpu / len(samples):.3f} ms, "
        f"mean inference {1000 * np.mean(elapsed):.3f} ms"
    )
    assert max(cpu / len(samples), np.mean(elapsed)) < 0.015
    return phases, samples


def test_train_blocks_descent_after_approach():
    obs = _obs("TRACK-PACK-01")
    policy = track_pack.TrackPackPolicy()
    obs["state"] = policy(obs)["actions"][0]
    # Bring the locomotive alongside the yellow cup during the approach.
    frame = obs["main_rgb"].copy()
    frame[236:306, 108:180] = 84
    frame[236:306, 135:207] = obs["main_rgb"][236:306, 108:180]
    for i in range(1, 60):
        obs.update(
            first=False,
            request_id=i,
            main_rgb=frame,
            state_sim_time_s=i / 20,
            image_sim_time_s=i / 20,
        )
        obs["state"] = policy(obs)["actions"][0]
        assert policy.phase not in {"PICK_LOWER", "PICK_GRASP"}
        if policy.phase == "CLEAR_TRAIN":
            assert policy.info["blocked_slot"] == 0
            return
    pytest.fail("The moving train was not recognized from hover")


def test_fourth_obstacle_touching_carton_in_image():
    frame = _frame("TRACK-PACK-01").copy()
    # Isolate the four tall objects for this adjacent-silhouette fixture.
    frame[274:283, 219:235] = 84
    frame[261:274, 98:114] = 84
    # A fourth tall object touches the red juice carton in projection.
    cv2.rectangle(frame, (220, 254), (232, 271), (100, 35, 60), -1)
    scene = track_pack.detect_scene(frame)
    assert [o.slot for o in scene.obstacles] == [0, 2, 3, 7]
    phases, samples = _wave2_replay("TRACK-PACK-01", True, frame=frame)
    packed = [s for s in samples if s["phase"] == "PACK_RELEASE"]
    # The shorter joint-space swing now clears slot 2 before the nose
    # arrives. Deferring it until the next lap would cause a collision.
    assert list(dict.fromkeys(s["slot"] for s in packed)) == [0, 2, 3, 7]
    lifts = [s for s in samples if s["phase"] == "PICK_LIFT"]
    for item in scene.obstacles:
        lifted = next(s for s in lifts if s["slot"] == item.slot and s["tcp"][2] > 0.09)
        assert lifted["train_arc"] + 0.105 < track_pack._arc(item.xy)
    assert phases.count("PACK_RELEASE") == 4
    assert samples[-1]["tray_y"] < 0.25


def test_bank_retries_require_fresh_images():
    phases, _ = _wave2_replay("BALL-REFLECT-01", False, frozen_camera=True)
    assert phases.count("SWEEP") == phases.count("RELEASE_BOARD") == 1
    obs = _obs("BALL-REFLECT-01")
    policy = bank_ball.BankBallPolicy()
    for i in range(3):
        obs.update(first=i == 0, request_id=i, state_sim_time_s=54.8 + i / 20)
        np.testing.assert_array_equal(policy(obs)["actions"], [obs["state"]])
    assert policy.phase == "WAIT_BALL"


def test_empty_rim_grasp_retries_once():
    policy = hang_mug.HangMugPolicy()
    obs = _obs("W-U07")
    frame = obs["main_rgb"].copy()
    frame[50:200, 240:400] = 80  # arm has moved, but the mug is still visible
    depths = []
    for i in range(300):
        obs.update(
            first=i == 0,
            request_id=i,
            state_sim_time_s=i / 20,
            image_sim_time_s=max(0, i / 20 - 0.1),
        )
        if i:
            obs["main_rgb"] = frame
        obs["state"] = policy(obs)["actions"][0]
        if policy.phase == "RIM_PINCH":
            depths.append(policy.target[2])
        if policy.phase == "DONE":
            break
    assert policy.info["empty_grasp"] and "intercept" not in policy.info
    assert len(set(depths)) == 2 and depths[-1] < depths[0]


def test_delayed_rack_measurements_correct_in_flight_intercept():
    policy = hang_mug.HangMugPolicy()
    obs = _obs("W-U07")
    original = obs["main_rgb"]
    rack = hang_mug.detect_rack(original)
    for i in range(180):
        now = i / 20
        seen = max(0, now - 0.5)
        # After acquisition the carrier runs 5 mm ahead of the nominal belt.
        # The branch disappears behind the arm, leaving just the foot.
        shift = round(480 * (0.009 * seen + 0.005))
        if seen > 0:
            image = original.copy()
            image[220:330, 120:245] = 128
            image[332:405] = np.roll(original[332:405], shift, axis=1)
            obs["main_rgb"] = image
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=now, image_sim_time_s=seen
        )
        obs["state"] = policy(obs)["actions"][0]
        if policy.phase == "RIM_RELEASE":
            assert policy.correction == pytest.approx(0.005, abs=0.0015)
            assert policy._tip(now)[1] == pytest.approx(
                rack.tip[1] + 0.009 * now + 0.005, abs=0.0015
            )
            return
    pytest.fail("Did not release on the visually corrected rack")


@pytest.mark.parametrize("delayed", [False, True])
def test_thread_handle_before_opening(delayed):
    phases, samples = _wave2_replay("W-U07", delayed)
    order = [
        "RIM_PINCH",
        "MUG_LIFT",
        "PEG_ALIGN",
        "PEG_THREAD",
        "PEG_SEAT",
        "RIM_RELEASE",
        "RIM_OPEN",
        "PEG_RETREAT",
        "CLEAR_RACK",
    ]
    assert [p for p in phases if p in order] == order
    pinch = next(tr for tr in samples if tr["phase"] == "RIM_PINCH")
    x, y, radius, height = pinch["mug"]
    assert pinch["grip"] == 0
    assert pinch["tcp"][:2] == pytest.approx((x - radius, y), abs=0.006)
    threaded = [tr for tr in samples if tr["phase"] == "PEG_THREAD"][-1]
    axis = np.array(threaded["axis"])
    radial = np.array([axis[1], -axis[0], 0])
    radial /= np.linalg.norm(radial)
    lever = hang_mug.detect_mug(_frame("W-U07")).handle_offset + radius - 0.003
    loop = threaded["tcp"] + radial * lever - (0, 0, height / 2 - 0.019)
    tip = np.add(threaded["peg"], (0, 0.009 * threaded["t"], 0))
    np.testing.assert_allclose(loop, tip - 0.017 * axis, atol=0.006)
    seat = [tr for tr in samples if tr["phase"] == "PEG_SEAT"]
    assert seat[-1]["t"] - seat[0]["t"] >= 0.35
    assert seat[-1]["tcp"][2] < threaded["tcp"][2] - 0.006
    assert samples[-1]["tcp"][2] > 0.29


@pytest.mark.parametrize("delayed", [False, True])
def test_pack_fold_and_intercept_tray(delayed):
    phases, samples = _wave2_replay("TRACK-PACK-01", delayed)
    packed = [tr for tr in samples if tr["phase"] == "PACK_RELEASE"]
    assert list(dict.fromkeys(tr["slot"] for tr in packed)) == [0, 3, 6, 7]
    low = [tr for tr in samples if tr["phase"] == "LOW_RELEASE"]
    assert list(dict.fromkeys(tr["slot"] for tr in low)) == [1, 2]
    assert phases.count("PICK_GRASP") == 6
    assert phases.count("PACK_RELEASE") == 4 and phases.count("LOW_RELEASE") == 2
    for tr in packed:
        assert np.all(abs(np.subtract(tr["tcp"][:2], tr["carton"])) < [0.06, 0.10])
        assert tr["grip"] == 0.08
    folds = ["FOLD_EAST", "FOLD_WEST", "FOLD_NORTH", "FOLD_SOUTH"]
    assert [p for p in phases if p in folds] == folds
    assert phases.index("FOLD_SOUTH") < phases.index("CARTON_GRASP")
    release = [tr for tr in samples if tr["phase"] == "TRAY_RELEASE"]
    for tr in release:
        tray_y = -0.4 + 0.004 * tr["t"]
        assert tr["tcp"][:2] == pytest.approx((0.77 - 0.09752, tray_y), abs=0.007)
        assert tr["grip"] > 0.04 and tray_y < 0.25
    assert samples[-1]["t"] - release[-1]["t"] >= 2


@pytest.mark.parametrize("delayed", [False, True])
def test_board_clearance_placement_and_deadline(delayed):
    phases, samples = _wave2_replay("BALL-REFLECT-01", delayed)
    assert 1 <= phases.count("SWEEP") <= 2
    assert 1 <= phases.count("RELEASE_BOARD") <= 2
    assert (
        phases.index("SWEEP")
        < phases.index("GRASP_BOARD")
        < phases.index("PLACE_BOARD")
    )
    swept = [tr for tr in samples if tr["phase"] == "SWEEP"][-1]
    assert np.linalg.norm(np.subtract(swept["tcp"][:2], swept["rebound"])) > 0.14
    release = next(tr for tr in samples if tr["phase"] == "RELEASE_BOARD")
    _check_bank_entry(release)
    assert release["grip"] > 0.05
    np.testing.assert_allclose(release["tcp"][:2], release["board_target"], atol=0.005)
    assert samples[-1]["t"] < 55 and samples[-1]["tcp"][2] > 0.28


def _wave2_pack(task, seed, version="v0"):
    pack = ROOT.parent / f"wave2_{version}_diag" / f"realtime_{task}_seed_{seed}"
    if not pack.is_dir():
        pytest.skip(f"Missing optional Dev replay {pack}")
    return pack


def _recorded_stop(task, seed, phase):
    rows = map(
        json.loads, (_wave2_pack(task, seed) / "trace.jsonl").read_text().splitlines()
    )
    return next(r for r in rows if r["phase"] == r.get("last_timeout") == phase)


@pytest.mark.parametrize(
    "seed,xy,foot,tip",
    [
        (0, (0.354, 0.293), (0.743, -0.292), (208, 281)),
        (1, (0.261, 0.183), (0.717, -0.375), (174, 243)),
    ],
)
def test_wave2_dev_mug_to_moving_peg(seed, xy, foot, tip):
    frame = _keyframe(_wave2_pack("W-U07", seed), "*HOLD_main.png")
    mug, rack = hang_mug.detect_mug(frame), hang_mug.detect_rack(frame)
    assert (mug.x, mug.y) == pytest.approx(xy, abs=0.007)
    assert 0.031 < mug.radius < 0.040 and 0.06 < mug.height < 0.08
    assert (rack.x, rack.y) == pytest.approx(foot, abs=0.008)
    assert project(*rack.tip) == pytest.approx(tip, abs=3)
    assert rack.axis[1] > 0.88 and rack.axis[2] > 0.2
    phases, samples = _wave2_replay("W-U07", True, frame=frame)
    assert (
        phases.index("RIM_PINCH")
        < phases.index("PEG_THREAD")
        < phases.index("PEG_SEAT")
    )
    assert (
        phases.index("PEG_SEAT")
        < phases.index("RIM_RELEASE")
        < phases.index("CLEAR_RACK")
    )
    thread = [r for r in samples if r["phase"] == "PEG_THREAD"][-1]
    assert thread["grip"] == 0
    # Account for the oblique rim pinch on the near-base mug. The initial
    # TCP-to-loop vector rotates around vertical with the peg heading.
    pinch = next(r for r in samples if r["phase"] == "RIM_PINCH")
    offset = np.subtract((mug.x + mug.handle_offset, mug.y), pinch["target"][:2])
    c, s = np.asarray(rack.axis)[[1, 0]] / np.linalg.norm(rack.axis[:2])
    loop = (
        thread["tcp"]
        + np.r_[np.array([[c, s], [-s, c]]) @ offset, 0.019 - mug.height / 2]
    )
    moving_tip = np.add(rack.tip, (0, 0.009 * thread["t"], 0))
    np.testing.assert_allclose(
        loop, moving_tip - 0.017 * np.array(rack.axis), atol=0.006
    )


@pytest.mark.parametrize("jam", [False, True])
def test_wave2_loaded_peg_capture_and_reintercept(jam):
    obs = _obs("W-U07")
    obs["main_rgb"] = _keyframe(_wave2_pack("W-U07", 0), "*HOLD_main.png")
    stop = _recorded_stop("W-U07", 0, "PEG_APPROACH")
    residual = np.subtract(stop["target"], stop["tcp"])
    policy = hang_mug.HangMugPolicy()
    for i in range(400):
        now = i / 10
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=now, image_sim_time_s=now
        )
        action = np.asarray(policy(obs)["actions"][0])
        if policy.phase == "PEG_APPROACH":
            assert action[7] == 0
            if jam and not policy.info.get("hook_retries"):
                continue
            # Impose the measured steady-state servo error in the moving
            # approach frame, keeping the IK solution's commanded orientation.
            xyz, hand, _ = fk(action[:7])
            if np.linalg.norm(policy.target - xyz) < 0.01:
                action[:7] = solve_ik(
                    action[:7], policy.target - residual, hand[:, 2], hand[:, 1]
                )
        obs["state"] = action
        if policy.phase == "RIM_RELEASE":
            assert policy.info.get("hook_retries", 0) == int(jam)
            assert policy.info["peg_trim"][2] == pytest.approx(residual[2], abs=0.001)
            return
    pytest.fail(f"Failed to re-intercept after a loaded approach: {policy.last_trace}")


@pytest.mark.parametrize(
    "seed,pick,yaw,width",
    [(0, (0.555, 0.385), -0.49, 0.225), (1, (0.410, -0.407), 0.60, 0.12)],
)
def test_wave2_dev_residual_clutter_and_board(seed, pick, yaw, width):
    pack = _wave2_pack("BALL-REFLECT-01", seed)
    frame = _keyframe(pack, "*HOLD_main.png")
    residual = _keyframe(pack, "*CHECK_FRAME_main.png") if seed else _video(pack, 2)
    scene = bank_ball.detect_scene(frame)
    assert scene.board.xy == pytest.approx(pick, abs=0.012)
    assert scene.board.yaw == pytest.approx(yaw, abs=0.055)
    assert scene.board.width == pytest.approx(width, abs=0.02)
    assert scene.clutter == pytest.approx((0.41, -0.19), abs=0.012)
    car = bank_ball.detect_clutter(residual, scene.rebound)
    assert car == pytest.approx((0.335, -0.228), abs=0.012)
    phases, samples = _wave2_replay(
        "BALL-REFLECT-01", True, frame=frame, after_sweep=residual
    )
    assert phases.count("SWEEP") == 2
    assert (
        phases.index("GRASP_BOARD")
        < phases.index("LIFT_BOARD")
        < phases.index("PLACE_BOARD")
    )
    release = next(r for r in samples if r["phase"] == "RELEASE_BOARD")
    assert release["clutter"] == pytest.approx(car)
    _check_bank_entry(release)
    np.testing.assert_allclose(release["tcp"][:2], release["board_target"], atol=0.005)
    assert release["t"] < samples[-1]["t"] < 55


def test_wave2_board_uses_supported_height_and_clears_multiple_items():
    obs = _obs("BALL-REFLECT-01")
    frame = _keyframe(_wave2_pack("BALL-REFLECT-01", 0), "*HOLD_main.png").copy()
    frame[341:356, 235:253] = (30, 22, 65)  # second blocker along the exit ray
    targets = bank_ball.clutter_targets(frame, (0.41, -0.19))
    assert len(targets) == 2
    stop = _recorded_stop("BALL-REFLECT-01", 0, "LOWER_BOARD")
    policy = bank_ball.BankBallPolicy()
    obs["main_rgb"] = frame
    for i in range(600):
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=i / 20, image_sim_time_s=i / 20
        )
        action = np.asarray(policy(obs)["actions"][0])
        if policy.phase == "LOWER_BOARD":
            _, hand, _ = fk(action[:7])
            action[:7] = solve_ik(action[:7], stop["tcp"], hand[:, 2], hand[:, 1])
        obs["state"] = action
        if policy.phase == "GRASP_BOARD":
            assert policy.swept == [targets[1], targets[0]]
            assert action[7] == 0
            assert policy.target[2] == pytest.approx(stop["tcp"][2], abs=0.001)
            assert "last_timeout" not in policy.info
            return
    pytest.fail(f"Recorded board contact was not accepted: {policy.last_trace}")


@pytest.mark.parametrize("seed,hue", [(0, None), (0, 45), (1, 0), (1, 105)])
def test_wave2_board_finish_and_end_view(seed, hue):
    frame = _keyframe(_wave2_pack("BALL-REFLECT-01", seed), "*HOLD_main.png")
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    if seed:
        # Hide the broad left panel to force the end-on alternative.
        hsv[270:365, 110:201] = (0, 0, 235)
    patch = hsv[285:365, 430:]
    face = cv2.inRange(patch, (86, 82, 28), (108, 255, 255)) > 0
    if hue is None:
        patch[face, 1] = 0
    else:
        patch[face, 0] = hue
    board = bank_ball.detect_scene(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)).board
    expected = (0.543, 0.326) if seed else (0.555, 0.385)
    assert board.xy == pytest.approx(expected, abs=0.012)
    assert board.yaw == pytest.approx(-1.67 if seed else -0.49, abs=0.06)


@pytest.mark.parametrize("seed,slots", [(0, [0, 1, 2, 3, 6, 7]), (1, [4, 6, 7])])
def test_wave2_dev_clear_before_train_and_transfer(seed, slots):
    pack = _wave2_pack("TRACK-PACK-01", seed)
    frame = _keyframe(pack, "*HOLD_main.png")
    scene = track_pack.detect_scene(frame)
    assert [obj.slot for obj in scene.obstacles] == slots
    assert scene.carton == pytest.approx((0.265, 0.36), abs=0.016)
    assert scene.tray == pytest.approx((0.77, -0.40), abs=0.006)
    train = track_pack.detect_train(frame)
    video = _video(pack, 1)
    later = track_pack.detect_train(video)
    assert [o.slot for o in track_pack.detect_obstacles(video)] == slots
    if seed == 1:
        # The low yellow vehicle beside the bottle can appear upright
        # when the rail and its shadow merge under JPEG compression.
        assert [o.slot for o in track_pack.detect_obstacles(_video(pack, 3))] == slots
    assert 0.035 < track_pack._arc(later) - track_pack._arc(train) < 0.075
    phases, samples = _wave2_replay("TRACK-PACK-01", True, frame=frame)
    lifted = next(
        r for r in samples if r["phase"] == "PICK_LIFT" and r["tcp"][2] > 0.09
    )
    assert lifted["slot"] == slots[0] and lifted["t"] < 6.3
    assert phases.count("PACK_RELEASE") + phases.count("LOW_RELEASE") == len(slots)
    assert (
        list(
            dict.fromkeys(
                r["slot"]
                for r in samples
                if r["phase"] in {"PACK_RELEASE", "LOW_RELEASE"}
            )
        )
        == slots
    )
    for name, (outward, rim, height) in track_pack.PANELS.items():
        final = [r for r in samples if r["phase"] == f"FOLD_{name}"][-1]
        end = np.add(scene.carton, (rim - 0.06) * np.array(outward))
        np.testing.assert_allclose(final["tcp"], [*end, height], atol=0.008)
    drop = [r for r in samples if r["phase"] == "TRAY_RELEASE"][-1]
    y = scene.tray[1] + 0.004 * drop["t"]
    assert drop["tcp"][:2] == pytest.approx((0.77 - 0.09752, y), abs=0.005)
    assert y + 0.004 * 2 < 0.25 and samples[-1]["t"] - drop["t"] >= 2


def test_wave2_train_direction_and_wrap():
    policy = track_pack.TrackPackPolicy()
    policy.reset()
    policy._update_train(track_pack._rail_xy(0.011), 0)
    policy._update_train(track_pack._rail_xy(-0.015), 2)
    assert policy.direction == -1
    assert policy._train_arc(3) == pytest.approx(track_pack.LAP - 0.028)
    scene = track_pack.detect_scene(
        _keyframe(_wave2_pack("TRACK-PACK-01", 0), "*HOLD_main.png")
    )
    assert min(scene.obstacles, key=lambda item: policy._gap(item, 3)).slot == 7
    policy._update_train(track_pack._rail_xy(0.04), 1)  # stale
    assert policy.direction == -1


def test_wave2_track_blocked_pick_changes_height_then_resumes():
    obs = _obs("TRACK-PACK-01")
    obs["main_rgb"] = _keyframe(_wave2_pack("TRACK-PACK-01", 1), "*HOLD_main.png")
    stop = _recorded_stop("TRACK-PACK-01", 1, "PICK_LOWER")
    policy = track_pack.TrackPackPolicy()
    heights = set()
    for i in range(450):
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=i / 20, image_sim_time_s=i / 20
        )
        action = np.asarray(policy(obs)["actions"][0])
        assert policy.phase != "STOPPED"
        if policy.phase == "PICK_LOWER" and policy.info["slot"] == 6:
            heights.add(policy.target[2])
            _, hand, _ = fk(action[:7])
            action[:7] = solve_ik(action[:7], stop["tcp"], hand[:, 2], hand[:, 1])
        obs["state"] = action
        if policy.phase == "PACK_RELEASE" and policy.info["slot"] == 7:
            assert len(heights) == 2 and min(heights) > stop["tcp"][2]
            assert policy.info["last_timeout"] == "PICK_LOWER"
            return
    pytest.fail(
        f"Persistent obstruction prevented further packing: {policy.last_trace}"
    )


@pytest.mark.parametrize("seed,order", [(0, [0, 1, 2, 3, 6, 7]), (1, [4, 5, 6, 7])])
def test_v1_train_reveals_compact_obstacles_and_meets_deadlines(seed, order):
    pack = _wave2_pack("TRACK-PACK-01", seed, "v1")
    frame = _keyframe(pack, "*HOLD_main.png")
    later = _keyframe(pack, "*PACK_LOWER_main.png") if not seed else _video(pack, 2)
    first = track_pack.detect_scene(frame)
    initial = [o.slot for o in first.obstacles]
    assert initial == ([4, 6, 7] if seed else order)
    assert [o.slot for o in track_pack.detect_obstacles(later)] == order[1:]
    # Preserve capture time. Feeding a future PACK_LOWER picture during
    # the lift would incorrectly advance the engine by several seconds.
    rows = map(json.loads, (pack / "trace.jsonl").read_text().splitlines())
    camera_frames = []
    for row in rows:
        if "keyframe" in row:
            path = pack / "frames" / (row["keyframe"] + "_main.png")
            if path.is_file():
                camera_frames.append((row["t"], _rgb(path)))
    phases, samples = _wave2_replay("TRACK-PACK-01", True, camera_frames=camera_frames)
    assert [
        r["slot"]
        for prev, r in zip(samples, samples[1:])
        if r["phase"] == "PICK_GRASP" and prev["phase"] != "PICK_GRASP"
    ] == order
    assert phases.count("PACK_RELEASE") == 4
    assert phases.count("LOW_RELEASE") == len(order) - 4
    collision = json.loads((pack / "out_env_0_result.json").read_text())["sim_time_s"]
    for slot in order:
        clear = next(
            r
            for r in samples
            if r.get("slot") == slot
            and r["phase"] == "PICK_LIFT"
            and r["tcp"][2] > 0.09
        )
        assert 0.014 * clear["t"] + track_pack.NOSE_GAP < track_pack.ARCS[slot]
        if slot == order[1]:
            assert clear["t"] < collision
    assert [
        p for p in phases if p.startswith("FOLD_") and p[5:] in track_pack.PANELS
    ] == ["FOLD_EAST", "FOLD_WEST", "FOLD_NORTH", "FOLD_SOUTH"]
    assert phases[-11:] == [
        "CARTON_APPROACH",
        "CARTON_LOWER",
        "CARTON_GRASP",
        "CARTON_LIFT",
        "CARTON_CARRY",
        "TRAY_ALIGN",
        "TRAY_SEAT",
        "TRAY_RELEASE",
        "TRAY_CLEAR",
        "TRAY_DWELL",
        "DONE",
    ]
    release = [r for r in samples if r["phase"] == "TRAY_RELEASE"][-1]
    assert release["tcp"][1] == pytest.approx(release["tray_y"], abs=0.005)
    assert release["tray_y"] + 0.004 * 2 < 0.25
    assert samples[-1]["t"] - release["t"] >= 2


def _check_bank_entry(release):
    # Check both the entrance and the interior, including ratio uncertainty.
    yaw = release["target_yaw"]
    normal = np.array([np.cos(yaw), np.sin(yaw)])
    impact = np.array(release["rebound"])
    center = np.array(release["board_target"])
    assert np.linalg.norm(center + 0.027 * normal - impact) < 0.009
    for ratio in (release["roll_ratio"] - 0.06, release["roll_ratio"] + 0.06):
        ray = np.array([0, -1]) + (1 + ratio) * normal[1] * normal
        assert ray[0] > 0
        assert abs(0.35 * ray[1] / ray[0]) < 0.03


@pytest.mark.parametrize("seed", [0, 1])
def test_v1_support_stop_and_feet_behind_reflector(seed):
    pack = _wave2_pack("BALL-REFLECT-01", seed, "v1")
    frame = _keyframe(pack, "*HOLD_main.png")
    # Use the final clear view before the v1 pickup.
    cleared = sorted((pack / "frames").glob("*CHECK_FRAME_main.png"))
    clear = _rgb(cleared[-1]) if cleared else _keyframe(pack, "*ALIGN_BOARD_main.png")
    rows = [
        json.loads(line) for line in (pack / "trace.jsonl").read_text().splitlines()
    ]
    stops = [
        np.subtract(r["tcp"], r["target"]) for r in rows if r["phase"] == "PLACE_BOARD"
    ]
    obs = _obs("BALL-REFLECT-01")
    obs["main_rgb"] = frame
    policy = bank_ball.BankBallPolicy()
    index = 0
    for i in range(510):
        obs.update(
            first=i == 0, request_id=i, state_sim_time_s=i / 10, image_sim_time_s=i / 10
        )
        action = np.array(policy(obs)["actions"][0])
        assert "last_timeout" not in policy.info
        if policy.phase == "CHECK_CLEAR":
            obs["main_rgb"] = clear
        if policy.phase == "GRASP_BOARD" and policy._moves[0].name == "GRASP_BOARD":
            pickup = policy._moves[0].yaw
        if policy.phase == "PLACE_BOARD":
            if not index:
                seat = np.array(policy.target)
                yaw = policy._moves[0].yaw
            _, hand, _ = fk(action[:7])
            action[:7] = solve_ik(
                action[:7],
                seat + stops[min(index, len(stops) - 1)],
                hand[:, 2],
                hand[:, 1],
            )
            index += 1
        if policy.phase == "RELEASE_BOARD":
            _check_bank_entry(policy.last_trace)
            # In both HOLD captures the long supports project toward +X.
            foot = policy.scene.board.yaw + yaw - pickup
            assert np.cos(foot - policy.info["target_yaw"]) < -0.99
            assert policy.target == pytest.approx(policy.tcp, abs=0.004)
            assert policy.tcp[2] - seat[2] < 0.012
            return
        obs["state"] = action
    pytest.fail(f"Board did not reach a supported release: {policy.last_trace}")


@pytest.mark.parametrize("seed,side", [(0, -1), (1, 1)])
def test_v1_shot_board_and_miss_side(seed, side):
    pack = _wave2_pack("BALL-REFLECT-01", seed, "v1")
    before = _rgb(pack / "video_frames/shot_07.jpg")
    board = bank_ball.detect_scene(before).board
    assert board.foot_side == side
    assert np.degrees(board.yaw) == pytest.approx(43, abs=5)
    # The collision itself is between shots 08 and 09. Project the first
    # observed ball on the table without treating this as its impact pose.
    after = _rgb(pack / "video_frames/shot_09.jpg")
    delta = cv2.absdiff(before, after).max(axis=2)
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        (delta > 45).astype("uint8")
    )
    (uv,) = [
        c
        for (_, y, w, h, area), c in zip(stats, centers)
        if y > 320 and 14 <= w <= 24 and 14 <= h <= 24 and area > 150
    ]
    point = unproject(*(uv + 0.5), bank_ball.TABLE_Z + bank_ball.BALL_RADIUS)
    expected = (0.62, -0.37) if not seed else (0.47, -0.05)
    assert point == pytest.approx(expected, abs=0.015)
    assert side * (point[1] + 0.19) > 0.12


@pytest.mark.parametrize("width,side", [(0.12, 1), (0.225, -1), (0.29, 1)])
def test_bank_shifted_rail_and_basket_keep_feet_behind_face(width, side):
    frame = _frame("BALL-REFLECT-01").copy()
    # Shift each landmark independently, retaining the public axis directions.
    rail = frame[221:342, 278:420].copy()
    basket = frame[360:446, 152:292].copy()
    frame[221:342, 278:420] = 235
    frame[360:446, 152:292] = 235
    frame[228:349, 289:431] = rail
    frame[368:454, 118:258] = basket
    scene = bank_ball.detect_scene(frame)
    assert scene.ramp == pytest.approx((0.45, -0.07), abs=0.009)
    assert scene.basket == pytest.approx((0.79, -0.26), abs=0.009)
    policy = bank_ball.BankBallPolicy()
    obs = _obs("BALL-REFLECT-01")
    policy(dict(obs, main_rgb=frame))
    policy._place(bank_ball.Board((0.5, 0.35), -0.5, width, side))
    pick = next(m for m in policy._moves if m.name == "GRASP_BOARD")
    seat = next(m for m in policy._moves if m.name == "PLACE_BOARD")
    yaw = policy.info["target_yaw"]
    normal = np.array([np.cos(yaw), np.sin(yaw)])
    assert side * np.cos(-0.5 + seat.yaw - pick.yaw - yaw) < -0.999
    impact = seat.xyz[:2] + (0.027 - bank_ball.PANEL_SETBACK) * normal
    np.testing.assert_allclose(impact, (scene.ramp[0], scene.basket[1]), atol=0.001)


def test_carton_hinge_stop_transfers_to_moving_tray():
    obs = _obs("TRACK-PACK-01")
    policy = track_pack.TrackPackPolicy()
    policy(obs)
    policy.stage = "DONE"
    policy._ship(policy.tray_origin)
    for i in range(1, 650):
        obs.update(first=False, request_id=i, state_sim_time_s=i / 20)
        action = np.array(policy(obs)["actions"][0])
        if policy.phase == "CARTON_LOWER":
            _, hand, _ = fk(action[:7])
            stop = np.add(policy.target, (0, 0, 0.013))
            action[:7] = solve_ik(action[:7], stop, hand[:, 2], hand[:, 1])
        obs["state"] = action
        assert "last_timeout" not in policy.info
        if policy.phase == "TRAY_RELEASE":
            assert policy.info["carton_grasp_rise"] == pytest.approx(0.013, abs=0.001)
            assert policy.target[2] == pytest.approx(0.207, abs=0.006)
            assert policy.target[1] == pytest.approx(policy.info["tray_y"])
            assert action[7] > 0.04
            return
    pytest.fail(f"No supported tray release: {policy.last_trace}")


def _v2_ball_pixels(pack):
    frames = [_rgb(pack / f"video_frames/shot5fps_{i:02d}.jpg") for i in range(1, 36)]
    # The first eight centres are above the tabletop, on the ramp.
    u, v = map(round, project(0.410, 0.16, 0.0894))
    launch = frames[0][v - 7 : v + 7, u - 7 : u + 7]
    y, x = np.ogrid[-7:7, -7:7]
    disk = (x * x + y * y <= 49).astype("uint8")
    pixels = []
    for frame in frames[:8]:
        match = cv2.matchTemplate(
            frame[266:309, 300:398], launch, cv2.TM_SQDIFF, mask=disk
        )
        pixels.append(np.add(cv2.minMaxLoc(match)[2], (307, 273)))
    # Track the changing blob from the board to first secondary contact.
    # Later motion includes the wire corner or the small green prop.
    for rgb, (left, top) in zip(
        frames[8:12], ((241, 311), (241, 330), (241, 343), (228, 347))
    ):
        diff = cv2.absdiff(frames[0], rgb)[top : top + 33, left : left + 69].max(2)
        _, _, stats, centers = cv2.connectedComponentsWithStats(
            (diff > 40).astype("uint8")
        )
        index = 1 + np.argmax(stats[1:, -1])
        assert stats[index, -1] > 80
        pixels.append(centers[index] + (left + 0.5, top + 0.5))
    # Once the ball separates, correlate its shaded surface locally so
    # that the wires and moving shadows can't become the new foreground.
    u, v = np.rint(pixels[-1]).astype(int)
    template = frames[11][v - 8 : v + 8, u - 8 : u + 8]
    for frame in frames[12:]:
        match = cv2.matchTemplate(
            frame[v - 23 : v + 23, u - 23 : u + 23], template, cv2.TM_CCOEFF_NORMED
        )
        u, v = np.add(cv2.minMaxLoc(match)[3], (u - 15, v - 15))
        pixels.append((u, v))
    return np.array(pixels)


@pytest.mark.parametrize("seed,angle", [(0, 19.0), (1, 10.8)])
def test_v2_bank_corrects_observed_free_roll(seed, angle):
    pack = _wave2_pack("BALL-REFLECT-01", seed, "v2")
    pixels = _v2_ball_pixels(pack)
    assert pixels.shape == (35, 2)
    assert np.allclose(pixels[:6], (382, 280), atol=1)
    assert np.allclose(pixels[6:8], [(368, 283), (322, 293)], atol=2)
    z = bank_ball.TABLE_Z + bank_ball.BALL_RADIUS
    points = np.array([unproject(*uv, z) for uv in pixels[8:]])
    if seed:
        assert points[2, 1] > points[3, 1] > points[4, 1]
        assert points[4] == pytest.approx((0.65, -0.20), abs=0.015)
        assert points[-1, 1] < -0.32
    else:
        assert points[3] == pytest.approx((0.645, -0.086), abs=0.01)
        assert points[-1, 0] < 0.40 and points[-1, 1] > 0.12
    x, y = points[:3].T
    slope, strike = np.polyfit(x - 0.41, y, 1)
    assert np.degrees(np.arctan(slope)) == pytest.approx(angle, abs=1)
    assert strike == pytest.approx(-0.185, abs=0.003)
    old = json.loads((pack / "trace.jsonl").read_text().splitlines()[-1])
    tangent = np.tan(old["target_yaw"])
    ratio = (1 + slope * tangent) / (tangent**2 - slope * tangent)
    # The v2 video starts after placement. Use the matching pre-pick RGB.
    frame = _keyframe(_wave2_pack("BALL-REFLECT-01", seed, "v1"), "*HOLD_main.png")
    _, samples = _wave2_replay("BALL-REFLECT-01", True, frame=frame)
    release = next(r for r in samples if r["phase"] == "RELEASE_BOARD")
    yaw = release["target_yaw"]
    n = np.array([np.cos(yaw), np.sin(yaw)])
    old_offset = np.linalg.norm(np.subtract(old["board_target"], old["rebound"]))
    offset = old_offset + (strike + 0.19) * np.sin(old["target_yaw"])
    plane = np.dot(release["board_target"], n) + offset
    impact_y = (plane - 0.41 * n[0]) / n[1]
    ray = (1 + ratio) * n[1] * n - [0, 1]
    assert impact_y == pytest.approx(-0.19, abs=0.003)
    for travel in (0.18, 0.25, 0.35):
        assert impact_y + travel * ray[1] / ray[0] == pytest.approx(-0.19, abs=0.012)


def test_v2_train_clears_unreported_gap_before_impact():
    pack = _wave2_pack("TRACK-PACK-01", 0, "v2")
    end = json.loads((pack / "trace.jsonl").read_text().splitlines()[-1])
    assert end["slot"] == 3 and 2 not in end["obstacles"]
    assert (
        end["train_arc"] < track_pack.ARCS[2] < end["train_arc"] + track_pack.NOSE_GAP
    )
    rgb = _keyframe(_wave2_pack("TRACK-PACK-01", 0, "v1"), "*HOLD_main.png")
    # v_01 is already partway through the first lift. Keep the initial
    # unoccluded fits when a subsequent view hides the low objects.
    frames = [(0, rgb)] + [(t, _video(pack, j)) for j, t in enumerate((4, 12, 20), 1)]
    assert 2 in [item.slot for item in track_pack.detect_obstacles(frames[1][1])]
    _, samples = _wave2_replay("TRACK-PACK-01", True, camera_frames=frames)
    assert list(
        dict.fromkeys(r["slot"] for r in samples if r["phase"] == "PICK_GRASP")
    ) == [0, 1, 2, 3, 6, 7]
    for slot, deadline in enumerate((6.3, 13.4, end["t"], 27.0)):
        lift = next(
            r
            for r in samples
            if r.get("slot") == slot
            and r["phase"] == "PICK_LIFT"
            and r["tcp"][2] > 0.09
        )
        assert lift["t"] < deadline
    packed = [r for r in samples if r["phase"] == "PACK_RELEASE"]
    assert list(dict.fromkeys(r["slot"] for r in packed)) == [0, 3, 6, 7]
    for r in samples:
        if r["phase"] == "LOW_RELEASE":
            assert np.linalg.norm(np.subtract(r["tcp"][:2], (0.1, -0.49))) < 0.07
            assert r["grip"] >= 0.05


def test_v2_track_keeps_four_picks_and_intercepts_blue_tray():
    pack = _wave2_pack("TRACK-PACK-01", 1, "v2")
    initial = _keyframe(_wave2_pack("TRACK-PACK-01", 1, "v1"), "*HOLD_main.png")
    frames = [(0, initial)] + [(4 + 8 * i, _video(pack, i + 1)) for i in range(18)]
    # Reacquire the yellow vehicle behind the train without adding any
    # of the four low objects that the locomotive passed in this run.
    assert [o.slot for o in track_pack.detect_obstacles(frames[2][1])] == [5, 6, 7]
    assert all(not track_pack.detect_obstacles(rgb) for _, rgb in frames[6:])
    phases, samples = _wave2_replay("TRACK-PACK-01", True, camera_frames=frames)
    assert [
        r["slot"]
        for prev, r in zip(samples, samples[1:])
        if r["phase"] == "PACK_RELEASE" and prev["phase"] != r["phase"]
    ] == [4, 5, 6, 7]
    assert [
        phase for phase in phases if phase.removeprefix("FOLD_") in track_pack.PANELS
    ] == ["FOLD_EAST", "FOLD_WEST", "FOLD_NORTH", "FOLD_SOUTH"]
    release = next(r for r in samples if r["phase"] == "TRAY_RELEASE")
    assert release["tcp"][1] == pytest.approx(release["tray_y"], abs=0.005)
    assert (
        release["tray_y"] + track_pack.BELT_VY * track_pack.DWELL
        < track_pack.SHIPPING_Y
    )


def test_v2_south_flap_and_offset_hinge_stop():
    pack = _wave2_pack("TRACK-PACK-01", 1, "v2")
    rows = list(map(json.loads, (pack / "trace.jsonl").read_text().splitlines()))
    south = next(r for r in rows if r.get("last_timeout") == "FOLD_LOWER")
    stop = next(r for r in rows if r.get("last_timeout") == "CARTON_LOWER")
    obs = _obs("TRACK-PACK-01")
    obs["main_rgb"] = _video(pack, 11)
    policy = track_pack.TrackPackPolicy()
    policy(obs)
    policy.stage = "FOLD"
    policy.panel = 3
    policy.tray_origin = -0.4
    phases = set()
    for i in range(820, 1360):
        obs.update(first=False, request_id=i, state_sim_time_s=i / 10)
        action = np.array(policy(obs)["actions"][0])
        phases.add(policy.phase)
        if policy.phase == "FOLD_LOWER":
            assert policy.target[0] > south["tcp"][0] + 0.012
        if policy.phase == "CARTON_LOWER" and policy.tcp[2] < 0.16:
            _, hand, _ = fk(action[:7])
            action[:7] = solve_ik(action[:7], stop["tcp"], hand[:, 2], hand[:, 1])
        if policy.phase == "CARTON_GRASP":
            assert policy.target == pytest.approx(stop["tcp"], abs=0.002)
        assert "last_timeout" not in policy.info
        obs["state"] = action
        if policy.phase == "TRAY_RELEASE":
            assert {"FOLD_SOUTH", "CARTON_GRASP", "CARTON_LIFT"} <= phases
            assert policy.target[2] == pytest.approx(0.207, abs=0.003)
            assert policy.info["tray_y"] + 0.004 * track_pack.DWELL < 0.25
            return
    pytest.fail(f"Did not recover the measured rim contact: {policy.last_trace}")


def test_v2_south_retry_starts_farther_outside():
    policy = track_pack.TrackPackPolicy()
    policy(_obs("TRACK-PACK-01"))
    policy.stage = "FOLD"
    policy.calls += 1
    policy.panel = 3
    policy.plan({}, 80)
    first = policy._moves[1]
    policy.tcp = first.xyz + [0.012, 0, 0.018]
    policy._on_timeout(first)
    assert policy._moves.popleft().name == "RECOVER"
    policy.plan({}, 85)
    assert policy._moves[1].xyz[0] >= first.xyz[0] + 0.015


def test_v2_carton_retry_needs_fresh_evidence_of_failed_lift():
    pack = _wave2_pack("TRACK-PACK-01", 1, "v2")
    obs = _obs("TRACK-PACK-01")
    obs["main_rgb"] = _video(pack, 12)
    policy = track_pack.TrackPackPolicy()
    policy(obs)
    policy.stage = "SHIP"
    policy.tray_origin = -0.4
    attempts = 0
    for i in range(930, 1400):
        obs.update(
            first=False, request_id=i, state_sim_time_s=i / 10, image_sim_time_s=i / 10
        )
        prev = policy.phase
        obs["state"] = policy(obs)["actions"][0]
        if policy.phase == "CARTON_GRASP" and prev != policy.phase:
            attempts += 1
        if policy.phase == "CARTON_LIFT" and prev != policy.phase:
            # New view of the gripper with the bottom of the carton
            # still on the table. The second attempt gets a frozen image.
            obs["main_rgb"] = _video(pack, 14)
        if policy.phase == "TRAY_RELEASE":
            assert attempts == 2
            assert policy.info["tray_y"] + 0.008 < 0.25
            return
    pytest.fail(f"Missing carton retry or release: {policy.last_trace}")


def test_carton_ignores_lagging_camera_and_exposed_table():
    pack = _wave2_pack("TRACK-PACK-01", 1, "v2")
    policy = track_pack.TrackPackPolicy()
    policy(_obs("TRACK-PACK-01"))
    policy.lifted_at, policy.now = 96, 98
    policy.grasp_view = _video(pack, 12)[135:240, 390:505]
    changed = _video(pack, 14)
    assert not policy._carton_on_table(changed, 96.1)
    assert policy._carton_on_table(changed, 97.9)
    lifted = changed.copy()
    lifted[300:325, 380:525] = 220
    assert not policy._carton_on_table(lifted, 97.9)


def test_carton_rejects_stop_across_hinge():
    obs = _obs("TRACK-PACK-01")
    policy = track_pack.TrackPackPolicy()
    policy(obs)
    policy.stage = "DONE"
    policy._ship(policy.tray_origin)
    for i in range(1, 160):
        obs.update(first=False, request_id=i, state_sim_time_s=i / 10)
        action = np.array(policy(obs)["actions"][0])
        assert policy.phase != "CARTON_GRASP"
        if policy.phase == "CARTON_LOWER":
            _, hand, _ = fk(action[:7])
            stop = np.add(policy.target, (0.014, 0, 0.013))
            action[:7] = solve_ik(action[:7], stop, hand[:, 2], hand[:, 1])
        if policy.phase == "RECOVER":
            assert policy.info["last_timeout"] == "CARTON_LOWER"
            return
        obs["state"] = action
    pytest.fail("Off-axis carton contact did not trigger recovery")
