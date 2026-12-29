"""Observation-only regression checks for the live C-TR-01 policy."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from franka_rsi.rsi.v12_ruabench_live.controller import CTr01Policy
from franka_rsi.rsi.v12_ruabench_live.kinematics import (
    Q_HI_SAFE,
    Q_INIT,
    Q_INSPECT,
    Q_INSPECT_HIGH,
    Q_LO_SAFE,
    fk,
    solve_ik,
    step_toward_q,
)
from franka_rsi.rsi.v12_ruabench_live.perception import (
    BASKET_XY,
    BELT_X_CENTER,
    BeltDetection,
    BeltPerception,
    TrackedParcel,
    parse_target_number,
    project_base_to_uv,
    unproject_uv_to_plane,
)


_LOGS = Path(__file__).resolve().parents[1] / "logs/rsi-v12/ctr01_v0_dev_failures"
_V1_LOGS = _LOGS.with_name("ctr01_v1_dev_failures")


def _images(run, call, logs=_LOGS):
    folder = logs / f"seed_{run}" / "frames"
    if not folder.is_dir():
        pytest.skip("Local RUABench failure capture unavailable")
    paths = sorted(folder.glob(f"call{call:04d}_*.png"))
    assert len(paths) == 2 and paths[0].stem.endswith("_main")
    return tuple(np.array(Image.open(path).convert("RGB")) for path in paths)


def _det(y, shape="carton", top=False):
    return BeltDetection(np.array([BELT_X_CENTER, y]), 900, shape, top)


def _obs(q=Q_INIT, width=0.08, tick=0, target=1, main=None, wrist=None):
    if main is None:
        main = np.zeros((480, 640, 3), dtype=np.uint8)
    return dict(
        env_id=0,
        episode_id=1,
        request_id=tick,
        stream="test",
        first=tick == 0,
        prompt=f"Pick parcel {target}",
        state=np.r_[q, width],
        state_sim_time_s=tick / 20,
        image_sim_time_s=tick / 20,
        main_rgb=main,
        wrist_rgb=main if wrist is None else wrist,
    )


@pytest.mark.parametrize("q", [Q_INIT, Q_INSPECT])
def test_geometric_jacobian_matches_finite_differences(q):
    _, rotation, jac = fk(q)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)
    eps = 1e-6
    for j, dq in enumerate(np.eye(7) * eps):
        plus, rp, _ = fk(q + dq)
        minus, rm, _ = fk(q - dq)
        skew = (rp - rm) @ rotation.T / (2 * eps)
        omega = skew[[2, 0, 1], [1, 2, 0]]
        np.testing.assert_allclose(
            jac[:, j], np.r_[(plus - minus) / (2 * eps), omega], atol=1e-8
        )


@pytest.mark.parametrize("y,z", [(-0.18, 0.135), (0.11, 0.010)])
def test_belt_ik_and_rate_limits(y, z):
    goal = np.array([BELT_X_CENTER, y, z])
    q = solve_ik(Q_INIT, goal)
    tcp, rot, _ = fk(q)
    np.testing.assert_allclose(tcp, goal, atol=0.003)
    np.testing.assert_allclose(rot, np.diag([1, -1, -1]), atol=0.005)
    assert np.all((Q_LO_SAFE <= q) & (q <= Q_HI_SAFE))
    step = step_toward_q(Q_INIT, q, max_dq=0.06)
    assert np.max(np.abs(step - Q_INIT)) == pytest.approx(0.06)
    np.testing.assert_allclose(step_toward_q(q, q + 0.001), q + 0.001)
    np.testing.assert_allclose(step_toward_q(Q_HI_SAFE, Q_HI_SAFE + 1), Q_HI_SAFE)
    np.testing.assert_allclose(step_toward_q(Q_LO_SAFE, Q_LO_SAFE - 1), Q_LO_SAFE)


def test_known_target_stays_gripped_until_diagonal_basket_drop():
    policy = CTr01Policy()
    policy(_obs())
    p = policy.params
    policy.phase = "LIFT"
    policy.active_is_known_target = True
    policy.grasp_xy = np.array([BELT_X_CENTER, 0.08])
    q = solve_ik(Q_INIT, np.r_[policy.grasp_xy, p.z_grasp])
    width = 0.04
    phases = []
    for tick in range(1, 100):
        phase = policy.phase
        if not phases or phases[-1] != phase:
            phases.append(phase)
        result = policy(_obs(q, width, tick))
        action = np.asarray(result["actions"][0])
        if phase == "BASKET_RELEASE":
            tcp, rot, _ = fk(q)
            np.testing.assert_allclose(
                tcp, np.r_[BASKET_XY, p.z_basket_drop], atol=0.01
            )
            np.testing.assert_allclose(
                rot[:, 1], np.array([1, -1, 0]) / np.sqrt(2), atol=0.01
            )
            np.testing.assert_allclose(rot[:, 2], [0, 0, -1], atol=0.01)
        opened = phase in ("BASKET_RELEASE", "BASKET_RETREAT")
        assert action[7] == (0.08 if opened else 0.0)
        assert np.all((Q_LO_SAFE <= action[:7]) & (action[:7] <= Q_HI_SAFE))
        # Ideal joint response with a 40 mm object between the fingers.
        q, width = action[:7], max(action[7], 0.04)
        if policy.phase == "DONE":
            break
    assert policy.phase == "DONE"
    assert phases == [
        "LIFT",
        "BASKET_HOVER",
        "BASKET_LOWER",
        "BASKET_RELEASE",
        "BASKET_RETREAT",
    ]
    assert fk(q)[0][2] >= p.z_basket_hover


def test_prompt_state_projection_and_reset():
    assert parse_target_number("Pick package #3") == 3
    assert parse_target_number("Pick up 5 号") == 5
    assert parse_target_number("unmarked") is None
    for y in (-0.5, 0.0, 0.38):
        xyz = np.array([BELT_X_CENTER, y, 0.034])
        u, v, depth = project_base_to_uv(xyz)
        assert depth > 0
        np.testing.assert_allclose(unproject_uv_to_plane(u, v, xyz[2]), xyz, atol=1e-12)
    policy = CTr01Policy()
    policy(_obs())
    policy.phase = "INSPECT_READ"
    policy.inspect_votes[1] = 9
    obs = _obs(tick=4, target=4)
    obs["episode_id"] = 2
    result = policy(obs)
    assert (
        policy.phase == "WAIT" and policy.target_num == 4 and not policy.inspect_votes
    )
    assert [result[k] for k in ("env_id", "episode_id", "request_id")] == [0, 2, 4]
    assert np.shape(result["actions"]) == (1, 8)
    json.dumps(policy.last_trace)
    for bad in (np.zeros(7), np.full(8, np.nan)):
        with pytest.raises(ValueError):
            policy(dict(obs, state=bad))


@pytest.mark.parametrize("digit", range(1, 7))
def test_rotated_stickers_and_shadow(digit):
    ocr = BeltPerception().ocr
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 32)
    sticker = Image.new("RGB", (80, 80), "white")
    ImageDraw.Draw(sticker).text(
        (40, 40), str(digit), font=font, fill="black", anchor="mm"
    )
    for angle in (0, 90, 180, 235):
        patch = np.asarray(
            sticker.rotate(angle, resample=Image.BILINEAR, fillcolor="white")
        )
        assert ocr.classify_sticker_patch(patch)[0] == digit
        shaded = (patch * 0.52).astype(np.uint8)
        assert ocr.find_digit_in_roi(shaded, 0, 80, 0, 80, shadow=True)[0] == digit


def test_barcode_and_uniform_patches_abstain():
    ocr = BeltPerception().ocr
    patch = np.full((80, 80, 3), 232, dtype=np.uint8)
    assert ocr.classify_sticker_patch(patch)[0] is None
    patch[20:60, 15:65:4] = 20
    assert ocr.classify_sticker_patch(patch)[0] is None
    assert ocr.find_digit_in_roi(patch, 0, 80, 0, 80)[0] is None
    assert BeltPerception().detect_belt(np.zeros((480, 640, 3), np.uint8)) == []


def test_tracker_uses_exposure_time_and_one_to_one_association():
    perc = BeltPerception()
    for i in range(16):
        t = i * 0.05
        a, b = _det(-0.1 + 0.022 * t, top=True), _det(0.1 - 0.075 * t, "tube")
        # A confident grazing guess still needs a wrist confirmation.
        a.digit, a.score, a.margin = 6, 0.98, 0.4
        perc.update_tracks([a, b] if i % 2 == 0 else [b, a], t, 6)
        perc.propagate(t + 0.12)
        perc.update_tracks([a, b], t, 6)
    carton, tube = perc.tracks
    assert carton.seen_frames == tube.seen_frames == 16
    assert (
        carton.status == "unknown" and not carton.digit_votes and carton.has_top_label
    )
    assert carton.y == pytest.approx(-0.1 + 0.022 * 0.87, abs=1e-4)
    assert tube.vy == pytest.approx(-0.075)
    assert perc.vy_est == pytest.approx(0.022)
    assert carton.settled(0.87) and not tube.settled(0.87)
    assert not carton.settled(1.3)


def test_ghosts_are_pruned_but_occlusion_does_not_count_as_a_miss():
    perc = BeltPerception()
    perc.update_tracks([_det(0), _det(-0.25), _det(0.52)], 0, 4)
    for i in range(1, 7):
        perc.update_tracks([], i * 0.1, 4, exclude_y=0.0)
    assert len(perc.tracks) == 1
    survivor = perc.tracks[0]
    assert survivor.missed_frames == 0 and not survivor.settled(0.6)
    perc.register_returned_parcel(0.11, 0.6)
    assert survivor.status == "unknown"
    assert perc.tracks[-1].status == "inspected_skip"
    perc.remove_track(survivor.track_id)
    assert len(perc.tracks) == 1
    perc.propagate(40)
    assert not perc.tracks


def test_empty_lift_invalidates_prediction_and_stale_descent_aborts():
    policy = CTr01Policy()
    policy(_obs())
    policy.phase = "LIFT"
    policy.grasp_xy = np.array([BELT_X_CENTER, -0.1])
    q = solve_ik(Q_INIT, np.r_[policy.grasp_xy, policy.params.z_lift])
    tr = TrackedParcel(9, BELT_X_CENTER, -0.1, 0, seen_frames=20)
    policy.active_track_id = tr.track_id
    policy.perc.tracks.append(tr)
    policy(_obs(q, width=0.0004, tick=1))
    assert policy.phase == "WAIT" and not policy.perc.tracks
    policy.phase = "DESCEND"
    action = policy(_obs(q, tick=2))["actions"][0]
    assert policy.phase == "WAIT" and action[7] == 0.08


def test_distinct_inspection_exposures_and_second_view():
    policy = CTr01Policy()
    policy(_obs())
    policy.phase = "INSPECT_READ"
    main, wrist = _images(3, 482)
    for i in range(1, policy.params.inspect_ticks + 1):
        obs = _obs(Q_INSPECT, 0.064, i, main=main, wrist=wrist)
        obs["image_sim_time_s"] = 0.05
        policy(obs)
    assert policy.inspect_votes[2] <= 1.0
    assert policy.phase == "INSPECT_MOVE"
    assert policy.inspect_pose is Q_INSPECT_HIGH


@pytest.mark.parametrize("call,visible", [(302, 4), (482, 2)])
def test_real_hidden_label_flip_and_routing(call, visible):
    main, wrist = _images(3, call)
    policy = CTr01Policy()
    digit, score, margin = policy.perc.read_held_parcel_digit(main)
    assert digit == visible and score > 0.68 and margin > 0.12
    for exposure in (0.55, 0.85, 1.30, 1.60):
        changed = np.clip(main.astype(np.float32) * exposure, 0, 255).astype(np.uint8)
        assert policy.perc.read_held_parcel_digit(changed)[0] == visible
    assert policy.perc.read_wrist_top_digit(wrist)[0] is None
    assert not any(d.has_top_label for d in policy.perc.detect_belt(main))
    policy(_obs(target=2))
    policy.phase = "LIFT"
    policy.grasp_xy = np.array([BELT_X_CENTER, -0.23])
    q = solve_ik(Q_INIT, np.r_[policy.grasp_xy, policy.params.z_lift])
    phases = []
    for tick in range(1, 100):
        phase = policy.phase
        phases.append(phase)
        # Static captured view, fresh timestamps, ideal joint feedback.
        result = policy(_obs(q, 0.064, tick, 2, main, wrist))
        q = np.asarray(result["actions"][0][:7])
        if policy.phase in ("WAIT", "DONE"):
            break
    assert "INSPECT_MOVE" in phases and "INSPECT_READ" in phases
    assert policy._verdict(policy.inspect_votes) == visible
    if visible == 2:
        assert policy.phase == "DONE" and "BASKET_RELEASE" in phases
        assert "RETURN_OPEN" not in phases
    else:
        assert policy.phase == "WAIT" and "RETURN_OPEN" in phases
        assert "BASKET_RELEASE" not in phases
        assert policy.perc.tracks[-1].status == "inspected_skip"


@pytest.mark.parametrize("call", [3, 23])
def test_real_rolling_tubes_remain_tubes_across_sticker_rotation(call):
    main, wrist = _images(3, call)
    perc = BeltPerception()
    dets = perc.detect_belt(main)
    assert [d.shape_hint for d in dets] == ["tube", "tube"]
    if call == 23:
        assert perc.read_wrist_top_digit(wrist)[0] == 5
        assert perc.read_wrist_top_digit(wrist, aligned=True)[0] is None


def test_real_two_tubes_carton_and_ghost_cleanup():
    perc = BeltPerception()
    for call, ys in [(152, [0.352, 0.094, -0.463]), (203, [0.514, 0.256, -0.301])]:
        main, wrist = _images(4, call)
        dets = perc.detect_belt(main)
        if call == 152:
            first = dets
        assert [d.shape_hint for d in dets] == ["tube", "tube", "carton"]
        np.testing.assert_allclose([d.xy[1] for d in dets], ys, atol=0.006)
        assert dets[-1].has_top_label
        assert perc.read_wrist_top_digit(wrist)[0] == 6
        assert perc.read_wrist_top_digit(wrist, aligned=True)[0] is None
    # Insert unsupported predictions beside the actual detections. Repeated
    # observations of the same scene must leave only the three visible parcels.
    perc.update_tracks([_det(-0.405), _det(0.711)], 0.0, 3)
    for i in range(1, 12):
        perc.update_tracks(first, i * 0.1, 3)
    assert len(perc.tracks) == 3
    assert all(t.seen_frames == 11 for t in perc.tracks)


def test_real_wrist_disambiguates_neighbours():
    main, wrist = _images(4, 367)
    perc = BeltPerception()
    dets = perc.detect_belt(main)
    assert len(dets) == 2 and all(d.has_top_label for d in dets)
    # Neither off-axis carton is under the gripper at phase entry.
    assert perc.read_wrist_top_digit(wrist, aligned=True)[0] is None
    for start, stop, expected in [(0, 320, 6), (320, 640, 5)]:
        digit, score, margin = perc.ocr.find_digit_in_roi(wrist, 140, 240, start, stop)
        assert digit == expected and score > 0.70 and margin > 0.10


def test_stalled_basket_motion_does_not_release_outside_basket():
    policy = CTr01Policy()
    policy(_obs())
    policy.phase = "BASKET_LOWER"
    policy.phase_ticks = 42
    policy(_obs(Q_INSPECT, 0.045, 1))
    assert policy.phase != "BASKET_RELEASE"


def test_tube_side_views_reacquire_without_borrowing_a_neighbours_digit():
    main, wrist = _images(4, 152)
    policy = CTr01Policy()
    q = Q_INIT
    sides = set()
    for i in range(80):
        result = policy(_obs(q, 0.08, i, 3, main, wrist))
        q = np.array(result["actions"][0][:7])
        if policy.phase == "HOVER_CHECK" and policy.view_frames:
            sides.add(policy.view_side)
            assert not any(t.digit_votes for t in policy.perc.tracks)
        if policy.phase == "CLOSE":
            break
    assert sides == {-1, 0, 1}
    assert policy.phase == "CLOSE" and policy.active_needs_inspect
    assert policy.grasp_xy[1] == pytest.approx(0.094, abs=0.006)


def test_moving_tube_needs_stable_motion_and_clear_fingers():
    policy = CTr01Policy()
    for i in range(12):
        t = 0.1 * i
        policy.perc.update_tracks([_det(-0.2 + 0.09 * t, "tube")], t, 2)
    assert policy._pick_candidate(t) is None
    for i in range(12, 25):
        t = 0.1 * i
        y = -0.101 + 0.022 * (t - 1.1)
        policy.perc.update_tracks([_det(y, "tube")], t, 2)
    tr = policy._pick_candidate(t)
    assert tr is not None and tr.track_id == 1
    assert policy._clear_to_grasp(tr, t)
    policy.perc.update_tracks([_det(y, "tube"), _det(y + 0.060, "tube")], t + 0.05, 2)
    assert not policy._clear_to_grasp(tr, t + 0.05)
    policy.perc.update_tracks([], t + 0.10, 2)
    assert policy._pick_candidate(t + 0.10) is None


def test_cpu_inference_budget_on_captured_images():
    # Keep PNG decoding outside the timed policy call as in the HTTP contract.
    frames = [_images(3, i) for i in (3, 23, 302, 482)]
    frames += [_images(4, i) for i in (152, 203, 367)]
    frames += [_images(4, i, _V1_LOGS) for i in (5, 51, 282, 491)]
    timings = []
    for main, wrist in frames:
        policy = CTr01Policy()
        q = Q_INIT
        for i in range(20):
            result = policy(_obs(q, 0.08, i, 3, main, wrist))
            q = np.array(result["actions"][0][:7])
            timings.append(result["model_inference_s"])
    print(
        f"{len(timings)} captured calls in ms, mean {1000 * np.mean(timings):.2f}, "
        f"p95 {1000 * np.percentile(timings, 95):.2f}, max {1000 * max(timings):.2f}"
    )
    assert 0 < np.mean(timings) < 0.020


def test_latency_and_control_from_aligned_ocr_through_placement():
    # This also runs without the local captures. Drive an observation-only
    # synthetic moving carton through a full ideal-feedback intercept.
    policy = CTr01Policy()
    wrist = Image.new("RGB", (640, 480), (85, 85, 85))
    draw = ImageDraw.Draw(wrist)
    draw.rectangle((301, 260, 339, 300), fill="white")
    draw.text(
        (320, 280),
        "3",
        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 28),
        fill="black",
        anchor="mm",
    )
    q, width = Q_INIT, 0.08
    times, phases = [], set()
    for tick in range(140):
        y = -0.13 + 0.022 * tick / 20
        x = round(project_base_to_uv([BELT_X_CENTER, y, 0.013])[0])
        main = np.zeros((480, 640, 3), dtype=np.uint8)
        main[332:378, x - 15 : x + 16] = [219, 198, 171]
        main[338:354, x - 11 : x + 11] = 244
        main[342:349, x - 3 : x + 3] = 20
        phase = policy.phase
        phases.add(phase)
        result = policy(_obs(q, width, tick, 3, main, np.asarray(wrist)))
        times.append(result["model_inference_s"])
        action = result["actions"][0]
        q = np.asarray(action[:7])
        width = max(0.064, action[7])
        if phase == "CLOSE" and policy.phase_ticks == 1:
            assert abs(fk(q)[0][1] - y) < 0.012
        if policy.phase == "DONE":
            break
    assert {"HOVER_CHECK", "DESCEND", "CLOSE", "LIFT", "BASKET_RELEASE"} <= phases
    assert policy.phase == "DONE" and "INSPECT_MOVE" not in phases
    assert 0 < np.mean(times) < 0.020


def test_unread_return_only_reconsidered_if_a_top_label_appears():
    policy = CTr01Policy()
    policy.perc.register_returned_parcel(0.08, 0.0, confirmed=False)
    for i in range(1, 8):
        t = i * 0.1
        policy.perc.update_tracks([_det(0.08 + 0.022 * t)], t, 3)
    assert policy._pick_candidate(t) is None
    policy.perc.update_tracks([_det(0.08 + 0.022 * 0.8, top=True)], 0.8, 3)
    assert policy._pick_candidate(0.8).status == "unread"


def test_merged_tubes_cannot_create_a_midpoint_grasp():
    main = np.zeros((480, 640, 3), np.uint8)
    main[334:371, 297:343] = [205, 173, 117]
    assert not BeltPerception().detect_belt(main)


def test_real_contact_pair_and_shaded_wrist_ownership():
    perc = BeltPerception()
    for call, kinds in [
        (5, ["tube", "tube"]),
        (51, ["tube", "tube"]),
        (282, ["tube", "tube", "carton"]),
        (491, ["carton", "carton"]),
    ]:
        main, wrist = _images(4, call, _V1_LOGS)
        dets = perc.detect_belt(main)
        assert [d.shape_hint for d in dets] == kinds
        pair = perc.read_wrist_tube_pair(wrist)
        if call == 51:
            np.testing.assert_allclose(
                [d.xy[1] for d in dets], [-0.040, -0.100], atol=0.004
            )
            assert not any(d.has_top_label for d in dets)
            assert pair[0][0] is None and pair[1][0] == 3
            assert pair[1][1] > 0.80 and pair[1][2] > 0.18
            assert perc.read_wrist_top_digit(wrist, aligned=True)[0] == 3
        else:
            assert pair is None
            assert perc.read_wrist_top_digit(wrist, aligned=True)[0] is None
        if call == 282:
            np.testing.assert_allclose(
                [d.xy[1] for d in dets], [0.477, 0.423, -0.301], atol=0.007
            )


def _tube_scene(*centers):
    main = np.zeros((480, 640, 3), np.uint8)
    for y in centers:
        x = round(project_base_to_uv([BELT_X_CENTER, y, 0.013])[0])
        main[334:368, x - 10 : x + 11] = [215, 175, 115]
    return main


def test_real_pair_selects_trailing_tube_and_requires_observed_separation():
    main, wrist = _images(4, 51, _V1_LOGS)
    policy = CTr01Policy()
    q, width = Q_INIT, 0.08
    history = []
    for i in range(160):
        phase = policy.phase
        result = policy(_obs(q, width, i, 3, main, wrist))
        action = result["actions"][0]
        q = np.asarray(action[:7])
        if policy.phase != phase:
            history.append(policy.phase)
        assert action[7] == 0.08
        assert policy.phase not in ("DESCEND", "CLOSE")
        if policy.phase == "SEPARATE_SWEEP":
            target = min(policy.perc.tracks, key=lambda t: t.y)
            other = max(policy.perc.tracks, key=lambda t: t.y)
            assert target.track_id == policy.active_track_id
            assert target.status == "target" and not other.digit_votes
            assert fk(q)[0][1] > (target.y + other.y) / 2
        if phase == "SEPARATE_RETREAT" and policy.phase == "WAIT":
            break
    assert "SEPARATE_SWEEP" in history and policy.phase == "WAIT"
    # Counterfactual contact response only. No post-action RGB was recorded.
    # Only the other tube moved. No wrist label is available after the roll.
    main = _tube_scene(-0.100, 0.012)
    for tick in range(i + 1, i + 110):
        phase = policy.phase
        result = policy(_obs(q, width, tick, 3, main))
        action = result["actions"][0]
        q, width = np.asarray(action[:7]), max(0.05, action[7])
        if phase != policy.phase:
            history.append(policy.phase)
        if policy.phase == "CLOSE":
            assert abs(fk(q)[0][1] + 0.100) < 0.010
        if policy.phase == "DONE":
            break
    assert {"DESCEND", "CLOSE", "LIFT", "BASKET_RELEASE", "DONE"} <= set(history)


def test_late_intercept_requires_room_to_close():
    policy = CTr01Policy()
    for i in range(12):
        t = i / 10
        policy.perc.update_tracks([_det(0.31 + 0.022 * t)], t, 1)
    assert policy._pick_candidate(t) is not None
    policy.perc.tracks[0].y = 0.39
    assert policy._pick_candidate(t) is None
    q = Q_INIT
    for z in (0.21, 0.135, 0.010, 0.235):
        xyz = [BELT_X_CENTER, 0.36, z]
        q = solve_ik(q, xyz)
        tcp, rot, _ = fk(q)
        assert np.linalg.norm(tcp - xyz) < 0.005 and rot[2, 2] < -0.995


def test_return_avoids_incoming_parcel_and_no_occupied_fallback():
    policy = CTr01Policy()
    policy.inspect_votes = {4: 2.0}
    policy.perc.update_tracks([_det(0.04)], 0, 2)
    assert policy._choose_return_y(0) != 0.24
    policy.perc.update_tracks([_det(y) for y in (-0.22, 0.04, 0.26)], 0.1, 2)
    assert policy._choose_return_y(0.1) is None


def test_returned_skip_cannot_attach_to_new_arrival():
    perc = BeltPerception()
    perc.register_returned_parcel(0.0, 0)
    perc.update_tracks([_det(-0.055)], 1.0, 3)
    assert min(perc.tracks, key=lambda tr: tr.y).status == "unknown"


@pytest.mark.parametrize("digit", range(1, 7))
def test_rotated_curved_held_print(digit):
    source = Image.new("L", (64, 64), 155)
    ImageDraw.Draw(source).text(
        (32, 32),
        str(digit),
        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 26),
        fill=10,
        anchor="mm",
    )
    # Render the ink on a shaded cylinder, off the central meridian.
    x = np.arange(-32, 32)
    theta = np.arcsin(np.clip(x / 24, -1, 1))
    col = np.rint(32 + 24 * (theta - 0.65)).astype(int).clip(0, 63)
    perc = BeltPerception()
    face = np.array([0.69, 0, 0.28])
    u, v = np.rint(project_base_to_uv(face)[:2]).astype(int)
    for angle in (35, 135, 260):
        flat = np.asarray(source.rotate(angle, resample=Image.BILINEAR, fillcolor=155))
        main = np.zeros((480, 640, 3), np.uint8)
        curved = flat[:, col] * (1 - 0.35 * (x / 32) ** 2)
        main[v - 32 : v + 32, u - 32 : u + 32] = curved[:, :, None]
        assert perc.read_held_parcel_digit(main, face, tube=True)[0] == digit


@pytest.mark.parametrize("visible_pose", [0, 1, 2, 3])
def test_tube_held_views_allow_a_label_visible_from_only_one_side(visible_pose):
    policy = CTr01Policy()
    policy(_obs(target=5))
    policy.active_shape = "tube"
    policy.phase = "INSPECT_MOVE"
    q = Q_INSPECT
    poses = []
    for tick in range(1, 145):
        main = Image.new("RGB", (640, 480), (60, 60, 60))
        if policy.phase == "INSPECT_READ":
            tcp, rotation, _ = fk(q)
            assert np.max(np.abs(q - policy.inspect_pose)) < 0.06
            if not poses or not np.allclose(poses[-1], policy.inspect_pose):
                poses.append(policy.inspect_pose)
            if len(poses) - 1 == visible_pose:
                u, v, _ = project_base_to_uv(tcp + 0.025 * rotation[:, 2])
                draw = ImageDraw.Draw(main)
                draw.rectangle((u - 15, v - 15, u + 15, v + 15), fill=(150,) * 3)
                draw.text(
                    (u, v),
                    "5",
                    font=ImageFont.truetype("DejaVuSans-Bold.ttf", 20),
                    anchor="mm",
                    fill="black",
                )
        result = policy(_obs(q, 0.05, tick, 5, np.asarray(main)))
        q = np.array(result["actions"][0][:7])
        assert np.all((q >= Q_LO_SAFE) & (q <= Q_HI_SAFE))
        if policy.phase in ("DONE", "RETURN_HOVER"):
            break
    assert policy.phase == "DONE"
    assert len(poses) >= 2 and poses[0] is Q_INSPECT and poses[1] is Q_INSPECT_HIGH
    if visible_pose >= 2:
        assert len(poses) == 4 and poses[2][4] * poses[3][4] < 0


def test_inspection_timeout_and_incoming_return_never_trigger_blind_actions():
    policy = CTr01Policy()
    policy(_obs())
    policy.phase = "INSPECT_MOVE"
    policy.phase_ticks = 45
    policy(_obs(Q_INIT, 0.05, 1))
    assert policy.phase != "INSPECT_READ"
    policy.phase = "RETURN_PLACE"
    policy.return_y = 0.20
    policy.phase_ticks = 32
    q = solve_ik(Q_INIT, [BELT_X_CENTER, 0.20, 0.10])
    result = policy(_obs(q, 0.05, 2, main=_tube_scene(0.09)))
    assert policy.phase != "RETURN_OPEN" and result["actions"][0][7] == 0
    q_next = np.array(policy(_obs(q, 0.05, 3))["actions"][0][:7])
    assert fk(q_next)[0][2] > fk(q)[0][2]
    assert abs(fk(q_next)[0][1] - 0.20) < 0.01


@pytest.mark.parametrize("digit", range(1, 7))
def test_contact_reads_are_owned_by_body_on_either_side(digit):
    for side in (0, 1):
        wrist = Image.new("RGB", (640, 480), (65, 65, 65))
        draw = ImageDraw.Draw(wrist)
        centers = (301, 339)
        for x in centers:
            draw.rectangle((x - 15, 155, x + 15, 270), fill=(215, 175, 105))
        x = centers[side]
        draw.rectangle((x - 13, 197, x + 13, 225), fill=(219,) * 3)
        draw.text(
            (x, 211),
            str(digit),
            font=ImageFont.truetype("DejaVuSans-Bold.ttf", 22),
            fill="black",
            anchor="mm",
        )
        policy = CTr01Policy()
        for tick in range(3):
            policy(
                _obs(
                    tick=tick,
                    target=digit,
                    main=_tube_scene(-0.03, 0.03),
                    wrist=np.asarray(wrist),
                )
            )
        tracks = sorted(policy.perc.tracks, key=lambda t: -t.y)
        assert tracks[side].status == "target" and not tracks[1 - side].digit_votes


def test_single_exposure_prioritizes_inspection_but_cannot_confirm_identity():
    main, wrist = _images(4, 51, _V1_LOGS)
    policy = CTr01Policy()
    # Begin on the leading tube. Only one image of the neighbour has ink.
    for tick in range(11):
        policy(_obs(tick=tick, target=3, main=main))
    assert policy.phase == "HOVER_CHECK"
    lead, trail = sorted(policy.perc.tracks, key=lambda tr: -tr.y)
    assert policy.active_track_id == lead.track_id
    for tick in range(11, 15):
        obs = _obs(tick=tick, target=3, main=main, wrist=wrist)
        obs["image_sim_time_s"] = 0.55
        policy(obs)
    assert trail.status == "unknown" and trail.digit_votes == {3: 1.0}
    assert policy.active_track_id == trail.track_id and policy.active_needs_inspect
    assert not lead.digit_votes


def test_moving_contact_without_separation_never_closes_or_pushes_forever():
    policy = CTr01Policy()
    q = Q_INIT
    attempts = 0
    for tick in range(120):
        t = tick * 0.1
        mid = -0.07 + 0.022 * t
        x = round(project_base_to_uv([BELT_X_CENTER, mid, 0.013])[0])
        main = np.zeros((480, 640, 3), np.uint8)
        main[334:368, x - 22 : x + 23] = [215, 175, 115]
        main[334:368, x - 2 : x + 2] = [156, 123, 83]
        phase = policy.phase
        result = policy(_obs(q, tick=2 * tick, main=main))
        cmd = result["actions"][0]
        q = q + 0.6 * (np.asarray(cmd[:7]) - q)
        if policy.phase == "SEPARATE_SWEEP" and policy.phase != phase:
            attempts += 1
        assert cmd[7] == 0.08 and policy.phase not in ("DESCEND", "CLOSE")
    assert attempts == 2 and policy.phase == "WAIT"


def test_marginal_or_conflicting_wrist_reads_cannot_skip_or_route():
    policy = CTr01Policy()
    policy.target_num = 4
    tr = TrackedParcel(1, BELT_X_CENTER, 0, 0)
    for _ in range(5):
        policy._record_wrist(tr, (2, 0.64, 0.10))
    assert tr.status == "unknown" and not tr.digit_votes
    for digit in (4, 5, 5):
        policy._record_wrist(tr, (digit, 0.90, 0.23))
    assert tr.status == "unknown"


@pytest.mark.parametrize("color", [(205, 173, 117), (219, 198, 171)])
def test_unresolved_merge_blocks_grasp_and_return(color):
    policy = CTr01Policy()
    main = np.zeros((480, 640, 3), np.uint8)
    x = round(project_base_to_uv([BELT_X_CENTER, 0.24, 0.013])[0])
    main[334:371, x - 29 : x + 29] = color
    assert not policy.perc.detect_belt(main)
    assert not policy._return_clear(0.24, 1.5)
    assert policy._return_clear(-0.20, 1.5)


def test_separation_stops_on_missing_pair_before_contact():
    policy = CTr01Policy()
    main, wrist = _images(4, 51, _V1_LOGS)
    q = Q_INIT
    for tick in range(40):
        action = policy(_obs(q, 0.08, tick, 3, main, wrist))["actions"][0]
        q = np.array(action[:7])
        if policy.phase == "SEPARATE_LOWER":
            break
    assert policy.phase == "SEPARATE_LOWER"
    policy(_obs(q, 0.08, tick + 1, 3))
    assert policy.phase == "SEPARATE_RETREAT" or policy.phase == "WAIT"
