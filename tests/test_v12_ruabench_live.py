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
_V2_LOGS = _LOGS.parents[1] / "rsi-v13/ctr01_v2_diag"


def _diag_run(mode, version="v3"):
    folder = _V2_LOGS.with_name(f"ctr01_{version}_s42_diag") / f"{mode}_C-TR-01_seed_42"
    if not folder.is_dir():
        pytest.skip(f"Local RUABench {version} diagnostic capture unavailable")
    with (folder / "trace.jsonl").open() as stream:
        rows = {r["call"]: r for r in map(json.loads, stream)}
    return folder, rows


def _diag_images(folder, row):
    return tuple(
        np.asarray(
            Image.open(folder / "frames" / f"{row['keyframe']}_{cam}.png").convert(
                "RGB"
            )
        )
        for cam in ("main", "wrist")
    )


def _images(run, call, logs=_LOGS):
    folder = logs / f"seed_{run}" / "frames"
    if not folder.is_dir():
        pytest.skip("Local RUABench failure capture unavailable")
    paths = sorted(folder.glob(f"call{call:04d}_*.png"))
    assert len(paths) == 2 and paths[0].stem.endswith("_main")
    return tuple(np.array(Image.open(path).convert("RGB")) for path in paths)


def _v2_frame(run, call, camera="main"):
    folder = _V2_LOGS / run / "frames"
    if not folder.is_dir():
        pytest.skip("Local RUABench diagnostic capture unavailable")
    (path,) = folder.glob(f"call{call:04d}_*_{camera}.png")
    return np.array(Image.open(path).convert("RGB"))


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
    width = 0.064
    for tick in range(1, 100):
        phase = policy.phase
        phases.append(phase)
        # Static captured view, fresh timestamps, ideal joint feedback.
        result = policy(_obs(q, width, tick, 2, main, wrist))
        width = max(0.064, result["actions"][0][7])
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
    policy(_obs(Q_INSPECT, 0.045, 86))
    assert policy.phase == "BASKET_HOVER"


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
    if _V2_LOGS.is_dir():
        for run, calls in [
            ("offline_seed_42", [10, 141]),
            ("rt_seed_42_pass", [5, 66, 124]),
            ("rt_dev_seed_4", [6, 57, 108, 280, 490]),
        ]:
            frames += [(_v2_frame(run, i), _v2_frame(run, i, "wrist")) for i in calls]
    for version in ("v3", "v4"):
        if not _V2_LOGS.with_name(f"ctr01_{version}_s42_diag").is_dir():
            continue
        for mode in ("realtime", "offline"):
            folder, rows = _diag_run(mode, version)
            frames += [
                _diag_images(folder, row)
                for row in rows.values()
                if row.get("keyframe")
                and (folder / "frames" / f"{row['keyframe']}_main.png").is_file()
            ]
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
    assert 0 < np.mean(timings) < 0.015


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
    assert 0 < np.mean(times) < 0.015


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
    width = 0.05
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
        result = policy(_obs(q, width, tick, 5, np.asarray(main)))
        width = max(0.05, result["actions"][0][7])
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
    policy(_obs(Q_INIT, 0.05, 46))
    assert policy.phase == "INSPECT_MOVE" and policy.inspect_pose is Q_INSPECT
    policy(_obs(Q_INIT, 0.05, 92))
    assert policy.phase == "INSPECT_MOVE" and policy.inspect_pose is Q_INSPECT_HIGH
    policy._transition("RETURN_PLACE")
    policy.return_y = 0.20
    q = solve_ik(Q_INIT, [BELT_X_CENTER, 0.20, 0.10])
    result = policy(_obs(q, 0.05, 93, main=_tube_scene(0.09)))
    assert policy.phase != "RETURN_OPEN" and result["actions"][0][7] == 0
    q_next = np.array(policy(_obs(q, 0.05, 94))["actions"][0][:7])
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


@pytest.mark.parametrize("traffic", ["clear", "occluded", "incoming"])
def test_return_place_does_not_track_held_carton_as_belt_traffic(traffic):
    policy = CTr01Policy()
    y = 0.24
    q = solve_ik(Q_INIT, [BELT_X_CENTER, y, 0.175])
    policy(_obs(q, 0.064))
    policy.phase = "RETURN_HOVER"
    policy.return_y = y
    policy(_obs(q, 0.064, 1))
    assert policy.phase == "RETURN_PLACE"

    # The low front edge of the held carton enters the grazing belt ROI.
    # Projecting those pixels onto the belt yields a spurious y near +0.27.
    q = solve_ik(q, [BELT_X_CENTER, y, 0.12])
    u, v, _ = project_base_to_uv([BELT_X_CENTER + 0.09, y, 0.10])
    main = np.zeros((480, 640, 3), np.uint8)
    main[round(v) - 30 : round(v) + 1, round(u) - 15 : round(u) + 16] = [219, 198, 171]
    (ghost,) = policy.perc.detect_belt(main)
    assert ghost.xy[1] == pytest.approx(y + 0.03, abs=0.008)
    if traffic == "occluded":
        # A prior track behind the hand still obstructs the slot.
        policy.perc.update_tracks([_det(y - 0.04)], 0.075, 1)
    elif traffic == "incoming":
        main = np.maximum(main, _tube_scene(y - 0.11))
    action = policy(_obs(q, 0.064, 2, main=main))["actions"][0]
    assert action[7] == 0
    if traffic != "clear":
        assert policy.phase == "RETURN_RAISE"
        assert any(tr.y < y for tr in policy.perc.tracks)
        return
    assert policy.phase == "RETURN_PLACE" and not policy.perc.tracks
    for tick in range(3, 15):
        action = policy(_obs(action[:7], 0.064, tick))["actions"][0]
        if policy.phase == "RETURN_OPEN":
            break
    assert policy.phase == "RETURN_OPEN"


def test_return_open_waits_for_measured_release_and_prevents_repick():
    policy = CTr01Policy()
    y = 0.16
    q = solve_ik(Q_INIT, [BELT_X_CENTER, y, policy.params.z_return_place])
    policy(_obs(q, 0.064))
    policy.phase = "RETURN_OPEN"
    policy.return_y = y
    policy.inspect_votes = {4: 2.0}
    for tick in range(1, 17):
        action = policy(_obs(q, 0.064, tick))["actions"][0]
        assert action[7] == 0.08 and policy.phase == "RETURN_OPEN"
        assert not policy.perc.tracks
    for tick in range(17, 50):
        action = policy(_obs(q, 0.08, tick))["actions"][0]
        q = action[:7]
        if policy.phase == "WAIT":
            break
    assert policy.phase == "WAIT"
    (returned,) = policy.perc.tracks
    assert returned.status == "inspected_skip"
    # Brief loss behind the retreating fingers must not erase the verdict.
    for i in range(1, 25):
        t = (tick + i) / 20
        dets = [] if i <= 8 else [_det(y + 0.022 * (t - 0.85))]
        policy.perc.update_tracks(dets, t, 1)
        assert policy._pick_candidate(t) is None
    (seen,) = policy.perc.tracks
    assert seen.status == "inspected_skip" and seen.settled(t)


@pytest.mark.parametrize(
    "run,call", [("offline_seed_42", 141), ("rt_seed_42_pass", 66)]
)
def test_contact_preserves_known_carton_and_separate_incoming_tube(run, call):
    perc = BeltPerception()
    perc.update_tracks([_det(0.15, top=True), _det(0.09, "tube")], 0, 2)
    carton = perc.tracks[0]
    carton.status = "skip"
    dets = perc.detect_belt(_v2_frame(run, call))
    assert [d.shape_hint for d in dets] == ["carton", "tube", "tube"]
    perc.update_tracks(dets, 0.2, 2)
    assert len(perc.tracks) == 3 and not carton.missed_frames
    assert carton.status == "skip" and abs(carton.y - 0.16) < 0.01


def test_three_touching_bodies_and_partial_wrist_digit():
    perc = BeltPerception()
    # The rightmost wrist tube is clear of both neighbors.
    main = _v2_frame("rt_seed_42_pass", 124)
    wrist = _v2_frame("rt_seed_42_pass", 124, "wrist")
    assert perc.read_wrist_top_digit(wrist, aligned=True)[0] == 2
    assert [d.shape_hint for d in perc.detect_belt(main)] == ["carton", "tube", "tube"]
    # Synthetic triple with narrow dark seams, including a carton.
    cluster = _tube_scene(-0.054, 0.0)
    cluster[334:368, 333:362] = [219, 198, 171]
    dets = perc.detect_belt(cluster)
    assert [d.shape_hint for d in dets] == ["carton", "tube", "tube"]
    np.testing.assert_allclose([d.xy[1] for d in dets], [0.062, 0, -0.054], atol=0.006)
    assert not perc.obstacles
    pair = perc.read_wrist_tube_pair(_v2_frame("rt_dev_seed_4", 57, "wrist"))
    assert pair[0][0] is None and pair[1][0] == 3
    assert pair[1][1] >= 0.70 and pair[1][2] >= 0.12
    hidden = perc.read_wrist_tube_pair(_v2_frame("rt_dev_seed_4", 108, "wrist"))
    assert all(reading[0] is None for reading in hidden)


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_close_and_open_follow_sim_time_not_callback_count(stride):
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, [BELT_X_CENTER, 0.0, 0.01])
    policy(_obs(q))
    policy._transition("CLOSE")
    for tick in range(stride, 13, stride):
        for _ in range(2):  # HTTP duplicate at the same simulation time
            policy(_obs(q, 0.05, tick))
        assert policy.phase == ("CLOSE" if tick < 12 else "LIFT")
    policy._transition("BASKET_RELEASE")
    for tick in range(stride, 13, stride):
        policy(_obs(q, 0.08, 12 + tick))
        assert policy.phase == ("BASKET_RELEASE" if tick < 10 else "BASKET_RETREAT")
        if tick >= 10:
            break


@pytest.mark.parametrize("stride", [1, 2])
def test_stale_or_future_images_cannot_vote_or_refresh_tracks(stride):
    policy = CTr01Policy()
    policy(_obs())
    main, wrist = _images(4, 51, _V1_LOGS)
    for tick in range(20, 40, stride):
        obs = _obs(tick=tick, main=main, wrist=wrist)
        obs["image_sim_time_s"] += -0.40 if tick < 32 else 0.50
        policy(obs)
    assert not policy.perc.tracks
    policy(_obs(tick=40, main=main, wrist=wrist))
    assert len(policy.perc.tracks) == 2


@pytest.mark.parametrize("stride,width", [(1, 0.075), (2, 0.0787)])
def test_compliant_contact_sweeps_and_reacquires_only_after_clearance(stride, width):
    main = _v2_frame("rt_dev_seed_4", 57)
    wrist = _v2_frame("rt_dev_seed_4", 57, "wrist")
    policy = CTr01Policy()
    q = Q_INIT
    for i in range(0, 100, stride):
        action = policy(_obs(q, 0.08, i, 3, main, wrist))["actions"][0]
        q = np.array(action[:7])
        if policy.phase == "SEPARATE_LOWER":
            break
    assert policy.phase == "SEPARATE_LOWER" and policy.sweep_direction == 1
    # A loaded fingertip bottoms out above the commanded 27 mm (v2 TCP
    # 39-42 mm). Also model a 6 mm lateral offset and a lagging servo.
    start_y = policy.sweep_y
    q = solve_ik(q, [BELT_X_CENTER + 0.006, start_y, 0.039])
    phases = set()
    for tick in range(i + stride, i + 100, stride):
        phase = policy.phase
        action = policy(_obs(q, width, tick, 3, main, wrist))["actions"][0]
        phases.add(policy.phase)
        assert action[7] == 0.08
        if phase == "SEPARATE_SWEEP" and policy.phase == "SEPARATE_RETREAT":
            assert fk(q)[0][1] - start_y >= 0.042
        if policy.phase == "SEPARATE_SWEEP":
            y = fk(q)[0][1] * 0.4 + fk(action[:7])[0][1] * 0.6
            q = solve_ik(q, [BELT_X_CENTER + 0.006, y, 0.039])
        else:
            q = np.array(action[:7])
        if policy.phase == "WAIT":
            break
    assert {"SEPARATE_SWEEP", "SEPARATE_RETREAT", "WAIT"} <= phases
    assert policy.sweep_offset == pytest.approx(policy.params.separate_distance)
    assert policy._pick_candidate(tick / 20) is None
    freed = _tube_scene(-0.085, 0.027)
    for j in range(tick + stride, tick + 100, stride):
        action = policy(_obs(q, 0.08, j, 3, freed))["actions"][0]
        q = np.array(action[:7])
        if policy.phase == "CLOSE":
            break
    assert policy.phase == "CLOSE" and policy.active_is_known_target
    assert fk(q)[0][1] == pytest.approx(-0.085, abs=0.010)


def _touching_cluster():
    main = np.zeros((480, 640, 3), np.uint8)
    main[333:370, 285:331] = [215, 175, 115]
    main[333:370, 331:361] = [219, 198, 171]
    for seam in (307, 331):
        # Dark, but still part of one warm connected component.
        main[333:370, seam - 1 : seam + 2] = [151, 120, 75]
    return main


def test_connected_cluster_only_sweeps_outward_and_rechecks_the_gap():
    policy = CTr01Policy()
    main = _touching_cluster()
    dets = policy.perc.detect_belt(main)
    assert [d.shape_hint for d in dets] == ["carton", "tube", "tube"]
    np.testing.assert_allclose([d.xy[1] for d in dets], [0.058, 0, -0.054], atol=0.006)
    q = Q_INIT
    swept = False
    for tick in range(100):
        phase = policy.phase
        action = policy(_obs(q, tick=tick, main=main))["actions"][0]
        q = np.array(action[:7])
        if not tick:
            policy.perc.tracks[0].status = "skip"
        if policy.phase == "SEPARATE_SWEEP":
            swept = True
            assert policy.sweep_direction == -1
        assert action[7] == 0.08
        if phase == "SEPARATE_RETREAT" and policy.phase == "WAIT":
            break
    assert swept and policy.phase == "WAIT"
    assert policy._pick_candidate(tick / 20) is None


def test_contact_guards_reject_compression_or_high_stall():
    for width, z in [(0.065, 0.039), (0.0787, 0.060)]:
        policy = CTr01Policy()
        q = solve_ik(Q_INIT, [BELT_X_CENTER, 0, z])
        policy(_obs(q))
        policy._transition("SEPARATE_LOWER")
        policy.sweep_direction = 1
        for tick in range(1, 66):
            result = policy(_obs(q, width, tick))
            assert result["actions"][0][7] == 0.08
            assert policy.phase != "SEPARATE_SWEEP"
            if policy.phase == "SEPARATE_RETREAT":
                break
        assert policy.phase == "SEPARATE_RETREAT" and policy.sweep_offset == 0


def _belt_sample(row):
    # The logger records filtered state-time centers, not the raw detections.
    # Undo the last exposure-to-state propagation for this proxy measurement.
    return [
        _det(t["y"] - row["image_age_s"] * t["vy"], t["shape"], t["top"])
        for t in row["tracks"]
        if not t["missed"]
    ]


@pytest.mark.parametrize(
    "mode,start,align,end", [("realtime", 75, 89, 146), ("offline", 154, 176, 291)]
)
def test_v3_incoming_tube_blocks_mixed_push_then_gets_own_sweep(
    monkeypatch, mode, start, align, end
):
    folder, rows = _diag_run(mode)
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, [0.48, 0, 0.30])
    detect = policy.perc.detect_belt
    captures = {c: _diag_images(folder, rows[c]) for c in (start, align, align + 1)}
    for main, wrist in captures.values():
        carton, tube, incoming = detect(main)
        assert [carton.shape_hint, tube.shape_hint, incoming.shape_hint] == [
            "carton",
            "tube",
            "tube",
        ]
        assert 0.060 < carton.xy[1] - tube.xy[1] < 0.070
        assert tube.xy[1] - incoming.xy[1] > 0.30
        assert policy.perc.read_wrist_tube_pair(wrist) is None
    # Supply the established skip and one second of motion. Images after
    # the first aborted alignment are missing, including the later OCR.
    first = next(c for c, r in rows.items() if r["t"] >= rows[start]["t"] - 1.0)
    policy(_obs(q, tick=1, target=2))
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: measurements)
    phases = []
    for c in range(first, end + 1):
        row = rows[c]
        main, wrist = captures.get(c, (None, None))
        measurements = detect(main) if main is not None else _belt_sample(row)
        obs = _obs(q, tick=round(row["t"] * 20), target=2, main=main, wrist=wrist)
        obs["image_sim_time_s"] -= row["image_age_s"] if row["fresh"] else 1
        action = policy(obs)["actions"][0]
        if c == first:
            policy.perc.tracks[0].status = "skip"
        if not phases or policy.phase != phases[-1]:
            phases.append(policy.phase)
        assert action[7] == 0.08
        if policy.phase.startswith("SEPARATE_"):
            assert row["t"] > 11.7
            assert (
                policy.active_track_id
                == min(policy.perc.tracks, key=lambda t: t.y).track_id
            )
        q += 0.6 * (np.asarray(action[:7]) - q)
        if policy.phase == "SEPARATE_LOWER":
            break
    assert phases.count("SEPARATE_ALIGN") == 1
    assert phases.count("HOVER_CHECK") == 1
    assert policy.phase == "SEPARATE_LOWER" and policy.sweep_direction == -1
    assert policy.sweep_distance == pytest.approx(0.070)

    # Simulated contact after lowering. Assume the same loaded
    # contact height as v3, finite servo response and 18 mm of lost travel.
    # The displaced tube must earn new votes from an aligned wrist view.
    centers = np.array(sorted(tr.y for tr in policy.perc.tracks))
    belt_vy = policy.active_vy
    t0 = row["t"]
    displacement = 0.0
    width = 0.08
    wrist = _v2_frame("rt_seed_42_pass", 124, "wrist")
    stride = round(row["dt_s"] * 20)
    for tick in range(round(t0 * 20) + stride, round(t0 * 20) + 400, stride):
        elapsed = tick / 20 - t0
        shifted = centers + belt_vy * elapsed
        shifted[0] -= displacement
        measurements = [
            _det(shifted[2]),
            _det(shifted[1], "tube"),
            _det(shifted[0], "tube"),
        ]
        phase = policy.phase
        # The first approach request still sees the aligned hover pose.
        # Supply the same synthetic camera until the arm starts down.
        view = (
            wrist
            if phase == "HOVER_CHECK"
            or (phase == "APPROACH" and policy.phase_ticks == 0)
            else None
        )
        action = policy(_obs(q, width, tick, 2, wrist=view))["actions"][0]
        if phase == "SEPARATE_SWEEP" and policy.phase == "SEPARATE_RETREAT":
            travel = policy.sweep_y + belt_vy * elapsed - fk(q)[0][1]
            assert travel >= 0.063
            displacement = travel - 0.018
        if policy.phase == "CLOSE":
            assert displacement and policy.active_is_known_target
            assert abs(fk(q)[0][1] - shifted[0]) < 0.015
        if policy.phase == "DONE":
            break
        q += 0.6 * (np.asarray(action[:7]) - q)
        if policy.phase in ("SEPARATE_LOWER", "SEPARATE_SWEEP") and fk(q)[0][2] < 0.041:
            q = solve_ik(q, [BELT_X_CENTER, fk(q)[0][1], 0.041])
        width = max(action[7], 0.050)
    assert policy.phase == "DONE" and displacement > 0.04


def test_opening_gap_needs_neither_contact_nor_premature_descent():
    policy = CTr01Policy()
    for i in range(16):
        t = i / 10
        policy.perc.update_tracks(
            [_det(0.075 + 0.030 * t, "tube"), _det(0.022 * t, "tube")], t, 2
        )
        if i == 10:  # 83 mm now, over 85 mm in 0.65 s
            assert policy._pick_candidate(t) is None
            assert not any(policy._clear_to_grasp(tr, t) for tr in policy.perc.tracks)
    candidate = policy._pick_candidate(t)
    assert candidate is not None and policy._clear_to_grasp(candidate, t)


@pytest.mark.parametrize(
    "mode,retreat,stop", [("realtime", 176, 209), ("offline", 343, 400)]
)
def test_v3_reacquire_displaced_tube_without_borrowing_votes(
    monkeypatch, mode, retreat, stop
):
    _, rows = _diag_run(mode)
    policy = CTr01Policy()
    entry = rows[retreat]
    q = solve_ik(Q_INIT, entry["tcp"])
    policy(_obs(q, tick=1, target=2))
    policy.perc.update_tracks(_belt_sample(entry), entry["t"] - 0.1, 2)
    carton, neighbor, moved = policy.perc.tracks
    carton.status, moved.status = "skip", entry["tracks"][-1]["st"]
    moved.digit_votes[2] = 2 if moved.status == "target" else 1
    neighbor.separation_attempts = moved.separation_attempts = 1
    policy.active_track_id, policy.partner_id = moved.track_id, neighbor.track_id
    lower = next(r for r in rows.values() if r["phase"] == "SEPARATE_LOWER")
    pair = lower["tracks"][1:]
    policy.sweep_start_t = lower["t"]
    policy.active_vy = sum(t["vy"] for t in pair) / 2
    policy.sweep_y = (
        sum(t["y"] for t in pair) / 2
        - policy.params.finger_center_y
        + 0.12 * policy.active_vy
    )
    policy.sweep_direction, policy.sweep_offset = -1, entry["sweep_offset_m"]
    policy._transition("SEPARATE_RETREAT")
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: _belt_sample(row))
    selected = False
    for c in range(retreat, stop + 1):
        row = rows[c]
        obs = _obs(q, tick=round(row["t"] * 20), target=2)
        obs["image_sim_time_s"] -= row["image_age_s"] if row["fresh"] else 1
        action = policy(obs)["actions"][0]
        q += 0.6 * (np.asarray(action[:7]) - q)
        if c == retreat:
            assert policy.phase == "WAIT" and not moved.history
        if policy.phase == "HOVER_CHECK":
            selected = True
            observed = min(policy.perc.tracks, key=lambda t: t.y)
            assert observed.track_id == policy.active_track_id != moved.track_id
            assert not observed.digit_votes and policy.active_needs_inspect
            assert fk(q)[0][0] > 0.62
        assert policy.phase not in ("SEPARATE_ALIGN", "CLOSE")
        assert action[7] == 0.08
        if policy.phase == "DESCEND":
            assert mode == "offline" and policy.active_needs_inspect
            break
    assert selected
    if mode == "realtime":
        # The gap closes again on this recorded path. No room for another
        # complete stroke. A fresh parcel is still eligible afterwards.
        assert policy.phase == "WAIT" and policy.active_track_id is None
        monkeypatch.undo()
        for tick in range(440, 460, 2):
            policy(_obs(q, tick=tick, target=2, main=_tube_scene(-0.10)))
        assert policy.phase == "HOVER_CHECK"
    else:
        assert policy.phase == "DESCEND"


def test_v3_offline_release_requires_centered_settled_tube():
    folder, rows = _diag_run("offline")
    metrics = json.loads((folder / "summary.json").read_text())["metrics"]
    assert metrics["score_target_intercepted"] == 35
    assert metrics["score_other_parcels_retained"] == 15
    assert metrics["basket_supported"] == 1 and metrics["inside"] == 0
    policy = CTr01Policy()
    diagonal = (1, -1, 0)
    q = solve_ik(Q_INIT, rows[481]["tcp"], target_y=diagonal)
    policy(_obs(q, 0.0499, 479, 2))
    policy.active_shape = "tube"
    policy._transition("BASKET_LOWER")
    # The camera files stop at call 177. Assume ideal orientation even on
    # the bad path, then simulate a servo that reaches the corrected goal.
    for c in range(481, 513):
        row = rows[c]
        q = solve_ik(q, row["tcp"], target_y=diagonal)
        action = policy(_obs(q, 0.0499, c - 1, 2))["actions"][0]
        assert action[7] == 0 and policy.phase == "BASKET_LOWER"
    width = 0.0499
    for tick in range(512, 580):
        action = policy(_obs(q, width, tick, 2))["actions"][0]
        if policy.phase == "BASKET_RELEASE":
            tcp, rotation, _ = fk(q)
            assert np.linalg.norm(tcp[:2] - BASKET_XY) < 0.005
            assert tcp[2] < 0.020
            assert rotation[:, 1] @ (np.array(diagonal) / np.sqrt(2)) > 0.998
        q += 0.6 * (np.asarray(action[:7]) - q)
        width = max(action[7], 0.0499)
        if policy.phase == "DONE":
            break
    assert policy.phase == "DONE"


def test_tube_rechecks_pose_before_first_open_command():
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, np.r_[BASKET_XY, 0.010], target_y=(1, -1, 0))
    policy(_obs(q, 0.05))
    policy.active_shape = "tube"
    policy._transition("BASKET_LOWER")
    for tick in range(1, 5):
        assert policy(_obs(q, 0.05, tick))["actions"][0][7] == 0
    assert policy.phase == "BASKET_RELEASE"
    drift = solve_ik(q, np.r_[BASKET_XY + 0.01, 0.010], target_y=(1, -1, 0))
    assert policy(_obs(drift, 0.05, 5))["actions"][0][7] == 0
    assert policy.phase == "BASKET_LOWER"
    for tick in range(6, 130):
        assert policy(_obs(drift, 0.05, tick))["actions"][0][7] == 0
        if policy.phase == "BASKET_HOVER":
            break
    assert policy.phase == "BASKET_HOVER"


@pytest.mark.parametrize("stride,response", [(1, 0.4), (2, 0.18)])
def test_v3_tube_stays_centered_through_rim_with_delayed_feedback(stride, response):
    _, rows = _diag_run("offline")
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, rows[481]["tcp"], target_y=(1, -1, 0))
    width = 0.0499
    policy(_obs(q, width, 480, 2))
    policy.active_shape = "tube"
    policy._transition("BASKET_LOWER")
    previous = q
    settled = 0
    for tick in range(480 + stride, 800, stride):
        tcp, rotation, _ = fk(q)
        xy = np.linalg.norm(tcp[:2] - BASKET_XY)
        if tcp[2] <= 0.08:
            assert xy < 0.005 and rotation[2, 2] < -0.998
        if policy.phase == "BASKET_LOWER":
            settled = settled + stride if abs(tcp[2] - 0.010) <= 0.007 else 0
        action = policy(_obs(q, width, tick, 2))["actions"][0]
        if action[7] > 0:
            assert settled >= 3 + stride
        assert policy.phase != "BASKET_HOVER"
        if policy.phase == "DONE":
            break
        q = q + response * (previous - q)
        previous = np.asarray(action[:7])
        width = max(action[7], 0.0499)
    assert policy.phase == "DONE"


@pytest.mark.parametrize("stride,age", [([1], 0), ([2], 1), ([1, 2, 2, 1, 5], 3)])
def test_captured_clear_tube_to_release_under_jitter(stride, age):
    main = _v2_frame("rt_seed_42_pass", 124)
    wrist = _v2_frame("rt_seed_42_pass", 124, "wrist")
    policy = CTr01Policy()
    q, width, tick = Q_INIT, 0.08, 0
    transitions = {}
    for i in range(125):
        phase = policy.phase
        obs = _obs(q, width, tick, 2, main, wrist)
        obs["image_sim_time_s"] = max(0, tick - age) / 20
        action = policy(obs)["actions"][0]
        if policy.phase != phase:
            transitions[policy.phase] = tick
        if policy.phase == "CLOSE":
            assert policy.active_is_known_target
            assert policy.grasp_xy[1] == pytest.approx(0.139, abs=0.006)
        if policy.phase == "DONE":
            break
        q = q + 0.6 * (np.array(action[:7]) - q)
        width = max(0.049, action[7])
        tick += stride[i % len(stride)]
    assert policy.phase == "DONE"
    assert 12 <= transitions["LIFT"] - transitions["CLOSE"] < 12 + max(stride)
    assert (
        10
        <= transitions["BASKET_RETREAT"] - transitions["BASKET_RELEASE"]
        < 10 + max(stride)
    )


def test_hover_ignores_exposures_before_alignment():
    policy = CTr01Policy()
    main = _v2_frame("rt_seed_42_pass", 124)
    wrist = _v2_frame("rt_seed_42_pass", 124, "wrist")
    q = solve_ik(Q_INIT, [BELT_X_CENTER, 0.139, 0.21])
    for tick in range(16):
        # The wrist has just arrived above the trailing tube, but the images
        # still predate arrival. Their timestamps increase and are within budget.
        obs = _obs(Q_INIT if tick < 13 else q, 0.08, tick, 2, main, wrist)
        obs["image_sim_time_s"] = max(0, tick - 3) / 20
        policy(obs)
    assert policy.phase == "HOVER_CHECK"
    assert not any(tr.digit_votes for tr in policy.perc.tracks)


def test_captured_return_slot_with_carton_in_hand_and_belt_traffic():
    policy = CTr01Policy()
    main = _v2_frame("offline_seed_3", 924)
    q = solve_ik(Q_INIT, [BELT_X_CENTER, 0.223, 0.170])
    policy(_obs(q, 0.064, target=2, main=main))
    policy._transition("RETURN_HOVER")
    policy.inspect_votes = {4: 2.0}
    policy.return_y = 0.24
    width = 0.064
    phases = []
    for tick in range(1, 80):
        phase = policy.phase
        action = policy(_obs(q, width, tick, 2, main))["actions"][0]
        q = q + 0.5 * (np.array(action[:7]) - q)
        width = max(action[7], 0.064)
        if phase != policy.phase:
            phases.append(policy.phase)
        if policy.phase == "WAIT":
            break
    assert phases == ["RETURN_PLACE", "RETURN_OPEN", "RETURN_RETREAT", "WAIT"]
    assert [tr.status for tr in policy.perc.tracks] == [
        "unknown",
        "unknown",
        "inspected_skip",
    ]
    assert policy.perc.tracks[-1].y == pytest.approx(0.24, abs=0.015)


def test_late_contact_at_recorded_retreat_does_not_exhaust_sweep_time():
    # Use the two logged endpoints, assuming a down-facing pose. No v2
    # image was saved between them. Model a late contact, then a stalled pad.
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, [0.656, 0.018, 0.137])
    policy(_obs(q, tick=150))
    policy._transition("SEPARATE_LOWER")
    policy.sweep_start_t = 7.50
    policy.sweep_y = -0.024 + policy.params.finger_center_y + 0.12 * 0.022
    policy.sweep_direction = 1
    for tick in range(159, 203, 2):
        y = policy.sweep_y + 0.022 * (tick / 20 - 7.50)
        q = solve_ik(q, [0.662, y, 0.078])
        policy(_obs(q, tick=tick))
    q = solve_ik(q, [0.666, 0.083, 0.039])
    policy(_obs(q, 0.0787, 203))
    assert policy.phase == "SEPARATE_SWEEP"
    for tick in range(205, 246, 2):
        y = policy.sweep_y + 0.022 * (tick / 20 - 7.50)
        q = solve_ik(q, [0.666, y, 0.039])
        action = policy(_obs(q, 0.0787, tick))["actions"][0]
        assert action[7] == 0.08 and policy.sweep_offset <= 0.013
        if policy.phase == "SEPARATE_RETREAT":
            break
    assert policy.phase == "SEPARATE_RETREAT"


def _v4_sample(row, prev):
    # Undo propagation to state time and the 25% prediction blend. Centers
    # in the trace are rounded. A new history starts without any blend.
    detections = _belt_sample(row)
    if prev is not None and row["fresh"]:
        dt = row["t"] - row["image_age_s"] - prev["t"]
        for det, t in zip(detections, prev["tracks"]):
            det.xy[1] += (det.xy[1] - (t["y"] + t["vy"] * dt)) / 3
    return detections


def _v4_sweep(mode, monkeypatch):
    """Drive the policy from incoming tubes through the measured sweep and retreat."""
    folder, rows = _diag_run(mode, "v4")
    policy = CTr01Policy()
    start = next(r["call"] for r in rows.values() if r["t"] >= 11.1)
    retreat = next(r["call"] for r in rows.values() if r["phase"] == "SEPARATE_RETREAT")
    clear = next(c for c in rows if c > retreat and rows[c]["phase"] == "WAIT")
    # Missing early wrist frames. Only inject the two distinct readings
    # which originally changed the trailing tube's verdict, never the echo.
    reads = [c for c, r in rows.items() if start <= c < retreat and r["ocr"][0] == 2][
        :2
    ]
    assert rows[reads[0]]["ocr"] != rows[reads[1]]["ocr"]
    policy(_obs(tick=1, target=2))
    detect = policy.perc.detect_belt
    read_pair = policy.perc.read_wrist_tube_pair
    with monkeypatch.context() as replay:
        replay.setattr(policy.perc, "detect_belt", lambda image: measurements)
        replay.setattr(
            policy.perc,
            "read_wrist_tube_pair",
            lambda image: ((None, 0, 0), tuple(row["ocr"]))
            if c in reads
            else read_pair(image),
        )
        for c in range(start, clear + 1):
            row = rows[c]
            # No joint vectors were logged. Fit a down-facing hand to each
            # measured TCP, refining away the default null-space bias.
            q = solve_ik(Q_INIT, row["tcp"])
            q = solve_ik(q, row["tcp"], q_null=q)
            obs = _obs(q, row["grip_w"], round(row["t"] * 20), 2)
            obs["image_sim_time_s"] -= row["image_age_s"] if row["fresh"] else 1
            if (
                row.get("keyframe")
                and (folder / "frames" / f"{row['keyframe']}_main.png").is_file()
            ):
                obs["main_rgb"], obs["wrist_rgb"] = _diag_images(folder, row)
                measurements = detect(obs["main_rgb"])
                assert [d.shape_hint for d in measurements] == [
                    "carton",
                    "tube",
                    "tube",
                ]
            else:
                measurements = _v4_sample(row, rows[c - 1] if c > start else None)
            action = policy(obs)["actions"][0]
            if c == start:
                carton, neighbor, target = policy.perc.tracks
                carton.status = "skip"  # confirmed before the replay window
            assert action[7] == 0.08 and policy.phase == row["phase"]
            if c >= reads[-1]:
                assert target.status == "target" and not neighbor.digit_votes
    assert policy.sweep_direction == -1 and policy.sweep_offset == pytest.approx(0.070)
    assert not target.history and not neighbor.history
    return policy, rows, clear, q, target


@pytest.mark.parametrize("mode", ["realtime", "offline"])
@pytest.mark.parametrize("delay", [0, 1])
def test_v4_swept_target_keeps_identity_and_intercepts_before_recontact(
    monkeypatch, mode, delay
):
    policy, rows, retreat, q, target = _v4_sweep(mode, monkeypatch)
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: measurements)
    phases = []
    width = 0.08
    commands = [q] * delay
    first_close = None
    for c in range(retreat + 1, retreat + 160):
        row = rows[c]
        obs = _obs(q, width, round(row["t"] * 20), 2)
        obs["image_sim_time_s"] -= row["image_age_s"] if row["fresh"] else 1
        measurements = _v4_sample(row, rows[c - 1] if c > retreat + 1 else None)
        action = policy(obs)["actions"][0]
        if c == retreat + 1:
            assert target in policy.perc.tracks and target.status == "target"
            assert target.y == pytest.approx(row["tracks"][-1]["y"], abs=0.002)
            assert len(target.history) == 1 and not target.settled(row["t"])
        if not phases or phases[-1] != policy.phase:
            phases.append(policy.phase)
            if policy.phase == "DESCEND":
                assert policy.active_track_id == target.track_id
                assert target.settled(row["t"]) and policy._clear_to_grasp(
                    target, row["t"]
                )
            if policy.phase == "CLOSE":
                assert policy.active_is_known_target and not policy.active_needs_inspect
                assert row["tracks"][1]["y"] - row["tracks"][2]["y"] > 0.085
                assert abs(fk(q)[0][1] - row["tracks"][2]["y"]) < 0.015
        if first_close is None and action[7] == 0:
            first_close = row["t"]
            assert policy.phase == "CLOSE"
            assert abs(fk(q)[0][1] - row["tracks"][2]["y"]) < 0.015
        if policy.phase == "DONE":
            break
        commands.append(np.asarray(action[:7]))
        q = q + 0.6 * (commands.pop(0) - q)
        width = max(0.050, action[7])
    assert first_close is not None
    assert phases == [
        "APPROACH",
        "DESCEND",
        "CLOSE",
        "LIFT",
        "BASKET_HOVER",
        "BASKET_LOWER",
        "BASKET_RELEASE",
        "BASKET_RETREAT",
        "DONE",
    ]


def test_v4_fresh_strong_target_starts_approach_without_reusing_one_vote(monkeypatch):
    _, rows = _diag_run("realtime", "v4")
    read = next(r for r in rows.values() if r["ocr"] == [2, 0.834, 0.215])
    assert read["call"] == 177 and rows[185]["ocr"] == read["ocr"]
    policy = CTr01Policy()
    q = solve_ik(Q_INIT, read["tcp"])
    policy(_obs(q, tick=1, target=2))
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: _belt_sample(read))
    for tick in range(340, 354):
        policy(_obs(q, tick=tick, target=2))
        policy.perc.tracks[0].status = "skip"
        if policy.phase == "HOVER_CHECK":
            break
    assert policy.phase == "HOVER_CHECK"
    monkeypatch.setattr(
        policy.perc, "read_wrist_top_digit", lambda *a, **k: tuple(read["ocr"])
    )
    policy(_obs(q, tick=354, target=2))
    assert policy.phase == "APPROACH" and policy.active_needs_inspect
    assert not policy.active_is_known_target
    monkeypatch.setattr(
        policy.perc, "read_wrist_top_digit", lambda *a, **k: (None, 0, 0)
    )
    for tick in range(355, 380):
        action = policy(_obs(q, tick=tick, target=2))["actions"][0]
        q = np.array(action[:7])
        assert policy.last_trace["ocr"][0] is None
        assert policy.phase != "WAIT"
        if policy.phase == "CLOSE":
            break
    assert policy.phase == "CLOSE" and policy.active_needs_inspect


def test_unread_tube_gets_one_wrist_check_without_a_blind_repick():
    policy = CTr01Policy()
    policy(_obs(target=5))
    policy.perc.register_returned_parcel(0.12, 0.0, confirmed=False, shape="tube")
    q = Q_INIT
    phases = []
    for tick in range(1, 110):
        main = _tube_scene(0.12 + 0.022 * tick / 20)
        action = policy(_obs(q, tick=tick, target=5, main=main))["actions"][0]
        q = np.asarray(action[:7])
        assert action[7] == 0.08
        if not phases or policy.phase != phases[-1]:
            phases.append(policy.phase)
    assert phases == ["WAIT", "HOVER_CHECK", "WAIT"]
    assert policy.perc.tracks[0].status == "inspected_skip"


def test_sweep_descent_still_aborts_for_a_closing_neighbor_or_motion_jump():
    policy = CTr01Policy()
    for i in range(7):
        t = i / 10
        target, other = policy.perc.update_tracks(
            [_det(0.022 * t, "tube"), _det(0.12 + 0.022 * t, "tube")], t, 4
        )
    policy.sweep_intercept = True
    policy.phase = "DESCEND"
    assert policy._clear_to_grasp(target, t)
    other.vy = -0.040  # still 120 mm apart but within 85 mm before contact
    assert not policy._clear_to_grasp(target, t)
    other.vy = 0.022
    target.history[-1] = (t, target.y + 0.013)
    assert not policy._clear_to_grasp(target, t)


@pytest.mark.parametrize(
    "problem", ["missing", "extra", "wrong_body", "late", "merged", "short"]
)
def test_sweep_correction_requires_unambiguous_new_pair(monkeypatch, problem):
    policy, rows, retreat, q, target = _v4_sweep("offline", monkeypatch)
    sample = _belt_sample(rows[retreat + 1])
    tick = round(rows[retreat + 1]["t"] * 20)
    if problem == "missing":
        sample.pop(1)
    elif problem == "extra":
        sample.append(_det(0.26, "tube"))
    elif problem == "wrong_body":
        sample[-1].shape_hint = "carton"
    elif problem == "late":
        tick += 8
    elif problem == "merged":
        policy.perc.obstacles = [(0.26, 0.04)]
    elif problem == "short":
        sample[-1].xy[1] -= 0.05
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: sample)
    policy(_obs(q, tick=tick, target=2))
    assert target not in policy.perc.tracks and policy.phase == "WAIT"
    assert not any(t.digit_votes for t in policy.perc.tracks)
    assert policy.swept_pair is None


def test_late_pair_chooses_free_upstream_side_to_keep_both_pickable():
    policy = CTr01Policy()
    for i in range(11):
        y = 0.160 + 0.022 * i / 10
        a, b = policy.perc.update_tracks(
            [_det(y, "tube"), _det(y + 0.055, "tube")], i / 10, 3
        )
    a.status = "target"
    plan = policy._separation_plan(a, b, 1.0)
    assert plan is not None and plan[1] == -1
    for body in (a, b):
        projected = body.y + 4.5 * body.vy - (plan[3] if body is a else 0)
        assert (
            policy.params.grasp_zone_lo_y <= projected <= policy.params.grasp_zone_hi_y
        )
        assert projected + 1.6 * body.vy <= 0.38


def test_v4_offline_weak_held_verdict_requires_another_pose(monkeypatch):
    _, rows = _diag_run("offline", "v4")
    policy = CTr01Policy()
    policy(_obs(target=2))
    policy.active_shape = "tube"
    policy.inspect_pose = Q_INSPECT_HIGH
    policy._transition("INSPECT_READ")
    policy.phase_start_t = rows[487]["t"]
    monkeypatch.setattr(
        policy.perc, "read_held_parcel_digit", lambda *a, **kw: tuple(row["ocr"])
    )
    for c in range(488, 493):
        row = rows[c]
        obs = _obs(Q_INSPECT_HIGH, row["grip_w"], c - 1, 2)
        if not row["fresh"]:
            obs["image_sim_time_s"] -= 0.05
        policy(obs)
    assert policy.phase == "INSPECT_MOVE" and policy.inspect_pose[4] > 0
    # No other face corroborates the weak 4. Do not register a permanent skip.
    for _ in range(2):
        policy.inspect_votes.clear()
        policy._finish_view(row["t"])
    assert policy.phase == "INSPECT_CENTER" and not policy.inspect_votes


@pytest.mark.parametrize("confirmed", [True, False])
def test_v4_offline_fresh_target_after_return(monkeypatch, confirmed):
    _, rows = _diag_run("offline", "v4")
    policy = CTr01Policy()
    policy(_obs(target=2))
    policy._transition("RETURN_OPEN")
    policy.phase_start_t = rows[548]["t"]
    policy.active_shape = "tube"
    policy.return_y = 0.24
    if confirmed:
        policy.inspect_votes = {4: 2.0}
    wrist = _v2_frame("rt_seed_42_pass", 124, "wrist")
    monkeypatch.setattr(policy.perc, "detect_belt", lambda image: detections)
    for c in range(558, 680):
        r = rows[c]
        if c <= 567:
            q = solve_ik(Q_INIT, r["tcp"])
        # Replay the actual release track. For a genuine non-target return,
        # add a distinct reachable target. In the recorded scene the only
        # other tube was already at +569 mm and disappeared on the next frame.
        detections = _belt_sample(r)
        y = detections[-1].xy[1]
        if confirmed and c > 567:
            y -= 0.25
            detections.append(_det(y, "tube"))
        obs = _obs(
            q,
            0.08,
            c - 1,
            2,
            wrist=wrist if policy.phase in ("HOVER_CHECK", "APPROACH") else None,
        )
        if not r["fresh"]:
            obs["image_sim_time_s"] -= 1
        action = policy(obs)["actions"][0]
        if c == 567:
            assert policy.phase == "WAIT"
            (returned,) = policy.perc.tracks
        if policy.phase == "CLOSE":
            assert policy.active_is_known_target and abs(fk(q)[0][1] - y) < 0.015
            assert (policy.active_track_id != returned.track_id) == confirmed
            if confirmed:
                assert returned.status == "inspected_skip"
            break
        q = np.asarray(action[:7])
    assert policy.phase == "CLOSE"
