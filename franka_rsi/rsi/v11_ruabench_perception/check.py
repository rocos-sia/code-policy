import itertools
import json
import cv2
import numpy as np
from .fixtures import Q, PROMPT, frame, rendered, observation
from .parcel_binding import Tracker, detect
from .http_server_v11 import Policy, kinematics, load


def need(value, msg):
    if not value:
        raise ValueError(msg)


def movement(speed):
    tracker = Tracker()
    errors = []
    origin = frame()[3][2]
    for i in range(21):
        now = i / 20
        rgb, d, c, _ = frame(offset=now * speed)
        b = tracker.bind("抓取 2 号包裹", rgb, d, c, now, 0.3)
        need(b is not None and b.parcel.number == 2, "lost identity")
        errors.append(
            float(
                np.linalg.norm(b.intercept - origin - [0, (now + 0.3) * speed, 0])
                * 1000
            )
        )
    tracker.close()
    err = float(np.linalg.norm(b.velocity - [0, speed, 0]))
    need(err < 0.002 and max(errors[10:]) < 3, "moving accuracy")
    return dict(
        speed_m_s=speed,
        velocity=b.velocity.tolist(),
        error_mm_s=err * 1000,
        frames=21,
        lead_s=0.3,
        intercept_error_mm=errors[-1],
        max_after_half_s_mm=max(errors[10:]),
    )


def check_actions(actions, truth):
    start = kinematics(Q[:7])[0]
    cosines = []
    for i, q in enumerate(actions, 1):
        step = (kinematics(q[:7])[0] - start)[:2]
        direction = (truth[i] - start)[:2]
        need(step @ direction > 0, "wrong direction")
        cosines.append(
            float(step @ direction / (np.linalg.norm(step) * np.linalg.norm(direction)))
        )
    norms = [
        float(np.linalg.norm(np.subtract(a[:7], b[:7])))
        for a, b in itertools.combinations(actions, 2)
    ]
    need(min(norms) > 0.004, "indistinguishable actions")
    return dict(pair_l2_rad=norms, xy_cosines=cosines, actions=actions)


def protocol(rgb, d, cam, truth):
    load()
    from ..v10_ruabench.protocol import local_client
    from .spec import META, CONTRACT
    from policy.vla.base import make_http_vla_policy
    from policy.common.embodiment import PANDA_JOINTS

    policy = Policy()
    try:
        with local_client(policy, False) as (client, kind):
            need(
                client.metadata() == META and client.reset() == {"reset": True},
                "metadata or reset",
            )
            extended = []
            for i in [1, 2, 3]:
                result = client.infer(observation(i, rgb, d, cam))
                extended.append(result["actions"][0])
            wire = []
            for i in [1, 2, 3]:
                client.reset()
                infer = make_http_vla_policy(client, CONTRACT, expected_metadata=META)
                result = infer(
                    dict(
                        robots={
                            "panda": dict(
                                joint_names=PANDA_JOINTS,
                                positions=Q[:7],
                                state=dict(finger_gap=0.08, gripper_max_width_m=0.08),
                            )
                        },
                        frames=dict(external=rgb, wrist=rgb),
                        instruction=PROMPT.format(i),
                        control_hz=20,
                        env_id=0,
                        episode_id="v11",
                        request_id=i,
                        sim_time_s=0.0,
                        captured_sim_time_s=0.0,
                    )
                )
                a = result["arms"]["panda"]["actions"][0]
                wire.append([*a["values"], a["gripper_width_m"]])
            return dict(
                transport=kind,
                metadata=META,
                extended=check_actions(extended, truth),
                rgb_only=check_actions(wire, truth),
            )
    finally:
        policy.close()


def run(output=None):
    if output:
        output.mkdir(parents=True, exist_ok=True)
    rgb, depth, cam, truth = rendered(True)
    if output:
        np.savez_compressed(
            output / "parcel_frame.npz",
            rgb=rgb,
            depth=depth,
            intrinsics=cam.K,
            base_from_camera=cam.base_from_camera,
        )
    report = dict(
        source="local MuJoCo boxes, standard external camera, visible digits; not Isaac",
        movement=[movement(v) for v in (0.022, 0.035)],
        protocol=protocol(rgb, depth, cam, truth),
    )
    for label, (img, d, c, gt) in [
        ("render_rgbd", (rgb, depth, cam, truth)),
        ("render_rgb", (rgb, None, cam, truth)),
        ("synthetic", frame()),
    ]:
        result = []
        for n in [1, 2, 3]:
            bind = Tracker()
            b = bind.bind(PROMPT.format(n), img, d, c)
            need(b is not None, "missing number")
            p = b.parcel
            err = float(np.linalg.norm(p.xyz - gt[n]) * 1000)
            need(err < 15, "position")
            result.append(
                dict(
                    number=n,
                    xyz=p.xyz.tolist(),
                    truth=gt[n].tolist(),
                    error_mm=err,
                    confidence=p.confidence,
                )
            )
            if output and label == "render_rgbd":
                vis = img[184:424, :, ::-1].copy()
                for r in bind.parcels:
                    x, y, w, h = r.bbox
                    col = (110, 250, 100) if r.number == n else (206, 174, 125)
                    cv2.rectangle(
                        vis,
                        (x, y - 184),
                        (x + w, y + h - 184),
                        col,
                        2 if r.number == n else 1,
                    )
                    cv2.putText(
                        vis,
                        str(r.number),
                        (x + 12, y - 196),
                        0,
                        0.6,
                        col,
                        2,
                        cv2.LINE_AA,
                    )
                vis = cv2.copyMakeBorder(
                    vis, 0, 80, 0, 0, cv2.BORDER_CONSTANT, value=(39, 29, 21)
                )
                cv2.putText(
                    vis,
                    f"Pick parcel {n}",
                    (34, 51),
                    0,
                    0.85,
                    (110, 250, 100),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    f"Base XYZ  {p.xyz[0]:.3f}   {p.xyz[1]:+.3f}   {p.xyz[2]:.3f} m     |     {err:.2f} mm",
                    (34, 285),
                    0,
                    0.62,
                    (244, 240, 232),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imwrite(str(output / f"binding-{n}.png"), vis)
            bind.close()
        report[label] = result
    for digits in [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]:
        parcels = detect(*frame(digits, perspective=True)[:3])
        need(
            sorted(p.number for p in parcels if p.number is not None) == digits,
            "digits",
        )
    report["perspective_digits"] = 10
    if output:
        (output / "parcel_binding_report.json").write_text(json.dumps(report, indent=2))
    return report
