"""Local visible-label fixture. No Isaac files or hidden identities are used by the policy."""

import cv2
import numpy as np
from .parcel_binding import Camera

PROMPT = "Pick out parcel {}, place it in the basket, and return other inspected parcels to the conveyor."
Q = [0, -0.569, 0, -2.81, 0, 3.037, 0.741, 0.08]
COLORS = [
    (60, 162, 205),
    (207, 135, 62),
    (57, 158, 106),
    (175, 119, 209),
    (192, 72, 74),
    (186, 172, 128),
]


def frame(digits=(3, 1, 2, 4), offset=0.0, perspective=False):
    rgb = np.full((480, 960, 3), 34, np.uint8)
    depth = np.full((480, 960), 0.8, np.float32)
    cam = Camera(
        [[900, 0, 480], [0, 900, 240], [0, 0, 1]],
        [[0, 1, 0, 0.47], [1, 0, 0, 0], [0, 0, -1, 0.8], [0, 0, 0, 1]],
    )
    truth = {}
    for i, digit in enumerate(digits):
        x = round(480 + (i - (len(digits) - 1) * 0.5) * 138 + offset * 1200)
        y = 175 + 120 * (i % 2)
        truth[digit] = cam.unproject((x, y), 0.75)
        local = np.full((101, 109, 3), COLORS[i], np.uint8)
        size = cv2.getTextSize(str(digit), 0, 2, 4)[0]
        cv2.putText(
            local,
            str(digit),
            (54 - size[0] // 2, 50 + size[1] // 2),
            0,
            2,
            (249, 249, 249) if i % 2 else (16, 16, 16),
            4,
            cv2.LINE_AA,
        )
        if perspective:
            m = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [108, 0], [0, 100], [108, 100]]),
                np.float32([[4, 6], [108, 0], [0, 99], [103, 96]]),
            )
            local = cv2.warpPerspective(local, m, (109, 101), borderValue=(34, 34, 34))
            local = np.uint8(
                local.astype(float) * np.linspace(0.76, 1, 109)[None, :, None]
            )
        rgb[y - 50 : y + 51, x - 54 : x + 55] = local
        depth[y - 50 : y + 51, x - 54 : x + 55] = 0.75
    return rgb, depth, cam, truth


def observation(digit, rgb, depth, cam):
    return dict(
        env_id=0,
        episode_id="test",
        request_id=int(digit),
        first=True,
        state=Q,
        main_rgb=rgb,
        wrist_rgb=rgb,
        prompt=PROMPT.format(digit),
        main_depth=depth,
        intrinsics=cam.K.tolist(),
        base_from_camera=cam.base_from_camera.tolist(),
        state_sim_time_s=0.0,
        image_sim_time_s=0.0,
    )


def rendered(standard=False):
    import mujoco as mj

    xml = [
        '<mujoco><visual><global offwidth="960" offheight="480"/><headlight ambient=".6 .6 .6" diffuse=".4 .4 .4"/></visual><worldbody><camera name="eye" pos=".47 0 .8" xyaxes="0 1 0 -1 0 0" fovy="29.862834"/><geom type="box" size=".2 .43 .01" pos=".47 0 -.01" rgba=".12 .15 .19 1"/>'
    ]
    if standard:
        xml[0] = (
            xml[0]
            .replace(
                'pos=".47 0 .8" xyaxes="0 1 0 -1 0 0" fovy="29.862834"',
                'pos="1.91 0 .698" xyaxes="0 1 0 -1 0 3" fovy="42"',
            )
            .replace('pos=".47 0 -.01"', 'pos=".66 0 -.022"')
        )
    truth = {}
    for i, n in enumerate([3, 1, 2, 4]):
        x, y = 0.47 + (0.055 if i % 2 == 0 else -0.055), (i - 1.5) * 0.152
        if standard:
            x = 0.66
        z = 0.038 if standard else 0.05
        truth[n] = np.array([x, y, z])
        color = " ".join(str(v / 255) for v in COLORS[i])
        xml.append(
            f'<geom type="box" size=".05 .055 .025" pos="{x} {y} {z - 0.025}" rgba="{color} 1"/>'
        )
        mask = cv2.putText(
            np.zeros((68, 68), np.uint8), str(n), (13, 55), 0, 2, 255, 5, cv2.LINE_8
        )
        for v, row in enumerate(mask):
            bounds = np.nonzero(np.diff(np.r_[0, row > 127, 0]))[0]
            for a, b in bounds.reshape(-1, 2):
                xml.append(
                    f'<geom type="box" size=".00052 {(b - a) * 0.0005} .00015" pos="{x + (v - 34) * 0.001} {y + ((a + b) / 2 - 34) * 0.001} {z + 0.0001}" rgba=".04 .04 .04 1"/>'
                )
    m = mj.MjModel.from_xml_string("".join(xml) + "</worldbody></mujoco>")
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    with mj.Renderer(m, height=480, width=640 if standard else 960) as r:
        r.update_scene(d, camera="eye")
        rgb = r.render()
        r.enable_depth_rendering()
        depth = r.render()
    return rgb, depth, Camera.standard(rgb.shape) if standard else frame()[2], truth
