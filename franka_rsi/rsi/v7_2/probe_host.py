"""Host stepping for support only, with voluntary stop at a control boundary.

The frozen V7/V7.1 engines only terminate on task success, fault or timeout.
Use their exact contact and constraint checks with a fourth completion event.
"""

from collections import deque
import json
import math
import numpy as np
import mujoco as mj
from ..v6 import lever_env as panda
from ..v7 import physics
from ..v7_1 import latch_env


def run(layout, policy):
    if layout["kind"] == "cam_detent":
        from . import cam_detent_env

        return cam_detent_env.run(layout, policy)
    latch = layout["kind"] == "latch"
    model = (latch_env if latch else physics).model_for(layout)
    site, obj = model.site("tcp").id, model.body(layout["kind"]).id
    if latch:
        detent = {model.geom(n).id for n in ("bead", "ball")}
        stop = {model.geom(n).id for n in ("ram", "stop")}
    else:
        state, support = physics._judge(model, layout["kind"])
    fingers = {model.body(n).id for n in ("left_finger", "right_finger")}
    hand = model.site_bodyid[site]
    data = physics._reset(model, layout["start"], site)
    noise = np.random.default_rng(layout["sensor_seed"])
    markers = deque(maxlen=layout["delay"] + 1)
    stationary = np.array([layout["pivot"], layout["start"]])
    for _ in range(5):
        markers.append((stationary + noise.normal(0, layout["noise"], (2, 3))).tolist())
    trace, wrench = [], np.empty(6)
    steps = 0
    peak = tilt = previous = speed = 0.0
    error = -layout["distance"]
    first = None
    touching = False
    reason = "timeout"
    while steps < 650:
        mj.mj_forward(model, data)
        tcp = data.site_xpos[site]
        points = np.array([layout["pivot"], data.xpos[obj]])
        markers.append((points + noise.normal(0, layout["noise"], (2, 3))).tolist())
        pivot, tip = markers[0]
        obs = dict(
            tcp=tcp.tolist(),
            tip=tip,
            pivot=pivot,
            frame="world-point",
            direction=1,
            time=steps / 200,
            goal=0.0,
            gripper=float(data.qpos[7:9].sum()),
            force=previous,
        )
        row = dict(
            obs=obs,
            qpos=data.qpos.tolist(),
            action=None,
            forces_n=[],
            tool_forces_n=[],
            contact_steps=[],
            checks=[],
        )
        trace.append(row)
        action = physics._action(policy(json.loads(json.dumps(obs, allow_nan=False))))
        if action is None:
            reason = "invalid_action"
            break
        row["action"] = action.tolist()
        if np.linalg.norm(action) > physics.MAX_DELTA + 1e-12 or not panda._bounded(
            tcp + action
        ):
            reason = "bounds"
            break
        data.ctrl[:7] = (
            data.qpos[:7]
            + panda._ik_delta(model, data, site, action)
            + data.qfrc_bias[:7] / model.actuator_gainprm[:7, 0]
        )
        data.ctrl[7] = 0.0005 / 0.04 * 255
        previous = 0.0
        for _ in range(10):
            mj.mj_step(model, data)
            steps += 1
            if latch:
                total, tool, _, _, touching, forbidden = latch_env._contacts(
                    model, data, fingers, obj, detent, stop, wrench
                )
                error, speed, angle = (
                    float(data.qpos[9] - layout["distance"]),
                    float(data.qvel[9]),
                    0.0,
                )
                fault = "bounds" if data.qpos[9] <= -0.045 or error >= 0.012 else None
            else:
                total, tool, touching, forbidden = physics._contacts(
                    model, data, fingers, obj, support, wrench
                )
                error, speed, angle, _, fault = state(data, layout)
            row["forces_n"].append(total)
            row["tool_forces_n"].append(tool)
            row["checks"].append([float(error), float(speed), float(angle)])
            if (
                not math.isfinite(total)
                or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()
            ):
                raise ValueError("nonfinite state")
            previous, peak, tilt = (
                max(previous, tool),
                max(peak, total),
                max(tilt, angle),
            )
            if touching:
                row["contact_steps"].append(steps)
            if first is None and tool > 0:
                first = steps
            if total > 15:
                reason = "force_limit"
                break
            if forbidden or data.warning.number.any() or fault:
                reason = "forbidden_collision" if forbidden else fault or "nonfinite"
                break
            mj.mj_kinematics(model, data)
            actual = (
                data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ model.site_pos[site]
            )
            if (
                not panda._bounded(actual)
                or (data.qpos[:7] < model.jnt_range[:7, 0]).any()
                or (data.qpos[:7] > model.jnt_range[:7, 1]).any()
            ):
                reason = "bounds"
                break
        if reason != "timeout":
            break
        if policy.finished:
            reason = "probe_complete"
            break
    return dict(
        safe_success=False,
        reason=reason,
        steps=steps,
        stable_steps=0,
        peak_n=peak,
        tilt_deg=tilt,
        contact=first is not None,
        first_contact=first,
        detached=not touching,
        error_m=float(error),
        velocity_m_s=float(speed),
        trace=trace,
        final_qpos=data.qpos.tolist(),
    )
