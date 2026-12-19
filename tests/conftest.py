"""Offline suite. No local credentials, SDK device discovery or upstream bytecode writes."""

import os
import sys

import pytest

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    from franka_rsi.agent import llm_client
    from franka_rsi.adapters import realsense_camera
    from franka_rsi.web import controller, server

    monkeypatch.setattr(llm_client, "_load_dotenv_into_env", lambda: None)
    monkeypatch.setitem(sys.modules, "franky", None)
    for module in (realsense_camera, controller, server):
        monkeypatch.setattr(module, "list_realsense_devices", lambda: [])


@pytest.fixture
def recorded_fixture():
    """Construct a deterministic, explicitly synthetic FCI test double with a physical clock."""
    import csv
    import numpy as np
    from franka_rsi.sim.replay import load_cmd_stream_csv
    from franka_rsi.core.frames import Q_READY

    def generate(seed):
        robot = seed / "robot"
        cmds = load_cmd_stream_csv(robot / "cmd_stream.csv")
        clock, prev = 0.01, Q_READY
        joint, tcp, grip, events = [], [], [], []
        with (robot / "tcp_pose.csv").open() as file:
            poses = list(csv.reader(file))[2:-1]
        assert len(poses) == len(cmds)
        for index, row in enumerate(cmds):
            row["t"] = clock
            dq = np.max(np.abs(np.asarray(row["q_cmd"]) - prev))
            prev = row["q_cmd"]
            joint.append(dict(t=clock, q=prev))
            tcp.append(dict(t=clock, pose_wxyz=poses[index][1:]))
            # Independently model a 40 mm hold followed by loss during lift.
            closing = row["gripper_width_m"] < 0.015
            held = closing and index < len(cmds) - 1
            width = 0.04 if held else row["gripper_width_m"]
            grip.append(dict(t=clock, width_m=width, is_grasped=held))
            if row["event"] == "gripper":
                events.append(
                    dict(
                        t=clock,
                        requested_width_m=row["gripper_width_m"],
                        requested_force_n=row["gripper_force_n"],
                        accepted_force_n=row["gripper_force_n"] if closing else None,
                        measured_width_m=width,
                    )
                )
            clock += 0.18 if row["event"] == "gripper" else max(0.014, dq / 1.8)
        return dict(cmd_stream=cmds, joint_states=joint, tcp_poses=tcp, gripper_states=grip, gripper_events=events)

    return generate
