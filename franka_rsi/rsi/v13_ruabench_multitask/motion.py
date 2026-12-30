"""Feedback-driven Cartesian waypoints shared by the three Wave 1 skills."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time

import numpy as np

from .kinematics import Q_INIT, fk, solve_ik, step_toward_q

PERIOD = 1 / 20


def panda_state(obs: dict) -> np.ndarray:
    state = np.asarray(obs["state"], dtype=float)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected seven finite joint angles and one gripper width")
    return state


def response(obs: dict, arm: np.ndarray, grip: float, started: float) -> dict:
    return dict(
        env_id=obs["env_id"],
        episode_id=obs["episode_id"],
        request_id=obs["request_id"],
        actions=[[*arm.tolist(), float(np.clip(grip, 0, 0.08))]],
        model_inference_s=time.perf_counter() - started,
    )


@dataclass
class _Move:
    name: str
    xyz: np.ndarray | None  # None requests the joint-space home pose.
    grip: float
    created: float
    dwell: float
    vy: float = 0.0
    speed: float = 0.45
    timeout: float = 3.0
    yaw: float = 0.0
    pitch: float = 0.0
    tolerance: float = 0.005
    accept_tilted_stop: bool = False
    contact_z: float = 0.0
    contact_xy: float = 0.005
    stall_z: float = 0.0
    q_null: np.ndarray | None = None
    stall_start: float | None = None
    stall_height: float = 0.0
    started: float | None = None
    reached: float | None = None

    def at_stop(self, delta: np.ndarray, now: float) -> bool:
        """Allow contact only in a bounded cylinder above a press goal."""
        height = -delta[2]
        if not (
            0 < height <= self.contact_z + self.stall_z
            and delta[:2] @ delta[:2] <= self.contact_xy**2
        ):
            self.stall_start = None
            return False
        if height <= self.contact_z:
            return True
        # Do not confuse a slow descent or a short bounce with a hard stop.
        if self.stall_start is None or abs(height - self.stall_height) > 0.002:
            self.stall_start, self.stall_height = now, height
        return now - self.stall_start >= 0.35 - 1e-9


class Skill:
    """One episode at a time. Plan the next segment when the queue empties."""

    def __init__(self):
        self.key = None
        self.last_trace = {}
        self.phase = "INIT"
        self.now = 0.0

    def reset(self) -> None:
        """Initialize private episode state."""

    def observe(self, obs: dict, now: float) -> None:
        """Optional continuous perception, including during motion."""

    def plan(self, obs: dict, now: float) -> None:
        raise NotImplementedError

    def move(
        self,
        phase,
        xyz,
        grip,
        *,
        dwell=0.0,
        vy=0.0,
        speed=0.45,
        timeout=3.0,
        yaw=0.0,
        pitch=0.0,
        tolerance=0.005,
        accept_tilted_stop=False,
        contact_z=0.0,
        contact_xy=0.005,
        stall_z=0.0,
        q_null=None,
    ):
        """Queue a vertical grasp. Y is at enqueue time even for later steps.

        contact_z allows a mechanical stop above a downward press target,
        with an optional extra stall_z band for a stationary fingertip.
        Keep commanding the full depth throughout the dwell. Positive pitch
        reaches along hand X without tilting the finger closing axis.
        """
        self._moves.append(
            _Move(
                phase,
                np.array(xyz, dtype=float),
                grip,
                self.now,
                dwell=dwell,
                vy=vy,
                speed=speed,
                timeout=timeout,
                yaw=yaw,
                pitch=pitch,
                tolerance=tolerance,
                accept_tilted_stop=accept_tilted_stop,
                contact_z=contact_z,
                contact_xy=contact_xy,
                stall_z=stall_z,
                q_null=q_null,
            )
        )

    def home(self, phase, grip=0.0, *, dwell=0.0):
        self._moves.append(_Move(phase, None, grip, self.now, dwell))

    def _on_timeout(self, move):
        # A timeout alone cannot establish that we arrived above a pickup
        # or release site. Skills can opt into task-specific recovery.
        if move.xyz is None:
            self._moves.popleft()

    def _servo(self, q, hand, dt):
        move = self._moves[0]
        self.phase = move.name
        if move.started is None:
            move.started = self.now
        if move.xyz is None:
            q_goal = Q_INIT
            arrived = np.max(np.abs(q - Q_INIT)) < 0.035
        else:
            goal = move.xyz.copy()
            goal[1] += move.vy * (self.now - move.created)
            self.target = goal.tolist()
            delta = goal - self.tcp
            distance = float(np.linalg.norm(delta))
            s, c = math.sin(move.yaw), math.cos(move.yaw)
            y_axis = (s, -c, 0.0)
            reach = math.sin(move.pitch)
            z_axis = (c * reach, s * reach, -math.cos(move.pitch))
            aligned = hand[:, 2] @ z_axis > 0.996 and hand[:, 1] @ y_axis > 0.996
            seated = move.contact_z > 0 and move.at_stop(delta, self.now)
            arrived = (aligned and distance < move.tolerance) or (
                seated and (aligned or move.accept_tilted_stop)
            )
            # Step in Cartesian space so a straight descent stays over its
            # target. A bounded horizon limits jumps after a slow request.
            step = min(1.0, move.speed * dt / max(distance, 1e-9))
            q_goal = solve_ik(
                q,
                self.tcp + step * delta,
                target_z=z_axis,
                target_y=y_axis,
                iters=8,
                q_null=move.q_null,
            )
        if arrived and move.reached is None:
            move.reached = self.now
        if move.reached is not None:
            if self.now - move.reached >= move.dwell - 1e-9:
                self._moves.popleft()
        elif self.now - move.started >= move.timeout:
            self.info["last_timeout"] = move.name
            self._on_timeout(move)
        return step_toward_q(q, q_goal, min(0.18, 2.8 * dt)), move.grip

    def __call__(self, obs: dict) -> dict:
        start = time.perf_counter()
        state = panda_state(obs)
        key = (obs.get("stream"), obs["env_id"], obs["episode_id"], obs["prompt"])
        first = obs.get("first") or key != self.key
        stamp = obs.get("state_sim_time_s")
        now = (
            float(stamp) if stamp is not None else (0.0 if first else self.now + PERIOD)
        )
        if not math.isfinite(now):
            raise ValueError("Expected finite state_sim_time_s")
        self.tcp, hand, _ = fk(state[:7])
        if first or now < self.now:
            self.key = key
            self._moves = deque()
            self.phase = "INIT"
            self.info = {}
            self.calls = 0
            self.now = now
            self.reset()
        dt = PERIOD if not self.calls else min(0.1, now - self.now)
        self.now = now
        self.calls += 1
        self.target = None
        self.observe(obs, now)
        if not self._moves:
            self.plan(obs, now)
        q, grip = state[:7], state[7]
        if self._moves:
            q, grip = self._servo(q, hand, dt)
        self.last_trace = dict(
            self.info,
            call=self.calls,
            phase=self.phase,
            t=now,
            tcp=self.tcp.tolist(),
            target=self.target,
            grip=float(grip),
        )
        return response(obs, q, grip, start)
