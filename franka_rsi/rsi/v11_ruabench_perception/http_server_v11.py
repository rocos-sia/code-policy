"""One Panda, one policy request per tick, using RUABench's own transport."""

import time
import threading
import numpy as np
from franka_rsi.core.frames import PANDA_Q_LO, PANDA_Q_HI
from ..v10_ruabench.visual_servo import kinematics
from ..v10_ruabench.http_server import Brain, reason
from ..v10_ruabench.official import load
from .parcel_binding import Camera, Tracker, target_number


def step(q, goal):
    xyz, j = kinematics(q)
    delta = goal - xyz
    delta *= min(1.0, 0.009 / max(1e-8, np.linalg.norm(delta)))
    angular = 0.025 * np.cross(j[3:, -1], [0.0, 0.0, -1.0])
    dq = j.T @ np.linalg.solve(j @ j.T + 0.0008 * np.eye(6), np.r_[delta, angular])
    return np.clip(
        q + dq * min(1, 0.032 / max(abs(dq).max(), 1.0e-9)), PANDA_Q_LO, PANDA_Q_HI
    )


class Policy:
    def __init__(
        self, backend="deterministic", worker=reason, vision_hook=None, camera=None
    ):
        self.lock = threading.RLock()
        self.camera = camera
        self.hook = vision_hook
        self.brain = Brain(backend, worker)
        self.generation = 0
        self.reset()

    def close(self):
        self.tracker.close()
        self.brain.send(None)

    def reset(self):
        with self.lock:
            if self.generation:
                self.tracker.close()
            self.generation += 1
            self.tracker = Tracker(self.hook)
            self.key = self.target = self.binding = None
            self.phase = "track"
            self.ticks = 0

    def __call__(self, obs):
        with self.lock:
            begin = time.perf_counter()
            ids = {k: obs[k] for k in ("env_id", "episode_id", "request_id")}
            q = np.asarray(obs["state"], float).copy()
            if q.shape != (8,) or not np.isfinite(q).all():
                raise ValueError("state")
            key = (obs.get("stream"), ids["env_id"], ids["episode_id"], obs["prompt"])
            if obs.get("first") or self.key != key:
                self.reset()
                self.key = key
                self.brain.send((self.generation, obs["prompt"]))
            now = float(obs.get("image_sim_time_s") or 0)
            age = max(0.0, float(obs.get("state_sim_time_s") or now) - now)
            result = self.brain.result
            job = (
                result[1]
                if result and result[0] == self.generation
                else dict(skill="pick", lead=0.2)
            )
            try:
                target_number(obs["prompt"])
            except ValueError:
                job = dict(skill="hold")
            if age < 0.25 and job["skill"] == "pick":
                self.servo(q, obs, now, age, job)
            return dict(
                ids, actions=[q.tolist()], model_inference_s=time.perf_counter() - begin
            )

    def servo(self, q, obs, now, age, job):
        xyz, _ = kinematics(q[:7])
        if self.phase in ("track", "descend"):
            camera = self.camera
            if "intrinsics" in obs:
                camera = Camera(
                    obs["intrinsics"],
                    obs["base_from_camera"],
                    obs.get("plane_z", 0.038),
                )
            lead = (
                age
                + float(job["lead"])
                + min(
                    0.5,
                    np.linalg.norm(xyz[:2] - self.target[:2]) / 0.18
                    if self.target is not None
                    else 0,
                )
            )
            self.binding = self.tracker.bind(
                obs["prompt"],
                obs["main_rgb"],
                obs.get("main_depth", obs.get("depth")),
                camera,
                now,
                lead,
            )
            if self.binding is None:
                self.target = None
                return
            self.target = self.binding.intercept
            if not (
                0.12 < self.target[0] < 0.83
                and abs(self.target[1]) < 0.55
                and -0.04 < self.target[2] < 0.30
            ):
                return
            error = np.linalg.norm(self.target[:2] - xyz[:2])
            if error > 0.035:
                self.phase = "track"
            if (
                self.phase == "track"
                and error < 0.012
                and xyz[2] < self.target[2] + 0.118
            ):
                self.phase = "descend"
            destination = self.target.copy()
            destination[2] += 0.10 if self.phase == "track" else -0.018
            if self.phase == "descend" and np.linalg.norm(xyz - destination) < 0.006:
                self.phase = "close"
                self.ticks = 0
            q[-1] = 0.08
        elif self.phase == "close":
            self.ticks += 1
            q[-1] = 0.0
            if self.ticks >= 10:
                self.phase = "lift"
            return
        elif self.phase == "lift":
            q[-1] = 0.0
            destination = np.array([*xyz[:2], 0.21])
            if xyz[2] > 0.198:
                self.phase = "carry"
        elif self.phase == "carry":
            q[-1] = 0.0
            destination = np.array([0.34, -0.04, 0.21])
            if np.linalg.norm(destination - xyz) < 0.01:
                self.phase = "lower"
        elif self.phase == "lower":
            q[-1] = 0.0
            destination = np.array([0.34, -0.04, 0.106])
            if np.linalg.norm(destination - xyz) < 0.008:
                self.phase = "release"
        else:
            q[-1] = 0.08
            return
        q[:7] = step(q[:7], destination)


def serve(port=8780, backend="deterministic"):
    load()
    from policy.common.transport import make_server
    from .spec import META

    policy = Policy(backend)
    try:
        with make_server("127.0.0.1", port, policy, META) as app:
            app.serve_forever()
    finally:
        policy.close()
