"""Panda HTTP policy. The fast loop never waits for the reasoning worker."""

import json
import os
import queue
import subprocess
import threading
import time
import urllib.request
import numpy as np
from .visual_servo import project, detect, kinematics, proxy, solve
from .guards import SafeDescentGuard, Feed

BACKENDS = ("deterministic", "openai_api", "codex_cli")


def reason(backend, prompt):
    prompt = prompt[:3000]
    if backend == "deterministic":
        press = any(w in prompt.lower() for w in ("push", "press", "insert", "slide"))
        return dict(skill="push" if press else "pick", lead=0.12 if press else 0.20)
    question = (
        'Choose one subgoal. Reply only with JSON {"skill":"push" or "pick" or "hold","lead":seconds from 0 to 0.4}. Task data: '
        + json.dumps(prompt)
    )
    if backend == "openai_api":
        body = dict(
            model=os.environ["OPENAI_MODEL"],
            messages=[dict(role="user", content=question)],
        )
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            raw = json.load(resp)["choices"][0]["message"]["content"]
    elif backend == "codex_cli":
        raw = subprocess.run(
            ["codex", "exec", "--sandbox", "read-only", "--ephemeral", "-"],
            text=True,
            input=question,
            timeout=45,
            check=True,
            capture_output=True,
        ).stdout
    else:
        raise ValueError(backend)
    job = json.loads(raw)
    if (
        job["skill"] not in ("pick", "push", "hold")
        or not 0 <= float(job["lead"]) <= 0.4
    ):
        raise ValueError("invalid subgoal")
    return dict(skill=job["skill"], lead=float(job["lead"]))


class Brain:
    def __init__(self, backend, worker=reason):
        self.backend = backend
        self.worker = worker
        self.requests = queue.Queue(1)
        self.result = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def send(self, item):
        try:
            self.requests.get_nowait()
        except queue.Empty:
            pass
        self.requests.put_nowait(item)

    def loop(self):
        while (item := self.requests.get()) is not None:
            generation, prompt = item
            try:
                job = self.worker(self.backend, prompt)
            except Exception as exc:
                job = {"skill": "hold", "lead": 0.0, "error": type(exc).__name__}
            self.result = (generation, job)


class Policy:
    def __init__(self, backend="deterministic", worker=reason):
        self.brain = Brain(backend, worker)
        self.generation = 0
        self.reset()

    def reset(self):
        self.generation += 1
        self.key = self.last = self.prev_q = None
        self.velocity = np.zeros(3)
        self.guard = SafeDescentGuard()
        self.feed = Feed()
        self.phase = "track"
        self.ticks = 0

    def __call__(self, obs):
        start = time.perf_counter()
        ids = {k: obs[k] for k in ("env_id", "episode_id", "request_id")}
        state = np.asarray(obs["state"], float)
        if (
            state.shape != (8,)
            or not np.isfinite(state).all()
            or not obs["prompt"].strip()
        ):
            raise ValueError("bad observation")
        key = (obs.get("stream"), ids["env_id"], ids["episode_id"], obs["prompt"])
        if obs.get("first") or self.key != key:
            self.reset()
            self.key = key
            self.brain.send((self.generation, obs["prompt"]))
        result = self.brain.result
        job = (
            result[1]
            if result and result[0] == self.generation
            else dict(skill="hold", lead=0.0)
        )
        now = float(obs.get("image_sim_time_s") or 0.0)
        age = max(0.0, float(obs.get("state_sim_time_s") or now) - now)
        objects = project(obs["main_rgb"])
        wrist = detect(obs["wrist_rgb"])
        out = state.copy()
        if objects:
            pos = objects[0]
            if self.last and now > self.last[0]:
                dt = now - self.last[0]
                self.velocity = 0.7 * self.velocity + 0.3 * np.clip(
                    (pos - self.last[1]) / dt, -0.12, 0.12
                )
            self.last = (now, pos)
            self.target = pos + (age + job["lead"]) * self.velocity
        if job["skill"] != "hold" and age < 0.25 and (objects or self.phase != "track"):
            boxes = [(center, [0.05, 0.05, 0.06]) for center in objects[1:]]
            self.servo(out, boxes, wrist, now, job)
        out[-1] = np.clip(out[-1], 0, 0.08)
        self.prev_q = out
        return dict(
            ids, actions=[out.tolist()], model_inference_s=time.perf_counter() - start
        )

    def servo(self, q, boxes, wrist, now, job):
        p, j = kinematics(q[:7])
        f = proxy(j, q[:7], None if self.prev_q is None else self.prev_q[:7])
        load = np.linalg.norm(f)
        push = job["skill"] == "push"
        advance = self.feed.step(p[0] if push else -p[2], 0.002, load, now)
        d = np.zeros(3)
        if self.phase == "track":
            err = self.target - p
            d[:2] = np.clip(err[:2], -0.006, 0.006)
            if load > 6:
                d = self.guard.normal(f)
            elif np.linalg.norm(err[:2]) > 0.015:
                d[2] = np.clip(0.13 - p[2], 0, 0.005)
            elif self.guard.clear(p, [*p[:2], self.target[2]], boxes):
                # Require a wrist confirmation for the final descent.
                if p[2] > 0.06 or wrist:
                    d[2] = np.clip(err[2], -advance, 0.004)
                if abs(err[2]) < 0.005 and wrist:
                    self.phase = "push" if push else "close"
                    self.ticks = 0
            else:
                d[2] = 0.004
        else:
            self.ticks += 1
            if self.phase == "push":
                d[0] = advance
            elif self.ticks < 8:
                q[-1] = 0.0
            elif self.ticks < 28:
                d[2] = 0.005
                q[-1] = 0.0
            elif self.ticks < 55:
                d[1] = -0.005
                q[-1] = 0.0
            else:
                q[-1] = 0.08
            if self.ticks >= 62:
                self.phase = "track"
                self.ticks = 0
                self.feed = Feed()
                self.generation += 1
                self.brain.send((self.generation, self.key[-1]))
        q[:7] = solve(q[:7], j, d)


def server(policy, port):
    from policy.common.transport import make_server
    from .spec import META

    return make_server("127.0.0.1", port, policy, META)


def serve(port, backend):
    from .official import load

    load()
    policy = Policy(backend)
    try:
        with server(policy, port) as srv:
            srv.serve_forever()
    finally:
        policy.brain.send(None)
