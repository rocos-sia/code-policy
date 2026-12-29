"""Data-only controller grammar. Model text never becomes executable Python."""

import ast
import json
import os
import subprocess
import tempfile
import urllib.request
import numpy as np

BASE = dict(
    offset=[0.0, 0.0, 0.0],
    height=45.0,
    stage=1,
    back=5.0,
    warn=5.0,
    speed=2.5,
    stop=1.0,
    lead=0.0,
    retry=2,
    weights=[0.0] * 4,
)
LIMITS = dict(
    offset=(-24, 24),
    height=(25, 65),
    stage=(0, 32),
    back=(2, 15),
    warn=(1, 11),
    speed=(0.5, 5.0),
    stop=(-3, 20),
    lead=(0, 12),
    retry=(0, 5),
    weights=(-4, 4),
)


def checked(p):
    if type(p) != dict or set(p) != set(BASE):
        raise ValueError("policy schema")
    for k, (lo, hi) in LIMITS.items():
        v = p[k]
        if k in ("stage", "retry") and type(v) != int:
            raise ValueError(k)
        if isinstance(BASE[k], list):
            if type(v) != list or len(v) != len(BASE[k]):
                raise ValueError(k)
        else:
            v = [v]
        if any(type(a) not in (int, float) or not lo <= a <= hi for a in v):
            raise ValueError(k)
    return p


def parse(text):
    if len(text) > 1500:
        raise ValueError("size")
    call = ast.parse(text.strip(), mode="eval").body
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != "stroke"
        or call.args
    ):
        raise ValueError("only stroke")
    params = {}
    for arg in call.keywords:
        if arg.arg not in BASE or arg.arg in params:
            raise ValueError("field")
        if any(
            type(n) not in (ast.Constant, ast.List, ast.UnaryOp, ast.USub, ast.Load)
            for n in ast.walk(arg.value)
        ):
            raise ValueError("literal only")
        params[arg.arg] = ast.literal_eval(arg.value)
    return checked({**BASE, **params})


def propose_llm(packet, backend, *, enabled=False):
    if not enabled:
        raise PermissionError("offline")
    data = np.array(packet["samples"], float)
    if data.ndim != 2 or data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError("telemetry")
    prompt = (
        "One literal stroke(keyword=value,...) expression only. mm, N, control ticks. Allowed defaults, bounds, telemetry [tcp xyz m,marker m,force N, vector xyz N], goal m: "
        + json.dumps(
            [BASE, LIMITS, data[-64:].tolist(), float(packet["goal"])], allow_nan=False
        )
    )
    if backend == "codex":
        with tempfile.TemporaryDirectory() as cwd:
            raw = subprocess.run(
                [
                    "codex",
                    "exec",
                    "--ignore-user-config",
                    "--skip-git-repo-check",
                    "--ephemeral",
                    "--sandbox",
                    "read-only",
                    "-",
                ],
                cwd=cwd,
                input=prompt,
                text=True,
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout
    elif backend == "openai":
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps(
                dict(
                    model=os.environ["OPENAI_MODEL"],
                    messages=[dict(role="user", content=prompt)],
                )
            ).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            },
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = json.load(resp)["choices"][0]["message"]["content"]
    else:
        raise ValueError(backend)
    return parse(raw)


def features(f, r):
    return [1.0, min(f / 6, 1.0), np.sin(2 * np.pi * r), np.cos(2 * np.pi * r)]


class Stroke:
    def __init__(self, p, start, distance):
        self.p = p
        self.start = start
        self.goal = distance
        self.phase = self.retreats = self.wait = 0
        self.hist = []

    def act(self, tcp, x, f, teacher, probe):
        p = self.p
        self.hist.append(x)
        v = max(0, (x - self.hist[-min(len(self.hist), 5)]) / 4)
        pt = self.start + np.array(p["offset"]) * 0.001 - [0.049, 0, 0]
        if self.wait:
            self.wait -= 1
            return self.escape
        if self.phase < 2:
            if f > 0.2:
                self.retreats += 1
                if self.retreats > p["retry"]:
                    return None
                self.wait = 3
                self.escape = np.array([0.0, 0.0, min(0.007, p["back"] * 0.001)])
                return self.escape
            for k, h in enumerate([p["height"], 0.0]):
                if self.phase == k:
                    a = pt + [0, 0, 0.001 * h] - tcp
                    if np.linalg.norm(a) > 0.0025:
                        return a * min(
                            1, (0.0018 if self.phase else 0.005) / np.linalg.norm(a)
                        )
                    self.phase += 1
        if self.phase == 2:
            if (teacher if teacher is not None else x + v * p["lead"]) + p[
                "stop"
            ] * 0.001 >= self.goal:
                self.phase = 3
                self.end = tcp - [0.001 * p["back"], 0, 0]
            elif f >= min(p["warn"], 10.5):
                self.retreats += 1
                if self.retreats > p["retry"]:
                    return None
                self.wait = 2
                self.escape = np.array([-0.001 * p["back"] / 3, 0.0, 0.0])
                return self.escape
            else:
                speed = p["speed"] + np.dot(features(f, x / self.goal), p["weights"])
                if teacher is not None:
                    speed = 1.5 + 0.45 * f
                if probe:
                    speed = 1.4
                if tcp[0] < self.start[0] - 0.031:
                    speed = min(speed, 2)
                if f > 8:
                    speed = min(speed, 0.6)
                return np.array([np.clip(speed, 0.25, 5) * 0.001, 0.0, 0.0])
        self.phase += 1
        if self.phase > 19:
            return None
        return np.clip(self.end - tcp, -0.004, 0.004)
