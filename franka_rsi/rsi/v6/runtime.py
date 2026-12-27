"""Closed, forward-only translation grammar. No executable payloads or file I/O."""

import math

import numpy as np

from .channels import Channels

LIMIT = 0.008
INPUTS = (
    "tip_tcp.x",
    "tip_tcp.y",
    "tip_tcp.z",
    "goal_tip.x",
    "goal_tip.y",
    "goal_tip.z",
    "marker_dx",
    "marker_dy",
    "marker_dz",
    "previous_dx",
    "previous_dy",
    "previous_dz",
)


def vector(value, size):
    if (
        type(value) != list
        or len(value) != size
        or not all(
            type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1e6
            for v in value
        )
    ):
        raise ValueError("invalid vector")
    return np.asarray(value, float)


def validate(program, weights=None):
    if type(program) != dict or set(program) not in ({"states"}, {"states", "model"}):
        raise ValueError("unexpected program field")
    states = program["states"]
    if type(states) != list or len(states) > 8:
        raise ValueError("state bound")
    if "model" in program:
        if (
            program["model"] not in ("bc", "residual")
            or (program["model"] == "bc") != (states == [])
            or type(weights) != dict
            or set(weights) != {"coef", "mean", "scale", "label_mean"}
        ):
            raise ValueError("invalid model")
        vector(weights["mean"], 12)
        vector(weights["label_mean"], 3)
        if (
            any(vector(weights["scale"], 12) <= 0)
            or type(weights["coef"]) != list
            or len(weights["coef"]) != 13
        ):
            raise ValueError("model dimensions")
        for row in weights["coef"]:
            vector(row, 3)
    elif weights is not None or not states:
        raise ValueError("expected executable states")
    for s in states:
        if type(s) != dict or set(s) != {
            "origin",
            "offset",
            "frame",
            "speed",
            "until",
            "threshold",
        }:
            raise ValueError("unknown instruction")
        if (
            s["frame"] not in ("chord", "tangent", "radial", "world")
            or s["origin"] not in ("initial", "tip", "goal", "tcp")
            or s["until"] not in ("near", "remaining", "marker_near", "elapsed")
            or np.linalg.norm(vector(s["offset"], 3)) > 0.25
            or not 0 < vector([s["speed"]], 1)[0] <= LIMIT
            or not 0 <= vector([s["threshold"]], 1)[0] <= 8
        ):
            raise ValueError("invalid instruction")


def bounded(delta, speed=LIMIT):
    return (delta * min(1.0, speed / max(1.0e-12, np.linalg.norm(delta)))).tolist()


def target(obs):
    if obs["frame"] == "world-point":
        return np.array(obs["pivot"])
    tip, pivot = np.array(obs["tip"]), np.array(obs["pivot"])
    r = np.linalg.norm((tip - pivot)[:2])
    return pivot + [r * math.cos(obs["goal"]), r * math.sin(obs["goal"]), 0.0]


def features(obs, last_tip, last_action):
    tip = np.asarray(obs["tip"])
    return np.r_[tip - obs["tcp"], target(obs) - tip, tip - last_tip, last_action]


class Controller:
    def __init__(self, program, weights=None):
        validate(program, weights)
        self.states = program["states"]
        self.model = weights
        self.index = self.ticks = self.enter = 0
        self.last_action = [0.0] * 3

    def __call__(self, packet):
        o = Channels.standard().observation(packet)
        tip, tcp, pivot = (vector(o[k], 3) for k in ("tip", "tcp", "pivot"))
        vector([o[k] for k in ("time", "stamp", "direction", "goal", "gripper")], 5)
        if self.ticks >= 160 or o["direction"] not in (-1, 1):
            raise ValueError("policy bounds")
        if self.ticks == 0:
            self.initial = self.last_tip = tip
            self.chord = target(o) - tip
        self.ticks += 1
        goal = target(o)
        radial = tip - pivot
        tangent = np.array([-radial[1], radial[0], 0]) * o["direction"]
        delta = np.zeros(3)
        while self.index < len(self.states):
            state = self.states[self.index]
            if self.enter == 0:
                self.entry_tcp = tcp
                self.enter = self.ticks
            base = {
                "tcp": self.entry_tcp,
                "goal": goal,
                "initial": self.initial,
                "tip": tip,
            }[state["origin"]]
            axis = {
                "chord": self.chord,
                "world": [1.0, 0.0, 0.0],
                "radial": radial,
                "tangent": tangent,
            }[state["frame"]]
            u = np.r_[axis[:2], 0.0]
            u /= max(1.0e-9, np.linalg.norm(u))
            dx, dy, dz = state["offset"]
            point = base + dx * u + dy * np.array([-u[1], u[0], 0]) + [0, 0, dz]
            diff = point - tcp
            metric = {
                "near": np.linalg.norm(diff),
                "remaining": float(
                    np.dot(goal - tip, self.chord)
                    / max(1.0e-9, np.linalg.norm(self.chord))
                )
                if o["frame"] == "world-point"
                else o["direction"] * (o["goal"] - math.atan2(*radial[1::-1])),
                "marker_near": np.linalg.norm(tip - goal),
                "elapsed": (self.ticks - self.enter) / 20,
            }[state["until"]]
            reached = (
                metric >= state["threshold"]
                if state["until"] == "elapsed"
                else metric <= state["threshold"]
            )
            if not reached:
                delta = np.asarray(bounded(diff, state["speed"]))
                break
            self.index += 1
            self.enter = 0
        if self.model:
            x = features(o, self.last_tip, self.last_action)
            norm = (x - self.model["mean"]) / self.model["scale"]
            delta += np.r_[norm, 1.0] @ self.model["coef"]
        self.last_tip = tip
        self.last_action = bounded(delta)
        return self.last_action
