"""Closed wire schemas. No scene, simulator, reward or contact handles cross this boundary."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Protocol

from franka_rsi.core.frames import PANDA_Q_HI, PANDA_Q_LO


class TimingMode(str, Enum):
    OFFLINE = "offline"
    ONLINE_SLOW = "online_slow"
    ONLINE_MEDIUM = "online_medium"
    ONLINE_REALTIME = "online_realtime"

    @property
    def realtime_factor(self) -> float | None:
        return {
            self.OFFLINE: None,
            self.ONLINE_SLOW: 0.125,
            self.ONLINE_MEDIUM: 0.25,
            self.ONLINE_REALTIME: 1.0,
        }[self]


class GuardEvent(str, Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    NEED_BRAIN = "NEED_BRAIN"
    ABORT = "ABORT"


def _number(value, lo=-math.inf, hi=math.inf):
    if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError("Invalid numeric value")
    return float(value)


def _vector(values, size: int) -> tuple[float, ...]:
    if type(values) not in (list, tuple) or len(values) != size:
        raise ValueError(f"Expected {size} elements")
    return tuple(_number(x) for x in values)


def _label(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 80:
        raise ValueError("Invalid label")


class _Message:
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict):
        if type(data) is not dict or data.keys() - {f.name for f in fields(cls)}:
            raise ValueError(f"Invalid {cls.__name__} fields")
        try:
            return cls(**data)
        except (TypeError, OverflowError) as exc:
            raise ValueError(f"Malformed {cls.__name__}") from exc


@dataclass(frozen=True)
class BrainDirective(_Message):
    target_id: str = "parcel_0"
    basket_id: str = "basket"

    def __post_init__(self):
        _label(self.target_id)
        _label(self.basket_id)
        if self.target_id == self.basket_id:
            raise ValueError("Target and destination must differ")


@dataclass(frozen=True)
class ObservedObject(_Message):
    """Metric centroid estimate from the frame timestamped by CerebellumObs."""

    object_id: str
    position_m: tuple[float, float, float]

    def __post_init__(self):
        _label(self.object_id)
        object.__setattr__(self, "position_m", _vector(self.position_m, 3))


@dataclass(frozen=True)
class CerebellumObs(_Message):
    sim_time_s: float
    captured_sim_time_s: float
    wall_time_s: float
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tcp_pose_wxyz: tuple[float, ...]
    gripper_width_m: float
    objects: tuple[ObservedObject, ...]

    def __post_init__(self):
        _number(self.sim_time_s, 0)
        _number(self.captured_sim_time_s, 0, self.sim_time_s)
        _number(self.wall_time_s, 0)
        _number(self.gripper_width_m, 0, 0.08)
        for name in ("q", "dq", "tcp_pose_wxyz"):
            object.__setattr__(self, name, _vector(getattr(self, name), 7))
        if abs(math.hypot(*self.tcp_pose_wxyz[3:]) - 1) > 1e-5:
            raise ValueError("Invalid TCP quaternion")
        if type(self.objects) not in (list, tuple) or len(self.objects) > 128:
            raise ValueError("Invalid object list")
        objects = tuple(
            item if type(item) is ObservedObject else ObservedObject.from_dict(item) for item in self.objects
        )
        if len({o.object_id for o in objects}) != len(objects):
            raise ValueError("Duplicate object ID")
        object.__setattr__(self, "objects", objects)

    @property
    def frame_age_s(self) -> float:
        return self.sim_time_s - self.captured_sim_time_s


@dataclass(frozen=True)
class ShortActionChunk(_Message):
    """Base-frame joint angles or top-down TCP positions/deltas, then full jaw aperture."""

    mode: str
    actions: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if self.mode not in ("joint_abs", "tcp_abs", "tcp_delta"):
            raise ValueError("Unknown action mode")
        if type(self.actions) not in (list, tuple) or len(self.actions) not in (1, 2, 4):
            raise ValueError("H must be 1, 2 or 4")
        size = 8 if self.mode == "joint_abs" else 4
        rows = tuple(_vector(row, size) for row in self.actions)
        for row in rows:
            _number(row[-1], 0, 0.08)
            if self.mode == "joint_abs":
                for q, lo, hi in zip(row, PANDA_Q_LO, PANDA_Q_HI):
                    _number(q, lo, hi)
            else:
                limit = 0.05 if self.mode == "tcp_delta" else 1.0
                for x in row[:3]:
                    _number(x, -limit, limit)
        object.__setattr__(self, "actions", rows)


@dataclass(frozen=True)
class CerebellumStep(_Message):
    event: GuardEvent
    chunk: ShortActionChunk | None = None
    phase: str = "IDLE"

    def __post_init__(self):
        object.__setattr__(self, "event", GuardEvent(self.event))
        _label(self.phase)
        if self.chunk is not None and type(self.chunk) is not ShortActionChunk:
            object.__setattr__(self, "chunk", ShortActionChunk.from_dict(self.chunk))
        if (self.event == GuardEvent.RUNNING) != (self.chunk is not None):
            raise ValueError("Only RUNNING requires and may carry a chunk")


class Cerebellum(Protocol):
    def reset(self, directive: BrainDirective) -> None: ...
    def tick(self, obs: CerebellumObs) -> CerebellumStep: ...
