"""Sensor grants belong to the host. A stored policy cannot restore a grant."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math

PUBLIC = (
    "pivot",
    "tip",
    "tcp",
    "gripper",
    "goal",
    "direction",
    "time",
    "stamp",
    "frame",
)


def _keys(names):
    if type(names) not in (tuple, list, set, frozenset) or any(
        type(name) is not str or not name for name in names
    ):
        raise ValueError("Expected explicit channel names")
    return frozenset(names)


@dataclass(frozen=True)
class Channels:
    available: frozenset[str]
    enabled: frozenset[str]

    def __post_init__(self):
        for field in ("available", "enabled"):
            object.__setattr__(self, field, _keys(getattr(self, field)))
        self.require(self.enabled)

    @classmethod
    def standard(cls):
        return cls(PUBLIC, PUBLIC)

    def require(self, required):
        required = _keys(required)
        if missing := required - self.available:
            raise PermissionError(f"No hardware for {sorted(missing)}")
        if disabled := required - self.enabled:
            raise PermissionError(f"Not enabled: {sorted(disabled)}")

    def enable(self, name, *, validate, charge):
        """A separate explicit host operation. Never called on the load path."""
        if name not in self.available:
            raise PermissionError(f"No hardware for {name}")
        if name in self.enabled:
            return self
        if validate(name) is not True or charge(name) is not True:
            raise PermissionError("Enable requires validation and a paid tool call")
        return Channels(self.available, self.enabled | {name})

    def require_legacy(self, skill, minimum):
        """Check host-known inputs even if the old declaration understates them."""
        declared = _keys(skill.keys)
        if not _keys(minimum) <= declared:
            raise PermissionError("Legacy model omits required inputs")
        self.require(declared)

    def observation(self, obs):
        """Copy a closed world-frame packet, with no nested private records."""
        self.require(PUBLIC)
        if (
            type(obs) is not dict
            or obs.keys() != set(PUBLIC)
            or obs["frame"] not in ("world", "world-point")
        ):
            raise ValueError("Expected only the public world-frame observations")
        packet = json.loads(json.dumps(obs, allow_nan=False))
        values = [packet[k] for k in ("gripper", "goal", "direction", "time", "stamp")]
        for key in ("pivot", "tip", "tcp"):
            if type(packet[key]) is not list or len(packet[key]) != 3:
                raise ValueError("Expected a three-dimensional position")
            values.extend(packet[key])
        if (
            any(
                type(v) not in (int, float) or abs(v) > 1e6 or not math.isfinite(v)
                for v in values
            )
            or packet["direction"] not in (-1, 1)
            or not 0 <= packet["stamp"] <= packet["time"]
        ):
            raise ValueError("Invalid sensor value or timestamp")
        return packet
