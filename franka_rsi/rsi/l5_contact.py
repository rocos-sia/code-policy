"""Online rim localization and force-guided insertion for the Panda."""

from __future__ import annotations

import math

import numpy as np

from franka_rsi.sim.peg_in_hole_env import LENGTH, OBS_KEYS, RADIUS, TARGET_DEPTH

from .contact_tools import ContactSkill

_TIP_MM = RADIUS * 1000 - 0.8  # Radius at the chamfered end.
_DEPTH_MM = TARGET_DEPTH * 1000


def _bearing(obs):
    # Translate the measured wrench to the tip plane. Its pressure centre
    # lies on the supported side, opposite the direction into the opening.
    return math.atan2(LENGTH * obs["fy"] - obs["tx"], LENGTH * obs["fx"] + obs["ty"])


def _unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


class _CompliantInsertion:
    """Estimate a hole centre from successive rim taps, in local millimetres."""

    def __init__(self, limit_n):
        self.limit_n = limit_n
        self.scale = min(1.0, limit_n / 10.0)
        self.target = None
        self.axis = None
        self.depth_ticks = 0
        self.wall = None
        self.probe_age = 0
        self.tilt_xy = 0.0
        self.tilt_xx = 0.04

    def __copy__(self):
        return type(self)(self.limit_n)

    def _localize(self, xy, z, angle):
        if self.target is None:
            g = np.arange(-9.0, 9.1, 0.25)
            self.centres = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
            self.cost = np.sum(self.centres**2, axis=1) / 60.0
        delta = self.centres - xy
        r = np.linalg.norm(delta, axis=1)
        # For a candidate centre a distance r away, the supported arc on
        # the tip has half angle w from the cosine rule. A tilted tip rests
        # at the lowest point on this arc, often one of its two endpoints.
        tip = _TIP_MM
        # Regress the plane slope from load-bearing edges. The small
        # height allowance accounts for compression at first detection.
        if z > -0.04 or self.tilt_xx < 0.5:
            self.tilt_xy += (z + 0.007) * math.cos(angle) / tip
            self.tilt_xx += math.cos(angle)**2
        bore = RADIUS * 1000 + 0.65  # Nominal clearance for the arc estimate.
        cosine = (bore**2 - tip**2 - r**2) / (2 * tip * np.maximum(0.1, r))
        w = np.arccos(np.clip(cosine, -1.0, 1.0))
        direction = np.arctan2(delta[:, 1], delta[:, 0])
        offset = np.abs((direction - angle + math.pi) % math.tau - math.pi)
        # For a near-axial pressure measurement the endpoint is ambiguous.
        # For oblique touches the measured height helps identify which side
        # of the tilted peg was lowest. Allow for compliance and rim facets.
        error = np.maximum(0.0, offset - w)
        if abs(math.sin(angle)) > 0.24:
            error = np.abs(offset - w)
            if abs(z * math.cos(angle)) > 0.008:
                side = math.copysign(1.0, z * math.sin(angle) * math.cos(angle))
                signed = (side * (direction - angle) + math.pi) % math.tau - math.pi
                error = np.minimum(error + 0.5, np.abs(signed - w))
        self.cost += np.minimum(5.0, 0.5 * (error / (0.16 + 0.35 / np.maximum(1.0, r)))**2)
        self.cost += 12.0 * (r < 1.15)
        weight = np.exp(self.cost.min() - self.cost)
        mean = np.average(self.centres, weights=weight, axis=0)
        # Keep the next tap in a plausible region even for two separated modes.
        rank = self.cost + np.sum((self.centres - mean)**2, axis=1) / 4.0
        self.target = self.centres[np.argmin(rank)]
        self.probe_age = 0

    def __call__(self, obs):
        xy = np.array([obs["rx"], obs["ry"]]) * 1000
        z, fz = obs["rz"] * 1000, obs["fz"]
        velocity = np.asarray(obs["velocity"])
        # Contact substantially below the expected edge height suggests
        # the lead-in is already in the mouth of the bore.
        threshold = -0.28
        if fz > 1.25 and self.tilt_xx > 0.45:
            expected = self.tilt_xy / self.tilt_xx * math.cos(_bearing(obs)) * _TIP_MM
            threshold = max(threshold, min(-0.1, expected - 0.075))
        if self.axis is None and z < threshold:
            self.axis = xy + 10 * velocity[:2]
        if self.axis is not None:
            return self._insert(obs, xy, z, velocity)

        if fz > 1.25 and (self.target is None or self.probe_age >= 8):
            self._localize(xy, z, _bearing(obs))
        if self.target is None:
            speed = min(1.5, max(0.065 * self.scale, (z - 0.2) * 0.4))
            return np.array([*(-xy), -speed]) * 0.001

        self.probe_age += 1
        if self.probe_age <= 4:
            return np.array([0.0, 0.0, 0.00038])
        delta = self.target - xy
        moving = self.probe_age < 15 or np.linalg.norm(delta) > 0.6
        if abs(self.tilt_xy) > 0.01 * self.tilt_xx:
            moving = moving or np.linalg.norm(velocity[:2]) > 0.015
        dz = 0.28 - z if moving else -0.074 * self.scale
        return np.array([*np.clip(delta, -1.45, 1.45), dz]) * 0.001

    def _insert(self, obs, xy, z, velocity):
        force = np.array([obs["fx"], obs["fy"]])
        lateral = np.linalg.norm(force)
        if z < -1.0:
            self.depth_ticks += 1
        t = self.depth_ticks
        # Estimate tilt from the height of the supported edge. Before
        # accelerating, test the clearance required by the shaft at full
        # depth, then return to the entry axis.
        tilt = np.clip(self.tilt_xy / self.tilt_xx, -0.025, 0.025)
        sweep = np.zeros(2)
        if 0 < t <= 50:
            phase = math.tau * t / 50
            reach = tilt * (_DEPTH_MM + 3.0)
            sweep[0] = math.copysign(0.1, reach) * math.cos(phase)
            sweep[0] -= reach * 0.5 * (1.0 - math.cos(phase))
            sweep[1] = 0.085 * math.sin(phase)
        if z > -1.0 and obs["fz"] > 0.8:
            self.axis = xy + 0.55 * _unit(_bearing(obs))
        elif 0 < t <= 52 and (abs(obs["fz"]) > 0.85 or lateral > 1.0):
            # Axial friction can reverse when traversing a side wall.
            if abs(obs["fz"]) > 0.7:
                normal = math.copysign(1.0, obs["fz"]) * _unit(_bearing(obs))
            else:
                normal = force / lateral
            if self.wall is not None and self.wall[1] @ normal < -0.55:
                # Two opposing contacts constrain the midline better than
                # a second independent nudge on very tight fits.
                self.axis = (xy + self.wall[0]) * 0.5
                self.axis[0] += tilt * _DEPTH_MM * 0.5
            else:
                self.axis = xy + 0.14 * normal - sweep
            self.wall = (xy, normal)
        elif lateral > 1.0:
            self.axis = xy + 0.255 * force / lateral - sweep
        delta = self.axis + sweep - xy
        speed = (0.076 if t == 0 else 0.024) * self.scale
        if t >= 53:
            speed = min(
                1.48 * self.scale, (z + _DEPTH_MM + 1.5) * 0.38, 0.1 + (t - 53) * 0.07
            )
        if z < -1.0:
            # Compensate the lateral drift of the servo during acceleration.
            delta[0] -= 0.68 * (speed + velocity[2] / 0.04)
        dz = -speed if obs["fz"] < 1.5 else 0.015
        return np.array([*delta, dz]) * 0.001


def compliant_skill(limit_n: float) -> ContactSkill:
    """Build a fresh student policy. Speed scaling cannot guarantee peak force."""
    if type(limit_n) not in (float, int) or not math.isfinite(limit_n) or limit_n <= 0:
        raise ValueError("Expected a positive finite force limit")
    return ContactSkill(OBS_KEYS, "compliant", _CompliantInsertion(limit_n), {"limit_n": limit_n})
