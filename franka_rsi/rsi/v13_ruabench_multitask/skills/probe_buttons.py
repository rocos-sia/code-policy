"""W-U12. Identify the bin, probe the unknown switch mapping and read the Y-junction."""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from ..camera import normalized_rgb, project, unproject
from ..motion import Skill

CLEAR_Z = 0.245
RELEASE_S = 30.0


@dataclass(frozen=True)
class ButtonScene:
    target_side: int  # -Y (left) or +Y (right)
    buttons: tuple[tuple[float, float], tuple[float, float]]
    baseline: np.ndarray


def _button(rgb: np.ndarray, side: int) -> tuple[float, float] | None:
    """Locate the saturated cap, independent of its randomly assigned hue."""
    u, v = map(round, project(0.46, side * 0.29, -0.007))
    patch = rgb[v - 12 : v + 13, u - 19 : u + 20]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 90, 90), (180, 255, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    for (_, _, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if 18 <= w <= 35 and 8 <= h <= 21 and area >= 120:
            return unproject(u - 19 + cx + 0.5, v - 12 + cy + 0.5, -0.007)
    return None


def _junction(rgb: np.ndarray) -> np.ndarray:
    # The vane extends upstream (above the hinge in the image). Exclude the
    # static hub and the nearer lip of the track, both dark even in neutral.
    u, v = map(round, project(0.625, 0.0, 0.070))
    return cv2.cvtColor(rgb[v - 30 : v - 5, u - 14 : u + 14], cv2.COLOR_RGB2GRAY)


def detect_scene(rgb: np.ndarray, prompt: str = "yellow") -> ButtonScene | None:
    rgb = normalized_rgb(rgb)
    target = re.search(r"\b(blue|yellow)\s+bin\b", prompt, re.I)
    blue = (target[1] if target else prompt).strip().lower() == "blue"
    # The central floor of each receiver remains visible inside the raised rim.
    scores = []
    for side in (-1, 1):
        u, v = map(round, project(0.90, side * 0.215, -0.048))
        r, g, b = rgb[v - 12 : v + 12, u - 20 : u + 20].mean(axis=(0, 1))
        scores.append(min(b, g) - r if blue else min(r, g) - b)
    if max(scores) < 35 or abs(scores[0] - scores[1]) < 35:
        return None
    button0, button1 = _button(rgb, 1), _button(rgb, -1)
    if button0 is None or button1 is None:
        return None
    side = 1 if scores[1] > scores[0] else -1
    return ButtonScene(side, (button0, button1), _junction(rgb))


def read_route(rgb: np.ndarray, baseline: np.ndarray) -> int:
    """Return the open branch (-1 left, +1 right), or 0 if inconclusive.

    The public scoring rule is branch = -sign(angle). In the camera we see
    the upstream end of the blade occupying the blocked channel. A blade on
    the left leaves the right channel open. Use the change from neutral so
    both dark shadows and bright metal highlights contribute.
    """
    delta = _junction(normalized_rgb(rgb)).astype(np.int16) - baseline
    changed = np.abs(delta - np.median(delta)) > 24
    # The neutral JPEGs can differ in 11 pixels along a rail. The real
    # blade changes over 180 pixels and spans most of the hinge-to-tip rows.
    left = changed[:, :12].sum(axis=1)
    right = changed[:, -12:].sum(axis=1)
    route = 1 if left.sum() > right.sum() else -1
    dominant, other = (left, right) if route > 0 else (right, left)
    if (
        dominant.sum() < 32
        or np.count_nonzero(dominant >= 2) < 10
        or dominant.sum() < 1.5 * other.sum()
    ):
        return 0
    return route


class ProbeButtonsPolicy(Skill):
    def reset(self) -> None:
        self.scene = None
        self.attempts = [0, 0]
        self.check_after = None
        self.done = False

    def _press(self, index: int) -> None:
        crossing = index == 1 and not self.attempts[1]
        self.index = index
        self.attempts[index] += 1
        self.info["presses"] = sum(self.attempts)
        self.check_after = None
        self.last_image = -float("inf")
        self.first_image = None
        self.previous_route = 0
        xy = self.scene.buttons[index]
        if crossing:
            self.move("CROSS_TRACK", (*xy, CLEAR_Z), 0.0, speed=0.75, timeout=5)
        self.move(f"APPROACH_{index}", (*xy, 0.14), 0.0, timeout=5)
        # A closed hand bottoms out at TCP z=-3 mm and can skid 16 mm
        # before the dwell finishes. Latch contact before that skid.
        self.move(
            f"PRESS_{index}",
            (*xy, -0.022),
            0.0,
            speed=0.22,
            dwell=0.50,
            contact_z=0.024,
            contact_xy=0.020,
            stall_z=0.010,
        )
        self.move(f"RETRACT_{index}", (*xy, CLEAR_Z), 0.0, speed=0.65)

    def plan(self, obs: dict, now: float) -> None:
        if self.done or now >= RELEASE_S - 4:
            self.home("WAIT_BALL")
            return
        if self.scene is None:
            self.scene = detect_scene(obs["main_rgb"], str(obs.get("prompt", "")))
            if self.scene is None:
                self.home("FIND_BUTTONS", dwell=0.15)
                return
            self.info.update(
                target_side=self.scene.target_side, buttons=self.scene.buttons
            )
            self._press(0)
            return
        if self.check_after is None:
            self.check_after = now
        # Wait for an image taken after retraction, allowing for sensor lag.
        stamp = obs.get("image_sim_time_s")
        seen = now if stamp is None else float(stamp)
        fresh = seen >= self.check_after and seen > self.last_image
        route = 0
        if fresh:
            if self.first_image is None:
                self.first_image = seen
            self.last_image = seen
            reading = read_route(obs["main_rgb"], self.scene.baseline)
            if reading == self.previous_route:
                route = reading
            self.previous_route = reading
        if not fresh or (not route and seen - self.first_image < 0.65):
            xy = self.scene.buttons[self.index]
            self.move(f"VERIFY_{self.index}", (*xy, CLEAR_Z), 0.0, dwell=0.1)
            return
        self.info.update(route=route, verified=route == self.scene.target_side)
        if route != self.scene.target_side:
            # A neutral blade may indicate a missed press. If 0 produced
            # a definite wrong branch, switch immediately. Leave enough
            # time to retract and return home even after a missed press.
            if self.index == 0 and route:
                if now < RELEASE_S - 12:
                    self._press(1)
                    return
            elif self.attempts[self.index] < 2 and now < RELEASE_S - 9:
                self._press(self.index)
                return
        self.done = True
        self.home("WAIT_BALL")
