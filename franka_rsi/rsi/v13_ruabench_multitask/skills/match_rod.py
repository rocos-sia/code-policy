"""W-U17. Measure rod sizes and intercept covered channels on the moving belt."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, sin, sqrt

import cv2
import numpy as np

from ..camera import normalized_rgb, project, unproject
from ..motion import Skill

BELT_X = 0.69
BELT_VY = 0.009
LID_HEIGHT = 0.064
HANDLE_Z = 0.070
SIZES = {"short": 0.065, "medium": 0.110, "long": 0.160}


@dataclass(frozen=True)
class Rod:
    x: float
    y: float
    length: float
    yaw: float


def detect_rods(rgb: np.ndarray) -> dict[str, Rod]:
    """Measure the three top faces in metres before the robot enters the view.

    The support can be near black or near white. The lit faces are midtones
    on either finish, with much darker vertical sides. Above the table edge
    subtract the local background (wall, robot mount, wall) row by row.
    """
    rgb = normalized_rgb(rgb)
    patch = rgb[285:319, 242:398]
    value = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    mask = (value > 54) & (value < 151)
    for start, end in ((0, 53), (53, 103), (103, 156)):
        band = patch[:8, start:end]
        background = np.median(band, axis=1, keepdims=True)
        mask[:8, start:end] &= np.abs(band - background).max(axis=2) > 30
    mask = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # Fit oriented rectangles in the top plane. The principal variance of
    # a uniformly filled rectangle is length^2 / 12, robust to edge noise.
    corners = [(x, y) for x in (0.2, 0.45) for y in (-0.2, 0.2)]
    camera = np.float32([project(x, y, -0.016) for x, y in corners])
    matrix = cv2.getPerspectiveTransform(camera, np.float32(corners))
    rods = []
    for i, (_, _, w, h, area) in enumerate(stats[1:], 1):
        if not (6 <= w <= 36 and 7 <= h <= 30 and area >= 55):
            continue
        v, u = np.nonzero(labels == i)
        uv = np.column_stack((u + 242.5, v + 285.5))
        xy = cv2.perspectiveTransform(uv[None], matrix)[0]
        # Each pixel covers a larger physical area at the far end.
        weights = np.abs(uv @ matrix[2, :2] + matrix[2, 2]) ** -3
        x, y = np.average(xy, axis=0, weights=weights)
        variance, axes = np.linalg.eigh(np.cov(xy.T, aweights=weights))
        length = sqrt(12 * variance[1])
        yaw = atan2(axes[1, 1], axes[0, 1])
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        if 0.269 < x < 0.351 and abs(yaw) < 0.42:
            rods.append(Rod(float(x), float(y), length, yaw))

    rods.sort(key=lambda rod: rod.length)
    if len(rods) == 3 and all(
        abs(rod.length - nominal) < 0.020 for rod, nominal in zip(rods, SIZES.values())
    ):
        return dict(zip(SIZES, rods))
    # For flat lighting the top and sides can have indistinguishable
    # intensity. Measure the entire silhouette against a bright support.
    return _silhouettes(rgb)


def _silhouettes(rgb: np.ndarray) -> dict[str, Rod]:
    """Recover rod endpoints from their far top and near bottom silhouettes."""
    # The table ends at row 292. A long piece can extend above that edge.
    # Preserve both saturated paint and graphite darker than the wall but
    # brighter than the shadow under the robot mount.
    patch = rgb[282:324, 233:407]
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    mask = hsv[..., 2] < 183
    value = hsv[:11, :, 2]
    mask[:11] &= (hsv[:11, :, 1] > 88) | ((value > 35) & (value < 76))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    rods = []
    for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
        if not (8 <= w <= 36 and 16 <= h <= 41 and area >= 135):
            continue
        region = labels[v : v + h, u : u + w] == i
        # Suppress individual antialiased outliers at either end.
        rows = np.flatnonzero(region.sum(axis=1) >= 4)
        if len(rows) < 15:
            continue
        first, last = rows[[0, -1]]
        left = u + 233.5
        far = left + np.nonzero(region[first : first + 2])[1].mean()
        near = left + np.nonzero(region[last - 1 : last + 1])[1].mean()
        x0, y0 = unproject(far, 282 + v + first, -0.016)
        x1, y1 = unproject(near, 283 + v + last, -0.052)
        length = hypot(x1 - x0, y1 - y0)
        yaw = atan2(y1 - y0, x1 - x0)
        if 0.042 < length < 0.19 and abs(yaw) < 0.45:
            rod = Rod((x0 + x1) / 2, (y0 + y1) / 2, length, yaw)
            rods.append((rod, v + last == len(mask) - 1))
    if len(rods) != 3:
        return {}
    rods.sort(key=lambda pair: pair[0].length)
    result = {}
    for (rod, clipped), (name, nominal) in zip(rods, SIZES.items()):
        if clipped:
            # The near end can disappear behind the belt. After visual
            # ranking, center the grasp from the visible far end and size.
            dx = 0.5 * max(0.0, nominal - rod.length) * cos(rod.yaw)
            rod = Rod(rod.x + dx, rod.y, rod.length, rod.yaw)
        result[name] = rod
    return result


def _plane(rgb, x, y, z, width, height):
    """Rectify the carrier plane at 2 mm/px, +X down and +Y right."""
    source = (
        np.float32(
            [
                project(x + i * 0.001 * height, y + j * 0.001 * width, z)
                for i in (-1, 1)
                for j in (-1, 1)
            ]
        )
        - 0.5
    )
    dest = np.float32([(0, 0), (width, 0), (0, height), (width, height)])
    matrix = cv2.getPerspectiveTransform(source, dest)
    return cv2.warpPerspective(normalized_rgb(rgb), matrix, (width, height))


def _lids(rgb):
    # Integrate along X to span the handle's shadow. The plate is 172 mm
    # wide and brighter than the belt even with a non-white finish.
    plane = _plane(rgb, BELT_X, 0, LID_HEIGHT, 720, 130)
    bright = plane.max(axis=2) > 135
    # The near edge includes bright side walls on off-axis boxes. Favor
    # the far half of the plate to keep them out of the width estimate.
    covered = bright[14:80].mean(axis=0) > 0.68
    runs = np.flatnonzero(np.diff(np.r_[False, covered, False])).reshape(-1, 2)
    for i, (start, end) in enumerate(runs):
        # A fin handle casts a narrow, full-height shadow in this band.
        # Join only pairs fitting one plate, never neighboring covers.
        if 27 <= end - start < 55:
            for left, right in runs[i + 1 :]:
                if left - end > 12:
                    break
                if 78 <= right - start <= 96:
                    end = right
                    break
        if 46 <= end - start < 86 and start < 20:
            # A newly arriving lid is clipped by the left edge of main_rgb.
            start = end - 86
        if not 76 <= end - start <= 96:
            continue
        y = float((start + end - 1) * 0.001 - 0.72)
        # Estimate the small belt X offset from the plate's near edge.
        interior = bright[:, max(0, start + 8) : end - 8]
        if interior[14:40].mean() < 0.65:
            continue  # The recessed rear wall of an already open carrier.
        rows = np.flatnonzero(interior.mean(axis=1) > 0.6)
        if rows.size:
            dx = float(np.clip((rows[-1] + 0.5 - 120) * 0.002, -0.01, 0.01))
            yield BELT_X + dx, y


def detect_carriers(rgb: np.ndarray) -> list[float]:
    """Return visible lid center Y positions in metres, from left to right."""
    return [y for _, y in _lids(rgb)]


def _interior(rgb, x, y, z):
    patch = _plane(rgb, x, y, z, 64, 110)
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    flanks = np.minimum(gray[:, 4:15].mean(axis=1), gray[:, -15:-4].mean(axis=1))
    return patch, gray, flanks[:, None]


def _handle_present(rgb, x, y):
    """An unrecovered lid has a long central shadow on an otherwise flat plate."""
    _, gray, flanks = _interior(rgb, x, y, LID_HEIGHT)
    shadow = gray[:64, 20:44] < 0.83 * flanks[:64] - 3
    return flanks[14:65].std() < 18 and np.count_nonzero(shadow.sum(axis=1) > 2) > 25


def _rim_yaw(rgb: np.ndarray, x: float, y: float) -> float:
    """Fit the long outer edge on the side facing away from the camera."""
    # The side facing the camera also shows the vertical wall. Scan from
    # the belt inwards on the opposite side, where the rim is a silhouette.
    side = -1 if y < 0 else 1
    rim = _plane(rgb, x, y + side * 0.082, 0.050, 20, 90)
    gray = cv2.cvtColor(rim, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gradient = np.diff(gray[:, ::-side], axis=1)
    col = (gradient > 26).argmax(axis=1)
    rows = np.flatnonzero((col > 0) & (col < 18))
    if len(rows) < 54:
        return 0.0
    # Interpolate the transition across three pixels. A pixel of slope
    # across the rim already moves the far end of a long rod by ~2 mm.
    col = col[rows]
    weights = gradient[rows[:, None], col[:, None] + [-1, 0, 1]].clip(min=0)
    edge = col + (weights[:, 2] - weights[:, 0]) / weights.sum(axis=1)
    slope, offset = np.polyfit(rows, edge, 1)
    good = abs(edge - (rows * slope + offset)) < 1.5
    if good.sum() < 54:
        return 0.0
    slope = np.polyfit(rows[good], edge[good], 1)[0]
    return atan2(-side * slope, 1) if 0.008 < abs(slope) < 0.08 else 0.0


def _slot_pose(
    rgb: np.ndarray, y: float, x: float
) -> tuple[str | None, float, float, float]:
    """Classify and center the exposed groove independently of the lid.

    The floor is almost as bright as the surround. In the low external
    view only the amber end wall is consistently in shadow. Its far edge
    lies half a channel length behind the center on the insert plane.
    """
    # The near edge of a lid can be displaced from the insert by ~10 mm,
    # more than the end clearance. Reference the known belt center instead.
    patch, value, flanks = _interior(rgb, BELT_X, y, 0.032)
    dark = (value < 0.65 * flanks - 8).astype(np.uint8)
    # Remove thin lateral shadows where the near wall hides the bottom.
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 7), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    for col, row, w, h, area in stats[1:]:
        if not (14 <= w <= 25 and 7 <= h <= 20 and 6 <= row <= 43):
            continue
        if abs(col + w / 2 - 32) > 7 or area < 0.68 * w * h:
            continue
        # The end wall spans ~38 mm. Both decoys lack this feature.
        r, _, b = patch[row : row + h, col : col + w].mean(axis=(0, 1))
        if r - b > 10:
            # The transition lies between the last bright row and first
            # dark row. Add back the nominal half-length and 5 mm clearance.
            edge = BELT_X + (row - 55.5) * 0.002
            # Use the lid as a weak prior at the extremes of the public
            # +/-10 mm X jitter, where a pixel can change the length class.
            length = 2 * (0.75 * BELT_X + 0.25 * x - edge) - 0.010
            size = min(SIZES, key=lambda key: abs(length - SIZES[key]))
            half = (SIZES[size] + 0.010) / 2
            # Correct perspective to the midpoint ~7 mm below the rim.
            end_y = (y + (col + (w - 1) / 2 - 32) * 0.002) * (0.673 / 0.666)
            # The shadow locates the far end. Following its Y at zero yaw
            # misses the near end by the full channel length times sin(yaw).
            yaw = _rim_yaw(rgb, edge + half, end_y)
            cx = float(np.clip(edge + half * cos(yaw), BELT_X - 0.01, BELT_X + 0.01))
            return size, cx, float(end_y + half * sin(yaw)), yaw

    # A uniformly dark recess can instead be measured by its entire area.
    _, value, flanks = _interior(rgb, x, y, 0.050)
    dark = (value < 0.87 * flanks - 7).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((4, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    for col, row, w, h, area in stats[1:]:
        if abs(col + w / 2 - 32) > 7 or abs(row + h / 2 - 55) > 12:
            continue
        if 14 <= w <= 26 and 25 <= h <= 95 and area > 0.75 * w * h:
            length = h * 0.002
            size = "short" if length < 0.095 else "medium" if length < 0.141 else "long"
            return size, x, y, _rim_yaw(rgb, x, y)
    return None, x, y, 0.0


def _slot(rgb: np.ndarray, y: float, x: float) -> tuple[str | None, float, float]:
    return _slot_pose(rgb, y, x)[:3]


def measure_slot(rgb: np.ndarray, y: float, x: float = BELT_X) -> str | None:
    return _slot(rgb, y, x)[0]


@dataclass(frozen=True)
class Carrier:
    x: float
    y0: float
    yaw: float = 0.0

    def y(self, t: float) -> float:
        return self.y0 + t * BELT_VY


class MatchRodPolicy(Skill):
    def reset(self) -> None:
        self.start_time = self.now
        self.rods = {}
        self.tracks: list[Carrier] = []
        self.last_scan = -float("inf")
        self.inspected: list[Carrier] = []
        self.parks = [-0.312, 0.312, -0.505, 0.505]
        self.used: set[str] = set()
        self.inspecting = False
        self.inspect_after = None

    def observe(self, obs, now: float) -> None:
        """Associate lid detections in belt coordinates, including during manipulation."""
        self.info["measured_width"] = float(obs["state"][7])
        stamp = obs.get("image_sim_time_s")
        self.image_t = now if stamp is None else float(stamp)
        if self.phase == "INSPECT" and self.inspect_after is None:
            # The lid is already parked. Reject exposures from before removal.
            self.inspect_after = now
        if self.image_t - self.last_scan < 0.2:
            return
        self.last_scan = self.image_t
        rgb = obs["main_rgb"]
        if self.phase == "ROD_GRASP":
            # A second unobstructed view just before transfer limits drift
            # from the single exposure taken immediately after lid removal.
            self._refine_groove(rgb)
        if len(self.used) == 3:
            return
        if not self.rods:
            self.rods = detect_rods(rgb)
            self.info["rods"] = {name: rod.length for name, rod in self.rods.items()}
        updated = []
        for x, y in _lids(rgb):
            y0 = y - BELT_VY * self.image_t
            for prior in self.tracks:
                if abs(prior.y0 - y0) < 0.025:
                    x = (prior.x + x) / 2
                    y0 = (prior.y0 + y0) / 2
                    break
            updated.append(Carrier(x, y0))
        self.tracks = updated
        self.info["carriers"] = [lid.y(now) for lid in self.tracks]

    def _set_groove(self, carrier: Carrier) -> None:
        self.groove = carrier
        self.info["groove"] = (carrier.x, carrier.y0)
        self.info["groove_yaw"] = carrier.yaw

    def _refine_groove(self, rgb):
        predicted = self.groove.y(self.image_t)
        size, x, y, yaw = _slot_pose(rgb, predicted, self.groove.x)
        if size != self.info["slot"] or abs(y - predicted) > 0.010:
            return
        dx, dy = (x - self.groove.x) / 2, (y - predicted) / 2
        yaw = (self.groove.yaw + yaw) / 2
        self._set_groove(Carrier(self.groove.x + dx, self.groove.y0 + dy, yaw))
        for move in self._moves:
            if move.name.startswith("SLOT_"):
                move.xyz[:2] += (dx, dy)
                move.yaw = yaw

    def _servo(self, q, hand, dt):
        move = self._moves[0]
        if move.name == "SLOT_LOWER" and move.reached is not None:
            # A brief dip followed by a rebound must restart the dwell.
            if abs(self.tcp[2] - move.xyz[2]) > move.contact_z:
                move.reached = None
        return super()._servo(q, hand, dt)

    def _on_timeout(self, move):
        if move.name == "SLOT_LOWER":
            # The lift retains the refined center and the original belt clock.
            lower, release, lift = self._moves
            x, y, _ = self.target
            if self.info["reseats"] == 2:
                # Both ends tried. Relieve the load just above the mouth
                # for a final gravity-assisted release at the center.
                self._moves.popleft()
                release.xyz[:] = (*lift.xyz[:2], 0.057)
                self.move(
                    "SLOT_UNLOAD",
                    (self.groove.x, y, 0.057),
                    0.0,
                    yaw=move.yaw,
                    vy=BELT_VY,
                    speed=0.10,
                    dwell=0.15,
                    tolerance=0.004,
                )
                self._moves.rotate(1)
                return
            # Unload vertically before shifting within the 5 mm end gap.
            # First oppose the observed deflection, then try the other end.
            if self.info["reseats"] == 0:
                dx = -0.0025 if self.tcp[0] >= x else 0.0025
            else:
                dx = self.groove.x - x
            self.info["reseats"] += 1
            lower.xyz[0] = release.xyz[0] = self.groove.x + dx
            move.started = move.reached = move.stall_start = None
            self.move(
                "SLOT_RESEAT",
                (x, y, 0.076),
                0.0,
                yaw=move.yaw,
                vy=BELT_VY,
                speed=0.30,
                tolerance=0.008,
                timeout=1.2,
            )
            self._moves.rotate(1)
        elif move.name in {"SLOT_RESEAT", "SLOT_RELEASE", "STAGE"}:
            self._moves.popleft()
        else:
            super()._on_timeout(move)

    def plan(self, obs, now: float) -> None:
        if self.inspecting:
            carrier = self.inspected[-1]
            if self.inspect_after is None or self.image_t < self.inspect_after:
                self.move("INSPECT", self.park_hover, 0.05, pitch=self.pitch)
                return
            size, x, y, yaw = _slot_pose(
                obs["main_rgb"], carrier.y(self.image_t), carrier.x
            )
            if size is None and self.image_t - self.inspect_after < 0.30:
                self.move("INSPECT", self.park_hover, 0.05, pitch=self.pitch)
                return
            if (
                size is None
                and not self.retried
                and carrier.y(now) < 0.17
                and _handle_present(obs["main_rgb"], carrier.x, y)
            ):
                # A visible handle means a missed grasp, not an empty box.
                self._open(carrier, now, retry=True)
                return
            self.inspecting = False
            self.info["slot"] = size
            if size in self.rods and size not in self.used:
                groove = Carrier(x, y - self.image_t * BELT_VY, yaw)
                self.used.add(size)
                self._insert(self.rods[size], groove, now)
                return

        if len(self.used) == 3 or len(self.inspected) == 5:
            self.home("DONE", 0.05)
            return

        # The leading visible lid has the least time left in the workspace.
        # Reference track identity to t=0, so moving inspected boxes are
        # excluded even when their bright rims look like lids.
        for lid in reversed(self.tracks):
            if not self.rods or lid.y(now) > 0.22:
                continue
            if any(abs(lid.y0 - prev.y0) < 0.16 for prev in self.inspected):
                continue
            if lid.y(now) < -0.500:
                # Wait clear of the incoming handles, already oriented for
                # the reach. Never descend to a still-unreachable carrier.
                self.move(
                    "STAGE",
                    (0.665, -0.485, 0.15),
                    0.05,
                    pitch=0.30,
                    speed=1.0,
                    tolerance=0.035,
                    timeout=6,
                )
                return
            self._open(lid, now)
            self.inspected.append(lid)
            return
        self.home("WAIT", 0.05, dwell=0.15)

    def _parking_pose(self, lid_y: float) -> tuple[float, float, float]:
        # Stacking onto a narrow handle can tip a cover onto the rods.
        # Use four separate spots. Prefer the vacated central pickup lane
        # for the fifth, otherwise use just one layer at the public pitch.
        z = -0.052 + (HANDLE_Z - 0.050) + 0.008
        if self.parks:
            y = min(self.parks, key=lambda y: abs(y - lid_y))
            self.parks.remove(y)
        else:
            y = 0.0
            if any(
                name not in self.used
                and abs(rod.y) < 0.11 + abs(rod.yaw) * rod.length / 2
                for name, rod in self.rods.items()
            ):
                y = -0.312 if lid_y < 0 else 0.312
                z += 0.055
        return 0.30, y, z

    def _open(self, lid: Carrier, now: float, *, retry: bool = False) -> None:
        self.inspecting = True
        self.inspect_after = None
        self.retried = retry
        # The fin runs along X. At the upstream edge pitch about the
        # closing axis and grip slightly inboard, keeping both pads level.
        # Maintain this orientation until the plate is safely parked.
        pitch = min(0.30, max(0.0, (-lid.y(now) - 0.37) * 2.4))
        self.pitch = pitch
        offset = 0.015 * pitch / 0.30
        xy = (lid.x - offset, lid.y(now + 0.24))
        width = 0.065 if retry else 0.05
        self.move(
            "LID_HOVER",
            (*xy, 0.14),
            width,
            vy=BELT_VY,
            speed=1.05,
            pitch=pitch,
            tolerance=0.009,
            timeout=6,
        )
        # The fingers can bottom on a plate a few mm above the nominal
        # handle center. A moving, laterally aligned stop is still a grasp.
        lid_stop = dict(contact_z=0.007, contact_xy=0.008, stall_z=0.008, pitch=pitch)
        self.move(
            "LID_DESCEND",
            (*xy, HANDLE_Z),
            width,
            vy=BELT_VY,
            speed=0.44,
            **lid_stop,
        )
        self.move("LID_GRASP", (*xy, HANDLE_Z), 0.0, vy=BELT_VY, dwell=0.32, **lid_stop)
        self.move(
            "LID_LIFT",
            (*xy, 0.14),
            0.0,
            vy=BELT_VY,
            speed=0.58,
            pitch=pitch,
            tolerance=0.012,
        )
        if not retry:
            self.park = self._parking_pose(xy[1])
        # At high pitch the folded elbow cannot reach the center parking
        # lane at X=0.30. The near edge at X=0.51 stays off the belt.
        park = (0.39 if pitch else self.park[0], *self.park[1:])
        self.park_hover = (*park[:2], 0.085)
        self.move(
            "PARK_HOVER",
            (*park[:2], 0.14),
            0.0,
            pitch=pitch,
            speed=1.05,
            tolerance=0.014,
            timeout=7,
        )
        self.move("PARK_LOWER", park, 0.0, speed=0.63, **lid_stop)
        self.move("PARK_RELEASE", park, 0.05, dwell=0.25, **lid_stop)
        self.move(
            "PARK_LIFT", self.park_hover, 0.05, pitch=pitch, speed=0.85, tolerance=0.012
        )
        # The parked arm leaves the entire carrier visible in main_rgb.
        # Avoid traversing the belt twice just to acquire an inspection.
        self.move("INSPECT", self.park_hover, 0.05, pitch=pitch, dwell=0.2)

    def _insert(self, rod: Rod, carrier: Carrier, now: float) -> None:
        # Grip 4 mm above center so the rod projects below the pads and
        # enters the recess before the fingers encounter the insert.
        grip = (rod.x, rod.y, -0.030)
        high = (rod.x, rod.y, 0.135)
        self.move(
            "ROD_HOVER", (rod.x, rod.y, 0.085), 0.05, yaw=rod.yaw, speed=1.05, timeout=5
        )
        self.move("ROD_DESCEND", grip, 0.05, yaw=rod.yaw, speed=0.48)
        self.move("ROD_GRASP", grip, 0.0, yaw=rod.yaw, dwell=0.32)
        self.move("ROD_LIFT", high, 0.0, yaw=rod.yaw, speed=0.62, tolerance=0.010)
        # Match the rim yaw during transfer. Continue advancing the target
        # through the settling dwell, opening of the fingers and withdrawal.
        # Observed TCP trails a moving command by ~3 mm at 9 mm/s.
        period = (now - self.start_time) / max(1, self.calls - 1)
        lead = min(0.32, 3.2 * period)
        xy = (carrier.x, carrier.y(now + lead))
        self._set_groove(carrier)
        self.info["reseats"] = 0
        seat = (*xy, 0.042)
        track = dict(vy=BELT_VY, yaw=carrier.yaw)
        self.move("SLOT_HOVER", (*xy, 0.135), 0.0, speed=0.95, timeout=6, **track)
        # Synchronize above the rim before the last 21 mm. A high stall
        # is a lip strike, even if XY is close and the fingers are steady.
        self.move("SLOT_ALIGN", (*xy, 0.063), 0.0, speed=0.46, dwell=0.10, **track)
        self.move(
            "SLOT_LOWER",
            seat,
            0.0,
            speed=0.14,
            dwell=0.25,
            timeout=1.3,
            tolerance=0.003,
            contact_z=0.003,
            contact_xy=0.004,
            **track,
        )
        self.move("SLOT_RELEASE", seat, 0.05, dwell=0.35, **track)
        self.move("SLOT_LIFT", (*xy, 0.14), 0.05, speed=0.65, tolerance=0.010, **track)
