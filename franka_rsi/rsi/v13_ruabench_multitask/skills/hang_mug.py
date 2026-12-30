"""W-U07. Pinch the back rim, then thread the loop along a moving wooden peg."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, pi, sin

import cv2
import numpy as np

from ..camera import CAM_EYE, normalized_rgb, project, unproject
from ..motion import Skill

BELT_VY = 0.009
_TABLE_Z = -0.052
# Belt surface plus the shallow carrier floor, in the robot base frame.
_RACK_FOOT_Z = -0.0115 + 0.006


@dataclass(frozen=True)
class Mug:
    x: float
    y: float
    radius: float
    height: float
    handle_offset: float


@dataclass(frozen=True)
class Rack:
    x: float
    y: float
    tip: tuple[float, float, float]
    axis: tuple[float, float, float]


def _at_x(u, v, x):
    """Intersect the pixel ray with a vertical plane at known depth."""
    px, py = unproject(u, v, 0)
    scale = (CAM_EYE[0] - x) / (CAM_EYE[0] - px)
    return float(py * scale), float(CAM_EYE[2] * (1 - scale))


def _components(mask):
    # Every crop is under 65k pixels. The 16-bit labeller avoids spinning
    # up a thread pool for a few dozen scanlines at camera cadence.
    return cv2.connectedComponentsWithStats(mask, ltype=cv2.CV_16U)


def detect_mug(rgb: np.ndarray) -> Mug | None:
    """Fit an upright cylinder from the lip, side walls and near foot.

    The mug has fixed pickup orientation (+X handle, viewed end-on). The
    three public variants share this orientation. Measure the body rather
    than assuming the diameter of one variant. The opening centre is
    estimated 14 mm outside the wall, halfway up the body.
    """
    patch = normalized_rgb(rgb)[260:332, 160:480]
    hue, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
    # Never merge a coloured glaze into a dark tabletop. Include the white
    # inside of the lip on dark desks, but also test the glaze separately
    # in case that lip is indistinguishable from a light desk. Avoid the
    # yellow and orange decoy cups and the floorboards behind the desk.
    glaze = (value > 38) & (sat > 80) & ((hue > 38) | (hue < 6))
    pale = (sat < 65) & (value > 108)
    dark = value < 128
    dark[:32] &= value[:32] < 55
    candidates = []
    for mask in (dark, glaze | pale, glaze):
        candidates.extend(_cylinders(mask))
    if not candidates:
        # Neutral glaze on neutral desks needs local intensity contrast.
        desk = np.median(value[35:67])
        neutral = (sat < 70) & ((value < 2) | (value > desk + 15))
        candidates.extend(_cylinders(neutral))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _cylinders(mask):
    _, labels, stats, _ = _components(mask.astype(np.uint8))
    for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
        if not (v and 20 <= w <= 36 and 20 <= h <= 46 and area > 0.61 * w * h):
            continue
        part = labels[v : v + h, u : u + w] == i
        body = part[h // 4 : 3 * h // 4]
        width = float(np.median(body.sum(axis=1)))
        if width < 0.80 * w or part[0].sum() > 0.85 * width:
            continue
        col = 160.5 + u + np.nonzero(body)[1].mean()
        # The near edge is one radius in front of the axis. Correct the
        # measured diameter for perspective at the estimated centre.
        front, _ = unproject(col, 260 + v + h, _TABLE_Z)
        r = 0.036
        for _ in range(2):
            scale = project(front - r, 1.0, _TABLE_Z + 0.035)[0] - 320
            r = width / (2 * scale)
        x = front - r
        if v + h == len(mask):  # conveyor hides the near foot
            x = unproject(col, 260 + v, _TABLE_Z + 0.068)[0] + r
        y = _at_x(col, 260 + v + h / 2, x)[0]
        height = _at_x(col, 260 + v, x - r)[1] - _TABLE_Z
        if not (0.25 <= x <= 0.49 and abs(y) <= 0.36):
            continue
        if 0.028 < r < 0.043 and 0.052 < height < 0.091:
            shape_error = abs(height - 0.068) + abs(r - 0.036)
            yield shape_error, Mug(x, y, r, height, r + 0.014)


def _rack_base(rgb):
    # The light rectangular foot has near-white varnish. A saturated
    # timber mask sees only its stem and front edge as disconnected parts.
    band = cv2.cvtColor(rgb[332:405], cv2.COLOR_RGB2HSV)
    amber = cv2.inRange(band, (10, 55, 55), (27, 245, 255))
    base = _fit_base(amber)
    if base is not None:
        return base
    pale = cv2.inRange(band, (9, 7, 45), (30, 245, 255))
    return _fit_base(cv2.morphologyEx(pale, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))


def _fit_base(mask):
    _, labels, stats, _ = _components(mask)
    for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
        if not (44 <= w <= 85 and 33 <= h <= 73 and 850 <= area < 3600):
            continue
        foot = labels[v : v + h, u : u + w] == i
        widths = foot.sum(axis=1)
        stems = np.flatnonzero((widths >= 5) & (widths < w / 3))
        stems = stems[stems < h // 3]
        if len(stems) < 5:
            continue
        col = u + 0.5 + np.nonzero(foot[stems])[1].mean()
        # A square foot projects to a skewed quadrilateral. Its bounding
        # box width is a poor depth estimate. Bisect the near contact and
        # far top edge (the visible front face is about 7 pixels tall).
        broad = np.flatnonzero(widths > w * 0.53)
        broad = broad[broad >= len(widths) // 5]  # clutter at the table edge
        if len(broad) > 0.53 * h:
            front = np.flatnonzero(widths > w * 0.22)[-1] + 1
            near = unproject(col, 332 + v + front, _RACK_FOOT_Z)[0]
            far = unproject(col, 332 + v + broad[0], _RACK_FOOT_Z + 0.016)[0]
            x = (near + far) / 2
        else:
            # Disk. Correct the projected width for off-axis perspective.
            near = unproject(col, 332.5 + v + h, _RACK_FOOT_Z)[0]
            scale = project(near - 0.062, 1.0, _RACK_FOOT_Z)[0] - 320
            radius = w / (2 * scale)
            x = near - radius
            y = _at_x(col, 332.5 + v + stems.mean(), x)[0]
            x = float(near - radius / np.hypot(1.0, y / (CAM_EYE[0] - x)))
        y = _at_x(col, 332.5 + v + stems.mean(), x)[0]
        if 0.655 < x < 0.765:
            return x, y
    return None


def _branches(rgb, x, y, pale=False):
    """Find the sunlit top edges of outward, upward sloping lateral pegs."""
    centre = round(project(x, y, 0.20)[0])
    left = max(0, centre - 56)
    patch = cv2.cvtColor(rgb[210:332, left : centre + 56], cv2.COLOR_RGB2HSV)
    if pale:
        mask = cv2.inRange(patch[:, :, 2], 172, 255)
    else:
        mask = cv2.inRange(patch, (11, 50, 165), (26, 240, 255))
    # Remove the stem so its highlights cannot join two shafts.
    margin = 12 if pale else 7
    mask[:, centre - left - margin : centre - left + margin] = 0
    _, labels, stats, _ = _components(mask)
    branches = {}
    for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
        if not (15 <= w <= 44 and 3 <= h <= 24 and w <= area <= (5 if pale else 4) * w):
            continue
        rows, cols = np.nonzero(labels == i)
        cols = cols + left + 0.5
        rows = rows + 210.5
        side = 1 if cols.mean() > centre else -1
        slope, intercept = np.polyfit(cols, rows, 1)
        end = cols.max() if side == 1 else cols.min()
        if not (0.12 < -side * slope < 0.75 and 20 < abs(end - centre) < 51):
            continue
        # Shift from the upper highlight to the centre of the rod.
        tip_v = slope * end + intercept + 1.2
        root_v = slope * centre + intercept + 1.2
        # Process top down. Keep the uppermost tier free of the other
        # prongs during the vertical release. Never triangulate across tiers.
        branches.setdefault(side, (end, tip_v, root_v))
    if len(branches) == 2 and abs(branches[1][1] - branches[-1][1]) > 10:
        del branches[-1]
    return branches


def detect_rack(rgb: np.ndarray) -> Rack | None:
    """Estimate the peg in 3D. Any threaded, supported peg qualifies.

    Prefer +Y for reach. Opposed pegs share a height and their midpoint
    lies on the stem. Solve that height by ray intersection, recovering
    the rack yaw as well. A single visible branch uses the nominal yaw.
    """
    rgb = normalized_rgb(rgb)
    base = _rack_base(rgb)
    if base is None:
        return None
    x, y = base
    pegs = _branches(rgb, x, y) or _branches(rgb, x, y, pale=True)
    if not pegs:
        return None
    u, v, root_v = pegs.get(1) or pegs[-1]
    plane_x = np.mean([unproject(a, b, 0)[0] for a, b, _ in pegs.values()])
    z = float(CAM_EYE[2] * (x - plane_x) / (CAM_EYE[0] - plane_x))
    tx, ty = unproject(u, v, z)
    root_z = _at_x(u, root_v, x)[1]
    axis = np.array([tx - x, ty - y, z - root_z])
    if not (0.12 < z < 0.34 and 0.037 < abs(ty - y) < 0.105):
        return None
    if abs(axis[0]) > 0.26 * abs(axis[1]) or not 0 < axis[2] < 0.060:
        return None
    axis /= np.linalg.norm(axis)
    return Rack(x, y, (tx, ty, z), tuple(axis.tolist()))


class HangMugPolicy(Skill):
    def reset(self):
        self.stage = "ACQUIRE"
        self.begin = self.now
        self.mug = self.rack = None
        self.stamp = self.last_stamp = None
        self.correction = 0.0
        self.retried = False
        self.hook_retries = 0

    def observe(self, obs, now):
        if (
            self._moves
            and self._moves[0].name == "MUG_LIFT"
            and self._moves[0].started is None
        ):
            self.lift_started = now
        if self.stage == "DONE" or (self.calls - 1) % 5:
            return
        rgb = obs.get("main_rgb")
        if rgb is None:
            return
        stamp = obs.get("image_sim_time_s")
        stamp = now if stamp is None else float(stamp)
        if not np.isfinite(stamp) or (
            self.last_stamp is not None and stamp <= self.last_stamp
        ):
            return
        self.last_stamp = stamp
        if self.mug is None:
            self.mug = detect_mug(rgb)
            if self.mug:
                self.arm_view = normalized_rgb(rgb)[50:200:4, 240:400:4].copy()
                self.info["mug"] = [
                    self.mug.x,
                    self.mug.y,
                    self.mug.radius,
                    self.mug.height,
                ]
        if self.rack is None:
            self.rack = detect_rack(rgb)
            if self.rack:
                self.stamp = stamp
                self.last_y = self.rack.y
                self.info.update(peg=self.rack.tip, axis=self.rack.axis)
        else:
            # The robot can hide the branch during pickup. Track the base
            # only, retaining the 3D branch fit from the unobstructed view.
            base = _rack_base(normalized_rgb(rgb))
            if base and abs(base[0] - self.rack.x) < 0.009:
                expected = (
                    self.rack.y + BELT_VY * (stamp - self.stamp) + self.correction
                )
                error = base[1] - expected
                if abs(error) < 0.009 and base[1] > self.last_y + 0.001:
                    self.last_y = base[1]
                    shift = 0.35 * error
                    self.correction += shift
                    for move in self._moves:
                        if move.vy:
                            move.xyz[1] += shift

    def plan(self, obs, now):
        if self.calls == 1:
            self.phase = "HOLD"  # acquire while preserving the initial gripper width
            return
        if self.stage == "ACQUIRE":
            if self.mug is None or self.rack is None:
                self.phase = "ACQUIRE"
                # Reacquire on fresh frames if the rack starts occluded.
                # The full moving window lasts much longer than pickup.
                return
            # Wait with the cup supported on the desk for upstream racks.
            if self._tip(now)[1] < -0.30 and now - self.begin < 30:
                self.phase = "WAIT_REACH"
                return
            self._pick()
            self.stage = "PICK"
        elif self.stage == "PICK":
            missed = self._missed_pickup(obs)
            if missed:
                if self.retried:
                    self.phase = self.stage = "DONE"
                    self.info["empty_grasp"] = True
                    return
                self.retried = self.info["regrasp"] = True
                self.mug = missed
                self._pick()
                return
            self._approach(now)
        elif self.stage == "REHOOK":
            self._approach(now)
        elif self.stage == "APPROACH":
            self._thread(now)
        else:
            self.phase = self.stage = "DONE"

    def _tip(self, now):
        tip = np.array(self.rack.tip)
        tip[1] += BELT_VY * (now - self.stamp) + self.correction
        return tip

    def _missed_pickup(self, obs):
        """Require both an empty pinch and a fresh view of the cup on the desk."""
        if obs["state"][7] > 0.0015 or obs.get("main_rgb") is None:
            return None
        stamp = obs.get("image_sim_time_s")
        if stamp is not None and not float(stamp) > self.lift_started:
            return None
        rgb = normalized_rgb(obs["main_rgb"])
        # A delayed image can still contain the initial arm and cup.
        if cv2.absdiff(rgb[50:200:4, 240:400:4], self.arm_view).mean() < 8:
            return None
        mug = detect_mug(rgb)
        if mug and np.hypot(mug.x - self.mug.x, mug.y - self.mug.y) < 0.025:
            return mug
        return None

    def _pick(self):
        mug = self.mug
        # Close radially with one finger inside the cup and one outside.
        # The handle remains entirely clear, including during release.
        self.rim = mug.radius - 0.003
        # A vertical tool exceeds the folded elbow limit near the base.
        # Pinch the rear quadrant and tilt along its tangent there.
        close = np.hypot(mug.x - self.rim, mug.y) < 0.325
        self.bias = -0.80 if close else 0.0
        self.pitch = -0.42 if close else 0.0
        xy = (mug.x - self.rim * cos(self.bias), mug.y - self.rim * sin(self.bias))
        self.depth = 0.024 if self.retried else 0.019
        pinch = (*xy, _TABLE_Z + mug.height - self.depth)
        pose = dict(yaw=pi / 2 + self.bias, pitch=self.pitch)
        self.move("RIM_HOVER", (*xy, 0.145), 0.042, timeout=7.0, speed=0.68, **pose)
        self.move("RIM_ALIGN", (*xy, pinch[2] + 0.050), 0.042, tolerance=0.003, **pose)
        stop = dict(**pose, contact_z=0.002, stall_z=0.006, tolerance=0.002)
        self.move("RIM_DESCEND", pinch, 0.042, speed=0.085, **stop)
        self.move("RIM_PINCH", pinch, 0.0, dwell=0.40, **stop)
        self.move("MUG_LIFT", (*xy, 0.15), 0.0, speed=0.22, timeout=5.0, **pose)

    def _approach(self, now):
        # Preserve the grasp pitch and rotate only about vertical so
        # that even the near-base, oblique pickup keeps the mug upright.
        tip = self._tip(now + 0.15)
        axis = np.array(self.rack.axis)
        yaw = atan2(axis[1], axis[0]) % pi
        handle = np.array([sin(yaw), -cos(yaw), 0.0])
        yaw += self.bias
        radial = np.array([sin(yaw), -cos(yaw), 0.0])
        offset = -self.mug.handle_offset * handle - self.rim * radial
        offset[2] = self.mug.height / 2 - self.depth
        self.offset, self.yaw = offset, yaw
        self.info["intercept"] = tip.tolist()
        self.stage = "APPROACH"
        # On hardware-rate feedback the loaded TCP followed the moving
        # approach with 5.45–5.88 mm residual for >4 s. Capture in free
        # space first and let this error settle before entering the loop.
        self.move(
            "PEG_APPROACH",
            tip + offset + 0.05 * axis,
            0.0,
            yaw=yaw,
            pitch=self.pitch,
            vy=BELT_VY,
            tolerance=0.009,
            dwell=0.45,
            speed=0.42,
            timeout=9,
        )

    def _thread(self, now):
        tip = self._tip(now + 0.15)
        axis = np.array(self.rack.axis)
        # Estimate loaded-arm sag at the *current* belt position, not
        # from the error at first entry into the approach tolerance.
        error = tip + self.offset + 0.05 * axis - self.tcp
        if np.linalg.norm(error) > 0.012:
            self._approach(now)
            return
        trim = np.clip(error, -0.005, 0.005)
        trim[1] *= 0.5  # _tip already includes 150 ms of belt lead
        self.info["peg_trim"] = trim.tolist()
        self.origin = self.offset + trim
        self.stage = "HOOK"
        # Hold each axial waypoint through the feedback lag. Even after
        # compensation the servo measures error to the *commanded* pose.
        follow = dict(yaw=self.yaw, pitch=self.pitch, vy=BELT_VY, tolerance=0.007)
        align = tip + self.origin + 0.012 * axis
        thread = tip + self.origin - 0.017 * axis
        seat = thread - (0, 0, 0.012)
        # A 5.5 mm step at 10 Hz can be entirely consumed by tracking
        # error. Split the insertion at the mouth, keeping enough servo
        # travel per tick for both the belt and the vertical correction.
        self.move("PEG_ALIGN", align, 0.0, speed=0.12, dwell=0.25, **follow)
        self.move("PEG_ENTER", tip + self.origin, 0.0, speed=0.12, dwell=0.15, **follow)
        self.move("PEG_THREAD", thread, 0.0, speed=0.12, dwell=0.25, **follow)
        stop = dict(**follow, contact_z=0.003, stall_z=0.010)
        self.move("PEG_SEAT", seat, 0.0, speed=0.06, dwell=0.35, **stop)
        self.move("RIM_RELEASE", seat, 0.024, dwell=0.20, **stop)
        self.move("RIM_OPEN", seat, 0.042, dwell=0.15, **stop)
        self.move(
            "PEG_RETREAT",
            seat + (0, 0, 0.085),
            0.042,
            speed=0.14,
            timeout=4.5,
            **follow,
        )
        self.move(
            "CLEAR_RACK", (0.45, 0.0, 0.315), 0.042, yaw=self.yaw, speed=0.40, timeout=5
        )

    def _on_timeout(self, move):
        self._moves.clear()
        if (
            move.name
            in ("PEG_APPROACH", "PEG_ALIGN", "PEG_ENTER", "PEG_THREAD", "PEG_SEAT")
            and self.hook_retries < 2
            and self._tip(self.now)[1] < 0.24
        ):
            self.hook_retries += 1
            self.info["hook_retries"] = self.hook_retries
            self.stage = "REHOOK"
            # Stay closed. Outside the peg, replan from the measured TCP.
            # If partly threaded, unload then back out along the moving
            # shaft before attempting another intercept.
            if move.name != "PEG_APPROACH":
                axis = np.array(self.rack.axis)
                center = self._tip(self.now + 0.15) + self.origin
                follow = dict(
                    yaw=self.yaw,
                    pitch=self.pitch,
                    vy=BELT_VY,
                    speed=0.14,
                    tolerance=0.009,
                    timeout=4,
                )
                if move.name == "PEG_SEAT":
                    self.move("UNSEAT", center - 0.017 * axis, 0.0, **follow)
                self.move("BACK_OUT", center + 0.04 * axis, 0.0, **follow)
            return
        # Never advance to release on a failed approach.
        self.stage = "DONE"
        if move.name != "RECOVER" and self.tcp[2] < 0.35:
            high = (*self.tcp[:2], min(self.tcp[2] + 0.095, 0.36))
            self.move(
                "RECOVER",
                high,
                move.grip,
                yaw=move.yaw,
                pitch=move.pitch,
                speed=0.15,
                timeout=1.5,
            )
