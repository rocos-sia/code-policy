"""TRACK-PACK-01. Clear the circular railway, fold the carton and ship it."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, dist, isfinite, pi, sin

import cv2
import numpy as np

from ..camera import normalized_rgb, project, unproject
from ..kinematics import Q_INIT, fk, solve_ik, step_toward_q
from ..motion import Skill

XY = tuple[float, float]

# All Cartesian coordinates are relative to the Panda. The track has eight
# occupied arcs, with +/-10 mm jitter along the rail. Only 3-4 are tall.
ARCS = (0.19, 0.29, 0.39, 0.49, 0.62, 0.75, 0.88, 1.01)
RAIL_Z = -0.032
TRAIN_SPEED = 0.013
NOSE_GAP = 0.105  # observed centre-to-obstacle gap at first contact
LAP = 2 * pi * 0.2
BELT_VY = 0.004
TRAY_X = 0.77
SHIPPING_Y = 0.25
DWELL = 2.0

# The tall carton's +90 degree rotation maps local east to world +Y.
# Each row is (outward unit vector, hinge offset, hinge height).
PANELS = {
    "EAST": ((0, 1), 0.16092, 0.14203),
    "WEST": ((0, -1), 0.16089, 0.14203),
    "NORTH": ((-1, 0), 0.09752, 0.14803),
    "SOUTH": ((1, 0), 0.09751, 0.14803),
}


@dataclass(frozen=True)
class Obstacle:
    slot: int
    xy: XY
    height: float
    yaw: float | None = None


@dataclass(frozen=True)
class TrackScene:
    obstacles: tuple[Obstacle, ...]
    carton: XY | None
    tray: XY | None


def _rail_xy(arc: float) -> XY:
    return 0.1 + 0.2 * cos(arc / 0.2), -0.49 + 0.2 * sin(arc / 0.2)


def _arc(xy: XY) -> float:
    return 0.2 * atan2(xy[1] + 0.49, xy[0] - 0.1) % LAP


def _signed_delta(arc: float) -> float:
    return (arc + LAP / 2) % LAP - LAP / 2


def detect_train(rgb: np.ndarray) -> XY | None:
    """Localize the red chassis under a broad blue cab on the rail."""
    region = normalized_rgb(rgb)[205:315, 52:260]
    h, s, v = cv2.split(cv2.cvtColor(region, cv2.COLOR_RGB2HSV))
    blue = (h >= 85) & (h <= 115) & (s > 70) & (v > 45)
    red = ((h < 9) | (h > 170)) & (s > 90) & (v > 50)
    contours, _ = cv2.findContours(
        red.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        if cv2.boundingRect(contour)[2] < 20:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] < 145:
            continue
        u = moments["m10"] / moments["m00"]
        row = moments["m01"] / moments["m00"]
        i, j = round(row), round(u)
        if blue[max(i - 52, 0) : i, max(j - 37, 0) : j + 37].sum() < 350:
            continue
        # The axle sits at .868 m world Z. A side view exposes slightly
        # more of the bottom of the chassis than its top.
        xy = unproject(52.5 + u, 205.5 + row, 0.010)
        if abs(np.hypot(xy[0] - 0.1, xy[1] + 0.49) - 0.2) < 0.05:
            return xy
    return None


def _silhouettes(region, mask):
    """Separate adjacent cargo whose projected outlines touch on a bend."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        u, v, width, height = cv2.boundingRect(contour)
        if width <= 27:
            area = cv2.countNonZero(mask[v : v + height, u : u + width])
            yield u, v, width, height, area
        elif width <= 46 and 15 <= height <= 46:
            patch = region[v : v + height, u : u + width]
            hue, sat, val = cv2.split(cv2.cvtColor(patch, cv2.COLOR_RGB2HSV))
            colors = (
                (sat > 65) & (hue < 15),
                (sat > 65) & (hue >= 15) & (hue <= 48),
                (sat > 65) & (hue > 48),
                val < 48,
            )
            for color in colors:
                layer = cv2.morphologyEx(
                    color.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
                )
                stats = cv2.connectedComponentsWithStats(layer)[2]
                for x, y, w, h, area in stats[1:].tolist():
                    yield u + x, v + y, w, h, area


def _compact_cargo(hue, sat, value, slot):
    """Check the rail footprint for short objects lost by the upright filter.

    The smallest raised cap spans only 3-4 rows. White packets and
    yellow vehicles can also interfere despite their low silhouettes.
    """
    arc = ARCS[slot]
    xy = _rail_xy(arc)
    u, v = map(round, project(*xy, RAIL_Z))
    u -= 60
    v -= 210
    roi = np.s_[v - 11 : v + 3, u - 9 : u + 10]
    h, s, val = hue[roi], sat[roi], value[roi]
    # A small gold top directly over a dark base, one row above the
    # orange lane dashes. Test the raw patch before morphology erases it.
    cap = (h >= 18) & (h <= 35) & (s >= 55) & (val >= 34)
    cap = cap[6:10, 3:16]
    left, top, width, height = cv2.boundingRect(cap.astype(np.uint8))
    raised = False
    if 2 <= width <= 6 and height >= 3 and cap.sum() >= 6:
        body = val[6 + top : 10, 3 + left : 3 + left + width]
        raised = body[0].max() >= 94 and np.count_nonzero(body[-2:] < 75) >= 3
    # Under the arm's shadow the colour can disappear entirely. Require
    # a compact core with exposed rail on both sides and above it.
    strip = val[6:10, 3:16]
    core = strip < 45
    left, top, width, height = cv2.boundingRect(core.astype(np.uint8))
    if raised or (
        3 <= width <= 6
        and height >= 2
        and top >= 1
        and top + height == 4
        and 2 <= left
        and left + width <= 11
        and core.sum() >= 6
        and strip.max() < 90
        and s[6:10, 3:16][core].max() < 85
    ):
        # Open along the tangent to tolerate jitter along the rail.
        return Obstacle(slot, xy, 0.010, arc / 0.2 - pi)
    # Require a broad highlight over dark wheels. Ignore isolated yellow
    # centreline dashes, the rail below the axle and neighbouring labels.
    patch = ((h >= 16) & (h <= 43) & (s >= 48) & (val >= 100))[:11, 1:-1].astype(
        np.uint8
    )
    patch[cv2.filter2D(patch, -1, np.ones((3, 3), np.uint8)) < 3] = 0
    left, top, width, height = cv2.boundingRect(patch)
    if (
        width >= 10
        and 3 <= height <= 10
        and 1 <= top < 7
        and 14 <= patch.sum() <= 80
        and (val[7:13, 3:15] < 64).sum() >= 6
    ):
        # Refine along the rail where the projected horizontal tangent
        # resolves the slot jitter. Use the arc midpoint at a turning point.
        col = u + 60 + left + width / 2 - 8
        fitted = min(
            (_rail_xy(arc + mm / 1000) for mm in range(-10, 11, 2)),
            key=lambda p: (project(*p, RAIL_Z + 0.012)[0] - col) ** 2
            + (dist(p, xy) / 0.009) ** 2,
        )
        return Obstacle(slot, fitted, 0.024, -pi / 2)

    white = ((val > 144) & (s < 59)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    for label, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        # Exclude the narrower flat strips and glints joined to the rim.
        if (
            13 <= w <= 18
            and 5 <= h <= 9
            and area >= 39
            and y >= 2
            and 10 <= y + h <= 12
            and abs(x + w / 2 - 9) < 3
        ):
            rows, cols = np.nonzero(labels == label)
            # Close across the short axis of the package in the table plane.
            slope = float(np.polyfit(cols, rows, 1)[0])
            yaw = atan2(1, 2.5 * slope) - pi
            return Obstacle(slot, xy, 0.016, yaw)
    return None


def detect_obstacles(rgb: np.ndarray) -> tuple[Obstacle, ...]:
    """Fit the upright cargo and compact collision risks in positive arc order."""
    rgb = normalized_rgb(rgb)
    train = detect_train(rgb)
    cab_col = project(*train, 0.10)[0] if train else None
    region = rgb[210:305, 60:250]
    hue, sat, value = cv2.split(cv2.cvtColor(region, cv2.COLOR_RGB2HSV))
    low = region.min(axis=2)
    # A single foreground mask joins the cup to the rail shadow and the
    # carton to the rear rim. Separate chroma, white and near-black cargo.
    # Bridge the narrow neck of a dark bottle up to its red cap without
    # joining it horizontally to neighbouring wheels.
    dark = (value < 18) | (((hue < 12) | (hue > 163)) & (sat > 95))
    # Isolate warm packages even when the blue cab touches their base in
    # projection. Keep the all-colour mask for multi-coloured labels.
    warm = (hue < 31) | (hue > 150)
    layers = (value - low >= 28, ((value - low) >= 26) & warm, low > 165)
    boxes = []
    for layer in layers:
        mask = cv2.morphologyEx(
            layer.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
        boxes.extend(_silhouettes(region, mask))
    mask = cv2.morphologyEx(
        dark.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 1), np.uint8)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    boxes.extend(_silhouettes(region, mask))
    found = {}
    for u, v, width, height, area in boxes:
        if not (5 <= width <= 27 and 11 <= height <= 36 and area >= 50):
            continue
        col = u + 60 + width / 2
        bottom = v + 210 + height - max(1.5, width * 0.15)
        # A low prop can present a long diagonal footprint. Require a face
        # extending well above the projected centre of its support as well.
        fits = []
        for slot, arc in enumerate(ARCS):
            x, y = _rail_xy(arc)
            column, row = project(x, y, RAIL_Z)
            if abs(column - col) > 9 or row - v - 210 < 9:
                continue
            # The foreground cab can hide the lowest few pixels of a
            # carton on the far rail. Do not lower its estimated height.
            foot = bottom
            if (
                cab_col is not None
                and abs(cab_col - col) < 40
                and x < train[0]
                and height >= 18
                and 3 < row - bottom < 8
            ):
                foot = row
            if abs(foot - row) > 5:
                continue
            pixels = row - project(x, y, RAIL_Z + 0.1)[1]
            tall = min(0.102, (row - v - 211) * 0.1 / pixels)
            if tall < 0.028 or (tall < 0.035 and width > height):
                continue
            # Estimate arc from image width centre and bottom tangent.
            # Regularise depth near the ends of the projected ellipse.
            for mm in range(-10, 11, 2):
                xy = _rail_xy(arc + mm / 1000)
                uc, _ = project(*xy, RAIL_Z + tall / 2)
                _, vb = project(*xy, RAIL_Z)
                error = (col - uc) ** 2 + (foot - vb) ** 2 + (mm / 9) ** 2
                fits.append((error, slot, xy, tall))
        if fits:
            error, slot, xy, tall = min(fits)
            if train and dist(xy, train) < NOSE_GAP:
                continue  # A detached wheel or cab highlight.
            # Prefer the whole body to a separately detected label.
            rank = error - 0.024 * area
            if error < 20 and (slot not in found or rank < found[slot][0]):
                found[slot] = rank, Obstacle(slot, xy, tall)
    for slot, arc in enumerate(ARCS):
        if slot in found or (train and dist(_rail_xy(arc), train) < NOSE_GAP):
            continue
        item = _compact_cargo(hue, sat, value, slot)
        if item is not None:
            found[slot] = 0, item
    return tuple(found[i][1] for i in sorted(found))


def detect_carton(rgb: np.ndarray) -> XY | None:
    """Use the front wall below the four leaves, independent of flap angle."""
    r, g, b = normalized_rgb(rgb)[275:330, 365:545].astype(np.int16).transpose(2, 0, 1)
    brown = (r - g > 14) & (g - b > 7) & (r < 200)
    stats = cv2.connectedComponentsWithStats(brown.astype(np.uint8))[2]
    for u, v, w, h, area in stats[1:]:
        if w < 100 or h < 35 or area < 3500:
            continue
        front, _ = unproject(0, 275 + v + h, -0.052)
        x = float(np.clip(front - 0.0975, 0.261, 0.269))
        # Read the bottom edge alone to exclude the visible side wall.
        cols = np.flatnonzero(brown[v + h - 3, u : u + w])
        if len(cols) < 95:
            continue
        centre = 365 + u + (cols[0] + cols[-1] + 1) / 2
        row = project(x + 0.0975, 0, -0.052)[1]
        _, y = unproject(centre, row, -0.052)
        if abs(y - 0.36) < 0.025:
            return x, y
    return None


def detect_tray(rgb: np.ndarray) -> XY | None:
    """Locate the white or blue tray across the dark conveyor belt."""
    band = normalized_rgb(rgb)[365:385].astype(np.int16)
    r, g, b = band.transpose(2, 0, 1)
    tray = ((r > 148) & (abs(r - b) < 30)) | ((b > 75) & (b - r > 29))
    line = tray.mean(axis=0) > 0.65
    runs = np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2)
    for left, right in runs:
        if not 198 <= right - left <= 257:
            continue
        # The leading frame may clip the negative-Y lip. Once both rims
        # are visible, averaging them removes any tray-width calibration.
        if left == 0:
            y = unproject(right, 375, 0.035)[1] - 0.238
        else:
            y = unproject((left + right) / 2, 375, 0.035)[1]
        return TRAY_X, y
    return None


def detect_scene(rgb: np.ndarray) -> TrackScene:
    rgb = normalized_rgb(rgb)
    return TrackScene(detect_obstacles(rgb), detect_carton(rgb), detect_tray(rgb))


class TrackPackPolicy(Skill):
    def reset(self):
        self.stage = "SCAN"
        self.start = self.now
        self.carton = None
        self.pending = {}
        self.slots = {}
        self.infield = set()
        self.retried = set()
        self.last_track = None
        self.last_scan_at = -float("inf")
        self.last_tray_y = None
        self.tray_origin = None
        self.next_scan = self.next_tray = self.now
        self.panel = 0
        self.fold_retry = None
        self.retries = 0
        self.train_fix = None
        self.direction = 1
        self.next_train = self.now
        self.transit = None
        self.lifted_at = None
        self.carton_attempts = 0
        self.grasp_view = None

    def _train_arc(self, now):
        if self.train_fix is None:
            return (now * TRAIN_SPEED) % LAP
        stamp, arc = self.train_fix
        return (arc + self.direction * TRAIN_SPEED * (now - stamp)) % LAP

    def _update_train(self, train, stamp):
        if train is None:
            return
        arc = _arc(train)
        if self.train_fix is not None:
            last, prev = self.train_fix
            travel = _signed_delta(arc - prev)
            # Wait for motion larger than chassis-centroid jitter. Do not
            # reset the extrapolation clock on repeated camera frames.
            if stamp <= last or abs(travel) < 0.014:
                return
            if abs(travel) > 0.025 + (stamp - last) * TRAIN_SPEED * 1.6:
                return
            self.direction = 1 if travel > 0 else -1
        self.train_fix = stamp, arc

    def _gap(self, item, now):
        return (self.direction * (_arc(item.xy) - self._train_arc(now))) % LAP

    def _carton_on_table(self, rgb, stamp):
        """Require a new view of the hand and an unmoved, supported front wall."""
        if (
            self.grasp_view is None
            or stamp <= self.lifted_at
            or not 0 <= self.now - stamp <= 0.35
        ):
            return False
        change = cv2.absdiff(self.grasp_view, rgb[135:240, 390:505])
        if np.count_nonzero(change.max(2) > 35) < 200:
            return False
        x, y = self.carton
        u, v = map(round, project(x + PANELS["SOUTH"][1], y, -0.052))
        # A 120 mm lift uncovers the bottom ~40 image rows. An unchanged
        # strip at the foot of the box rules out a successful transfer.
        strip = rgb[v - 13 : v - 3, u - 40 : u + 40].astype(np.int16)
        r, g, b = strip.transpose(2, 0, 1)
        return np.mean((r - g > 14) & (g - b > 7) & (r < 200)) > 0.8

    def observe(self, obs, now):
        stamp = obs.get("image_sim_time_s")
        image_at = float(stamp) if stamp is not None and isfinite(stamp) else now
        rgb = obs.get("main_rgb")
        next_move = self._moves[0] if self._moves else None
        lower = next_move is not None and next_move.name == "PICK_LOWER"
        dispatch = self.stage == "PICK" and not self._moves
        if (
            self.phase == "PICK_LIFT"
            and next_move
            and next_move.name in {"PACK_ALIGN", "INFIELD"}
        ):
            self.lifted_at = now
        if next_move and next_move.started is None:
            # A closed flap can stop the inside pad above the nominal pinch.
            # Preserve that TCP-to-floor offset through the lift and seating.
            if next_move.name == "CARTON_GRASP" and self.phase == "CARTON_LOWER":
                offset = self.tcp - next_move.xyz
                if (
                    next_move.contact_z
                    < offset[2]
                    <= next_move.contact_z + next_move.stall_z
                ):
                    # Ignore sub-millimetre IK residuals on an aligned stop.
                    offset[abs(offset) < 0.0005] = 0.0
                    self.info["carton_grasp_rise"] = float(offset[2])
                    self.info["carton_grasp_offset"] = offset.tolist()
                    for move in self._moves:
                        if move.name in {"CARTON_GRASP", "CARTON_LIFT"} or move.vy:
                            move.xyz += offset
                        elif move.name == "CARTON_CARRY":
                            move.xyz[2] += offset[2]
            elif next_move.name == "CARTON_LIFT" and rgb is not None:
                self.grasp_view = normalized_rgb(rgb)[135:240, 390:505].copy()
                self.lifted_at = now
            elif (
                next_move.name == "CARTON_CARRY"
                and self.phase == "CARTON_LIFT"
                and rgb is not None
                and obs["state"][7] < 0.003
                and self._carton_on_table(normalized_rgb(rgb), image_at)
            ):
                # Empty jaws over the original carton. Reopen at clearance
                # and recheck the shipping deadline before the second pinch.
                self._moves.clear()
                self.move("CARTON_REOPEN", self.tcp, 0.052, yaw=pi / 2, dwell=0.3)
                self.stage = "SHIP" if self.carton_attempts < 2 else "DONE"
            elif next_move.name == "TRAY_RELEASE" and self.phase == "TRAY_SEAT":
                # Open at the observed support, continuing to follow the belt.
                next_move.xyz[2] = self.tcp[2]
        train = None
        if (
            rgb is not None
            and self.stage in {"SCAN", "PICK"}
            and (
                dispatch
                or now >= self.next_train
                or (lower and next_move.started is None)
            )
        ):
            train = detect_train(rgb)
            self.next_train = now + 0.3
            self._update_train(train, image_at)
        self.info.update(train_arc=self._train_arc(now), direction=self.direction)
        if lower:
            move = self._moves[0]
            if move.started is None:
                # Recheck from hover. A slow transit or a stopped locomotive
                # can invalidate the clearance estimated at dispatch.
                slot = self.info["slot"]
                gap = self._gap(self.current, now)
                if not 0.120 < gap < LAP - NOSE_GAP or (
                    train and dist(train, move.xyz[:2]) < 0.120
                ):
                    self.info["blocked_slot"] = slot
                    self.pending[slot] = self.current
                    self._moves.clear()
                    self.move(
                        "CLEAR_TRAIN", (*self.tcp[:2], 0.25), move.grip, yaw=move.yaw
                    )
        if rgb is None or (self.stage == "DONE" and not self._moves):
            return
        if now >= self.next_tray:
            self.next_tray = now + 0.4
            tray = detect_tray(rgb)
            if tray and tray[1] != self.last_tray_y:
                self.last_tray_y = tray[1]
                origin = tray[1] - BELT_VY * image_at
                # Reject a hand crossing the belt or an old repeated picture.
                if abs(origin + 0.4) < 0.018:
                    if self.tray_origin is None:
                        self.tray_origin = origin
                    else:
                        correction = 0.2 * (origin - self.tray_origin)
                        self.tray_origin += correction
                        for move in self._moves:
                            if move.vy:
                                move.xyz[1] += correction
        if self.tray_origin is not None:
            self.info["tray_y"] = self.tray_origin + BELT_VY * now
        clear_view = (
            self.stage == "SCAN"
            or dispatch
            or self.phase
            in {
                "PACK_ALIGN",
                "PACK_LOWER",
                "PACK_RELEASE",
                "PACK_CLEAR",
                "SCAN_TRACK",
            }
        )
        if (
            clear_view
            and (dispatch or now >= self.next_scan)
            and image_at > self.last_scan_at
        ):
            self.next_scan = now + 0.55
            self.last_scan_at = image_at
            if self.carton is None:
                self.carton = detect_carton(rgb)
                self.info["carton"] = self.carton
            # Revisit the far-side arcs once the engine moves. A repeated
            # frame cannot establish a failed grasp. On a fresh view, allow
            # one retry if a picked object is still standing on the track.
            track = normalized_rgb(rgb)[226:300, 70:245]
            if np.array_equal(track, self.last_track):
                return
            self.last_track = track.copy()
            for item in detect_obstacles(rgb):
                slot = item.slot
                if slot in self.retried:
                    continue
                if slot in self.slots and (
                    slot != self.current.slot
                    or self.lifted_at is None
                    or image_at <= self.lifted_at
                    or self.phase == "PACK_ALIGN"
                ):
                    continue
                # Keep the full-height fit through partial occlusions. A new
                # slot behind the cab must enter the very next ETA sort.
                if slot not in self.pending or item.height >= self.pending[slot].height:
                    self.pending[slot] = item
            self.info["obstacles"] = sorted(self.pending.keys() | self.slots.keys())

    def _servo(self, q, hand, dt):
        """Swing around the base between clear poses, then servo vertically."""
        move = self._moves[0]
        if move.name == "CARTON_LOWER":
            # Sliding along the long north hinge is harmless. Limit the
            # error across it and the tilt so the pads still straddle it.
            across = abs(self.tcp[0] - move.xyz[0])
            move.contact_xy = 0.017 if across <= 0.009 else 0.0
            move.accept_tilted_stop = hand[0, 1] > 0.985 and hand[2, 2] < -0.985
        if move.name in {"PICK_HOVER", "PACK_ALIGN"}:
            # A straight line between rail and carton cuts through the base.
            # Interpolate between elbow-up configurations instead. Solve once,
            # maintaining the same rate bound as the shared Cartesian servo.
            if move.started is None:
                move.started = self.now
                seed = move.q_null if move.q_null is not None else Q_INIT
                goal = solve_ik(
                    seed,
                    move.xyz,
                    target_y=(sin(move.yaw), -cos(move.yaw), 0),
                    q_null=seed,
                )
                self.transit = goal if dist(fk(goal)[0], move.xyz) < 0.002 else None
            if (
                self.transit is not None
                and dist(self.tcp, move.xyz) > move.tolerance
                and self.now - move.started < move.timeout
            ):
                self.phase = move.name
                self.target = move.xyz.tolist()
                return step_toward_q(q, self.transit, min(0.18, 2.8 * dt)), move.grip
        return super()._servo(q, hand, dt)

    def _pick(self, item):
        x, y = item.xy
        self.current = item
        self.lifted_at = None
        slot = item.slot
        self.info["slot"] = slot
        # Keep the shoulder facing the pickup throughout descent. A home
        # null-space bias can unwind the wrist just above the back arcs.
        bearing = atan2(y, x)
        yaw = item.yaw if item.yaw is not None else (-1.2 if slot == 0 else -pi / 2)
        # A close pair near the start can leave <10 s between pickups.
        # Spread the swing across shoulder and elbow, and release the first
        # small load over the open carton without a deep insertion.
        next_gap = min(
            (self._gap(o, self.now) for o in self.pending.values()), default=LAP
        )
        urgent = item.height < 0.070 and next_gap < NOSE_GAP + 16 * TRAIN_SPEED
        compact = item.height < 0.028
        shoulder = 0.68 if (compact or urgent) and x > 0.1 else 0.82
        bias = np.array(
            [
                shoulder * bearing,
                0.03,
                (1 - shoulder) * bearing,
                -2.65,
                0,
                2.7,
                pi / 4 + bearing - yaw,
            ]
        )
        # Limit insertion on tall bottles. At a 93 mm bottle the TCP
        # stopped at Z=23 mm and deflected sideways on the deeper grasp.
        # Pinch the shoulder just above that stop on the first attempt.
        depth = 0.034 if item.height > 0.088 else 0.039
        z = RAIL_Z + max(item.height * 0.5, item.height - depth)
        width = 0.061 if item.height > 0.088 or compact else 0.08
        hover_z = max(0.106, z + 0.074)
        if compact and len(self.slots) > 1 and self.info["collision_eta"] < 9:
            hover_z = max(0.065, z + 0.083)
        pose = dict(yaw=yaw, q_null=bias)
        self.move(
            "PICK_HOVER",
            (x, y, hover_z),
            width,
            tolerance=0.013,
            timeout=5,
            **pose,
        )
        stop = dict(**pose, contact_z=0.006, stall_z=0.014, contact_xy=0.009)
        self.move("PICK_LOWER", (x, y, z), width, speed=0.64, timeout=2.15, **stop)
        self.move("PICK_GRASP", (x, y, z), 0, dwell=0.30, timeout=1.2, **stop)
        if slot in self.infield:
            # The white packet and tiny cap are low cargo. Release on the
            # table inside the ring, leaving the four carton wells for tall
            # cargo and saving two full swings between adjacent deadlines.
            dx, dy = ((0.132, -0.465), (0.061, -0.492))[self.slots[slot]]
            self.move(
                "PICK_LIFT", (x, y, 0.108), 0, speed=0.85, tolerance=0.012, **pose
            )
            self.move(
                "INFIELD", (dx, dy, 0.080), 0, speed=0.70, tolerance=0.012, **pose
            )
            self.move(
                "LOW_SEAT", (dx, dy, 0.004), 0, speed=0.65, tolerance=0.008, **pose
            )
            self.move("LOW_RELEASE", (dx, dy, 0.004), 0.055, dwell=0.20, **pose)
            self.move(
                "LOW_CLEAR", (dx, dy, 0.104), 0.055, speed=0.85, tolerance=0.015, **pose
            )
            return
        lift_z = 0.141 if urgent else max(0.18, z + 0.18)
        self.move("PICK_LIFT", (x, y, lift_z), 0, speed=0.85, tolerance=0.021, **pose)

        # Keep the carried object above the open flaps through the swing.
        # Separate drops in both dimensions to avoid dislodging earlier cargo.
        i = self.slots[slot]
        dx = self.carton[0] + (0.030 if i % 2 else -0.030)
        dy = self.carton[1] + (-0.074 if i < 2 else 0.074 if i < 4 else 0)
        pack_pose = dict(yaw=0.62)
        if urgent:
            pack_pose["q_null"] = np.array([0.18, -0.5, 0.68, -2.65, 0.4, 2.3, 0.76])
        release_z = 0.245 if urgent else 0.124
        self.move(
            "PACK_ALIGN",
            (dx, dy, 0.31 if urgent else 0.345),
            0,
            timeout=6,
            tolerance=0.018,
            **pack_pose,
        )
        stop = dict(**pack_pose, contact_z=0.008, stall_z=0.029, contact_xy=0.012)
        self.move("PACK_LOWER", (dx, dy, release_z), 0, speed=0.90, **stop)
        self.move("PACK_RELEASE", (dx, dy, release_z), 0.08, dwell=0.24, **stop)
        self.move(
            "PACK_CLEAR",
            (dx, dy, 0.29 if urgent else 0.31),
            0.08,
            speed=0.92,
            tolerance=0.018,
            **pack_pose,
        )

    def _fold(self, side):
        (nx, ny), offset, z = PANELS[side]
        x, y = self.carton
        radius, clearance, finger = 0.060, 0.013, 0.043
        approach, retreat, step = 0.060, 0.120, 0.3
        yaw = pi / 2 if ny else 0

        def point(angle):
            # Follow the outside of the leaf. Keep the finger shaft clear
            # of the overhanging free edge until it passes through vertical.
            distance = offset - radius * cos(angle) + clearance * sin(angle)
            distance += finger * max(0, -cos(angle))
            return x + nx * distance, y + ny * distance, z + radius * sin(angle)

        px, py, pz = point(7 * step)
        # The open south tip deflected the descending fingers 12 mm
        # outward at z=218 mm. Descend outside the overhang, then engage
        # horizontally below the tip. Widen the approach on any retry.
        extra = (0.035 if side == "SOUTH" else 0.0) + (
            0.018 if self.fold_retry == self.panel + 1 else 0.0
        )
        outside = px + nx * extra, py + ny * extra
        # Cross above the other open leaves before descending on the outside.
        self.move(
            "FOLD_APPROACH", (*outside, pz + approach + radius), 0, yaw=yaw, timeout=5
        )
        self.move("FOLD_LOWER", (*outside, pz), 0, yaw=yaw, speed=0.25)
        for i in range(7 if extra else 6, -1, -1):
            end = point(i * step)
            self.move(
                "FOLD_" + side,
                end,
                0,
                yaw=yaw,
                speed=0.125,
                contact_z=0.006,
                # At least 52 mm of lever arm remains with the XY error.
                # A 9 mm stop there is still below the 10 degree limit.
                stall_z=0.003 if i == 0 else 0.011,
                contact_xy=0.008,
                dwell=0.45 if i == 0 else 0,
                timeout=2.0 if i == 7 else 1.3,
            )
        self.move("FOLD_RETREAT", (*end[:2], z + retreat), 0, yaw=yaw)

    def _ship(self, tray_y):
        x, y = self.carton
        _, rim, z = PANELS["NORTH"]
        self.carton_attempts += 1
        self.info["carton_attempts"] = self.carton_attempts
        self.grasp_view = None
        # On an empty lift, start closer to the outer edge with less pad
        # overhang above the lid. Keep the same offset on the moving tray.
        retry = self.carton_attempts > 1
        width = 0.040 if retry else 0.052
        if retry:
            rim += 0.006
        # Pinch the thin north hinge. The same offset relative to the tray
        # centres the carton without needing a wrist rotation while loaded.
        x -= rim
        pinch = (x, y, z - 0.013)
        stop = dict(yaw=pi / 2, contact_z=0.003, stall_z=0.017)
        self.move("CARTON_APPROACH", (x, y, z + 0.12), width, yaw=pi / 2, timeout=5)
        self.move("CARTON_LOWER", pinch, width, speed=0.22, timeout=4, **stop)
        self.move("CARTON_GRASP", pinch, 0, dwell=0.55, **stop)
        self.move(
            "CARTON_LIFT",
            (x, y, 0.265),
            0,
            yaw=pi / 2,
            speed=0.20,
            tolerance=0.012,
            timeout=5,
        )
        self.move(
            "CARTON_CARRY", (0.42, 0.22, 0.265), 0, yaw=pi / 2, speed=0.27, timeout=7
        )
        target = (TRAY_X - rim, tray_y)
        follow = dict(vy=BELT_VY, yaw=pi / 2)
        self.move(
            "TRAY_ALIGN",
            (*target, 0.265),
            0,
            speed=0.27,
            timeout=8,
            tolerance=0.01,
            **follow,
        )
        # Seat on the tray floor, follow the belt while opening, and leave
        # the entire two-second support window free of gripper contact.
        stop = dict(**follow, contact_z=0.005, stall_z=0.012, contact_xy=0.009)
        self.move("TRAY_SEAT", (*target, 0.194), 0, speed=0.1, timeout=5, **stop)
        self.move("TRAY_RELEASE", (*target, 0.194), 0.056, dwell=0.4, **stop)
        self.move("TRAY_CLEAR", (*target, 0.30), 0.056, **follow)
        self.home("TRAY_DWELL", 0.056, dwell=DWELL)
        self._moves[-1].timeout = 6.0

    def _on_timeout(self, move):
        if move.xyz is None:
            return super()._on_timeout(move)
        if move.name == "PICK_HOVER" and dist(self.tcp, self.dispatch_tcp) < 0.002:
            # No actuator response at all. Do not command a blind descent.
            self._moves.clear()
            self.stage = "DONE"
            return
        if move.name == "RECOVER":
            self._moves.clear()
            self.home("CLEAR_WORKSPACE", move.grip)
            return
        if move.name.startswith("FOLD_"):
            self._moves.clear()
            # A premature contact is not evidence of a closed flap.
            # Come back from outside once before moving to the next hinge.
            if self.fold_retry != self.panel:
                self.fold_retry = self.panel
                self.panel -= 1
            self.move("RECOVER", (*self.tcp[:2], 0.30), 0, yaw=move.yaw)
            return
        if move.name == "PICK_LOWER":
            # Retry once from above the *measured* contact. Repeating the
            # same deep command on a bottle just wedges the palm again.
            if (
                not self.retries
                and 0.15 < self._gap(self.current, self.now) < LAP - NOSE_GAP
            ):
                # Raise above the observed stop but keep both pads below
                # the top of even a short cup.
                rise = np.clip(self.tcp[2] + 0.005 - move.xyz[2], 0.005, 0.012)
                rise = min(rise, self.current.height / 4)
                for target in list(self._moves)[:2]:
                    target.xyz[2] += rise
                move.grip = 0.08
                move.stall_start = None
            else:
                self.retried.add(self.current.slot)
                self._moves.clear()
        elif self.retries:
            # Keep the current grip until clear, even on a failed carry.
            self._moves.clear()
        self.retries += 1
        move.started = None
        self.move(
            "RECOVER",
            (*self.tcp[:2], max(0.19, self.tcp[2])),
            move.grip,
            yaw=move.yaw,
            q_null=move.q_null,
            tolerance=0.015,
            timeout=2.1,
        )
        self._moves.rotate(1)

    def plan(self, obs, now):
        if self.calls == 1:
            self.phase = "HOLD"
            return
        self.retries = 0
        if self.stage in {"SCAN", "PICK"}:
            gaps = {
                s: self._gap(item, now)
                for s, item in self.pending.items()
                if s not in self.slots or now < 65
            }
            if gaps and self.carton is not None:
                # All objects share a train speed and nose offset, so the
                # shortest forward arc has the earliest collision deadline.
                slot = min(gaps, key=gaps.get)
                # Use the measured engine position, direction, and jittered
                # slot centre. Reserve the nose and the final descent time.
                if 0.120 + TRAIN_SPEED * 1.7 < gaps[slot] < LAP - NOSE_GAP:
                    self.stage = "PICK"
                    self.dispatch_tcp = self.tcp.copy()
                    self.info["collision_eta"] = (gaps[slot] - NOSE_GAP) / TRAIN_SPEED
                    if slot in self.slots:
                        self.retried.add(slot)
                    elif self.pending[slot].height < 0.020 and len(self.infield) < 2:
                        self.slots[slot] = len(self.infield)
                        self.infield.add(slot)
                    else:
                        self.slots[slot] = len(self.slots) - len(self.infield)
                    self._pick(self.pending.pop(slot))
                    return
                # Never start a long round trip past a nearer blocked item.
                # Wait above the workcell and reacquire the chassis instead.
            if (len(self.slots) < 3 and now - self.start < 15) or (
                self.pending and now < 65 and self.carton is not None
            ):
                self.home("SCAN_TRACK", 0.08, dwell=0.2)
                return
            self.stage = "FOLD" if self.slots else "DONE"
        if self.stage == "FOLD":
            if self.panel < 4:
                self._fold(tuple(PANELS)[self.panel])
                self.panel += 1
                return
            self.stage = "SHIP"
        if self.stage == "SHIP":
            # Allow the tray to enter the well-conditioned part of the
            # workspace before lifting the carton. Bound the wait even if
            # the tray was never visible.
            if self.tray_origin is None:
                if now - self.start < 70:
                    self.home("FIND_TRAY", 0.052, dwell=0.35)
                    return
                self.stage = "DONE"
            else:
                y = self.tray_origin + BELT_VY * now
                if y < -0.18:
                    self.home("TRAY_WAIT", 0.052, dwell=0.35)
                    return
                # At delayed 10 Hz the lift, transit and release can take
                # over 20 s. Reserve this time before committing the grip.
                if y + BELT_VY * (26 + DWELL) < SHIPPING_Y:
                    self._ship(y)
                    self.stage = "DONE"
                    return
                self.stage = "DONE"
        self.phase = self.stage
