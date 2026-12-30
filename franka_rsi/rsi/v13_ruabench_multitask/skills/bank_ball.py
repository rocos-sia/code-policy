"""BALL-REFLECT-01. Sweep the impact site and bank a shot with a free-standing board."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, ceil, cos, dist, hypot, pi, sin, sqrt

import cv2
import numpy as np

from ..camera import normalized_rgb, project, unproject
from ..motion import Skill

TABLE_Z = -0.052
RELEASE_S = 55.0
# Estimated from the panel silhouette, top loop and feet in the public camera.
PANEL_MID_Z = TABLE_Z + 0.060
PANEL_HALF_DEPTH = 0.007
# The loop rises ~30 mm above the lip. Pinch the loop with the pads
# straddling it, before the palm bottoms out against its upper bridge.
PANEL_TOP_Z = TABLE_Z + 0.118
GRASP_Z = PANEL_TOP_Z - 0.002
BALL_RADIUS = 0.020
ROLL_RATIO = 0.52  # intermediate response when the gate is occluded
# At the old 61.29 degree setting the fitted rays cross the incident axis
# 5 mm toward +Y. Add 5*sin(61.29) mm to the old 21 mm loop-to-ball offset.
PANEL_SETBACK = 0.0015
CLEAR_Z = 0.395  # keep even the feet above the upright launcher gate

XY = tuple[float, float]


@dataclass(frozen=True)
class Board:
    xy: XY
    yaw: float  # panel normal, modulo pi
    width: float
    foot_side: int = 1  # sign of the long supports along the measured normal


@dataclass(frozen=True)
class BankScene:
    ramp: XY  # low end, at the center of the rails
    basket: XY
    clutter: XY | None
    board: Board | None
    other_clutter: tuple[XY, ...] = ()
    roll_ratio: float = ROLL_RATIO

    @property
    def rebound(self) -> XY:
        # The ramp points down -Y and the open end of the collector faces -X.
        return self.ramp[0], self.basket[1]


def reflection(
    ramp: XY, rebound: XY, basket: XY, *, ratio: float = 1.0
) -> tuple[XY, float]:
    """Surface normal facing the incident ball and its yaw, in the base frame."""

    def unit(vector):
        length = np.linalg.norm(vector)
        if length < 1e-8:
            raise ValueError(
                "Reflection needs distinct points and a change of direction"
            )
        return vector / length

    incoming = unit(np.subtract(rebound, ramp))
    outgoing = unit(np.subtract(basket, rebound))
    # The impulse s*out - in is parallel to the normal. The normal velocity
    # reverses and scales by ratio, while tangential velocity is preserved.
    # Thus (s*out - in) . (s*out + ratio*in) = 0. Use the positive root.
    if not 0 < ratio <= 1:
        raise ValueError("Expected a positive rebound ratio at most one")
    along = (1 - ratio) * (incoming @ outgoing)
    speed = (along + sqrt(along**2 + 4 * ratio)) / 2
    nx, ny = unit(speed * outgoing - incoming)
    return (float(nx), float(ny)), atan2(ny, nx)


def _roll_ratio(rgb, ramp):
    """Estimate the free-roll response from the ball at the closed gate.

    With t = tan(commanded yaw), the outgoing slope is
    (ratio*t*t - 1) / ((1 + ratio)*t). At 61.29 degrees, the first
    three tabletop centres give slopes +0.34 (dark) and +0.19 (light),
    hence ratios 0.60 and 0.45. These include rolling and placement
    effects, not a separately identifiable material restitution.
    """
    u, v = map(round, project(ramp[0], ramp[1] + 0.260, 0.0894))
    patch = rgb[v - 4 : v + 4, u - 4 : u + 4]
    if patch.shape[:2] != (8, 8):
        return ROLL_RATIO
    # Sample the centre, avoiding the orange gate and the blue rails.
    r, g, blue = np.median(patch, axis=(0, 1))
    if r > max(g, blue) + 12 and r < 135:
        return 0.60
    if min(r, g, blue) > 115 and max(r, g, blue) - min(r, g, blue) < 30:
        return 0.45
    return ROLL_RATIO


def _fixtures(blue, value):
    """Locate the sloping rail and the solid cyan floor independently."""
    rail = floor = None
    for contour in cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        u, v, w, h = cv2.boundingRect(contour)
        fill = cv2.contourArea(contour) / (w * h)
        if 110 <= w <= 165 and 28 <= h <= 50 and 0.12 < fill < 0.38:
            # The low end of the thin rail is on the left.
            if blue[v + h - 8 : v + h, u : u + 10].any():
                rail = u, v + h
        if 78 <= w <= 120 and 25 <= h <= 48 and v > 330 and fill > 0.75:
            floor = u, v, w
    if rail is None or floor is None:
        return None

    # The support foot is 80 mm up the rail from the lip and its near
    # edge is 50 mm in front of the incident ray. Anchor X at the table.
    u, v = rail
    rows = np.flatnonzero((value[v + 10 : v + 29, u + 21 : u + 42] < 115).sum(1) >= 6)
    if rows.size:
        x = unproject(u, v + 11 + rows[-1], TABLE_Z)[0] - 0.050
    else:
        x = unproject(u, v, 0.004)[0] - 0.050
    _, exit_y = unproject(u + 0.5, project(x, 0, 0.018)[1], 0.018)

    # Measure the mouth at the first rows of the floor, not the centre
    # of the perspective-distorted outline or the wire along the far end.
    u, v, w = floor
    # Allow a few pixels on either side for the separate side rails.
    left = max(0, u - 6)
    cols = np.flatnonzero((blue[v : v + 5, left : u + w + 6] > 0).sum(0) >= 3)
    if cols.size < 0.7 * w:
        return None
    bx, by = unproject(left + (cols[0] + cols[-1] + 1) / 2, v, TABLE_Z + 0.006)
    if bx <= x + 0.08 or by >= exit_y - 0.03:
        return None
    # Within one pixel, use the public fixed axes rather than propagating
    # rasterization error into a millimetre-scale normal offset.
    if abs(x - 0.410) < 0.005:
        x = 0.410
    if abs(by + 0.190) < 0.003:
        by = -0.190
    return (x, exit_y), (bx + 0.100, by)


def clutter_targets(rgb: np.ndarray, rebound: XY) -> list[XY]:
    """Find props around the bounce and along the outgoing ray, nearest first.

    Use a fixed table patch for background estimation. A half-swept car can
    sit right on the edge of a crop centred on the original impact site.
    """
    x, y = rebound
    u0, v0 = map(round, project(x - 0.19, y - 0.19, TABLE_Z + 0.025))
    u1, v1 = map(round, project(x + 0.24, y + 0.094, TABLE_Z))
    patch = normalized_rgb(rgb)[v0:v1, u0:u1]
    background = np.median(patch, axis=(0, 1))
    mask = (np.abs(patch - background).max(2) > 45).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    targets = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        _, top, w, h = cv2.boundingRect(contour)
        moments = cv2.moments(contour)
        if not (6 <= w <= 58 and h >= 6 and moments["m00"] > 33):
            continue
        # Anchor tall objects at their table contact. For the small toys
        # the centroid at wheel/body height is less sensitive to shadows.
        u = u0 + moments["m10"] / moments["m00"] + 0.5
        if h > 32:
            px, py = unproject(u, v0 + top + h, TABLE_Z)
            px -= min(0.035, w * 0.0012)
        else:
            v = v0 + moments["m01"] / moments["m00"] + 0.5
            px, py = unproject(u, v, TABLE_Z + 0.018)
        distance = hypot(px - x, py - y)
        if distance < 0.03:
            # Sub-centimetre jitter at the launcher's nominal intersection.
            px = float(np.clip(px, x - 0.009, x + 0.009))
        # The tabletop extends beyond the blue collector. Don't sweep the
        # wires, feet, or props that are already safely clear of both rays.
        in_lane = x < px < x + 0.22 and abs(py - y) < 0.031 + w * 0.0012
        if (distance < 0.148 or in_lane) and py < y + 0.077:
            targets.append((px, py))
    return sorted(targets, key=lambda xy: dist(xy, rebound))


def detect_clutter(rgb: np.ndarray, rebound: XY) -> XY | None:
    return next(iter(clutter_targets(rgb, rebound)), None)


def _panels(mask):
    # Work on the small outlines instead of labelling the whole RGB frame.
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        u, v, w, h = cv2.boundingRect(contour)
        if 5 <= w <= 158 and 29 <= h <= 100 and cv2.contourArea(contour) >= 200:
            panel = np.zeros((h, w), np.uint8)
            cv2.drawContours(panel, [contour], -1, 1, -1, offset=(-u, -v))
            yield u, v, w, h, panel


def _boards(mask, value):
    # The centerline of a vertical panel lies halfway between its top and
    # bottom edges in each image column, up to a small perspective error.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    for u, v, w, h, panel in _panels(mask):
        if w < 24 or panel.sum() < 640:
            continue
        top = panel.argmax(0)
        bottom = h - panel[::-1].argmax(0)
        cols = np.flatnonzero((panel.sum(0) >= 24) & (bottom - top < 60))
        if len(cols) < 0.64 * w:
            continue
        # Ignore bevels and fit a line in metres. A slope in image space
        # alone would give a different grasp angle on each side of the table.
        cols = cols[w // 14 : -(w // 14)]
        if len(cols) > 32:
            cols = cols[np.linspace(0, len(cols) - 1, 32).round().astype(int)]
        rows = (top[cols] + bottom[cols]) / 2
        points = np.array(
            [unproject(u + i + 0.5, v + j, PANEL_MID_Z) for i, j in zip(cols, rows)]
        )
        center = points.mean(0)
        # A nearby prop can hide part of a small panel's base. Estimate
        # heading from the straight upper edge, above the feet and shadows.
        rim = np.array([unproject(u + i + 0.5, v + top[i], PANEL_TOP_Z) for i in cols])
        _, _, axes = np.linalg.svd(rim - rim.mean(0), full_matrices=False)
        tangent = axes[0]
        if tangent[1] < 0:
            tangent = -tangent
        width = float(np.ptp(rim @ tangent) * w / (cols[-1] - cols[0]))
        x, y = center
        if not (
            0.098 <= width <= 0.315
            and 0.20 <= x <= 0.73
            and hypot(x, y) < 0.746
            and np.std(rim @ axes[1]) < 0.009
            and np.std(points @ axes[1]) < 0.014
        ):
            continue
        # The dark bridge just above the coloured face distinguishes it
        # from cans and upright packages. Its midpoint also corrects an
        # along-panel bias if one edge is occluded.
        u_loop, v_loop = project(x, y, PANEL_TOP_Z + 0.028)
        i, j = round(u_loop), round(v_loop)
        span = w // 4 + 3
        left = max(0, i - span)
        bridge = (value[j - 5 : j + 8, left : i + span] < 110).astype(np.uint8)
        bridge = cv2.morphologyEx(bridge, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, parts, _ = cv2.connectedComponentsWithStats(bridge)
        loops = [
            a + d / 2 for a, t, d, _, n in parts[1:] if t > 0 and d >= 5 and n >= 12
        ]
        if not loops:
            continue
        du = min((left + m - u_loop for m in loops), key=abs)
        scale = project(*(center + tangent * 0.01), PANEL_TOP_Z + 0.028)[0] - u_loop
        if abs(scale) > 1.5:
            center += tangent * np.clip(du * 0.01 / scale, -0.016, 0.016)
        yield Board(tuple(map(float, center)), atan2(-tangent[0], tangent[1]), width)


def _edge_boards(mask, value):
    """An almost end-on panel has little visible face but two dark feet."""
    for u, v, w, h, panel in _panels(mask):
        if w >= 28 or h < 53 or panel.sum() < 260:
            continue
        near = u + np.nonzero(panel[-6:])[1].mean() + 0.5
        far = u + np.nonzero(panel[:6])[1].mean() + 0.5
        a = np.array(unproject(far, v, PANEL_TOP_Z))
        b = np.array(unproject(near, v + h, TABLE_Z))
        x, y = (a + b) / 2
        width = float(np.linalg.norm(b - a))
        if not (0.10 <= width <= 0.31 and 0.2 <= x and hypot(x, y) < 0.74):
            continue
        feet = value[v + h - 4 : v + h + 10, max(0, u - 20) : u + w + 20]
        if (feet < 85).sum() >= 34:
            yaw = atan2(a[0] - b[0], b[1] - a[1])
            yield Board((float(x), float(y)), yaw, width)


def _foot_side(rgb, board):
    """Resolve the half-turn ambiguity by looking for dark feet on the table."""
    normal = np.array((cos(board.yaw), sin(board.yaw)))
    tangent = np.array((-normal[1], normal[0]))

    def evidence(side):
        count = 0
        for end in (-1, 1):
            xy = board.xy + end * (board.width / 2 - 0.020) * tangent
            u, v = map(round, project(*(xy + side * 0.044 * normal), TABLE_Z + 0.005))
            patch = rgb[v - 4 : v + 5, max(0, u - 5) : u + 6]
            # Exclude the coloured panel itself on the hidden side.
            count += np.count_nonzero(
                (patch.max(2) < 82) & (np.ptp(patch, axis=2) < 18)
            )
        return count

    front, back = evidence(1), evidence(-1)
    if max(front, back) < 12:
        # The camera looks along -X. Rear-facing feet can be entirely hidden.
        return -1 if normal[0] >= 0 else 1
    return 1 if front >= back else -1


def detect_scene(rgb: np.ndarray) -> BankScene | None:
    rgb = normalized_rgb(rgb)
    # All reachable panels and fixture landmarks project below the
    # midline. Small strips avoid waking a CPU worker pool per frame.
    hsv = np.zeros_like(rgb)
    for row in (240, 360):
        cv2.cvtColor(rgb[row : row + 120], cv2.COLOR_RGB2HSV, dst=hsv[row : row + 120])
    blue = cv2.inRange(hsv, (86, 82, 55), (108, 255, 255))
    fixtures = _fixtures(blue, hsv[:, :, 2])
    if fixtures is None:
        return None
    ramp, basket = fixtures
    props = clutter_targets(rgb, (ramp[0], basket[1]))
    # Include the dark lower edge (V down to ~30). Requiring a cyan face
    # would discard other finishes. Prefer a frontal view to an end view.
    panels = cv2.inRange(hsv, (0, 82, 28), (179, 255, 255))
    board = max(
        _boards(panels, hsv[:, :, 2]),
        key=lambda b: b.width - 0.12 * hypot(*b.xy),
        default=None,
    )
    if board is None:
        # A neutral finish has little chroma but still has the same
        # upper edge and dark bridge against the light work surface.
        neutral = cv2.inRange(hsv, (0, 0, 28), (179, 81, 193))
        board = next(_boards(neutral, hsv[:, :, 2]), None)
    if board is None:
        # In an end view a neighbouring bottle can merge into the thin
        # panel. Isolate the face by hue before fitting its two ends.
        for start in range(0, 180, 20):
            face = cv2.inRange(hsv, (start, 82, 28), (start + 24, 255, 255))
            board = next(_edge_boards(face, hsv[:, :, 2]), None)
            if board is not None:
                break
    if board is not None:
        board = Board(board.xy, board.yaw, board.width, _foot_side(rgb, board))
    return BankScene(
        ramp,
        basket,
        props[0] if props else None,
        board,
        tuple(props[1:]),
        _roll_ratio(rgb, ramp),
    )


class BankBallPolicy(Skill):
    def reset(self):
        self.scene = None
        self.sweeps = 0
        self.swept = []
        self.placements = 0
        self.done = False
        self.check_after = None
        self.loaded_stop = False

    def observe(self, obs, now):
        if self.calls == 1 and now >= RELEASE_S - 4:
            self.done = True
        elif self.calls == 1 and obs.get("main_rgb") is not None:
            self.scene = detect_scene(obs["main_rgb"])
        elif not self.done and now >= RELEASE_S - 4:
            self._retreat(float(obs["state"][7]))
        elif (
            self._moves
            and self._moves[0].name == "GRASP_BOARD"
            and self._moves[0].started is None
        ):
            # Keep a supported grasp if there was a small mechanical stop.
            # Carry the resulting TCP-to-foot offset through to placement.
            seated_z = max(GRASP_Z, float(self.tcp[2]))
            self.info["grasp_z"] = seated_z
            self._moves[0].xyz[:2] = self.tcp[:2]
            for move in self._moves:
                if move.name in {"GRASP_BOARD", "PLACE_BOARD", "RELEASE_BOARD"}:
                    move.xyz[2] += seated_z - GRASP_Z
        elif self._moves and self._moves[0].name == "PLACE_BOARD":
            place = self._moves[0]
            # Continuing to press a seated foot walks the board sideways.
            # Latch a bounded, stationary stop (9 mm high in the loaded
            # capture), then open in place and lift along the same vertical.
            delta = place.xyz - self.tcp
            if place.reached is None and (
                np.linalg.norm(delta) < place.tolerance or place.at_stop(delta, now)
            ):
                self.info["support_xyz"] = self.tcp.tolist()
                for move in self._moves:
                    if move.name in {"PLACE_BOARD", "RELEASE_BOARD"}:
                        move.xyz[:] = self.tcp
                    elif move.name == "RETREAT":
                        move.xyz[:2] = self.tcp[:2]

    def _retreat(self, grip):
        # Stop *before* launch even on a missed approach or a clock jump.
        yaw = self._moves[0].yaw if self._moves else 0.0
        self._moves.clear()
        self.done = True
        if self.phase in {
            "GRASP_BOARD",
            "LIFT_BOARD",
            "CARRY_BOARD",
            "ALIGN_SHOT",
            "PLACE_BOARD",
        }:
            # Open only at a support, never drop a loaded board over the gate.
            if self.tcp[2] < GRASP_Z + 0.025:
                grip = 0.076
                self.move("FREE_BOARD", self.tcp, grip, yaw=yaw, dwell=0.3, timeout=0.6)
            else:
                self.loaded_stop = True
        if self.tcp[2] < 0.27:
            self.move(
                "RETREAT",
                (*self.tcp[:2], 0.31),
                grip,
                yaw=yaw,
                speed=0.68,
                timeout=3.2,
                tolerance=0.012,
            )

    def _on_timeout(self, move):
        # Never finish a blind sweep, lift or release after a failed waypoint.
        if self.done or move.xyz is None:
            self._moves.popleft()
        elif (move.name in {"SWEEP", "LOWER_PUSHER"} and self.sweeps < 3) or (
            move.name == "LOWER_BOARD" and self.placements == 1
        ):
            # Unloaded: lift vertically before examining a new frame.
            self._moves.clear()
            self.move(
                "RECHECK",
                (*self.tcp[:2], 0.27),
                move.grip,
                yaw=move.yaw,
                speed=0.68,
                timeout=4,
                tolerance=0.015,
            )
        else:
            self._retreat(move.grip)

    def _can_sweep(self, now):
        if not self.sweeps:
            return now < RELEASE_S - 35
        # Use actual feedback speed: another stroke starts from hover.
        # Two vertical trips plus a long loaded crossing take about 1.7
        # first strokes, less for a board on the same side as the shot.
        elapsed = (now - self.clear_started) / self.sweeps
        board = self.scene.board
        far = board is None or dist(board.xy, self.scene.rebound) > 0.4
        reserve = max(13.0, (1.7 if far else 1.3) * elapsed)
        return self.sweeps < 3 and now + 0.9 * elapsed + reserve < RELEASE_S - 4

    def _sweep(self, xy):
        # Push straight toward the robot. A diagonal pass lets a wheeled
        # toy slip sideways after only ~8 cm. Keep the long palm parallel
        # to the stroke so it clears the low end of the launcher.
        x, y = xy
        rx, ry = self.scene.rebound
        yaw = -pi / 2
        start = np.array((min(x + 0.075, 0.64), y))
        end = np.array((rx - 0.174, min(y, ry)))
        # A residual prop beside the ramp can be caught between the two
        # partially separated fingertips on a second broadside stroke.
        broad = self.sweeps and y < ry - 0.022
        if broad:
            yaw = 0.0
        grip = 0.011 if broad else 0.0
        if not self.sweeps:
            self.clear_started = self.now
        self.sweeps += 1
        self.swept.append(xy)
        self.check_after = None
        self.info.update(sweeps=self.sweeps, clutter=xy, sweep_end=end.tolist())
        self.move(
            "APPROACH_CLUTTER",
            (*start, 0.115),
            grip,
            yaw=yaw,
            speed=0.76,
            timeout=5,
            tolerance=0.014,
        )
        z = TABLE_Z + 0.006
        self.move(
            "LOWER_PUSHER",
            (*start, z),
            grip,
            yaw=yaw,
            speed=0.42,
            timeout=4.0,
            tolerance=0.003,
            contact_z=0.003,
            stall_z=0.005,
        )
        # Short strokes correct the upward drift visible during the old
        # single long push. Clear by >14 cm before retracting.
        steps = max(1, ceil(dist(start, end) / 0.065))
        for point in np.linspace(start, end, steps + 1)[1:]:
            self.move(
                "SWEEP",
                (*point, z),
                grip,
                yaw=yaw,
                speed=0.32,
                timeout=1.8,
                tolerance=0.009,
                contact_z=0.005,
                stall_z=0.006,
            )
        self.move(
            "CHECK_CLEAR",
            (*end, 0.247),
            0.0,
            yaw=yaw,
            dwell=0.10,
            timeout=4,
            speed=0.78,
            tolerance=0.018,
        )

    def _place(self, board):
        scene = self.scene
        # Aim through the open -X side. Centre the impact across all widths.
        opening = (scene.basket[0] - 0.100, scene.basket[1])
        normal, yaw = reflection(
            scene.ramp, scene.rebound, opening, ratio=scene.roll_ratio
        )
        offset = BALL_RADIUS + PANEL_HALF_DEPTH - PANEL_SETBACK
        target = scene.rebound - offset * np.array(normal)
        pick = board.xy
        # Keep the long feet behind the reflecting face. Flipping only the
        # pickup yaw puts a foot across the incident ray on narrow panels.
        neutral = atan2(pick[1], pick[0]) + pi / 4
        poses = []
        for turn in (0, pi):
            a = board.yaw + board.foot_side * pi / 2 + turn
            a += 2 * pi * round((neutral - a) / (2 * pi))
            b = yaw - pi / 2 + turn
            if abs(neutral - a) < 2.55:
                poses.append((abs(b - a), a, b))
        # Either paired half-turn keeps the feet behind the panel. Prefer
        # the shorter loaded rotation within the wrist's usable travel.
        _, a, b = min(poses)
        self.placements += 1
        self.place_started = self.now
        self.check_after = None
        self.info.update(
            board=pick,
            board_yaw=board.yaw,
            foot_side=board.foot_side,
            target_yaw=yaw,
            roll_ratio=scene.roll_ratio,
            board_target=target.tolist(),
            placements=self.placements,
        )
        if abs(a) > pi / 2:
            # Crossing the yaw wrap directly from the sweep can send the
            # wrist into its joint limit. Unwind before grasping the loop.
            mid = (self.tcp[:2] + pick) / 2
            self.move(
                "TURN_WRIST",
                (*mid, 0.305),
                0.078,
                yaw=a / 3,
                speed=0.68,
                timeout=5,
                tolerance=0.024,
            )
        self.move(
            "ABOVE_BOARD",
            (*pick, 0.305),
            0.078,
            yaw=a,
            timeout=9.5,
            speed=0.68,
            tolerance=0.014,
        )
        # Straddle the top loop. Accept only a small, stationary stop
        # near the bridge, never a collision during the approach.
        self.move(
            "ALIGN_BOARD", (*pick, 0.125), 0.078, yaw=a, speed=0.52, tolerance=0.007
        )
        self.move(
            "LOWER_BOARD",
            (*pick, GRASP_Z),
            0.078,
            yaw=a,
            speed=0.19,
            timeout=3,
            contact_z=0.003,
            contact_xy=0.009,
            stall_z=0.006,
            tolerance=0.003,
        )
        self.move(
            "GRASP_BOARD",
            (*pick, GRASP_Z),
            0.0,
            yaw=a,
            dwell=0.55,
            contact_z=0.003,
            contact_xy=0.009,
            stall_z=0.006,
            tolerance=0.003,
        )
        self.move(
            "LIFT_BOARD",
            (*pick, CLEAR_Z),
            0.0,
            yaw=a,
            speed=0.45,
            timeout=6,
            tolerance=0.012,
        )
        # Rotate gradually during transfer, keeping the feet above the gate.
        steps = max(1, ceil(abs(b - a) / 0.23))
        for f in np.linspace(1 / steps, 1, steps):
            xy = pick + f * (target - pick)
            self.move(
                "CARRY_BOARD",
                (*xy, CLEAR_Z),
                0.0,
                yaw=a + f * (b - a),
                speed=0.58,
                tolerance=0.018,
            )
        self.move(
            "ALIGN_SHOT",
            (*target, 0.125),
            0.0,
            yaw=b,
            speed=0.54,
            tolerance=0.008,
            timeout=4,
        )
        self.move(
            "PLACE_BOARD",
            (*target, GRASP_Z),
            0.0,
            yaw=b,
            speed=0.17,
            timeout=4,
            contact_z=0.002,
            contact_xy=0.009,
            stall_z=0.010,
            dwell=0.22,
            tolerance=0.002,
        )
        self.move(
            "RELEASE_BOARD",
            (*target, GRASP_Z),
            0.076,
            yaw=b,
            contact_z=0.006,
            stall_z=0.012,
            dwell=0.38,
        )
        self.move(
            "RETREAT",
            (*target, 0.32),
            0.076,
            yaw=b,
            speed=0.55,
            dwell=0.32,
            tolerance=0.014,
            timeout=4,
        )

    def plan(self, obs, now):
        if self.calls == 1:
            self.phase = "HOLD"
            return
        if self.done:
            self.phase = "SAFE_GRIP" if self.loaded_stop else "WAIT_BALL"
            return
        rgb = obs.get("main_rgb")
        if self.scene is None:
            if rgb is not None:
                self.scene = detect_scene(rgb)
            if self.scene is None:
                self.home("FIND_RAMP", dwell=0.20)
                return
        scene = self.scene
        self.info["rebound"] = scene.rebound
        # A delayed image of the initial pose cannot justify a second sweep
        # or grasp. Give the camera a bounded window after each retraction.
        fresh = True
        if self.placements == 1 or (not self.placements and self.sweeps):
            if self.check_after is None:
                self.check_after = now
            stamp = obs.get("image_sim_time_s")
            fresh = rgb is not None and (
                stamp is None or float(stamp) >= self.check_after
            )
            if not fresh and now - self.check_after < 0.40:
                self.phase = "CHECK_FRAME"
                return
        # Inspect after *each* stroke. A fresh frame may reveal a different
        # item or a toy that rolled aside short of the clearance radius.
        if not self.placements and self._can_sweep(now):
            if not self.sweeps:
                targets = [scene.clutter, *scene.other_clutter] if scene.clutter else []
            else:
                targets = clutter_targets(rgb, scene.rebound) if fresh else []
            self.info["clutter_count"] = len(targets) if fresh else None

            # Prefer an untouched item. Start at the far end so one pass
            # can collect several props that share an outgoing lane.
            def priority(xy):
                return sum(dist(xy, old) < 0.035 for old in self.swept), -xy[0]

            if targets:
                xy = min(targets, key=priority)
                # A third stroke is reserved for a new obstruction.
                if not priority(xy)[0] or self.sweeps < 2:
                    self._sweep(xy)
                    return
        board = scene.board
        if (
            self.placements == 1
            and fresh
            and now < RELEASE_S - max(18, now - self.place_started + 5)
        ):
            # A board still standing at the pickup after release indicates
            # a missed grasp. Never re-grasp a placed reflector.
            latest = detect_scene(rgb)
            candidate = latest.board if latest else None
            if candidate and dist(candidate.xy, board.xy) < 0.035:
                self._place(candidate)
                return
        elif not self.placements and now < RELEASE_S - 18:
            if board is None and fresh and rgb is not None:
                latest = detect_scene(rgb)
                if latest is not None:
                    self.scene = latest
                    board = latest.board
            if board is not None:
                self._place(board)
                return
        self.done = True
        self.phase = "WAIT_BALL"
