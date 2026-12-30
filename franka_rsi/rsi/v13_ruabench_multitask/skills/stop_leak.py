"""D-LEAK-02. Locate the valve and both deliveries before the arm obscures them."""

from dataclasses import dataclass

import cv2
import numpy as np

from ..camera import normalized_rgb, project, unproject
from ..kinematics import Q_INIT
from ..motion import Skill

XY = tuple[float, float]
FAUCET_X = 0.48
HINGE_Z = 0.208
LEVER_X = FAUCET_X - 0.070
TABLE_PLANE = -0.035


@dataclass
class LeakScene:
    faucet_y: float | None
    brown: XY | None
    pale: XY | None
    ivory: XY | None
    blue: XY | None


def detect_faucet_y(rgb: np.ndarray) -> float | None:
    """Match the hinge collar to a vertical shaft and the top of the spout."""
    rgb = normalized_rgb(rgb)
    _, v = project(FAUCET_X, 0, HINGE_Z)
    j = round(v)
    # Live lighting shades the middle of the cylinder down to 115/255.
    # The collar crosses the dark seam behind both stations.
    collar = rgb[j - 2 : j + 2, :, 1].mean(axis=0) > 126
    _, bottom = project(FAUCET_X, 0, 0.04)
    j = round(bottom)
    band = rgb[j - 10 : j + 10]
    neutral = (np.ptp(band, axis=2) < 14) & (band[..., 1] > 75) & (band[..., 1] < 211)
    shaft = neutral.mean(axis=0) > 0.7
    # A white robot behind the faucet can hide both edges of the collar.
    for mask, row, z, lo, hi in (
        (collar, v, HINGE_Z, 19, 28),
        (shaft, bottom, 0.04, 14, 23),
    ):
        runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
        for left, right in runs:
            if not lo <= right - left <= hi:
                continue
            _, y = unproject((left + right) / 2, row, z)
            if not -0.31 <= y <= 0.21:
                continue
            base = round(project(FAUCET_X, y, 0.04)[0])
            top = round(project(FAUCET_X, y, 0.39)[0])
            if shaft[base - 10 : base + 10].sum() < 10:
                continue
            if rgb[167:176, top - 6 : top + 7, 1].mean() > 188:
                return y
    return None


def blade_visible(rgb: np.ndarray, faucet_y: float) -> bool:
    """The open blade has a dark diagonal face between two shiny edges."""
    rgb = normalized_rgb(rgb)
    u, v = project(LEVER_X, faucet_y - 0.08, HINGE_Z + 0.08)
    axis = np.arange(14)
    # Allow small perspective shifts of the diagonal relative to the shaft.
    rows = round(v) + axis + np.arange(-9, 10)[:, None, None]
    cols = round(u) + axis + np.arange(-6, 7)[:, None]
    band = rgb[rows, cols, 1]
    face = band[8:11].mean(axis=0)
    # The retreating gripper can supply one dark edge across this patch.
    # The open blade is a stripe, with lighter pixels on both sides.
    rim = np.minimum(band[:5].max(axis=0), band[-5:].max(axis=0))
    votes = np.count_nonzero((face < 145) & (rim - face > 30), axis=1)
    return bool(votes.max() >= 9)


def _boxes(mask):
    stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2]
    return sorted(stats[1:].tolist(), key=lambda box: -box[4])


def _pad(mask):
    # Remove JPEG colour fringes before bridging the shadow of the shaft.
    clean = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    joined = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((1, 27), np.uint8))
    for u, v, w, h, area in _boxes(joined):
        if 34 <= w <= 62 and 15 <= h <= 29 and area > 420:
            # Compression erases a few rows of the low-contrast far edge.
            # Use the front lip, allowing for one antialiased boundary pixel,
            # and the public 75 mm half-length on the actual pad top.
            front, _ = unproject(u + w / 2, 293 + v + h + 0.75, -0.042)
            x = front - 0.075
            _, row = project(x, 0, -0.042)
            _, y = unproject(u + w / 2, row, -0.042)
            return x, y
    return None


def _parcel(mask, top, offset):
    # At oblique angles the thin side face connects to the end face. It
    # biases the depth and makes the carton appear too tall for the filter.
    face = cv2.morphologyEx(
        mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 5), np.uint8)
    )
    for u, v, w, h, area in _boxes(face):
        if not (22 <= w <= 42 and 8 <= h <= 30 and area > w * h * 0.55):
            continue
        if v < 22 or top[v - 20 : v, u : u + w].sum() < 100:
            continue
        # The dark face lies in front of the grasp centre. Account for the
        # half-length and the two different face heights on the common plane.
        x, y = unproject(u + w / 2, 330 + v + h / 2, TABLE_PLANE)
        return x - offset, y
    return None


def detect_scene(rgb: np.ndarray) -> LeakScene:
    rgb = normalized_rgb(rgb)
    r, g, b = rgb[293:326].astype(np.int16).transpose(2, 0, 1)
    ivory = _pad(
        (r > 180) & (r < 240) & (r - b >= 4) & (g - b >= 4) & (abs(r - g) <= 5)
    )
    blue = _pad((b - r > 55) & (g - r > 25) & (b > 85))
    r, g, b = rgb[330:445].astype(np.int16).transpose(2, 0, 1)
    brown = _parcel(
        (r > 38) & (r < 155) & (r - g > 10) & (g - b >= 8),
        (r > 165) & (r - b > 38),
        0.034,
    )
    pale = _parcel(
        (g >= 45) & (g < 138) & (abs(r - g) < 6) & (g - b >= 4) & (g - b < 18),
        (r > 185) & (r - b >= 3) & (r - b < 20),
        0.045,
    )
    return LeakScene(detect_faucet_y(rgb), brown, pale, ivory, blue)


def stream_visible(rgb: np.ndarray, faucet_y: float) -> bool:
    """Detect a thin jet against the table below the spout, clear of its base."""
    rgb = normalized_rgb(rgb)
    u, v = map(round, project(FAUCET_X + 0.26, faucet_y + 0.08, 0.02))
    strip = rgb[v - 14 : v + 14, u - 10 : u + 11, 1].astype(float)
    sides = np.minimum(strip[:, :4].mean(1), strip[:, -4:].mean(1))
    return bool(np.count_nonzero(sides - strip[:, 5:-5].min(1) > 24) >= 18)


class StopLeakPolicy(Skill):
    def reset(self):
        self.scene = None
        self.attempts = 0
        self.delivered = []
        self.pending = None
        self.retracted_at = None
        self.swept_at = None

    def observe(self, obs, now):
        self.info["measured_width"] = float(obs["state"][7])
        if self.phase == "VALVE_RETRACT":
            if self.swept_at is None:
                self.swept_at = now
            self.retracted_at = now

    def _on_timeout(self, move):
        if move.xyz is None:
            return super()._on_timeout(move)
        name = move.name
        # Release the pressure even on a glancing stop. Retraction and a
        # fresh visual check are still mandatory before any delivery.
        if name == "VALVE_SWEEP" or name == "VALVE_VERIFY":
            self._moves.popleft()
            return
        if name.endswith("_LIFT") and self.tcp[2] >= 0.075:
            if np.linalg.norm(self.tcp[:2] - move.xyz[:2]) < 0.020:
                self._moves.popleft()
                return
        if name.endswith("_LOWER"):
            # A slightly high stop over the pad permits a short drop. Never
            # open a loaded hand on the strength of elapsed time alone.
            if (
                np.linalg.norm(self.tcp[:2] - move.xyz[:2]) < 0.012
                and -0.006 <= self.tcp[2] - move.xyz[2] <= 0.014
            ):
                self._moves.popleft()
                self._moves[0].xyz = self.tcp.copy()
                return
        if name.endswith(("_RELEASE", "_GRASP")) or name in {"HOLD", "RECOVER"}:
            # Grip changes follow a confirmed lower/descend. RECOVER always
            # returns to the interrupted waypoint, even if the lift failed.
            self._moves.popleft()
            return
        if name.endswith("_CLEAR") and self.tcp[2] >= 0.12:
            self._moves.popleft()
            return
        # Lift in place before repeating a blocked approach or carry. Keep
        # the grip and the side of the column chosen for this parcel.
        move.started = None
        height = 0.32 if name.startswith("VALVE") else 0.12
        self.move(
            "RECOVER",
            (*self.tcp[:2], max(height, self.tcp[2])),
            move.grip,
            q_null=move.q_null,
            speed=0.45,
            tolerance=0.015,
            timeout=2.0,
        )
        self._moves.rotate(1)

    def _close_valve(self):
        # First water contact is terminal. At 2 mL/s, closing within 5 s
        # bounds the eventual pool radius to about 53 mm (including the
        # 0.35 s flow tail). Picking first leaves the other parcel at risk.
        y = self.scene.faucet_y
        self.swept_at = None
        # The blade swings from about (-80,+80) to (-80,-80) mm in the
        # hinge YZ plane. Press just inside the tip with closed fingers.
        lever_y = y - (0.077 if self.attempts == 0 else 0.085)
        self.move("VALVE_ALIGN", (0.355, lever_y, 0.35), 0.0, speed=1.20, timeout=5)
        phase = "VALVE_RETRY" if self.attempts else "VALVE_APPROACH"
        self.move(phase, (LEVER_X, lever_y, 0.325), 0.0, speed=0.60)
        self.move(
            "VALVE_SWEEP",
            (LEVER_X, lever_y, 0.138),
            0.0,
            speed=0.62,
            dwell=0.24,
            contact_z=0.026,
            contact_xy=0.023,
            stall_z=0.028,
            accept_tilted_stop=True,
            timeout=2.2,
        )
        self.move("VALVE_RETRACT", (LEVER_X, lever_y, 0.32), 0.0, speed=0.65)
        self.verify_pose = (0.30, y + 0.13, 0.31)
        self.move("VALVE_VERIFY", self.verify_pose, 0.0, dwell=0.15, speed=0.70)
        self.attempts += 1
        self.info.update(lever_xy=(LEVER_X, lever_y), attempts=self.attempts)

    def _deliver(self, name, source, pad, pick_z):
        x, y = source
        # Pass the column on the parcel side. Cross Y behind the lever.
        station = self.scene.faucet_y
        lane = station + (0.23 if y > station else -0.19)
        # On the right, straight reaches put the forearm within a few
        # millimetres of the shaft. Bias the redundant joints toward the
        # pickup side until the parcel clears the station.
        posture = Q_INIT.copy()
        if station > 0:
            posture[0] = 0.85 if y > station else -0.85
            posture[2] = -posture[0]
        transit = (0.615, lane, 0.12)
        clear = (0.31, lane, 0.17)
        grip = (x, y, pick_z)
        # The pad top is 10 mm higher than the table. Release 4 mm clear.
        drop = (*pad, pick_z + 0.014)
        self.move(name + "_ALIGN", clear, 0.08, speed=0.75, timeout=5)
        self.move(
            name + "_APPROACH", transit, 0.08, speed=0.75, timeout=5, q_null=posture
        )
        self.move(
            name + "_HOVER",
            (x, y, 0.10),
            0.08,
            speed=0.60,
            q_null=posture,
            tolerance=0.008,
        )
        pick_stop = dict(
            q_null=posture, contact_z=0.003, stall_z=0.004, contact_xy=0.004
        )
        self.move(name + "_DESCEND", grip, 0.08, speed=0.32, **pick_stop)
        self.move(name + "_GRASP", grip, 0.0, dwell=0.36, **pick_stop)
        # Loaded TCP sag at full extension is ~6 mm. Allow it only in
        # free space, keeping the tighter lateral gate at each pad.
        self.move(
            name + "_LIFT",
            (x, y, 0.10),
            0.0,
            speed=0.40,
            q_null=posture,
            tolerance=0.012,
        )
        self.move(name + "_TRANSIT", transit, 0.0, q_null=posture, tolerance=0.012)
        self.move(name + "_RETURN", clear, 0.0, speed=0.60, timeout=5, tolerance=0.012)
        self.move(
            name + "_CARRY", (*pad, 0.135), 0.0, speed=0.55, timeout=5, tolerance=0.010
        )
        pad_stop = dict(contact_z=0.005, stall_z=0.005, contact_xy=0.007)
        self.move(name + "_LOWER", drop, 0.0, speed=0.32, **pad_stop)
        self.move(name + "_RELEASE", drop, 0.08, dwell=0.40, **pad_stop)
        self.move(name + "_CLEAR", (*pad, 0.23), 0.08, speed=0.60, tolerance=0.012)
        self.pending = name
        self.hold = (*pad, 0.23)

    def plan(self, obs, now):
        if self.pending:
            self.delivered.append(self.pending)
            self.pending = None
        if self.attempts == 0:
            self.scene = detect_scene(obs["main_rgb"])
            if self.scene.faucet_y is None:
                self.home("FIND_VALVE")
                return
            self.info.update(vars(self.scene))
            self._close_valve()
            return

        scene = self.scene
        if not self.delivered:
            stamp = obs.get("image_sim_time_s")
            image_at = now if stamp is None else float(stamp)
            if image_at < self.retracted_at and now - self.retracted_at < 4.0:
                self.move("VALVE_VERIFY", self.verify_pose, 0.0)
                return
            fresh = image_at >= self.retracted_at
            visible = fresh and blade_visible(obs["main_rgb"], scene.faucet_y)
            jet = fresh and stream_visible(obs["main_rgb"], scene.faucet_y)
            self.info.update(blade_visible=visible, stream_visible=jet, fresh=fresh)
            if self.attempts == 1 and (not fresh or visible or jet):
                # A partially turned blade can disappear. The stream can
                # persist for seven 0.35 s response times after full closure.
                if (
                    not visible
                    and image_at < self.swept_at + 2.45
                    and now < self.swept_at + 4
                ):
                    self.move("VALVE_VERIFY", self.verify_pose, 0.0, dwell=0.1)
                else:
                    self._close_valve()
                return

        if len(self.delivered) == 2:
            self.move("HOLD", self.hold, 0.08)
            return

        # Preserve first-frame detections when the arm occludes a parcel.
        if None in vars(scene).values():
            fresh = detect_scene(obs["main_rgb"])
            for key, value in vars(fresh).items():
                if getattr(scene, key) is None:
                    setattr(scene, key, value)
            self.info.update(vars(scene))
        jobs = [
            ("BROWN", scene.brown, scene.ivory, -0.022),
            ("PALE", scene.pale, scene.blue, -0.030),
        ]
        ready = [
            job for job in jobs if job[0] not in self.delivered and job[1] and job[2]
        ]
        if not ready:
            self.home("FIND_DELIVERY", grip=0.08)
            return
        # A late closure leaves enough residual water to cover the inner
        # arc. Prioritize its parcel even after the stream has stopped.
        if self.swept_at > 6.0:
            origin = np.array([FAUCET_X + 0.26, scene.faucet_y + 0.08])
            ready.sort(key=lambda job: np.linalg.norm(job[1] - origin))
        self._deliver(*ready[0])
