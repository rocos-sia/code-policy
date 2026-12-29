"""20 Hz reactive zero-privilege controller for official RUABench C-TR-01 Pick Parcel."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .kinematics import (
    Q_INIT,
    Q_INSPECT,
    Q_INSPECT_HIGH,
    estimate_travel_time,
    fk,
    solve_ik,
    step_toward_q,
)
from .perception import (
    BASKET_XY,
    BELT_X_CENTER,
    BeltPerception,
    Reading,
    TrackedParcel,
    parse_target_number,
)

# Diagonal 45-deg yaw alignment over wire basket triples cavity clearance for 18 cm tubes.
_DIAG_Y = (float(np.sin(np.pi / 4.0)), -float(np.cos(np.pi / 4.0)), 0.0)

# At the high pose the camera looks nearly along the hand Z axis. Turning
# joint 5 presents opposite flanks of a tube whose long axis is hand X.
_TUBE_SIDES = tuple(
    Q_INSPECT_HIGH + np.array([0, 0, 0, 0, angle, 0, 0]) for angle in (0.80, -0.80)
)


@dataclass
class ControllerParams:
    """Tunable cerebellum parameters (evolvable by RSI without developer edits)."""

    max_dq_fast: float = 0.24
    max_dq_carry: float = 0.16
    max_dq_grasp: float = 0.14
    z_hover: float = 0.135
    z_grasp: float = 0.010
    z_lift: float = 0.235
    z_basket_hover: float = 0.240
    z_basket_drop: float = 0.020
    z_return_place: float = 0.024
    close_ticks: int = 12
    open_ticks: int = 10
    inspect_ticks: int = 16
    extra_lead_s: float = 0.15
    grasp_width_min_m: float = 0.014
    grasp_zone_lo_y: float = -0.34
    grasp_zone_hi_y: float = 0.36
    return_preferred_y: float = 0.22
    # A fully open hand puts one pad over the valley and the other outside.
    finger_center_y: float = 0.047
    separate_z: float = 0.027
    separate_distance: float = 0.050


class CTr01Policy:
    """Zero-privilege HTTP policy for C-TR-01 with dynamic intercept, flip-inspect, and return."""

    def __init__(
        self, params: ControllerParams | None = None, debug_dir: str | None = None
    ):
        self.lock = threading.RLock()
        self.params = params or ControllerParams()
        self.debug_dir = debug_dir
        self._reset_episode()

    def _reset_episode(self) -> None:
        self.key = None
        self.perc = BeltPerception()
        self.target_num: int | None = None
        self.phase = "WAIT"
        self.phase_ticks = 0
        self.active_track_id: int | None = None
        self.active_is_known_target = False
        self.active_needs_inspect = False
        self.active_vy = 0.022
        self.active_shape = "carton"
        self.partner_id: int | None = None
        self.sweep_direction = 0
        self.sweep_y = self.sweep_start_t = self.sweep_offset = 0.0
        self.grasp_xy = np.array([BELT_X_CENTER, 0.0], dtype=np.float64)
        self.return_y = self.params.return_preferred_y
        self.inspect_votes: dict[int, float] = {}
        self.view_side = 0
        self.view_frames = 0
        self.remaining_views: list[int] = []
        self.inspect_pose = Q_INSPECT
        self.inspect_ready_t = -np.inf
        self.pose_verdicts: list[int] = []
        self.last_reading = (None, 0.0, 0.0)
        self.last_image_t = self.last_state_t = None
        self.call_count = 0
        self.last_trace: dict = {}

    def _pick_candidate(self, now: float) -> TrackedParcel | None:
        """Only observed, settled parcels can start a new intercept."""
        p = self.params
        eligible = []
        for t in self.perc.tracks:
            if t.status not in ("target", "unknown") and not (
                t.status == "unread" and t.has_top_label
            ):
                continue
            lo = p.grasp_zone_lo_y + (0 if t.status == "target" else 0.04)
            if not (t.settled(now) and lo <= t.y <= p.grasp_zone_hi_y):
                continue
            # Reserve space for arm travel, descent and closing at the far end.
            if t.y + max(0, t.vy) * 1.6 > 0.38:
                continue
            if t.separation_attempts >= 2 and not self._clear_to_grasp(t, now):
                continue
            eligible.append(t)
        return max(
            eligible,
            key=lambda t: (
                t.status == "target",
                self.target_num in t.digit_votes,
                t.status != "unread",
                t.y <= 0.24,
                t.y,
            ),
            default=None,
        )

    def _clear_to_grasp(self, tr: TrackedParcel, now: float) -> bool:
        # The open fingers need clearance on both sides. Reacquire after
        # rolling parcels collide rather than descending on a merged centroid.
        if not tr.settled(now) or any(
            abs(tr.y - y) < half + 0.085 for y, half in self.perc.obstacles
        ):
            return False
        for other in self.perc.tracks:
            if other is tr or other.age(now) > 0.35:
                continue
            gap = other.y - tr.y
            closing = -np.sign(gap) * (other.vy - tr.vy)
            if abs(gap) - max(0, closing) * 0.65 <= 0.085:
                return False
        return True

    def _partner(self, tr: TrackedParcel) -> TrackedParcel | None:
        if tr.shape_hint != "tube":
            return None
        return next(
            (
                other
                for other in self.perc.tracks
                if other.shape_hint == "tube"
                and not other.missed_frames
                and 0.042 <= abs(tr.y - other.y) <= 0.085
            ),
            None,
        )

    def _record_wrist(self, tr: TrackedParcel, reading: Reading) -> None:
        """A disputed read needs a held inspection, even if one glyph wins on count."""
        digit, score, margin = reading
        if (
            digit is None
            or score < 0.70
            or margin < 0.12
            or tr.status == "inspected_skip"
        ):
            return
        self.last_reading = reading
        tr.has_top_label = True
        self._vote(tr.digit_votes, reading)
        verdict = self._verdict(tr.digit_votes)
        if len(tr.digit_votes) > 1:
            tr.status = "unknown"
        elif verdict is not None:
            tr.status = "target" if verdict == self.target_num else "skip"

    def _observe_pair(self, wrist, tcp, rotation, now) -> None:
        # Left-to-right wrist order is decreasing world Y in a down-facing
        # view. Body-specific reads can be acquired while the hand is moving.
        if rotation[1, 1] > -0.90 or rotation[2, 2] > -0.65 or tcp[2] < 0.12:
            return
        tubes = [
            tr
            for tr in self.perc.tracks
            if tr.shape_hint == "tube" and not tr.missed_frames and tr.age(now) <= 0.20
        ]
        if len(tubes) != 2:
            return
        a, b = sorted(tubes, key=lambda t: -t.y)
        if self._partner(a) is not b or abs((a.y + b.y) / 2 - tcp[1]) > 0.14:
            return
        pair = self.perc.read_wrist_tube_pair(wrist)
        if pair is None:
            return
        for tr, reading in zip((a, b), pair):
            self._record_wrist(tr, reading)

    def _prefer_partner(self, tr: TrackedParcel, partner: TrackedParcel) -> bool:
        # A single good glimpse may choose which parcel to inspect, never
        # whether to bypass inspection and deliver it.
        return tr.status != "target" and (
            partner.status == "target"
            or (
                self.target_num in partner.digit_votes
                and self.target_num not in tr.digit_votes
            )
        )

    def _separate(self, tr, q_arm, tcp, rotation, grip_w, now):
        """Part a stable pair with one open finger, then remeasure both parcels."""
        p = self.params
        grip_ready = (
            grip_w >= 0.070 and rotation[2, 2] < -0.99 and rotation[1, 1] < -0.99
        )
        if self.phase == "SEPARATE_ALIGN":
            partner = self._partner(tr) if tr is not None else None
            if (
                partner is None
                or partner.track_id != self.partner_id
                or tr.status == "skip"
                or self._prefer_partner(tr, partner)
                or self.phase_ticks > 30
                or tr.separation_attempts >= 2
            ):
                self._transition("WAIT")
                return q_arm
            mid = (tr.y + partner.y) / 2
            side = 1 if partner.y > tr.y else -1
            vy = (tr.vy + partner.vy) / 2
            y = mid + side * p.finger_center_y + 0.12 * vy
            end = y + side * p.separate_distance + 2.5 * vy
            if (
                max(abs(y), abs(end)) > 0.36
                or any(abs(oy - mid) < half + 0.23 for oy, half in self.perc.obstacles)
                or any(
                    t.track_id not in (tr.track_id, partner.track_id)
                    and abs(t.y - mid) < 0.23
                    for t in self.perc.tracks
                )
            ):
                self._transition("WAIT")
                return q_arm
            goal = np.array([BELT_X_CENTER, y, p.z_hover])
            if (
                grip_ready
                and np.linalg.norm(tcp - goal) < 0.009
                and tr.settled(now)
                and partner.settled(now)
                and abs(tr.vy - partner.vy) < 0.010
            ):
                self.sweep_y, self.sweep_direction = y, side
                self.active_vy, self.sweep_start_t = vy, now
                self.sweep_offset = 0.0
                tr.separation_attempts += 1
                partner.separation_attempts += 1
                self._transition("SEPARATE_LOWER")
        else:
            elapsed = now - self.sweep_start_t
            y = (
                self.sweep_y
                + elapsed * self.active_vy
                + self.sweep_direction * self.sweep_offset
            )
            if self.phase == "SEPARATE_LOWER" and tcp[2] > 0.09:
                partner = self._partner(tr) if tr is not None else None
                if (
                    partner is None
                    or partner.track_id != self.partner_id
                    or not tr.settled(now)
                    or not partner.settled(now)
                    or abs(
                        (tr.y + partner.y) / 2
                        + self.sweep_direction * p.finger_center_y
                        - y
                    )
                    > 0.009
                ):
                    self._transition("SEPARATE_RETREAT")
            if not grip_ready or elapsed > 2.6 or abs(y) > 0.37:
                self._transition("SEPARATE_RETREAT")
            if self.phase == "SEPARATE_RETREAT":
                goal = np.array([BELT_X_CENTER, tcp[1], p.z_hover])
                if tcp[2] >= p.z_hover - 0.015:
                    # Never infer a successful push. Demand a new position and
                    # velocity history even for the previously identified tube.
                    for t in self.perc.tracks:
                        if t.track_id in (self.active_track_id, self.partner_id):
                            t.history.clear()
                    self._transition("WAIT")
            else:
                goal = np.array([BELT_X_CENTER, y, p.separate_z])
                if np.linalg.norm(tcp - goal) < 0.007:
                    if self.phase == "SEPARATE_LOWER":
                        self._transition("SEPARATE_SWEEP")
                    elif self.sweep_offset >= p.separate_distance:
                        self._transition("SEPARATE_RETREAT")
                    else:
                        delta = min(0.005, p.separate_distance - self.sweep_offset)
                        self.sweep_offset += delta
                        goal[1] += delta * self.sweep_direction
        return step_toward_q(q_arm, solve_ik(q_arm, goal), p.max_dq_grasp)

    @staticmethod
    def _vote(
        votes: dict[int, float], reading: tuple[int | None, float, float]
    ) -> None:
        d, score, margin = reading
        if d is not None and score >= 0.60 and margin >= 0.075:
            votes[d] = votes.get(d, 0.0) + min(1.0, score + margin)

    @staticmethod
    def _verdict(votes: dict[int, float]) -> int | None:
        if votes:
            best = max(votes, key=votes.get)
            if votes[best] >= 1.6 and 2 * votes[best] - sum(votes.values()) >= 0.75:
                return best
        return None

    def _hover_check(
        self,
        tr: TrackedParcel,
        q_arm: np.ndarray,
        tcp: np.ndarray,
        rotation: np.ndarray,
        wrist_rgb: np.ndarray,
        fresh: bool,
    ) -> np.ndarray:
        """Look straight down, then around a tube if its sticker wraps out of sight."""
        partner = self._partner(tr)
        y = tr.y + tr.vy * 0.12
        if partner is not None:
            # Resolve the pair straight down. A tilt around either member
            # can put the other's sticker directly on the optical axis.
            y = (tr.y + partner.y) / 2
            self.view_side = 0
        # Pivot around the parcel while keeping the wrist sight line centered.
        # Limit outward tilt by available lateral reach of the Panda flange.
        side = self.view_side
        sine = side * np.clip((0.42 + side * y) / 0.38, 0, 0.61)
        cosine = np.sqrt(1.0 - sine * sine)
        axis = np.array([0.0, sine, -cosine])
        lateral = (0.0, -cosine, -sine)
        pos = np.array([BELT_X_CENTER, y, 0.020]) - (0.155 if side else 0.19) * axis
        goal = solve_ik(q_arm, pos, axis, lateral, iters=24)
        aligned = np.linalg.norm(tcp - pos) < 0.022 and rotation[:, 2] @ axis > 0.995
        if tr.status == "skip" or (
            partner is not None and self._prefer_partner(tr, partner)
        ):
            self._transition("WAIT")
        elif partner is not None:
            if aligned and fresh:
                self.view_frames += 1
            if tr.status == "target" or self.view_frames >= 5:
                self.partner_id = partner.track_id
                self._transition("SEPARATE_ALIGN")
            elif self.phase_ticks >= 28:
                self._transition("WAIT")
        elif tr.status == "target":
            self.active_is_known_target = True
            self.active_needs_inspect = False
            self._transition("APPROACH")
        elif aligned and fresh and self._clear_to_grasp(tr, tr.last_t):
            self.view_frames += 1
            reading = self.perc.read_wrist_top_digit(wrist_rgb, aligned=True)
            self.last_reading = reading
            self._record_wrist(tr, reading)
            if tr.status in ("target", "skip"):
                if tr.status == "target":
                    self.active_is_known_target = True
                    self.active_needs_inspect = False
                    self._transition("APPROACH")
                else:
                    self._transition("WAIT")
                return step_toward_q(q_arm, goal, self.params.max_dq_fast)

        if (
            partner is None
            and self.phase == "HOVER_CHECK"
            and (self.view_frames >= 5 or self.phase_ticks >= 28)
        ):
            if self.remaining_views and y < 0.24:
                self.view_side = self.remaining_views.pop(0)
                self.view_frames = 0
                self._transition("HOVER_CHECK")
            elif tr.status == "unread":
                # One top-side retry after a return exposes new ink. Do not loop
                # through another blind lift of the same object.
                tr.status = "inspected_skip"
                self._transition("WAIT")
            else:
                self.active_needs_inspect = True
                self._transition("APPROACH")
        return step_toward_q(q_arm, goal, self.params.max_dq_fast)

    def _return_clear(self, y: float, horizon: float) -> bool:
        if any(
            abs(y - center) < half + 0.19 + 0.04 * horizon
            for center, half in self.perc.obstacles
        ):
            return False
        for tr in self.perc.tracks:
            if tr.track_id == self.active_track_id:
                continue
            start, end = sorted((tr.y, tr.y + tr.vy * horizon))
            if start - 0.19 < y < end + 0.19:
                return False
        return True

    def _finish_view(self, now: float) -> None:
        """Count at most one verdict per pose, never pool weak frames across moves."""
        digit = self._verdict(self.inspect_votes)
        tube = self.active_shape == "tube"
        if tube and digit is not None:
            self.pose_verdicts.append(digit)
        next_pose = None
        if self.inspect_pose is Q_INSPECT and (tube or digit is None):
            next_pose = Q_INSPECT_HIGH
        elif tube:
            # A primary and a frontal view for every tube, then both flanks
            # when there was no read or the two poses disagreed.
            if (
                self.inspect_pose is Q_INSPECT_HIGH
                and len(set(self.pose_verdicts)) != 1
            ):
                next_pose = _TUBE_SIDES[0]
            elif self.inspect_pose is _TUBE_SIDES[0]:
                next_pose = _TUBE_SIDES[1]
            votes = {d: 2.0 * self.pose_verdicts.count(d) for d in self.pose_verdicts}
            self.inspect_votes = votes
        if next_pose is not None:
            self.inspect_pose = next_pose
            self._transition("INSPECT_MOVE")
        elif self.inspect_pose is _TUBE_SIDES[1]:
            # Starting diagonal basket IK on the last flank can trap the
            # solver at a joint limit. Unwind to the frontal pose first.
            self._transition("INSPECT_CENTER")
        else:
            self._route_inspected(now)

    def _route_inspected(self, now: float) -> None:
        digit = self._verdict(self.inspect_votes)
        if digit is not None and digit == self.target_num:
            self.active_is_known_target = True
            self._transition("BASKET_HOVER")
        else:
            self.return_y = self._choose_return_y(now)
            self._transition("RETURN_HOVER")

    def _choose_return_y(self, now: float) -> float | None:
        """Reserve space along the incoming parcels' paths through release."""
        self.perc.propagate(now)
        slots = (0.24, 0.16, 0.08, -0.04, -0.14, 0.30, -0.22)
        if self._verdict(self.inspect_votes) is None:
            slots = (0.08, -0.04, -0.14, 0.16, 0.24, -0.22, 0.30)
        for cand in slots:
            if self._return_clear(cand, 5.0):
                return cand
        return None

    def _transition(self, new_phase: str) -> None:
        self.phase = new_phase
        self.phase_ticks = 0

    def __call__(self, obs: dict) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            ids = {k: obs[k] for k in ("env_id", "episode_id", "request_id")}
            q_full = np.asarray(obs["state"], dtype=np.float64).copy()
            if q_full.shape != (8,) or not np.isfinite(q_full).all():
                raise ValueError("Invalid 8-DoF Panda state")
            q_arm = q_full[:7]
            grip_w = float(q_full[7])

            key = (
                obs.get("stream"),
                ids["env_id"],
                ids["episode_id"],
                obs.get("prompt", ""),
            )
            if obs.get("first") or self.key != key:
                self._reset_episode()
                self.key = key
                self.target_num = parse_target_number(str(obs.get("prompt", "")))

            self.call_count += 1
            now = float(obs.get("state_sim_time_s") or 0.0)
            stamp = obs.get("image_sim_time_s")
            img_t = now if stamp is None else float(stamp)
            fresh = self.last_image_t is None or img_t > self.last_image_t
            if fresh:
                self.last_image_t = img_t
            dt = (
                0.05
                if self.last_state_t is None
                else float(np.clip(now - self.last_state_t, 0.01, 0.20))
            )
            self.last_state_t = now
            main_rgb = np.asarray(obs["main_rgb"], dtype=np.uint8)
            wrist_rgb = np.asarray(obs.get("wrist_rgb", main_rgb), dtype=np.uint8)

            tcp, rotation, _ = fk(q_arm)
            # The overhead gripper does not mask the belt in the grazing main
            # camera until final descent. Continue measuring through approach.
            visible = self.phase in (
                "WAIT",
                "APPROACH",
                "HOVER_CHECK",
                "SEPARATE_ALIGN",
                "INSPECT_MOVE",
                "INSPECT_READ",
                "INSPECT_CENTER",
                "RETURN_HOVER",
            ) or (
                self.phase in ("DESCEND", "SEPARATE_LOWER", "RETURN_PLACE")
                and tcp[2] > 0.09
            )
            if visible and fresh:
                dets = self.perc.detect_belt(main_rgb)
                occ_y = float(tcp[1]) if tcp[2] < 0.09 and tcp[0] > 0.50 else None
                self.perc.update_tracks(dets, img_t, self.target_num, exclude_y=occ_y)
            self.perc.propagate(now)
            if fresh and self.phase in (
                "WAIT",
                "HOVER_CHECK",
                "APPROACH",
                "SEPARATE_ALIGN",
            ):
                self._observe_pair(wrist_rgb, tcp, rotation, now)
            tr = next(
                (t for t in self.perc.tracks if t.track_id == self.active_track_id),
                None,
            )

            q_cmd = q_arm.copy()
            grip_cmd = 0.08
            p = self.params
            self.phase_ticks += 1

            if self.phase == "WAIT":
                q_wait = solve_ik(
                    q_arm,
                    np.array([0.48, 0.0, 0.30]),
                    (0.0, 0.0, -1.0),
                    (0.0, -1.0, 0.0),
                )
                q_cmd = step_toward_q(q_arm, q_wait, p.max_dq_fast)
                grip_cmd = 0.08
                cand = self._pick_candidate(now)
                if cand is not None:
                    self.active_track_id = cand.track_id
                    self.active_shape = cand.shape_hint
                    self.active_is_known_target = cand.status == "target"
                    self.active_needs_inspect = not self.active_is_known_target
                    self.active_vy = cand.vy
                    self.grasp_xy = np.array([cand.x, cand.y], dtype=np.float64)
                    self.view_side = self.view_frames = 0
                    self.last_reading = (None, 0.0, 0.0)
                    self.inspect_votes.clear()
                    tube = cand.shape_hint == "tube"
                    side = 1 if cand.y >= 0 else -1
                    self.remaining_views = [side, -side] if tube else []
                    if self._partner(cand) is not None or (
                        (tube or cand.has_top_label) and not self.active_is_known_target
                    ):
                        self._transition("HOVER_CHECK")
                    else:
                        self._transition("APPROACH")

            elif self.phase == "HOVER_CHECK":
                if tr is None or tr.age(now) > 0.35 or not -0.38 <= tr.y <= 0.365:
                    self._transition("WAIT")
                else:
                    q_cmd = self._hover_check(
                        tr, q_arm, tcp, rotation, wrist_rgb, fresh
                    )

            elif self.phase.startswith("SEPARATE_"):
                q_cmd = self._separate(tr, q_arm, tcp, rotation, grip_w, now)

            elif self.phase == "APPROACH":
                if (
                    tr is None
                    or not -0.38 <= tr.y <= 0.37
                    or tr.age(now) > 0.35
                    or tr.status == "skip"
                    or self._partner(tr) is not None
                ):
                    self._transition("WAIT")
                else:
                    self.active_vy = tr.vy
                    q_probe = solve_ik(
                        q_arm,
                        np.array(
                            [BELT_X_CENTER, np.clip(tr.y, -0.38, 0.38), p.z_hover]
                        ),
                    )
                    t_move = estimate_travel_time(q_arm, q_probe, p.max_dq_fast * 0.5)
                    y_aim = float(
                        np.clip(
                            tr.y + tr.vy * (t_move + 0.12),
                            -0.38,
                            0.38,
                        )
                    )
                    self.grasp_xy = np.array([BELT_X_CENTER, y_aim], dtype=np.float64)
                    q_goal = solve_ik(
                        q_arm, np.array([BELT_X_CENTER, y_aim, p.z_hover])
                    )
                    q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_fast)
                    grip_cmd = 0.08
                    xy_err = float(np.linalg.norm(tcp[:2] - self.grasp_xy))
                    z_err = abs(float(tcp[2]) - p.z_hover)
                    if (
                        xy_err < 0.020
                        and z_err < 0.025
                        and abs(tr.y + tr.vy * 0.65) <= 0.38
                        and rotation[2, 2] < -0.99
                        and rotation[1, 1] < -0.99
                        and self._clear_to_grasp(tr, now)
                    ):
                        self._transition("DESCEND")
                    elif self.phase_ticks >= 35:
                        self._transition("WAIT")

            elif self.phase == "DESCEND":
                if (
                    tr is None
                    or tr.age(now) > 1.45
                    or abs(tr.y + tr.vy * p.extra_lead_s) > 0.38
                    or (visible and not self._clear_to_grasp(tr, now))
                ):
                    self._transition("WAIT")
                else:
                    self.active_vy = tr.vy
                    y_now = tr.y
                    q_probe = solve_ik(
                        q_arm,
                        np.array(
                            [BELT_X_CENTER, np.clip(y_now, -0.38, 0.38), p.z_grasp]
                        ),
                    )
                    t_desc = estimate_travel_time(q_arm, q_probe, p.max_dq_grasp * 0.5)
                    y_aim = float(
                        np.clip(
                            y_now + self.active_vy * (t_desc + p.extra_lead_s),
                            -0.38,
                            0.38,
                        )
                    )
                    self.grasp_xy = np.array([BELT_X_CENTER, y_aim], dtype=np.float64)
                    q_goal = solve_ik(
                        q_arm, np.array([BELT_X_CENTER, y_aim, p.z_grasp])
                    )
                    q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_grasp)
                    grip_cmd = 0.08
                    err = float(
                        np.linalg.norm(
                            tcp - np.array([BELT_X_CENTER, y_aim, p.z_grasp])
                        )
                    )
                    if err < 0.016 and abs(tcp[1] - y_aim) < 0.012:
                        self._transition("CLOSE")
                    elif self.phase_ticks >= 70:
                        self._transition("WAIT")

            elif self.phase == "CLOSE":
                if self.phase_ticks <= 6 and grip_w > 0.070:
                    self.grasp_xy[1] = float(
                        np.clip(self.grasp_xy[1] + self.active_vy * dt, -0.38, 0.38)
                    )
                q_goal = solve_ik(
                    q_arm, np.array([self.grasp_xy[0], self.grasp_xy[1], p.z_grasp])
                )
                q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_grasp)
                grip_cmd = 0.0
                if self.phase_ticks >= p.close_ticks:
                    self._transition("LIFT")

            elif self.phase == "LIFT":
                grip_cmd = 0.0
                q_goal = solve_ik(
                    q_arm, np.array([self.grasp_xy[0], self.grasp_xy[1], p.z_lift])
                )
                q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_carry)
                if tcp[2] >= p.z_lift - 0.025 or self.phase_ticks >= 32:
                    # A failed intercept also invalidates the prediction. Require
                    # a new observation history before attempting it again.
                    self.perc.remove_track(self.active_track_id)
                    if grip_w < p.grasp_width_min_m:
                        self._transition("WAIT")
                    elif self.active_is_known_target and not self.active_needs_inspect:
                        self._transition("BASKET_HOVER")
                    else:
                        self.inspect_pose = Q_INSPECT
                        self.inspect_votes.clear()
                        self.pose_verdicts.clear()
                        self._transition("INSPECT_MOVE")

            elif self.phase == "INSPECT_MOVE":
                grip_cmd = 0.0
                q_cmd = step_toward_q(q_arm, self.inspect_pose, p.max_dq_carry)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif np.max(np.abs(q_arm - self.inspect_pose)) < 0.06:
                    self.inspect_votes.clear()
                    self.view_frames = 0
                    self.inspect_ready_t = now
                    self._transition("INSPECT_READ")
                elif self.phase_ticks >= 45:
                    self.inspect_votes.clear()
                    self._finish_view(now)

            elif self.phase == "INSPECT_READ":
                grip_cmd = 0.0
                q_cmd = step_toward_q(q_arm, self.inspect_pose, 0.03)
                if (
                    fresh
                    and img_t >= self.inspect_ready_t
                    and np.max(np.abs(q_arm - self.inspect_pose)) < 0.06
                ):
                    self.view_frames += 1
                    # The fingers hide most of the top in wrist_rgb. Only the
                    # exposed face projected from measured joints votes here.
                    face = tcp + 0.025 * rotation[:, 2]
                    self.last_reading = self.perc.read_held_parcel_digit(
                        main_rgb, face, tube=self.active_shape == "tube"
                    )
                    self._vote(self.inspect_votes, self.last_reading)
                digit = self._verdict(self.inspect_votes)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif (
                    self.phase_ticks >= p.inspect_ticks
                    or (digit is not None and self.view_frames >= 5)
                    or (not self.inspect_votes and self.view_frames >= 7)
                ):
                    self._finish_view(now)

            elif self.phase == "INSPECT_CENTER":
                grip_cmd = 0.0
                q_cmd = step_toward_q(q_arm, Q_INSPECT_HIGH, p.max_dq_carry)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif np.max(np.abs(q_arm - Q_INSPECT_HIGH)) < 0.06:
                    self._route_inspected(now)

            elif self.phase == "RETURN_RAISE":
                grip_cmd = 0.0
                goal = np.array([BELT_X_CENTER, tcp[1], p.z_hover + 0.04])
                q_cmd = step_toward_q(q_arm, solve_ik(q_arm, goal), p.max_dq_carry)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif tcp[2] > p.z_hover:
                    self._transition("RETURN_HOVER")

            elif self.phase == "RETURN_HOVER":
                grip_cmd = 0.0
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                else:
                    if self.return_y is None or not self._return_clear(
                        self.return_y, 2.5
                    ):
                        self.return_y = self._choose_return_y(now)
                    if self.return_y is not None:
                        goal = np.array(
                            [BELT_X_CENTER, self.return_y, p.z_hover + 0.04]
                        )
                        q_cmd = step_toward_q(
                            q_arm, solve_ik(q_arm, goal), p.max_dq_carry
                        )
                        if (
                            np.linalg.norm(tcp - goal) < 0.025
                            and rotation[2, 2] < -0.99
                            and now - self.last_image_t <= 0.35
                        ):
                            self._transition("RETURN_PLACE")

            elif self.phase == "RETURN_PLACE":
                grip_cmd = 0.0
                q_goal = solve_ik(
                    q_arm, np.array([BELT_X_CENTER, self.return_y, p.z_return_place])
                )
                q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_grasp)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif (
                    not self._return_clear(self.return_y, 1.5) or self.phase_ticks >= 32
                ):
                    self.return_y = None
                    self._transition("RETURN_RAISE")
                    q_cmd = q_arm
                elif (
                    np.linalg.norm(
                        tcp - [BELT_X_CENTER, self.return_y, p.z_return_place]
                    )
                    < 0.016
                    and rotation[2, 2] < -0.99
                ):
                    self._transition("RETURN_OPEN")

            elif self.phase == "RETURN_OPEN":
                grip_cmd = 0.08
                q_cmd = q_arm.copy()
                if self.phase_ticks >= p.open_ticks:
                    self.perc.register_returned_parcel(
                        self.return_y,
                        now,
                        confirmed=self._verdict(self.inspect_votes) is not None,
                        shape=self.active_shape,
                    )
                    self._transition("RETURN_RETREAT")

            elif self.phase == "RETURN_RETREAT":
                grip_cmd = 0.08
                q_goal = solve_ik(
                    q_arm, np.array([BELT_X_CENTER, self.return_y, p.z_hover + 0.08])
                )
                q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_fast)
                if tcp[2] >= p.z_hover + 0.05 or self.phase_ticks >= 25:
                    self._transition("WAIT")

            elif self.phase in ("BASKET_HOVER", "BASKET_LOWER"):
                lowering = self.phase == "BASKET_LOWER"
                goal = np.r_[
                    BASKET_XY, p.z_basket_drop if lowering else p.z_basket_hover
                ]
                q_goal = solve_ik(q_arm, goal, target_y=_DIAG_Y)
                speed = p.max_dq_grasp if lowering else p.max_dq_carry
                q_cmd = step_toward_q(q_arm, q_goal, speed)
                grip_cmd = 0.0
                # Crossing a tick budget cannot establish that the basket is below us.
                aligned = rotation[:, 1] @ _DIAG_Y > 0.98 and rotation[2, 2] < -0.98
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif aligned and np.linalg.norm(tcp - goal) < (
                    0.018 if lowering else 0.022
                ):
                    self._transition("BASKET_RELEASE" if lowering else "BASKET_LOWER")
                elif lowering and self.phase_ticks >= 42:
                    self._transition("BASKET_HOVER")

            elif self.phase == "BASKET_RELEASE":
                grip_cmd = 0.08
                q_cmd = q_arm.copy()
                if self.phase_ticks >= p.open_ticks:
                    self._transition("BASKET_RETREAT")

            elif self.phase == "BASKET_RETREAT":
                grip_cmd = 0.08
                q_goal = solve_ik(
                    q_arm,
                    np.array([BASKET_XY[0], BASKET_XY[1], p.z_basket_hover + 0.04]),
                    (0.0, 0.0, -1.0),
                    _DIAG_Y,
                )
                q_cmd = step_toward_q(q_arm, q_goal, p.max_dq_fast)
                if tcp[2] >= p.z_basket_hover or self.phase_ticks >= 28:
                    self._transition("DONE")

            else:  # DONE
                grip_cmd = 0.08
                q_cmd = step_toward_q(q_arm, Q_INIT, p.max_dq_fast)

            self.last_trace = {
                "call": self.call_count,
                "t": round(now, 3),
                "version": "v2",
                "phase": self.phase,
                "target_num": self.target_num,
                "active_id": self.active_track_id,
                "view_side": self.view_side,
                "ocr": [
                    self.last_reading[0],
                    *[round(x, 3) for x in self.last_reading[1:]],
                ],
                "grip_w": round(grip_w, 4),
                "tcp": np.round(tcp, 3).tolist(),
                "vy_est": round(self.perc.vy_est, 4),
                "inspect_votes": {
                    k: round(v, 2) for k, v in self.inspect_votes.items()
                },
                "tracks": [
                    {
                        "id": tr.track_id,
                        "y": round(tr.y, 3),
                        "top": tr.has_top_label,
                        "shape": tr.shape_hint,
                        "vy": round(tr.vy, 4),
                        "missed": tr.missed_frames,
                        "st": tr.status,
                        "d": tr.best_digit()[0],
                    }
                    for tr in self.perc.tracks
                ],
            }
            action = np.r_[q_cmd, grip_cmd].tolist()
            return dict(
                ids,
                actions=[action],
                model_inference_s=time.perf_counter() - t0,
            )
