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
    project_base_to_uv,
)

# Preserve the 20 Hz parameter file units. Timers run on the state clock.
_PERIOD = 1.0 / 20
_MAX_FRAME_AGE = 0.25
_CONTACT_BUDGET_S = 4.5
_SWEEP_HOVER_Z = 0.110
_TUBE_DROP_INSET = 0.010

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
    sweep_speed_m_s: float = 0.055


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
        self.wait_goal = None
        self.phase_ticks = 0
        self.phase_start_t = 0.0
        self.dt = _PERIOD
        self.last_action = None
        self.active_track_id: int | None = None
        self.active_is_known_target = False
        self.active_needs_inspect = False
        self.active_vy = 0.022
        self.active_shape = "carton"
        self.partner_id: int | None = None
        self.sweep_direction = 0
        self.sweep_y = self.sweep_start_t = self.sweep_offset = 0.0
        self.sweep_distance = self.params.separate_distance
        self.swept_pair: tuple[TrackedParcel, TrackedParcel, float] | None = None
        self.sweep_intercept = False
        self.reacquire_t = -np.inf
        self.search_y = None
        self.drop_ready_t = None
        self.grasp_xy = np.array([BELT_X_CENTER, 0.0], dtype=np.float64)
        self.return_y = self.params.return_preferred_y
        self.inspect_votes: dict[int, float] = {}
        self.strong_held_digits: set[int] = set()
        self.view_side = 0
        self.view_frames = 0
        self.hover_ready_t = None
        self.remaining_views: list[int] = []
        self.inspect_pose = Q_INSPECT
        self.inspect_ready_t = -np.inf
        self.pose_verdicts: list[int] = []
        self.last_reading = (None, 0.0, 0.0)
        self.last_image_t = self.last_state_t = None
        self.call_count = 0
        self.last_trace: dict = {}

    @property
    def phase_s(self) -> float:
        return round((self.last_state_t or 0.0) - self.phase_start_t, 9)

    def _step(self, q, goal, limit):
        # Respect both the joint step cap and its nominal rate for short steps.
        return step_toward_q(q, goal, limit * min(1.0, self.dt / _PERIOD))

    def _in_window(self, y: float, vy: float) -> bool:
        # Reserve travel, descent and closing time at the far end.
        return (
            self.params.grasp_zone_lo_y <= y <= self.params.grasp_zone_hi_y
            and y + max(0, vy) * 1.6 <= 0.38
        )

    def _pick_candidate(self, now: float) -> TrackedParcel | None:
        """Only observed, settled parcels can start a new intercept."""
        p = self.params
        eligible = []
        for t in self.perc.tracks:
            if t.status not in ("target", "unknown") and not (
                t.status == "unread" and (t.has_top_label or t.shape_hint == "tube")
            ):
                continue
            lo = p.grasp_zone_lo_y + (0 if t.status == "target" else 0.04)
            if not (t.settled(now) and lo <= t.y and self._in_window(t.y, t.vy)):
                continue
            if t.separation_attempts >= 2 and not self._clear_to_grasp(t, now):
                continue
            neighbors = [
                other.y - t.y
                for other in self.perc.tracks
                if other is not t and abs(other.y - t.y) <= 0.085
            ]
            if neighbors and min(neighbors) < 0 < max(neighbors):
                # Free an outside member of a cluster first.
                continue
            partner = self._partner(t)
            if partner is not None and self._separation_plan(t, partner, now) is None:
                continue
            eligible.append(t)
        return max(
            eligible,
            key=lambda t: (
                t.status == "target",
                self.target_num in t.digit_votes,
                self._clear_to_grasp(t, now),
                t.status != "unread",
                t.y <= 0.24,
                t.y,
            ),
            default=None,
        )

    def _clear_to_grasp(self, tr: TrackedParcel, now: float) -> bool:
        # The open fingers need clearance on both sides. Reacquire after
        # rolling parcels collide rather than descending on a merged centroid.
        if (
            not self.perc.belt_recent(now, _MAX_FRAME_AGE)
            or not tr.settled(
                now, fitted=self.sweep_intercept and self.phase == "DESCEND"
            )
            or any(abs(tr.y - y) < half + 0.085 for y, half in self.perc.obstacles)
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
        return min(
            (
                other
                for other in self.perc.tracks
                if "tube" in (tr.shape_hint, other.shape_hint)
                and not other.missed_frames
                and 0.042 <= abs(tr.y - other.y) <= 0.085
            ),
            key=lambda t: (t.shape_hint != "tube", abs(tr.y - t.y)),
            default=None,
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
            if tr.status != "unread":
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

    def _sweep_clear(self, tr, partner, mid, vy, side):
        """The far pad moves on one side of the seam only."""
        if any(abs(oy - mid) < half + 0.23 for oy, half in self.perc.obstacles):
            return False
        for other in self.perc.tracks:
            if other is tr or other is partner:
                continue
            start = side * (other.y - mid)
            end = start + side * (other.vy - vy) * _CONTACT_BUDGET_S
            if min(start, end) < 0.23 and max(start, end) > -0.075:
                return False
        return True

    def _separation_plan(self, tr, partner, now):
        """A neighbor blocks the fingers even when there is no safe push."""
        gap = partner.y - tr.y
        relative_vy = partner.vy - tr.vy
        if (
            not self.perc.belt_recent(now, _MAX_FRAME_AGE)
            or not tr.settled(now)
            or not partner.settled(now)
            or abs(relative_vy) >= 0.010
            or abs(gap + 0.65 * relative_vy) > 0.085
            or max(tr.separation_attempts, partner.separation_attempts) >= 2
            or tr.status in ("skip", "inspected_skip")
            or self._prefer_partner(tr, partner)
        ):
            return None
        mid = (tr.y + partner.y) / 2
        vy = (tr.vy + partner.vy) / 2
        p = self.params
        # Prefer moving the neighbor, but try the opposite free side if
        # the first stroke would run the hand or a parcel out of reach.
        for moving, stationary in ((partner, tr), (tr, partner)):
            side = 1 if moving.y > mid else -1
            if moving.shape_hint != "tube" or not self._sweep_clear(
                tr, partner, mid, vy, side
            ):
                continue
            distance = p.separate_distance
            if moving is tr and side * vy < 0:
                # Reserve up to one second of belt travel for rebound.
                distance += min(0.020, abs(vy))
            drift = _CONTACT_BUDGET_S * vy
            if not self._in_window(moving.y + drift + side * distance, vy):
                continue
            if not self._in_window(stationary.y + drift, vy):
                continue
            y = mid + side * p.finger_center_y + 0.12 * vy
            end = y + side * distance + drift
            if (
                max(abs(y), abs(y + side * distance), abs(y + 3.0 * vy), abs(end))
                <= 0.36
            ):
                return y, side, vy, distance
        return None

    def _remember_sweep(self, tr, progress):
        """Only compensate a confirmed target moved by a completed stroke."""
        if tr is None or tr.status != "target" or tr.shape_hint != "tube":
            return
        anchor = next(
            (t for t in self.perc.tracks if t.track_id == self.partner_id), None
        )
        if anchor is not None and self.sweep_direction * (tr.y - anchor.y) > 0:
            self.swept_pair = tr, anchor, self.sweep_direction * progress

    def _match_sweep(self, dets, img_t):
        """Correct one prediction only when both bodies account for the stroke."""
        moved, anchor, travel = self.swept_pair
        self.swept_pair = None
        if img_t - self.reacquire_t > _MAX_FRAME_AGE or self.perc.obstacles:
            return None
        # The far side of the anchor can still touch a third parcel. On the
        # swept side there must be just one body, including the old location.
        side = np.sign(travel)
        anchor_y = anchor.y + anchor.vy * (img_t - anchor.last_t)
        start = moved.y + moved.vy * (img_t - moved.last_t)
        expected = start + travel
        corridor = sorted(
            (side * (d.xy[1] - anchor_y), d.shape_hint)
            for d in dets
            if -0.032 <= side * (d.xy[1] - anchor_y) <= 0.23
        )
        if len(corridor) > 2:
            # A third detection can even satisfy the ordinary gate at
            # the vacated location. Do not give it the moved body's ID.
            self.perc.remove_track(moved.track_id)
        if len(corridor) != 2:
            return None
        (near, first), (far, second) = corridor
        if (
            first != anchor.shape_hint
            or second != moved.shape_hint
            or abs(near) > 0.020
            or far - near <= 0.085
            or abs(far - side * (expected - anchor_y)) > 0.025
        ):
            return None
        # Leave the tracker's ordinary 32 mm identity gate and one-to-one
        # assignment intact. Only actual detections rebuild motion history.
        moved.y += travel
        return moved

    def _separate(self, tr, q_arm, tcp, rotation, grip_w, now):
        """Part a stable pair with one open finger, then remeasure both parcels."""
        p = self.params
        grip_ready = (
            grip_w >= 0.070 and rotation[2, 2] < -0.99 and rotation[1, 1] < -0.99
        )
        if self.phase == "SEPARATE_ALIGN":
            partner = self._partner(tr) if tr is not None else None
            plan = (
                self._separation_plan(tr, partner, now)
                if partner is not None and partner.track_id == self.partner_id
                else None
            )
            if plan is None or self.phase_s > 3.0:
                self._transition("WAIT")
                return q_arm
            y, side, vy, distance = plan
            goal = np.array([BELT_X_CENTER, y, p.z_hover])
            if grip_ready and np.linalg.norm(tcp - goal) < 0.009:
                self.sweep_y, self.sweep_direction = y, side
                self.active_vy, self.sweep_start_t = vy, now
                self.sweep_distance = distance
                self.sweep_offset = 0.0
                tr.separation_attempts += 1
                partner.separation_attempts += 1
                self._transition("SEPARATE_LOWER")
        else:
            elapsed = now - self.sweep_start_t
            base_y = self.sweep_y + elapsed * self.active_vy
            y = base_y + self.sweep_direction * self.sweep_offset
            if self.phase == "SEPARATE_LOWER" and tcp[2] > 0.09:
                partner = self._partner(tr) if tr is not None else None
                if (
                    partner is None
                    or partner.track_id != self.partner_id
                    or not tr.settled(now)
                    or not partner.settled(now)
                    or not self._sweep_clear(
                        tr,
                        partner,
                        (tr.y + partner.y) / 2,
                        self.active_vy,
                        self.sweep_direction,
                    )
                    or abs(
                        (tr.y + partner.y) / 2
                        + self.sweep_direction * p.finger_center_y
                        - y
                    )
                    > 0.009
                ):
                    self._transition("SEPARATE_RETREAT")
            # Allow contact late in the descent without spending the sweep's
            # entire budget. The overall deadline still bounds blind motion.
            stage_limit = 3.0 if self.phase == "SEPARATE_LOWER" else 2.6
            if self.phase != "SEPARATE_RETREAT" and (
                not grip_ready
                or self.phase_s > stage_limit
                or elapsed > _CONTACT_BUDGET_S
                or abs(y) > 0.37
            ):
                self._transition("SEPARATE_RETREAT")
            if self.phase == "SEPARATE_RETREAT":
                goal = np.array([BELT_X_CENTER, tcp[1], p.z_hover])
                if tcp[2] >= p.z_hover - 0.015:
                    # Never infer a successful push. Demand a new position and
                    # velocity history even for the previously identified tube.
                    self.search_y = tr.y if tr is not None else float(tcp[1])
                    seam = base_y - self.sweep_direction * p.finger_center_y
                    if tr is not None and self.sweep_direction * (tr.y - seam) > 0:
                        self.search_y += self.sweep_direction * self.sweep_offset
                    for t in self.perc.tracks:
                        if t.track_id in (self.active_track_id, self.partner_id):
                            t.history.clear()
                    self._transition("WAIT")
            else:
                goal = np.array([BELT_X_CENTER, y, p.separate_z])
                # Loaded pads may ride up a tube by 12-15 mm. Require a
                # centered hand at contact height, not free-space IK precision.
                if (
                    abs(tcp[0] - BELT_X_CENTER) < 0.012
                    and p.separate_z - 0.007 <= tcp[2] <= p.separate_z + 0.018
                    and abs(tcp[1] - y) < 0.016
                ):
                    if self.phase == "SEPARATE_LOWER":
                        if abs(tcp[1] - y) < 0.010:
                            self._transition("SEPARATE_SWEEP")
                    else:
                        progress = self.sweep_direction * (tcp[1] - base_y)
                        # Rate-limit in the belt frame and keep the command
                        # within 12 mm of measured travel under load.
                        self.sweep_offset = max(
                            self.sweep_offset,
                            min(
                                self.sweep_distance,
                                self.sweep_offset + p.sweep_speed_m_s * self.dt,
                                progress + 0.012,
                            ),
                        )
                        goal[1] = base_y + self.sweep_direction * self.sweep_offset
                        if (
                            self.sweep_offset >= self.sweep_distance
                            and progress >= self.sweep_distance - 0.007
                        ):
                            self._remember_sweep(tr, progress)
                            self._transition("SEPARATE_RETREAT")
        return self._step(q_arm, solve_ik(q_arm, goal), p.max_dq_grasp)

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
        # Current alignment says nothing about a queued wrist image. Wait
        # for a distinct exposure taken after the measured pose arrived.
        if not aligned:
            self.hover_ready_t = None
            self.view_frames = 0
        elif self.hover_ready_t is None:
            self.hover_ready_t = self.last_state_t
        strong_target = False
        if (
            aligned
            and fresh
            and self.last_image_t >= self.hover_ready_t
            and (partner is not None or self._clear_to_grasp(tr, self.last_state_t))
        ):
            self.view_frames += 1
            if partner is None:
                self.last_reading = self.perc.read_wrist_top_digit(
                    wrist_rgb, aligned=True
                )
                self._record_wrist(tr, self.last_reading)
                digit, score, margin = self.last_reading
                strong_target = (
                    digit is not None
                    and digit == self.target_num
                    and score >= 0.80
                    and margin >= 0.18
                    and len(tr.digit_votes) == 1
                )
        viewed = (
            self.view_frames >= 2
            and self.last_image_t - self.hover_ready_t >= 0.20 - 1e-8
        )
        if tr.status == "skip" or (
            partner is not None and self._prefer_partner(tr, partner)
        ):
            self._transition("WAIT")
        elif partner is not None:
            if self._separation_plan(tr, partner, self.last_state_t) is None:
                self._transition("WAIT")
            elif tr.status == "target" or viewed:
                self.partner_id = partner.track_id
                self._transition("SEPARATE_ALIGN")
            elif self.phase_s >= 2.8:
                self._transition("WAIT")
        elif tr.status == "target" or strong_target:
            # A clear single exposure can save the intercept. It cannot
            # authorize delivery without a second vote or held inspection.
            self.active_is_known_target = tr.status == "target"
            self.active_needs_inspect = not self.active_is_known_target
            self._transition("APPROACH")
        elif viewed or self.phase_s >= 2.8:
            if self.remaining_views and y < 0.24:
                self.view_side = self.remaining_views.pop(0)
                self._transition("HOVER_CHECK")
            elif tr.status == "unread":
                # One wrist retry for an unread return, even when the main
                # camera cannot see a tube's curved sticker. No blind lift.
                tr.status = "inspected_skip"
                self._transition("WAIT")
            else:
                self.active_needs_inspect = True
                self._transition("APPROACH")
        return self._step(q_arm, goal, self.params.max_dq_fast)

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
            # if the only verdict is a weak match repeated at one pose.
            votes = {
                d: 2.0 * self.pose_verdicts.count(d)
                for d in self.pose_verdicts
                if d in self.strong_held_digits or self.pose_verdicts.count(d) >= 2
            }
            if self.inspect_pose is Q_INSPECT_HIGH and (
                not votes or len(set(self.pose_verdicts)) != 1
            ):
                next_pose = _TUBE_SIDES[0]
            elif self.inspect_pose is _TUBE_SIDES[0]:
                next_pose = _TUBE_SIDES[1]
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
        if new_phase == "WAIT":
            self.wait_goal = None
            self.sweep_intercept = False
            self.active_track_id = self.partner_id = None
            if self.phase != "SEPARATE_RETREAT":
                self.search_y = None
        if new_phase == "WAIT" and self.phase in ("SEPARATE_RETREAT", "RETURN_RETREAT"):
            # Even a recent image can show the fingers in the belt corridor.
            self.reacquire_t = self.last_state_t
        self.phase = new_phase
        self.phase_ticks = 0
        self.phase_start_t = self.last_state_t or 0.0
        if new_phase == "HOVER_CHECK":
            self.hover_ready_t = None
            self.view_frames = 0
        if new_phase == "BASKET_LOWER":
            self.drop_ready_t = None

    def _watch_belt(self, now):
        """Keep the wrist near a closing pair or a recently swept parcel."""
        if self.search_y is not None and now - self.reacquire_t <= 2.0:
            # A search position only. A displaced parcel may have a new ID.
            # Never copy a verdict to it or descend from this prediction.
            return self.search_y + self.active_vy * (now - self.reacquire_t)
        tubes = [
            t
            for t in self.perc.tracks
            if t.shape_hint == "tube"
            and not t.missed_frames
            and t.age(now) <= _MAX_FRAME_AGE
        ]
        if len(tubes) == 2:
            a, b = sorted(tubes, key=lambda t: t.y)
            if 0.042 <= b.y - a.y <= 0.18 and (
                a.vy - b.vy > 0.010 or not a.settled(now) or not b.settled(now)
            ):
                return (a.y + b.y) / 2
        return None

    def _tube_at_drop_pose(self, tcp, rotation):
        return (
            np.linalg.norm(tcp[:2] - BASKET_XY) <= 0.005
            and abs(tcp[2] - (self.params.z_basket_drop - _TUBE_DROP_INSET)) <= 0.007
            and rotation[:, 1] @ _DIAG_Y >= 0.998
            and rotation[2, 2] <= -0.998
        )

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

            stamp = obs.get("image_sim_time_s")
            state_stamp = obs.get("state_sim_time_s")
            if state_stamp is None:
                state_stamp = obs.get("sim_time_s")
            now = float(state_stamp if state_stamp is not None else stamp or 0.0)
            if not np.isfinite(now):
                raise ValueError("Invalid simulation time")
            if self.last_state_t is None:
                self.phase_start_t = now
            elif now <= self.last_state_t:
                # A retry must not advance a phase or integrate the belt twice.
                return dict(
                    ids,
                    actions=[self.last_action.copy()],
                    model_inference_s=time.perf_counter() - t0,
                )
            else:
                self.dt = now - self.last_state_t
            self.call_count += 1
            # Trace this callback's OCR, never a cached read from an old pose.
            self.last_reading = (None, 0.0, 0.0)
            img_t = now if stamp is None else float(stamp)
            fresh = (
                img_t >= self.reacquire_t
                and 0 <= now - img_t <= _MAX_FRAME_AGE
                and (self.last_image_t is None or img_t > self.last_image_t)
            )
            if fresh:
                self.last_image_t = img_t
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
            reacquired = None
            if visible and fresh:
                dets = self.perc.detect_belt(main_rgb)
                occ_y = float(tcp[1]) if tcp[2] < 0.09 and tcp[0] > 0.50 else None
                if (
                    self.phase == "RETURN_PLACE"
                    and grip_w >= self.params.grasp_width_min_m
                ):
                    # The held front face crosses the top of the grazing ROI
                    # before the hand occludes the belt. Mask only its shallow
                    # projection. Full-height arrivals and old tracks still block.
                    h, w = main_rgb.shape[:2]
                    _, bottom, _ = project_base_to_uv(tcp + [0.10, 0, -0.04], w, h)
                    dets = [
                        d
                        for d in dets
                        if abs(d.xy[1] - tcp[1]) > 0.065 or d.bbox[3] > bottom + 3
                    ]
                if self.swept_pair is not None and self.phase == "WAIT":
                    reacquired = self._match_sweep(dets, img_t)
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
                cand = self._pick_candidate(now)
                if (
                    reacquired is not None
                    and reacquired.status == "target"
                    and reacquired.age(now) <= _MAX_FRAME_AGE
                    and self._in_window(reacquired.y, reacquired.vy)
                ):
                    # Stage the open hand at hover during remeasurement.
                    # DESCEND still needs a complete fresh motion history.
                    cand = reacquired
                    self.sweep_intercept = True
                watch_y = self._watch_belt(now)
                if watch_y is not None and abs(watch_y) <= 0.36:
                    z = _SWEEP_HOVER_Z if self.sweep_intercept else 0.21
                    goal = solve_ik(q_arm, [BELT_X_CENTER, watch_y, z])
                    q_cmd = self._step(q_arm, goal, p.max_dq_fast)
                elif cand is None:
                    # Solve the stationary standby pose once per visit.
                    if self.wait_goal is None:
                        self.wait_goal = solve_ik(q_arm, [0.48, 0.0, 0.30])
                    q_cmd = self._step(q_arm, self.wait_goal, p.max_dq_fast)
                if cand is not None:
                    self.active_track_id = cand.track_id
                    self.active_shape = cand.shape_hint
                    self.active_is_known_target = cand.status == "target"
                    self.active_needs_inspect = not self.active_is_known_target
                    self.active_vy = cand.vy
                    self.grasp_xy = np.array([cand.x, cand.y], dtype=np.float64)
                    self.view_side = self.view_frames = 0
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
                    tr is not None
                    and self.active_needs_inspect
                    and self.phase_ticks == 1
                    and fresh
                    and self.view_side == 0
                    and self.target_num in tr.digit_votes
                    and np.linalg.norm(tcp - [BELT_X_CENTER, tr.y + tr.vy * 0.12, 0.21])
                    < 0.022
                    and rotation[2, 2] < -0.995
                    and self._clear_to_grasp(tr, now)
                ):
                    # The first approach exposure may still be at the wrist
                    # reading pose. Never count a persisted last_reading.
                    self._record_wrist(
                        tr, self.perc.read_wrist_top_digit(wrist_rgb, aligned=True)
                    )
                    self.active_is_known_target = tr.status == "target"
                    self.active_needs_inspect = not self.active_is_known_target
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
                    # Stay above the 90 mm visibility cutoff during the
                    # short post-sweep window instead of climbing to read.
                    hover_z = _SWEEP_HOVER_Z if self.sweep_intercept else p.z_hover
                    q_probe = solve_ik(
                        q_arm,
                        np.array([BELT_X_CENTER, np.clip(tr.y, -0.38, 0.38), hover_z]),
                    )
                    t_move = estimate_travel_time(
                        q_arm,
                        q_probe,
                        p.max_dq_fast * 0.5,
                        max(_PERIOD, min(self.dt, 0.15)),
                    )
                    y_aim = float(
                        np.clip(
                            tr.y + tr.vy * (t_move + 0.12),
                            -0.38,
                            0.38,
                        )
                    )
                    self.grasp_xy = np.array([BELT_X_CENTER, y_aim], dtype=np.float64)
                    limit = p.max_dq_fast
                    xy_err = float(np.linalg.norm(tcp[:2] - self.grasp_xy))
                    z_err = abs(float(tcp[2]) - hover_z)
                    if (
                        xy_err < 0.020
                        and z_err < 0.025
                        and abs(tr.y + tr.vy * 0.65) <= 0.38
                        and rotation[2, 2] < -0.99
                        and rotation[1, 1] < -0.99
                        and self._clear_to_grasp(tr, now)
                    ):
                        self._transition("DESCEND")
                        if self.sweep_intercept:
                            # Start down on this callback, leaving the belt
                            # visible for one more measurement above 90 mm.
                            hover_z = 0.095
                            limit = p.max_dq_grasp
                    elif self.phase_s >= 3.5:
                        self._transition("WAIT")
                    q_goal = solve_ik(q_arm, [BELT_X_CENTER, y_aim, hover_z])
                    q_cmd = self._step(q_arm, q_goal, limit)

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
                    t_desc = estimate_travel_time(
                        q_arm,
                        q_probe,
                        p.max_dq_grasp * 0.5,
                        max(_PERIOD, min(self.dt, 0.15)),
                    )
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
                    q_cmd = self._step(q_arm, q_goal, p.max_dq_grasp)
                    grip_cmd = 0.08
                    err = float(
                        np.linalg.norm(
                            tcp - np.array([BELT_X_CENTER, y_aim, p.z_grasp])
                        )
                    )
                    if err < 0.016 and abs(tcp[1] - y_aim) < 0.012:
                        self._transition("CLOSE")
                        if self.sweep_intercept:
                            # Rebound can consume the finger clearance in a
                            # single callback. The measured pose is ready now.
                            grip_cmd = 0.0
                    elif self.phase_s >= 5.0:
                        self._transition("WAIT")

            elif self.phase == "CLOSE":
                if self.phase_s <= 0.30 and grip_w > 0.070:
                    self.grasp_xy[1] = float(
                        np.clip(
                            self.grasp_xy[1] + self.active_vy * self.dt, -0.38, 0.38
                        )
                    )
                q_goal = solve_ik(
                    q_arm, np.array([self.grasp_xy[0], self.grasp_xy[1], p.z_grasp])
                )
                q_cmd = self._step(q_arm, q_goal, p.max_dq_grasp)
                grip_cmd = 0.0
                if self.phase_s + 1e-8 >= p.close_ticks * _PERIOD and grip_w < 0.070:
                    self._transition("LIFT")
                elif self.phase_s > 2.0 and grip_w >= 0.070:
                    self.perc.remove_track(self.active_track_id)
                    self._transition("WAIT")

            elif self.phase == "LIFT":
                grip_cmd = 0.0
                q_goal = solve_ik(
                    q_arm, np.array([self.grasp_xy[0], self.grasp_xy[1], p.z_lift])
                )
                q_cmd = self._step(q_arm, q_goal, p.max_dq_carry)
                if tcp[2] >= p.z_lift - 0.025:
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
                        self.strong_held_digits.clear()
                        self._transition("INSPECT_MOVE")

            elif self.phase == "INSPECT_MOVE":
                grip_cmd = 0.0
                q_cmd = self._step(q_arm, self.inspect_pose, p.max_dq_carry)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif np.max(np.abs(q_arm - self.inspect_pose)) < 0.06:
                    self.inspect_votes.clear()
                    self.view_frames = 0
                    self.inspect_ready_t = now
                    self._transition("INSPECT_READ")
                elif self.phase_s >= 4.5:
                    self.inspect_votes.clear()
                    self._finish_view(now)

            elif self.phase == "INSPECT_READ":
                grip_cmd = 0.0
                q_cmd = self._step(q_arm, self.inspect_pose, 0.03)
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
                    d, score, margin = self.last_reading
                    if d is not None and score >= 0.70 and margin >= 0.12:
                        self.strong_held_digits.add(d)
                digit = self._verdict(self.inspect_votes)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif (
                    self.phase_s + 1e-8 >= p.inspect_ticks * _PERIOD
                    or (digit is not None and self.phase_s >= 0.25)
                    or (
                        not self.inspect_votes
                        and self.view_frames >= 2
                        and self.phase_s >= 0.35
                    )
                ):
                    self._finish_view(now)

            elif self.phase == "INSPECT_CENTER":
                grip_cmd = 0.0
                q_cmd = self._step(q_arm, Q_INSPECT_HIGH, p.max_dq_carry)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif np.max(np.abs(q_arm - Q_INSPECT_HIGH)) < 0.06:
                    self._route_inspected(now)

            elif self.phase == "RETURN_RAISE":
                grip_cmd = 0.0
                goal = np.array([BELT_X_CENTER, tcp[1], p.z_hover + 0.04])
                q_cmd = self._step(q_arm, solve_ik(q_arm, goal), p.max_dq_carry)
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
                        q_cmd = self._step(q_arm, solve_ik(q_arm, goal), p.max_dq_carry)
                        if (
                            np.linalg.norm(tcp - goal) < 0.025
                            and rotation[2, 2] < -0.99
                            and self.perc.belt_recent(now, _MAX_FRAME_AGE)
                        ):
                            self._transition("RETURN_PLACE")

            elif self.phase == "RETURN_PLACE":
                grip_cmd = 0.0
                q_goal = solve_ik(
                    q_arm, np.array([BELT_X_CENTER, self.return_y, p.z_return_place])
                )
                q_cmd = self._step(q_arm, q_goal, p.max_dq_grasp)
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif (
                    not self._return_clear(self.return_y, 1.5)
                    or self.phase_s >= 3.2
                    or (visible and not self.perc.belt_recent(now, _MAX_FRAME_AGE))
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
                if grip_w >= 0.075 and self.phase_s + 1e-8 >= p.open_ticks * _PERIOD:
                    self.perc.register_returned_parcel(
                        float(tcp[1]),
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
                q_cmd = self._step(q_arm, q_goal, p.max_dq_fast)
                if tcp[2] >= p.z_hover + 0.05:
                    self._transition("WAIT")

            elif self.phase in ("BASKET_HOVER", "BASKET_LOWER"):
                lowering = self.phase == "BASKET_LOWER"
                tube = self.active_shape == "tube"
                # A long joint-space move bows out sideways at rim height.
                # Follow a short vertical segment and seat tubes 10 mm deeper.
                drop_z = p.z_basket_drop - (_TUBE_DROP_INSET if tube else 0.0)
                z = drop_z if lowering else p.z_basket_hover
                if lowering and tube:
                    z = max(z, tcp[2] - 0.040)
                goal = np.r_[BASKET_XY, z]
                q_goal = solve_ik(q_arm, goal, target_y=_DIAG_Y)
                speed = p.max_dq_grasp if lowering else p.max_dq_carry
                q_cmd = self._step(q_arm, q_goal, speed)
                grip_cmd = 0.0
                # A deadline cannot establish that the basket is below us.
                aligned = rotation[:, 1] @ _DIAG_Y > 0.98 and rotation[2, 2] < -0.98
                if grip_w < p.grasp_width_min_m:
                    self._transition("WAIT")
                elif lowering and tube:
                    if not self._tube_at_drop_pose(tcp, rotation):
                        self.drop_ready_t = None
                    elif self.drop_ready_t is None:
                        self.drop_ready_t = now
                    if (
                        self.drop_ready_t is not None
                        and now - self.drop_ready_t >= 0.15 - 1e-8
                    ):
                        self._transition("BASKET_RELEASE")
                    # Allow for the shorter vertical steps at slower callback
                    # rates. A stalled descent still has to retry from above.
                    elif self.phase_s >= 6.0:
                        self._transition("BASKET_HOVER")
                elif aligned and np.linalg.norm(tcp - goal) < (
                    0.018 if lowering else 0.022
                ):
                    self._transition("BASKET_RELEASE" if lowering else "BASKET_LOWER")
                elif lowering and self.phase_s >= 4.2:
                    self._transition("BASKET_HOVER")

            elif self.phase == "BASKET_RELEASE":
                grip_cmd = 0.08
                q_cmd = q_arm.copy()
                # The first open command is one callback after the decision.
                # Recheck while still holding, never re-close during opening.
                if (
                    self.active_shape == "tube"
                    and self.phase_ticks == 1
                    and not self._tube_at_drop_pose(tcp, rotation)
                ):
                    grip_cmd = 0.0
                    self._transition("BASKET_LOWER")
                elif grip_w >= 0.075 and self.phase_s + 1e-8 >= p.open_ticks * _PERIOD:
                    self._transition("BASKET_RETREAT")

            elif self.phase == "BASKET_RETREAT":
                grip_cmd = 0.08
                z = p.z_basket_hover + 0.04
                if self.active_shape == "tube" and tcp[2] < p.z_hover:
                    z = min(z, tcp[2] + 0.040)
                q_goal = solve_ik(
                    q_arm,
                    np.r_[BASKET_XY, z],
                    (0.0, 0.0, -1.0),
                    _DIAG_Y,
                )
                q_cmd = self._step(q_arm, q_goal, p.max_dq_fast)
                if tcp[2] >= p.z_basket_hover:
                    self._transition("DONE")

            else:  # DONE
                grip_cmd = 0.08
                q_cmd = self._step(q_arm, Q_INIT, p.max_dq_fast)

            self.last_trace = {
                "call": self.call_count,
                "t": round(now, 3),
                "version": "v5",
                "dt_s": round(self.dt, 4),
                "phase_s": round(self.phase_s, 4),
                "image_age_s": round(now - img_t, 4) if np.isfinite(img_t) else None,
                "fresh": fresh,
                "sweep_offset_m": round(self.sweep_offset, 4),
                "sweep_goal_m": round(self.sweep_distance, 4),
                "partner_id": self.partner_id,
                "sweep_intercept": self.sweep_intercept,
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
            self.last_action = action.copy()
            return dict(
                ids,
                actions=[action],
                model_inference_s=time.perf_counter() - t0,
            )
