"""Fixed 200 Hz physics and 20 Hz control on virtual or monotonic wall time."""

from __future__ import annotations

from collections.abc import Callable
import math
import time

from .protocol import TimingMode


_NS = 1_000_000_000
_PHYSICS_HZ = 200
_CONTROL_HZ = 20


class SimulationClock:
    """Start after model initialization, just before acquiring the first frame.

    With a real clock, call advance_wall(0, step) after blocking inference.
    A positive delay adds to the time already spent computing.
    """

    def __init__(self, mode: TimingMode, *, virtual: bool = True):
        self.mode = TimingMode(mode)
        self.virtual = virtual
        self._tick_ns = round(_NS / _PHYSICS_HZ / (self.mode.realtime_factor or 1.0))
        self._ticks = self._captured_ticks = 0
        self._deadline_ns = 0
        self._fraction_ns = 0.0
        self._start_ns = 0 if virtual else time.monotonic_ns()

    def _now_ns(self) -> int:
        return self._deadline_ns if self.virtual else time.monotonic_ns() - self._start_ns

    @property
    def wall_time_s(self) -> float:
        return self._now_ns() / _NS

    @property
    def sim_time_s(self) -> float:
        return self._ticks / _PHYSICS_HZ

    @property
    def captured_sim_time_s(self) -> float:
        return self._captured_ticks / _PHYSICS_HZ

    @property
    def frame_age_s(self) -> float:
        return (self._ticks - self._captured_ticks) / _PHYSICS_HZ

    @property
    def clock_lag_s(self) -> float:
        """Online simulation seconds owed, including unfinished physics ticks."""
        if self.mode is TimingMode.OFFLINE:
            return 0.0
        return max(0, self._now_ns() - self._ticks * self._tick_ns) / (self._tick_ns * _PHYSICS_HZ)

    def capture(self) -> None:
        self._captured_ticks = self._ticks

    def _wait_until(self, deadline_ns: int) -> None:
        if not self.virtual:
            remaining = deadline_ns - self._now_ns()
            if remaining > 0:
                time.sleep(remaining / _NS)
        self._deadline_ns = deadline_ns

    def _tick(self, deadline_ns: int, step: Callable[[], None] | None) -> None:
        self._wait_until(deadline_ns)
        self._ticks += 1
        if step is not None:
            step()

    def advance_wall(self, seconds: float, step: Callable[[], None] | None = None) -> None:
        """Account for inference latency, holding the world fixed offline."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("wall delay must be finite and nonnegative")
        delay_ns = seconds * _NS + self._fraction_ns
        whole_ns = round(delay_ns)
        self._fraction_ns = delay_ns - whole_ns
        target_ns = self._now_ns() + whole_ns
        if self.mode is not TimingMode.OFFLINE:
            # Use cumulative time so sub-tick delays survive calls and captures.
            while self._ticks < target_ns // self._tick_ns:
                self._tick((self._ticks + 1) * self._tick_ns, step)
        self._wait_until(target_ns)

    def advance_control(self, step: Callable[[], None] | None = None) -> None:
        """Run one control period. Absolute deadlines include callback costs."""
        for _ in range(_PHYSICS_HZ // _CONTROL_HZ):
            self._tick(self._deadline_ns + self._tick_ns, step)
