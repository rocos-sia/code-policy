"""One-dimensional limiter in the commanded stroke frame. SI units, 20 Hz."""

import math


class RecontactGuard:
    """Re-arm from local observations, irrespective of accumulated stroke."""

    detach = 0.25
    touch = 0.32
    warn = 8.7
    step = 0.0017
    settle = 3
    ramp_ticks = 4
    dt = 0.05

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.reset()

    def reset(self, last_contact=None):
        """A new route (including each residual proposal) has no contact credit."""
        self.recontact_armed = True
        self.stable = self.ramp = 0
        self.last_f = 0.0
        self.last_x = None
        self.face = last_contact

    def project(self, force, tcp_x, request, *, retreat=False):
        f, x, a = float(force), float(tcp_x), float(request)
        if not all(map(math.isfinite, (f, x, a))) or f < 0:
            raise ValueError("invalid contact observation")
        rate = (f - self.last_f) / self.dt
        dx = 0.0 if self.last_x is None else x - self.last_x
        self.last_f, self.last_x = f, x
        forecast = f + 0.035 * max(rate, 0.0)
        if retreat or f < self.detach or forecast >= self.warn:
            self.recontact_armed = True
            self.stable = self.ramp = 0
        elif self.touch <= f < self.warn and abs(rate) <= 32 and dx >= -0.0003:
            self.stable += 1
            if self.stable >= self.settle and self.ramp < self.ramp_ticks:
                self.recontact_armed = False
                self.ramp = min(self.ramp_ticks, self.stable - self.settle)
        else:
            self.stable = 0
            if self.ramp < self.ramp_ticks:
                self.recontact_armed = True
                self.ramp = 0
        blend = self.ramp / self.ramp_ticks
        # Reduce the energy of a rising front before the next force sample.
        soft = self.step / (1 + 0.006 * max(0.0, rate))
        cap = (1 - blend) * soft + blend * max(soft, a)
        if self.face is not None and x > self.face - 0.0032 and blend < 1:
            cap = min(cap, 0.0005 + blend * 0.0031)
        if self.recontact_armed and f >= 2.5:
            cap = min(cap, 0.00050)
        cap *= min(1.0, max(0.0, (self.warn - forecast) / 2.0))
        out = min(a, cap) if self.enabled else a
        return out, [
            int(self.enabled),
            int(self.recontact_armed),
            f,
            rate,
            a,
            out,
            cap,
            blend,
        ]
