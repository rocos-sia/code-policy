"""Deterministic discrete-event equivalent of concurrent planning and control."""

import json
from . import ROOT, METHODS

PROGRAM = json.loads((ROOT / "skill_library/v10/program.json").read_text())


def plan(skill, target):
    return dict(skill=skill, target=target, **PROGRAM[skill])


class Mailbox:
    """Replace a superseded plan immediately. Only expose its successor at completion."""

    def __init__(self, method, latency):
        self.online = method != METHODS[3]
        self.latency = latency if self.online else 0
        self.events = []

    def submit(self, tick, skill, target):
        if self.online:
            self.result = plan(skill, target)
            self.events.append([tick, tick + self.latency, skill, target])
        else:
            self.result = dict(PROGRAM[skill], skill=skill, target=target)
        self.ready = tick + self.latency

    def poll(self, tick):
        return self.result if tick >= self.ready else None
