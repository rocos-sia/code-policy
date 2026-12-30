"""Route only on the public prompt. Keep episode state local to each stream."""

from collections import OrderedDict
import re
import threading
import time

from ..v12_ruabench_live.controller import CTr01Policy
from .kinematics import fk
from .motion import panda_state, response
from .skills.bank_ball import BankBallPolicy
from .skills.hang_mug import HangMugPolicy
from .skills.match_rod import MatchRodPolicy
from .skills.probe_buttons import ProbeButtonsPolicy
from .skills.stop_leak import StopLeakPolicy
from .skills.track_pack import TrackPackPolicy


SKILLS = {
    "C-TR-01": CTr01Policy,
    "W-U12": ProbeButtonsPolicy,
    "D-LEAK-02": StopLeakPolicy,
    "W-U17": MatchRodPolicy,
    "W-U07": HangMugPolicy,
    "TRACK-PACK-01": TrackPackPolicy,
    "BALL-REFLECT-01": BankBallPolicy,
}


def route_prompt(prompt: str) -> str:
    """Handle the Pilot paraphrases, including tap/faucet and bar/rod."""
    prompt = prompt.strip()
    if prompt.upper() in SKILLS:
        return prompt.upper()
    words = set(re.findall("[a-z]+", prompt.casefold()))
    if words & {"mug", "cup"} and words & {"peg", "rack"}:
        return "W-U07"
    if {"train", "carton"} <= words:
        return "TRACK-PACK-01"
    if {"rebound", "board"} <= words:
        return "BALL-REFLECT-01"
    if words & {"faucet", "tap"} and words & {"water", "packages", "leak"}:
        return "D-LEAK-02"
    if words & {"button", "buttons", "diverter"} and {"ball", "bin"} <= words:
        return "W-U12"
    if words & {"rod", "rods", "bar", "bars"} and words & {
        "channel",
        "slots",
        "groove",
    }:
        return "W-U17"
    if words & {"parcel", "package"} and (
        {"basket", "pick"} & words or re.search(r"\d", prompt)
    ):
        return "C-TR-01"
    return "UNKNOWN"


class SkillRouter:
    """HTTP backend returning one absolute seven-joint + width action per tick."""

    def __init__(self):
        self._lock = threading.RLock()
        self._streams = OrderedDict()
        self.last_trace = {}

    def reset(self):
        with self._lock:
            self._streams.clear()
            self.last_trace = {}

    def __call__(self, obs: dict) -> dict:
        with self._lock:
            started = time.perf_counter()
            stream = (obs.get("stream"), obs["env_id"])
            episode = (obs["episode_id"], obs["prompt"])
            entry = self._streams.get(stream)
            if obs.get("first") or entry is None or entry[0] != episode:
                task = route_prompt(obs["prompt"])
                factory = SKILLS.get(task)
                entry = (episode, task, factory() if factory else None)
                self._streams[stream] = entry
            self._streams.move_to_end(stream)
            # Clients create a new stream UUID on every launch.
            if len(self._streams) > 32:
                self._streams.popitem(last=False)
            _, task, policy = entry
            if policy is None:
                state = panda_state(obs)
                result = response(obs, state[:7], state[7], started)
                trace = dict(phase="HOLD", tcp=fk(state[:7])[0].tolist())
            else:
                result = policy(obs)
                trace = policy.last_trace
            self.last_trace = dict(
                trace,
                skill=task,
                env_id=obs["env_id"],
                episode_id=obs["episode_id"],
                request_id=obs["request_id"],
                stream=obs.get("stream"),
                t=obs.get("state_sim_time_s"),
            )
            return result
