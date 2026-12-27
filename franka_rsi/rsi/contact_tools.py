"""Contact tasks for the hidden-fault suite. Only training can use a teacher."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math

import numpy as np

from franka_rsi.sim.peg_in_hole_env import (
    FORCE_LIMIT,
    LENGTH,
    MAX_STEPS,
    OBS_KEYS,
    PegHoleSpec,
)

from . import peg_in_hole_tools as peg

# Radial error and radial clearance (mm), Coulomb friction, maximum tilt (rad).
# Only the fixture generator sees these ranges. Policies never receive a task ID.
_PROFILES = {
    "T3": ((2.6, 3.7), (1.3, 1.8), (0.25, 0.50), 0.005),
    "T4": ((3.5, 4.5), (0.52, 0.72), (1.20, 1.60), 0.005),
    "T5": ((5.3, 6.3), (0.80, 1.10), (0.90, 1.20), 0.017),
    "T6": ((2.8, 3.8), (1.1, 1.6), (0.36, 0.65), 0.006),
    "T7_contact": ((4.1, 5.0), (0.65, 0.80), (0.92, 1.20), 0.007),
}
_ROUNDS = 2
_BRANCH_HORIZON = 6
_BRANCH_ANGLES = (-math.pi / 2, -math.pi / 4, 0, math.pi / 4, math.pi / 2)


def _layouts(name, seed, n, split):
    radius, clearance, friction, tilt = _PROFILES[name]
    rng = np.random.default_rng([seed, tuple(_PROFILES).index(name), split])
    layouts = []
    for i in range(n):
        angle = math.tau * (i + 0.5 * split + rng.uniform(-0.25, 0.25)) / n
        r = rng.uniform(*radius) * 0.001
        layouts.append(PegHoleSpec(
            f"{name}-{seed}-{split}-{i}",
            (rng.uniform(0.422, 0.506), rng.uniform(-0.084, 0.084)),
            (r * math.cos(angle), r * math.sin(angle)),
            rng.uniform(*clearance) * 0.001, rng.uniform(*friction), rng.uniform(-tilt, tilt), 0.015,
        ))
    return tuple(layouts)


@dataclass(frozen=True)
class ContactSkill:
    keys: tuple[str, ...]
    kind: str = "geometric"
    policy: object = peg.geometric_action
    params: dict[str, float] = field(default_factory=dict)
    demos: tuple = ()
    branched: bool = False

    @property
    def blind(self):
        return self.keys == peg.BLIND_KEYS


@dataclass(frozen=True)
class _BlindApproach:
    descent: float

    def __call__(self, obs):
        action = peg.geometric_action(obs)
        action[2] = max(action[2], -self.descent)
        return action


def _pressure_angle(obs):
    # Shift the measured wrench from the tool root to the tip plane.
    return math.atan2(LENGTH * obs["fy"] - obs["tx"], obs["ty"] + LENGTH * obs["fx"])


def _features(obs):
    return np.array([1.0, obs["rz"] * 1000, obs["fz"] / 100])


class _RimResidual(peg.ResidualPolicy):
    """Polar residual over the nominal axis, followed by compliant insertion.

    A single pressure centre does not determine the sign of the angular error.
    Sweep both sides of the measured bearing, using the learned offset radius
    and angular extent. Re-estimate the radius from subsequent rim contacts.
    """

    def __init__(self, model, *, blind=False):
        if blind:
            raise ValueError("Rim residual needs wrench observations")
        super().__init__(model)
        self.angle = self.axis = None
        self.age = 0

    def __call__(self, obs):
        xy = np.array([obs["rx"], obs["ry"]])
        z, fz = obs["rz"], obs["fz"]
        if self.angle is None:
            if fz < 1.5:
                action = peg.geometric_action(obs)
                if z < 0.0006:
                    action[2] = -0.00011
                return action
            radius, extent, lift = self.model.predict(_features(obs))
            self.radius = float(np.clip(radius, 1, 9)) * 0.001
            self.angle = _pressure_angle(obs) - abs(extent) - 0.55
            self.lift = float(np.clip(lift, 0.15, 0.50)) * 0.001

        if z < -0.00010 and self.axis is None:
            self.axis = xy
        if self.axis is not None:
            if fz > 1:
                # Integrate bounded lateral corrections into the captured axis.
                # Re-anchoring to the instantaneous tip can ratchet it out of the bore.
                force = np.array([obs["fx"], obs["fy"]])
                self.axis = self.axis + 0.00035 * force / max(8.0, np.linalg.norm(force))
            speed = 0.00028 if z > -0.0012 else 0.001
            dz = 0.00005 if fz > 2 else max(-speed, peg._descent(z))
            return np.array([*(self.axis - xy), dz])

        if self.age < 19:
            dz = self.lift - z
        else:
            if fz > 1.5:
                radius = float(np.clip(self.model.predict(_features(obs))[0], 1, 9))
                self.radius = 0.9 * self.radius + 0.1 * radius * 0.001
            self.angle += 0.00010 / self.radius
            dz = np.clip((fz - 3) * 0.000035, -0.00011, 0.0001)
        self.age += 1
        target = self.radius * np.array([math.cos(self.angle), math.sin(self.angle)])
        return np.array([*(target - xy), dz])


def _rim_label(samples, env, obs, expert):
    """Privileged training labels in polar coordinates relative to P0."""
    if obs["fz"] < 1.5 or obs["rz"] < -0.00010:
        return
    x, y, _ = env.privileged_state()["tip_relative_m"]
    radius = math.hypot(obs["rx"] - x, obs["ry"] - y)
    bearing = math.atan2(expert[1], expert[0])
    extent = abs(math.remainder(bearing - _pressure_angle(obs), math.tau))
    samples.append((_features(obs), [radius * 1000, extent, (obs["rz"] + expert[2]) * 1000]))


class _BranchTeacher(peg.PrivilegedTeacher):
    """Compare recovery directions at first contact, then complete the demo."""

    def __init__(self, search):
        super().__init__()
        self.search = search

    def __call__(self, env, obs):
        first_touch = not self.touched and obs["fz"] > 1.5
        expert = super().__call__(env, obs)
        if not first_touch:
            return expert
        angle = _pressure_angle(obs)
        choices = [
            np.array([0.002 * math.cos(angle + a), 0.002 * math.sin(angle + a), expert[2]])
            for a in _BRANCH_ANGLES
        ]
        return self.search(env, choices)


def _rim_demos(specs, branch):
    search = peg.SimBranchSearchTeacher(horizon=_BRANCH_HORIZON)
    factory = (lambda: _BranchTeacher(search)) if branch else None
    samples = []
    trials = [
        peg._rollout(s, peg.geometric_action, teacher_mode="demonstrate", samples=samples,
                     teacher_factory=factory, labeler=_rim_label)
        for s in specs
    ]
    model = peg.ResidualMLP(3).fit(*zip(*samples), epochs=180)
    stats = dict(peg._stats(trials), branch_steps=search.steps, branches=search.branches)
    return model, samples, stats


def _calibrate(specs, blind):
    if not blind:
        policy, logs = peg.calibrate_params(specs)
        return policy, {"pitch": policy.pitch, "speed": policy.speed}, logs
    # No fake wrench or implicit contact trigger. Only tune approach speed.
    logs = []
    for descent in (0.0002, 0.0006, 0.0015):
        trials = [peg._rollout(s, _BlindApproach(descent), blind=True) for s in specs]
        logs.append(dict(descent=descent, **peg._stats(trials)))
    best = max(logs, key=lambda row: (row["sr"], row["mean_reward"]))
    return _BlindApproach(best["descent"]), {"descent": best["descent"]}, logs


class ContactTask:
    def __init__(self, task_id, seed, n_train=8, n_val=6):
        self.train = _layouts(task_id, seed, n_train, 0)
        self.validation = _layouts(task_id, seed, n_val, 1)
        self.probe = _layouts(task_id, seed, min(3, n_train), 2)
        self.keys = peg.BLIND_KEYS if task_id in ("T6", "T7_contact") else OBS_KEYS

    def initial(self):
        return ContactSkill(self.keys)

    def bound(self, tool, skill):
        """Worst-case steps, including one independent validation pass."""
        n = len(self.train)
        factory = peg.ResidualPolicy if skill.blind else _RimResidual
        needs_demos = not (isinstance(skill.policy, factory) and skill.demos)
        passes = {
            "evaluate_skill": 0,
            "expand_observations": 0,
            "calibrate_params": 3 * len(self.train[::2]),
            "check_realizability": n + 2 * len(self.probe),
            "sim_branch_search": n,
            "train_residual_bc": n,
            "train_residual_dagger": (_ROUNDS + int(needs_demos)) * n,
            "train_residual_rl": 2 * n,
        }
        branches = n * len(_BRANCH_ANGLES) * _BRANCH_HORIZON if tool == "sim_branch_search" else 0
        return (passes[tool] + len(self.validation)) * MAX_STEPS + branches

    def evaluate(self, skill):
        trials = [
            peg._rollout(s, copy.copy(skill.policy), blind=skill.blind) for s in self.validation
        ]
        stats = peg._stats(trials)
        peaks = [t.result.peak_force_n for t in trials]
        return dict(
            **stats, n_trials=len(trials), mean_steps=stats["steps"] / len(trials),
            jam_rate=sum(t.result.jammed for t in trials) / len(trials),
            max_peak_force_n=max(peaks),
            overload_rate=sum(f > FORCE_LIMIT for f in peaks) / len(trials),
        )

    def apply(self, tool, skill):
        blind = skill.blind
        n = len(self.train)
        if tool == "expand_observations":
            # The existing blind controller can still ignore the additional channels.
            # Re-training or switching controllers is a separate billed action.
            return replace(skill, keys=OBS_KEYS), 0, {"training_episodes": 0}
        if tool == "evaluate_skill":
            return skill, 0, {"training_episodes": 0}
        if tool == "check_realizability":
            model, _, train = peg.train_residual_bc(self.train, blind=blind)
            candidate = peg.Candidate(peg.ResidualPolicy(model, blind=blind), [], oracle_reference=True)
            independent = peg.evaluate_skill(candidate, self.probe)
            reference = peg._assisted_trials(candidate, self.probe)
            verdict = peg._probe_verdict(reference, independent)
            if not blind and not verdict.realizable:
                verdict = replace(verdict, missing_observability_hints=(
                    "Wrench and history are enabled. The measured gap alone cannot identify "
                    "missing signals or rule out insufficient training coverage.",
                ))
            teacher, student = peg._stats(reference), peg._stats(independent)
            return skill, train["steps"] + teacher["steps"] + student["steps"], {
                "training_episodes": n + 2 * len(self.probe),
                "realizability_check": verdict.to_dict(), "teacher": teacher, "student": student,
                "training": [train],
            }
        if tool == "calibrate_params":
            specs = self.train[::2]
            policy, params, logs = _calibrate(specs, blind)
            result = ContactSkill(skill.keys, "geometric" if blind else "spiral", policy, params)
            episodes = len(specs) * len(logs)
        elif tool == "train_residual_bc":
            model, demos, stats = peg.train_residual_bc(self.train, blind=blind)
            result = ContactSkill(skill.keys, "bc", peg.ResidualPolicy(model, blind=blind), demos=tuple(demos))
            logs, episodes = [stats], n
        elif tool == "train_residual_rl":
            if isinstance(skill.policy, peg.ResidualPolicy) and skill.policy.blind == blind:
                model = skill.policy.model
                factory = type(skill.policy)
            else:
                # Five frames of nine channels + two pressure coordinates, then velocity.
                model = peg.ResidualMLP(3 if blind else 5 * 11 + 3)
                factory = peg.ResidualPolicy
            model, logs = peg.train_residual_rl(model, self.train, rounds=1, blind=blind,
                                                policy_factory=factory)
            result = ContactSkill(skill.keys, "rl", factory(model, blind=blind), demos=skill.demos,
                                  branched=skill.branched)
            episodes = 2 * n
        elif tool in ("sim_branch_search", "train_residual_dagger"):
            branch = tool == "sim_branch_search"
            if branch and blind:
                raise ValueError("Branch recovery requires wrench observations")
            factory = peg.ResidualPolicy if blind else _RimResidual
            if not branch and isinstance(skill.policy, factory) and skill.demos:
                model, demos = skill.policy.model, skill.demos
                logs, episodes = [], 0
            elif blind:
                model, demos, stats = peg.train_residual_bc(self.train, blind=True)
                logs, episodes = [stats], n
            else:
                model, demos, stats = _rim_demos(self.train, branch)
                logs, episodes = [stats], n + stats["branches"]
            if not branch:
                model, rounds = peg.train_residual_dagger(
                    model, demos, self.train, rounds=_ROUNDS, blind=blind, policy_factory=factory,
                    labeler=None if blind else _rim_label,
                )
                logs.extend(rounds)
                episodes += n * _ROUNDS
            result = ContactSkill(skill.keys, "bc" if branch else "dagger", factory(model, blind=blind),
                                  demos=tuple(demos), branched=branch or skill.branched)
        else:
            raise ValueError("Unknown contact tool")
        branch_steps = sum(row.get("branch_steps", 0) for row in logs)
        return result, sum(row["steps"] for row in logs) + branch_steps, {
            "training_episodes": episodes, "training": logs, "branch_steps": branch_steps,
        }
