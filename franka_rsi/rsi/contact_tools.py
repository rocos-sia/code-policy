"""Contact tasks for the hidden-fault suite. Only training can use a teacher."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, replace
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


def _unit(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def _soft_approach(xy, z):
    # Distances and displacements in the soft controller are in mm. Slow
    # before reaching the rim, since a force-triggered stop misses the impact.
    return np.array([*(-xy), -min(1.5, max(0.068, (z - 0.14) * 0.39))]) * 0.001


class _SoftRimResidual(peg.ResidualPolicy):
    """Learn a polar search region, then tap the rim without sliding under load.

    Only local student measurements are used. Timing and displacements are
    tuned for the Panda's 200 Hz position servo. The peak limit is evaluated
    independently on the full trajectory, including transient loads.
    """

    def __init__(self, model, *, blind=False):
        if blind:
            raise ValueError("Soft rim residual needs wrench observations")
        super().__init__(model)
        self.angle = self.axis = None
        self.centering_steps = 0
        self.max_descent_mm = 1.48

    def set_force_limit(self, limit_n, *, handoff=False):
        # Grip slip can tilt the part. Slow down in the bore before side
        # contact, where the wrist sensor alone reacts one tick too late.
        self.max_descent_mm = (0.60 if handoff else 1.48) * min(1.0, limit_n / FORCE_LIMIT)

    def __call__(self, obs):
        xy = np.array([obs["rx"], obs["ry"]]) * 1000
        z, fz = obs["rz"] * 1000, obs["fz"]
        if self.axis is None and z < -0.076:
            # Account for the remaining lateral motion as the tip settles.
            self.axis = xy + 13 * obs["velocity"][:2]
        if self.axis is not None:
            return self._insert(obs, xy, z)

        if self.angle is None:
            if fz < 1.3:
                return _soft_approach(xy, z)
            radius, extent, lift = self.model.predict(_features(obs))
            self.radius = float(np.clip(radius, 1, 9))
            self.span = float(np.clip(abs(extent) + 0.5, 1.27, 1.39))
            self.lift = float(np.clip(lift, 0.22, 0.25))
            pressure = _pressure_angle(obs)
            # Tilt about Y can concentrate the load on either X edge.
            # Start at the indicated end of the arc. If the bearing is
            # oblique, check the opposite endpoint before filling in the arc.
            self.direction = -1 if math.sin(2 * pressure) > 0 else 1
            self.opposite = abs(math.sin(pressure)) > 0.26
            self.angle = pressure - self.direction * self.span
            self.age, self.settle = 0, 22
        elif fz > 1.0:
            self.age = 0
            if self.opposite:
                self.angle += 2 * self.span * self.direction
                self.direction *= -1
                self.opposite = False
            else:
                # Bound the arc length of each advance so successive taps
                # still cover the chamfered opening at larger radii.
                self.angle += self.direction * min(0.47, 2.40 / self.radius)
                self.settle = 11

        self.age += 1
        if self.age <= 3:
            return np.array([0.0, 0.0, 0.00032])  # unload before any XY motion
        delta = self.radius * _unit(self.angle) - xy
        moving = self.age < self.settle or np.linalg.norm(delta) > 0.6
        dz = self.lift - z if moving else -0.095
        return np.array([*np.clip(delta, -1.7, 1.7), dz]) * 0.001

    def _insert(self, obs, xy, z):
        force = np.array([obs["fx"], obs["fy"]])
        if z > -1.0 and obs["fz"] > 0.8:
            self.axis = xy + 0.66 * _unit(_pressure_angle(obs))
        elif np.linalg.norm(force) > 1:
            self.axis = xy + 0.42 * force / np.linalg.norm(force)

        # A small, slow circle tests wall clearance before accelerating.
        # Contact on a wall shifts the axis away from that wall.
        if z < -0.86:
            self.centering_steps += 1
        t = self.centering_steps
        delta = self.axis - xy
        if 0 < t < 24:
            delta += 0.27 * _unit(math.tau * t / 23)
        speed = 0.115 if t < 24 else min(self.max_descent_mm, (z + 23.5) * 0.33, 0.12 + (t - 24) * 0.075)
        if z < -1.0:
            # Counter X drift during changes in axial speed. One mm of Z
            # command produces about 0.04 m/s at steady state.
            delta[0] -= 0.68 * (speed + obs["velocity"][2] / 0.04)
        return np.array([*delta, -speed if obs["fz"] < 1.5 else 0.015]) * 0.001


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


class _SoftTeacher(peg.PrivilegedTeacher):
    """Provide training labels and compare small recovery motions during unloading."""

    def __init__(self, search=None):
        super().__init__()
        self.search = search

    def __call__(self, env, obs):
        x, y, z = env.privileged_state()["tip_relative_m"] * 1000
        if not self.touched:
            if obs["fz"] < 1.5 and z > -0.076:
                return _soft_approach(np.array([obs["rx"], obs["ry"]]) * 1000, z)
            self.touched = True
            if self.search is not None:
                angle = _pressure_angle(obs)
                choices = [
                    np.array([*(0.35 * _unit(angle + a)), 0.245 - z]) * 0.001
                    for a in _BRANCH_ANGLES
                ]
                return self.search(env, choices)
            scale = max(1, math.hypot(x, y) / 0.35)
            return np.array([-x / scale, -y / scale, 0.245 - z]) * 0.001
        if z > -0.1 and math.hypot(x, y) > 0.35:
            if z < 0.21:
                return np.array([0.0, 0.0, 0.00035])
            dz = 0.34 - z
        else:
            dz = max(-1.15, min(-0.12, (z - 0.2) * 0.32), (-23.5 - z) * 0.33)
        scale = max(1, math.hypot(x, y) / (0.35 if obs["fz"] > 1 else 1.6))
        return np.array([-x / scale, -y / scale, dz]) * 0.001


def _rim_demos(specs, branch, *, soft=False):
    search = peg.SimBranchSearchTeacher(horizon=_BRANCH_HORIZON)
    if soft:
        factory = (lambda: _SoftTeacher(search)) if branch else _SoftTeacher
    else:
        factory = (lambda: _BranchTeacher(search)) if branch else None
    samples = []
    trials = [
        peg._rollout(s, peg.geometric_action, teacher_mode="demonstrate", samples=samples,
                     teacher_factory=factory, labeler=_rim_label)
        for s in specs
    ]
    model = peg.ResidualMLP(3).fit(*zip(*samples), epochs=180)
    stats = dict(peg._stats(trials), branch_steps=search.steps, branches=search.branches)
    if soft:
        stats.update(labels=len(samples), max_peak_force_n=max(t.result.peak_force_n for t in trials))
    return model, samples, stats


def _soft_dagger(parent, demos, specs):
    """Use the same gentle teacher on DAgger recoveries as in demonstrations."""
    model, samples, logs = copy.deepcopy(parent), list(demos), []
    for i in range(_ROUNDS):
        previous = len(samples)
        trials = [
            peg._rollout(s, _SoftRimResidual(model), teacher_mode="dagger", samples=samples,
                         teacher_factory=_SoftTeacher, labeler=_rim_label)
            for s in specs
        ]
        model.fit(*zip(*samples), epochs=25, seed=i + 1)
        logs.append(dict(
            round=i + 1, dataset_size=len(samples), labels=len(samples) - previous,
            max_peak_force_n=max(t.result.peak_force_n for t in trials), **peg._stats(trials),
        ))
    return model, samples, logs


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
    """Opt into soft rim training and independent peak scoring with a force limit."""

    def __init__(self, task_id, seed, n_train=8, n_val=6, *, safe_peak_force_n=None):
        if safe_peak_force_n is not None and (
            type(safe_peak_force_n) not in (int, float)
            or not math.isfinite(safe_peak_force_n) or safe_peak_force_n <= 0
        ):
            raise ValueError("safe_peak_force_n must be finite and positive")
        self.safe_peak_force_n = safe_peak_force_n
        self.rim_policy = _SoftRimResidual if safe_peak_force_n is not None else _RimResidual
        self.train = _layouts(task_id, seed, n_train, 0)
        self.validation = _layouts(task_id, seed, n_val, 1)
        self.probe = _layouts(task_id, seed, min(3, n_train), 2)
        self.keys = peg.BLIND_KEYS if task_id in ("T6", "T7_contact") else OBS_KEYS

    def initial(self):
        return ContactSkill(self.keys)

    def bound(self, tool, skill):
        """Worst-case steps, including one independent validation pass."""
        n = len(self.train)
        factory = peg.ResidualPolicy if skill.blind else self.rim_policy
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
        limit = self.safe_peak_force_n if self.safe_peak_force_n is not None else FORCE_LIMIT
        stats.update(
            n_trials=len(trials), mean_steps=stats["steps"] / len(trials),
            jam_rate=sum(t.result.jammed for t in trials) / len(trials),
            max_peak_force_n=max(peaks),
            overload_rate=sum(f > limit for f in peaks) / len(trials),
        )
        if self.safe_peak_force_n is not None:
            stats.update(
                teacher_calls=0, safe_peak_force_n=limit,
                safe_sr=sum(t.result.success and t.result.peak_force_n <= limit for t in trials) / len(trials),
                trials=[asdict(t.result) for t in trials],
            )
        return stats

    def apply(self, tool, skill):
        blind = skill.blind
        n = len(self.train)
        if tool in ("expand_observations", "evaluate_skill"):
            # The existing blind controller can still ignore the additional channels.
            # Re-training or switching controllers is a separate billed action.
            result = replace(skill, keys=OBS_KEYS) if tool == "expand_observations" else skill
            evidence = {"training_episodes": 0}
            if self.safe_peak_force_n is not None:
                evidence.update(teacher_calls=0, labels=0, interventions=0, branch_steps=0)
            return result, 0, evidence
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
            evidence = {
                "training_episodes": n + 2 * len(self.probe),
                "realizability_check": verdict.to_dict(), "teacher": teacher, "student": student,
                "training": [train],
            }
            if self.safe_peak_force_n is not None:
                train.update(teacher_calls=train["steps"], labels=train["steps"])
                evidence.update(
                    teacher_calls=train["steps"] + teacher["steps"],
                    interventions=train["interventions"] + teacher["interventions"],
                    labels=train["steps"], branch_steps=0,
                )
            return skill, train["steps"] + teacher["steps"] + student["steps"], evidence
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
            factory = peg.ResidualPolicy if blind else self.rim_policy
            soft = factory is _SoftRimResidual
            if not branch and isinstance(skill.policy, factory) and skill.demos:
                model, demos = skill.policy.model, skill.demos
                logs, episodes = [], 0
            elif blind:
                model, demos, stats = peg.train_residual_bc(self.train, blind=True)
                logs, episodes = [stats], n
            else:
                model, demos, stats = _rim_demos(self.train, branch, soft=soft)
                logs, episodes = [stats], n + stats["branches"]
            if not branch:
                if soft:
                    model, demos, rounds = _soft_dagger(model, demos, self.train)
                else:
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
        if isinstance(result.policy, _SoftRimResidual):
            result.policy.set_force_limit(self.safe_peak_force_n)
        branch_steps = sum(row.get("branch_steps", 0) for row in logs)
        evidence = {"training_episodes": episodes, "training": logs, "branch_steps": branch_steps}
        if self.safe_peak_force_n is not None:
            # _rollout queries the teacher every supervised tick. Only some
            # queries yield rim labels or result in an executed teacher action.
            supervised = tool in ("sim_branch_search", "train_residual_dagger", "train_residual_bc")
            for row in logs:
                row["teacher_calls"] = row["steps"] if supervised else 0
            evidence.update(
                teacher_calls=sum(row["teacher_calls"] for row in logs),
                interventions=sum(row["interventions"] for row in logs),
                labels=sum(row.get("labels", row["teacher_calls"]) for row in logs),
            )
        return result, sum(row["steps"] for row in logs) + branch_steps, evidence
