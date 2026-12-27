"""Trusted Panda insertion tools. Student policies receive detached local observations only."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import re
from pathlib import Path

import mujoco
import numpy as np

from franka_rsi.rsi.toolbox import (
    ImprovementHistory,
    LearningDecision,
    LearningToolSpec,
    RealizabilityCheck,
    SkillEvaluation,
    SkillTuple,
    TeacherSpec,
)
from franka_rsi.sim.peg_in_hole_env import (
    DT,
    LENGTH,
    MAX_STEPS,
    OBS_KEYS,
    TARGET_DEPTH,
    InsertionResult,
    PegInHoleEnv,
    heldout_peg_specs,
    train_peg_specs,
)

TEACHER = TeacherSpec("privileged_sim", True, "action_target")
BRANCH_TEACHER = TeacherSpec("sim_branch_search", True, "recovery_branch")
BLIND_KEYS = OBS_KEYS[:3]
_TRAINING_AUDIT = ContextVar("training_audit", default=None)
_BRANCH_AUDIT = ContextVar("branch_audit", default=None)


@contextmanager
def branch_audit(observer):
    """Record the additional force on forked segments, excluding the common prefix."""
    token = _BRANCH_AUDIT.set(observer)
    try:
        yield
    finally:
        _BRANCH_AUDIT.reset(token)


@contextmanager
def training_audit(observer):
    """T0 hook for individual demos and probes usually reduced to tool averages."""
    token = _TRAINING_AUDIT.set(observer)
    try:
        yield
    finally:
        _TRAINING_AUDIT.reset(token)


def _descent(z):
    return max(-0.0015, -0.024 - z)


def geometric_action(obs):
    """P0. Track the estimated axis and descend to 24 mm."""
    return np.array([-obs["rx"], -obs["ry"], _descent(obs["rz"])])


class SpiralSearch:
    """P1. Force feedback on the rim, then capture the opening and insert."""

    def __init__(self, pitch=0.0022, speed=0.000135):
        self.pitch = pitch
        self.speed = speed
        self.angle = None
        self.axis = None

    def __call__(self, obs):
        x, y, z = obs["rx"], obs["ry"], obs["rz"]
        fz = obs["fz"]
        if self.angle is None:
            if fz < 1.5:
                return geometric_action(obs)
            self.angle = 0.0
        if z < -0.00009 and fz < 3 and self.axis is None:
            self.axis = (x, y)
        if self.axis is not None:
            # Let the lead-in guide the pin instead of forcing the initial XY.
            a, b = self.axis
            if fz > 1:
                a = x + 0.000035 * obs["fx"]
                b = y + 0.000035 * obs["fy"]
                self.axis = a, b
            return np.array([a - x, b - y, max(-0.0002, _descent(z)) if fz > 3 else _descent(z)])
        b = self.pitch / math.tau
        self.angle += min(0.35, self.speed / (b * math.hypot(1, self.angle)))
        radius = min(0.005, b * self.angle)
        dz = np.clip((fz - 5.0) * 0.00006, -0.0003, 0.00012)
        return np.array([radius * math.cos(self.angle) - x, radius * math.sin(self.angle) - y, dz])


class PrivilegedTeacher:
    """P2. Demonstrate acquisition from the same initial touch as the student."""

    def __init__(self):
        self.touched = False

    def __call__(self, env, obs):
        x, y, z = env.privileged_state()["tip_relative_m"]
        self.touched |= obs["fz"] > 1.5 or z < -0.00025
        if not self.touched:
            return geometric_action(obs)
        dz = _descent(z)
        if math.hypot(x, y) > 0.00045 and z > -0.0004:
            dz = 0.00025 - z  # unload before lateral correction
        elif obs["fz"] > 4:
            dz = min(0.0005, (obs["fz"] - 4) * 0.00005)
        return np.array([np.clip(-x, -0.002, 0.002), np.clip(-y, -0.002, 0.002), dz])


class SimBranchSearchTeacher:
    """One-step lookahead with a short rollout per recovery direction."""

    def __init__(self, horizon=6):
        self.horizon = horizon
        self.steps = 0
        self.branches = 0

    def __call__(self, env, actions):
        def score(action):
            branch = env.fork()
            self.branches += 1
            observe = _BRANCH_AUDIT.get()
            peak = 0.
            start = self.steps
            for _ in range(self.horizon):
                if branch.done:
                    break
                branch.step(action)
                self.steps += 1
                if observe is not None:
                    peak = max(peak, branch.last_peak_force_n)
            if observe is not None:
                observe(self.steps - start, peak)
            x, y, z = branch.privileged_state()["tip_relative_m"]
            return -z - math.hypot(x, y) - 0.00002 * branch.result().peak_force_n

        return max(actions, key=score)


class ResidualMLP:
    """Map normalized features to a 3D correction in mm with one tanh hidden layer."""

    def __init__(self, input_dim: int, seed: int = 0, hidden: int = 32):
        if input_dim < 1 or hidden < 1:
            raise ValueError("input_dim and hidden must be positive")
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, input_dim**-0.5, (input_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.w2 = np.zeros((hidden, 3))  # Start with no correction.
        self.b2 = np.zeros(3)
        self._m = [np.zeros_like(p) for p in self._params()]
        self._v = [np.zeros_like(p) for p in self._params()]
        self._step = 0

    def _params(self):
        return self.w1, self.b1, self.w2, self.b2

    def _hidden(self, x):
        # Avoid starting a BLAS thread pool for narrow matrix multiplies.
        return np.tanh(np.einsum("...i,ij->...j", x, self.w1) + self.b1)

    def predict(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.w1):
            raise ValueError("Expected (input_dim,) or (n, input_dim) features")
        return self._hidden(x) @ self.w2 + self.b2

    def fit(self, x, y, *, epochs=50, lr=0.003, seed=0):
        """Continue Adam training on shuffled minibatches, minimizing MSE."""
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.w1) or not len(x) or y.shape != (len(x), 3):
            raise ValueError("Expected nonempty (n, input_dim) features and (n, 3) targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Training data must be finite")
        if epochs < 0 or lr <= 0 or not np.isfinite(lr):
            raise ValueError("Expected nonnegative epochs and a positive finite learning rate")
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), 64):
                idx = order[start : start + 64]
                batch = x[idx]
                h = self._hidden(batch)
                dy = (h @ self.w2 + self.b2 - y[idx]) * (2 / (3 * len(idx)))
                dh = (dy @ self.w2.T) * (1 - h * h)
                dw1 = np.einsum("ni,nj->ij", batch, dh)
                self._adam((dw1, dh.sum(0), h.T @ dy, dy.sum(0)), lr)
        return self

    def _adam(self, grads, lr):
        self._step += 1
        c1, c2 = 1 - 0.9**self._step, 1 - 0.999**self._step
        for p, g, m, v in zip(self._params(), grads, self._m, self._v):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= lr * (m / c1) / (np.sqrt(v / c2) + 1e-8)

    def _state(self):
        state = dict(zip(("w1", "b1", "w2", "b2"), self._params()))
        for name, moments in (("m", self._m), ("v", self._v)):
            state.update({f"{name}{i}": a for i, a in enumerate(moments)})
        return state

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(f, allow_pickle=False, step=self._step, **self._state())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            input_dim, hidden = data["w1"].shape
            model = cls(input_dim, hidden=hidden)
            for key, dest in model._state().items():
                src = data[key]
                if src.shape != dest.shape or src.dtype.kind != "f" or not np.isfinite(src).all():
                    raise ValueError(f"Invalid model array {key}")
                if key.startswith("v") and (src < 0).any():
                    raise ValueError("Adam second moments must be nonnegative")
                dest[...] = src
            step = data["step"]
            if step.shape != () or step.dtype.kind not in "iu" or step < 0:
                raise ValueError("Invalid Adam step")
            model._step = int(step)
            return model


_SCALE = np.array([0.003, 0.003, 0.012, 8, 8, 15, 0.35, 0.35, 0.10])


def student_features(obs, *, blind=False):
    """No absolute coordinates. Express the wrench also about the tip contact plane."""
    if blind:
        return np.array([obs[k] for k in BLIND_KEYS]) / _SCALE[:3]
    frames = np.vstack(([obs[k] for k in OBS_KEYS[:9]], obs["history"]))
    # Horizontal moment at the tip encodes the eccentricity of axial loading.
    fx, fy, fz, tx, ty, _ = frames[:, 3:].T
    pressure = np.stack((ty + LENGTH * fx, LENGTH * fy - tx), axis=1)
    pressure /= np.maximum(2, fz[:, None]) * 0.01
    return np.concatenate(((frames / _SCALE).ravel(), pressure.ravel(), obs["velocity"] / 0.06))


class ResidualPolicy:
    def __init__(self, model, *, blind=False):
        self.model = model
        self.blind = blind

    def __call__(self, obs):
        features = student_features(obs, blind=self.blind)
        return geometric_action(obs) + self.model.predict(features) * 0.001


@dataclass
class Trial:
    result: InsertionResult
    interventions: int
    reward: float
    action_std: float


def _rollout(spec, policy, *, teacher_mode=None, samples=None, blind=False, teacher_factory=None,
             labeler=None):
    """Only demonstrations, assisted diagnostics and DAgger may instantiate a teacher."""
    if teacher_mode not in (None, "demonstrate", "assist", "dagger"):
        raise ValueError("Unknown teacher mode")
    env = PegInHoleEnv(spec, allow_privileged=teacher_mode is not None)
    teacher = (teacher_factory or PrivilegedTeacher)() if teacher_mode else None
    obs = env.student_obs()
    interventions = stalled = recovery = 0
    actions = []
    cost = 0.0
    while not env.done:
        inputs = {k: obs[k] for k in BLIND_KEYS} if blind else obs
        base = geometric_action(inputs)
        action = policy(inputs)
        if teacher is not None:
            expert = teacher(env, obs)
            if samples is not None:
                if labeler is None:
                    samples.append((student_features(inputs, blind=blind), (expert - base) * 1000))
                else:
                    labeler(samples, env, inputs, expert)
            # Count *executed* expert actions, separately from labeling student states.
            if obs["rz"] < -0.001:
                stalled = 0
            elif teacher.touched:
                stalled += 1
            if stalled >= (45 if teacher_mode == "dagger" else 180):
                recovery = 16 if teacher_mode == "dagger" else MAX_STEPS
                stalled = 0
            if teacher_mode == "demonstrate" or recovery > 0:
                action = expert
                interventions += 1
                recovery -= 1
        actions.append(action)
        obs = env.step(action)
        residual_mm = (action - base) * 1000
        cost += 0.002 + 0.0002 * float(residual_mm @ residual_mm)
    result = env.result()
    observe = _TRAINING_AUDIT.get()
    if observe is not None:
        observe(spec, result)
    # Depth increments telescope to final progress. Peak load charges even a brief impact.
    reward = 10 * result.success + result.depth_m / TARGET_DEPTH - 0.02 * result.peak_force_n - cost
    return Trial(result, interventions, reward, float(np.std(actions, axis=0).mean()))


def _stats(trials):
    steps = sum(t.result.steps for t in trials)
    return dict(
        sr=sum(t.result.success for t in trials) / len(trials),
        steps=steps,
        interventions=sum(t.interventions for t in trials),
        intervention_rate=sum(t.interventions for t in trials) / steps,
        mean_peak_force_n=float(np.mean([t.result.peak_force_n for t in trials])),
        mean_depth_m=float(np.mean([t.result.depth_m for t in trials])),
        mean_reward=float(np.mean([t.reward for t in trials])),
    )


def train_residual_bc(specs, *, blind=False):
    samples = []
    trials = [
        _rollout(s, geometric_action, teacher_mode="demonstrate", samples=samples, blind=blind)
        for s in specs
    ]
    x, y = zip(*samples)
    model = ResidualMLP(len(x[0])).fit(x, y)
    return model, samples, _stats(trials)


def train_residual_dagger(parent, demos, specs, *, rounds=3, blind=False,
                          policy_factory=ResidualPolicy, labeler=None):
    model = copy.deepcopy(parent)
    samples = list(demos)
    logs = []
    for i in range(rounds):
        trials = [
            _rollout(s, policy_factory(model, blind=blind), teacher_mode="dagger",
                     samples=samples, blind=blind, labeler=labeler)
            for s in specs
        ]
        model.fit(*zip(*samples), epochs=25, seed=i + 1)
        logs.append(dict(round=i + 1, dataset_size=len(samples), **_stats(trials)))
    return model, logs


def train_residual_rl(parent, specs, *, rounds=2, seed=31, blind=False, policy_factory=ResidualPolicy):
    """Mirrored parameter search on the output layer, with paired training layouts."""
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(parent)
    logs = []
    for i in range(rounds):
        # Each training layout contributes once to each sign. No oracle queries.
        groups = np.array_split(rng.permutation(len(specs)), min(4, len(specs)))
        directions = rng.normal(size=(len(groups), *model.w2.shape))
        returns = []
        trials = []
        for direction, indices in zip(directions, groups):
            pair = []
            for sign in (1, -1):
                candidate = copy.deepcopy(model)
                candidate.w2 += sign * 0.025 * direction
                batch = [
                    _rollout(specs[j], policy_factory(candidate, blind=blind), blind=blind)
                    for j in indices
                ]
                trials.extend(batch)
                pair.append(_stats(batch)["mean_reward"])
            returns.append(pair)
        diff = np.subtract(*np.array(returns).T)
        gradient = np.einsum("i,ijk->jk", diff, directions) / max(1e-8, np.linalg.norm(diff))
        model.w2 += 0.012 * gradient
        logs.append(dict(round=i + 1, paired_returns=returns, **_stats(trials)))
    return model, logs


_SPIRALS = ((0.0022, 0.000135), (0.0025, 0.000095), (0.002, 0.000115))


def calibrate_params(specs):
    """Select on training success, breaking ties by reward (force and time included)."""
    logs = []
    for pitch, speed in _SPIRALS:
        trials = [_rollout(s, SpiralSearch(pitch, speed)) for s in specs]
        logs.append(dict(pitch=pitch, speed=speed, **_stats(trials)))
    best = max(logs, key=lambda row: (row["sr"], row["mean_reward"]))
    return SpiralSearch(best["pitch"], best["speed"]), logs


@dataclass
class Candidate:
    policy: object
    training: list[dict]
    demos: list | None = None
    oracle_reference: bool = False

    @property
    def blind(self):
        return isinstance(self.policy, ResidualPolicy) and self.policy.blind

    def skill(self, decision, output):
        weights_path = None
        mode = "pure_code"
        params = {}
        if isinstance(self.policy, SpiralSearch):
            params = dict(pitch=self.policy.pitch, speed=self.policy.speed)
        if isinstance(self.policy, ResidualPolicy):
            mode = "code_residual"
            weights_path = f"{decision.decision_id}.npz"
            self.policy.model.save(output / weights_path)
        return SkillTuple(
            decision.decision_id,
            1,
            mode,
            sha256(Path(__file__).read_bytes()).hexdigest(),
            weights_path,
            params,
            ("Panda at estimated approach pose",),
            "stable_insertion_v1",
            decision.observation_keys,
        )


def evaluate_skill(candidate, specs):
    """No teacher argument or privileged environment on the independent path."""
    return [_rollout(s, copy.copy(candidate.policy), blind=candidate.blind) for s in specs]


def _assisted_trials(candidate, specs):
    mode = "demonstrate" if candidate.oracle_reference else "assist"
    return [
        _rollout(s, copy.copy(candidate.policy), teacher_mode=mode, blind=candidate.blind) for s in specs
    ]


def _probe_verdict(reference, independent):
    teacher_sr = _stats(reference)["sr"]
    student_sr = _stats(independent)["sr"]
    gap = teacher_sr - student_sr
    feasible = gap <= 0.20
    return RealizabilityCheck(
        teacher_sr,
        student_sr,
        gap,
        float(np.mean([t.action_std for t in independent])),
        feasible,
        () if feasible else ("Missing 6D contact force/torque and short wrench history",),
    )


def run_realizability_probe():
    """Ablate everything except instantaneous local XYZ at both fit and deployment."""
    model, _, _ = train_residual_bc(train_peg_specs(), blind=True)
    candidate = Candidate(ResidualPolicy(model, blind=True), [], oracle_reference=True)
    specs = heldout_peg_specs()
    return _probe_verdict(_assisted_trials(candidate, specs), evaluate_skill(candidate, specs))


# Each cap covers all training passes plus independent and assisted episodes.
# Keep tool selection separate from execution so a later improver can submit its own plan.
_TRAIN_PASSES = {
    "modify_code": 0,
    "calibrate_params": len(_SPIRALS),
    "train_residual_bc": 1,
    "train_residual_dagger": 3,
    "train_residual_rl": 4,
    "check_realizability": 1,
    "evaluate_skill": 0,
    "rollback": 0,
}


class PegToolbox:
    def __init__(self):
        self.train = train_peg_specs()
        self.test = heldout_peg_specs()
        self.candidates = {}
        self.decisions = {}
        clues = {
            "modify_code": "Enable contact-triggered spiral recovery",
            "calibrate_params": "Tune the spiral on training stalls",
            "train_residual_bc": "Teacher succeeds on the task",
            "train_residual_dagger": "BC student and demonstrations available",
            "train_residual_rl": "Residual student and physical reward available",
            "check_realizability": "Suspected unobservable teacher action",
            "evaluate_skill": "Measure a baseline or frozen skill",
            "rollback": "Restore a previous parent after regression",
        }
        self.tools = {
            name: LearningToolSpec(
                name, (clues[name],), MAX_STEPS * (passes * len(self.train) + 2 * len(self.test))
            )
            for name, passes in _TRAIN_PASSES.items()
        }

    def invoke(self, decision: LearningDecision) -> Candidate:
        """Build one candidate. Never use a held-out rollout for optimization."""
        name = decision.tool_name
        if self.tools[name].estimated_budget > decision.budget_cap:
            raise ValueError("Insufficient step budget")
        if decision.decision_id in self.candidates:
            raise ValueError("Duplicate decision")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", decision.decision_id):
            raise ValueError("Invalid output name")
        if decision.parent_skill_id and decision.parent_skill_id not in self.candidates:
            raise ValueError("Unknown parent")
        parent = self.candidates.get(decision.parent_skill_id)
        needs_teacher = name in ("check_realizability", "train_residual_bc", "train_residual_dagger")
        if name == "evaluate_skill" and decision.teacher_kind is not None:
            needs_teacher = True
        if decision.teacher_kind != (TEACHER.teacher_kind if needs_teacher else None):
            raise ValueError("Incompatible teacher declaration")
        blind = name == "check_realizability"
        if name == "rollback":
            if parent is None or self.decisions[decision.parent_skill_id].parent_skill_id is None:
                raise ValueError("No earlier skill to restore")
            ancestor = self.decisions[decision.parent_skill_id].parent_skill_id
            blind = self.candidates[ancestor].blind
        elif name == "evaluate_skill" and parent:
            blind = parent.blind
        if decision.observation_keys != (BLIND_KEYS if blind else OBS_KEYS):
            raise ValueError("Incompatible observation declaration")
        if name == "modify_code":
            candidate = Candidate(SpiralSearch(), [])
        elif name == "calibrate_params":
            candidate = Candidate(*calibrate_params(self.train))
        elif name in ("check_realizability", "train_residual_bc"):
            model, demos, stats = train_residual_bc(self.train, blind=blind)
            candidate = Candidate(
                ResidualPolicy(model, blind=blind), [stats], demos, oracle_reference=blind
            )
        elif name == "train_residual_dagger":
            if parent is None or not parent.demos or parent.blind:
                raise ValueError("DAgger requires full-observation BC demonstrations")
            model, logs = train_residual_dagger(parent.policy.model, parent.demos, self.train)
            candidate = Candidate(ResidualPolicy(model), logs)
        elif name == "train_residual_rl":
            if parent is None or not isinstance(parent.policy, ResidualPolicy) or parent.blind:
                raise ValueError("RL requires a full-observation residual model")
            model, logs = train_residual_rl(parent.policy.model, self.train)
            candidate = Candidate(ResidualPolicy(model), logs)
        elif name == "rollback":
            candidate = Candidate(self.candidates[ancestor].policy, [])
        else:
            candidate = Candidate(
                parent.policy if parent else geometric_action,
                [],
                oracle_reference=decision.teacher_kind is not None,
            )
        self.candidates[decision.decision_id] = candidate
        self.decisions[decision.decision_id] = decision
        return candidate

    def benchmark_plan(self):
        rows = (
            ("P0", None, "evaluate_skill", None, "Measure estimated-axis insertion without corrections"),
            ("P1", "P0", "calibrate_params", None, "Tune force-controlled spiral recovery at rim stalls"),
            (
                "P2",
                "P0",
                "evaluate_skill",
                TEACHER.teacher_kind,
                "Measure the privileged ceiling at first touch",
            ),
            (
                "P3",
                "P0",
                "train_residual_bc",
                TEACHER.teacher_kind,
                "Distill local corrections on teacher states",
            ),
            (
                "P4",
                "P3",
                "train_residual_dagger",
                TEACHER.teacher_kind,
                "Relabel states the student actually visits",
            ),
            ("P5", "P4", "train_residual_rl", None, "Optimize independent reward without the teacher"),
            (
                "probe",
                "P0",
                "check_realizability",
                TEACHER.teacher_kind,
                "Test the information gap with XYZ alone",
            ),
        )
        return tuple(
            LearningDecision(
                key,
                parent,
                tool,
                teacher,
                reason,
                BLIND_KEYS if key == "probe" else OBS_KEYS,
                self.tools[tool].estimated_budget,
            )
            for key, parent, tool, teacher, reason in rows
        )

    def run(self, plan, output_dir):
        """Train the entire plan before opening any test trial. Record all physics steps."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        skills = {}
        for decision in plan:
            candidate = self.invoke(decision)
            skills[decision.decision_id] = candidate.skill(decision, output).to_dict()

        independent = {k: evaluate_skill(c, self.test) for k, c in self.candidates.items()}
        history = ImprovementHistory()
        records = {}
        for key, candidate in self.candidates.items():
            decision = self.decisions[key]
            trials = independent[key]
            diagnostic = _assisted_trials(candidate, self.test)
            solo, assisted = _stats(trials), _stats(diagnostic)
            parent = decision.parent_skill_id
            gain = solo["sr"] - _stats(independent[parent])["sr"] if parent else 0.0
            evaluation = SkillEvaluation(
                assisted["sr"],
                solo["sr"],
                assisted["intervention_rate"],
                solo["mean_depth_m"],
                solo["mean_peak_force_n"],
                solo["steps"] / len(trials),
                gain >= 0,
                len(trials),
            )
            probe = None
            if decision.tool_name == "check_realizability":
                probe = _probe_verdict(diagnostic, trials)
            train_steps = sum(row["steps"] for row in candidate.training)
            spent = train_steps + solo["steps"] + assisted["steps"]
            history = history.append(decision, evaluation, probe, spent)
            records[key] = {
                "skill": skills[key],
                "training": candidate.training,
                "training_steps": train_steps,
                "independent": solo,
                "assisted": assisted,
                "budget_spent": spent,
                "gain_per_1000_steps": 1000 * gain / spent,
                "trials": [
                    dict(layout_id=s.layout_id, independent=asdict(t), assisted=asdict(a))
                    for s, t, a in zip(self.test, trials, diagnostic)
                ],
            }
        return history, records


def _markdown(report):
    lines = [
        "# Panda 插孔对照实验",
        "",
        f"MuJoCo {mujoco.__version__}，200 Hz。训练和留出各 12 个场景，单次最多 {MAX_STEPS} 步。",
        "每组先独立盲测，再另开有教师诊断。独立评测不允许访问特权信息。所有平均值包含失败回合。",
        "",
        "|策略|辅助 SR|独立 SR|辅助接管率|独立终深 mm|独立峰值 N|独立步数|训练步|总步数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = ("P0 几何", "P1 柔顺螺旋", "P2 特权教师", "P3 残差 BC", "P4 DAgger", "P5 残差 RL")
    for label in names:
        key = label[:2]
        e = report["evaluations"][key]
        row = report["records"][key]
        lines.append(
            f"|{label}|{e['sr_with_teacher']:.1%}|{e['sr_independent']:.1%}|"
            f"{e['teacher_intervention_rate']:.1%}|{1000 * e['mean_insertion_depth_m']:.3f}|"
            f"{e['mean_peak_force_n']:.2f}|{e['mean_steps']:.1f}|{row['training_steps']}|{row['budget_spent']}|"
        )
    ref = report["records"]["P2"]["assisted"]
    delta = report["p5_minus_p4"]
    lines += [
        "",
        "P2 在辅助诊断中全程执行教师动作，首次接触后按真实偏心纠正。关闭教师后仅剩 P0。",
        f"教师运行的平均终深为 {ref['mean_depth_m'] * 1000:.2f} mm，"
        f"平均峰值力 {ref['mean_peak_force_n']:.2f} N，平均 {ref['steps'] / 12:.1f} 步。",
        "其他组的辅助诊断在触口后连续 180 步未进入 1 mm 时接管。接管率按实际执行的教师步数计算。",
        "独立成功要求深度至少 22 mm、偏心小于间隙加 0.5 mm、速度低于 8 mm/s，连续保持 8 帧。",
        "力值来自去静态偏置的根部传感器，包含动态载荷。18 N 触发减载，瞬态峰值可能超过阈值。",
        "P1 的训练成本包括三组螺旋参数的训练集筛选。回归通过表示独立 SR 未低于父策略。",
        "",
        "## 学习过程",
        "",
    ]
    for row in report["records"]["P4"]["training"]:
        lines.append(
            f"- DAgger 第 {row['round']} 轮接管 {row['interventions']}/{row['steps']} 步"
            f"（{row['intervention_rate']:.2%}），累计 {row['dataset_size']} 个标签。"
        )
    lines += [
        f"- P5 相对 P4 的独立 SR 变化为 {delta['sr_independent'] * 100:+.2f} 个百分点，"
        f"平均峰值力变化 {delta['mean_peak_force_n']:+.2f} N，平均步数变化 {delta['mean_steps']:+.2f}。",
        "",
        "## 工具收益",
        "",
        "按父技能计算独立 SR 差值。每千步收益使用训练、独立盲测和辅助诊断的总步数，根节点收益记零。",
        "",
        "|工具|仿真步数|独立 SR 增益（百分点）|每千步增益（百分点）|",
        "|---|---:|---:|---:|",
    ]
    for name, row in report["tools"].items():
        lines.append(
            f"|{name}|{row['budget_spent']}|{100 * row['sr_gain']:+.2f}|"
            f"{100 * row['gain_per_1000_steps']:+.3f}|"
        )
    probe = report["probe"]
    lines += [
        "",
        "## 可实现性探针",
        "",
        "相同教师与 BC 算法，学生只接收当前相对 XYZ。差距超过 20 个百分点时提示可观测性不足。",
        f"教师 SR {probe['teacher_sr']:.1%}，学生 SR {probe['student_sr']:.1%}，"
        f"差距 {100 * probe['sr_gap']:.1f} 个百分点。学生各轴动作标准差均值 "
        f"{probe['student_action_std'] * 1000:.4f} mm，realizable={probe['realizable']}。",
        *probe["missing_observability_hints"],
        "",
        "探针也移除了历史与速度，单次差距不能证明缺少力觉是唯一原因。",
        "",
        "## 复现",
        "",
        "`PYTHONNOUSERSITE=1 /home/rocos/miniconda3/envs/franka-gpt/bin/python -m franka_rsi.main "
        "peg-in-hole-bench --output-dir logs/peg-in-hole-bench`",
        "",
    ]
    return "\n".join(lines)


def run_benchmark(output_dir):
    output = Path(output_dir)
    toolbox = PegToolbox()
    history, records = toolbox.run(toolbox.benchmark_plan(), output)
    evaluations = {e.decision.decision_id: e.evaluation.to_dict() for e in history.entries}
    delta = {
        k: evaluations["P5"][k] - evaluations["P4"][k]
        for k in ("sr_independent", "mean_peak_force_n", "mean_steps")
    }
    report = {
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "dt_s": DT,
        "max_steps": MAX_STEPS,
        "train": [asdict(s) for s in toolbox.train],
        "heldout": [asdict(s) for s in toolbox.test],
        "teacher": TEACHER.to_dict(),
        "tool_specs": [t.to_dict() for t in toolbox.tools.values()],
        "evaluations": evaluations,
        "records": records,
        "p5_minus_p4": delta,
        "probe": history.entries[-1].realizability_check.to_dict(),
        "tools": history.summary_by_tool(),
    }
    (output / "improvement_history.json").write_text(history.to_json() + "\n", encoding="utf-8")
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "report.md").write_text(_markdown(report), encoding="utf-8")
    return report
