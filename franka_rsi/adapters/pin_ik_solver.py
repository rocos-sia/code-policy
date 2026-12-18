"""Collision-aware Franka Panda IK solver backed by C++17 `pin_ik` (`pin_ik_py`).

Key design choices:
  - Uses a two-stage strategy:
      1) Fast `Speed` mode (default 1.5 ms) seeded from `q_seed` with branch-jump guard.
      2) Fallback to `Distance` mode (default 5.0 ms) returning all zero-space solutions,
         filtered by external collision/safety checkers to pick the nearest collision-free `q`.
  - Respects `pin_ik`'s single-instance thread-safety contract via a per-worker pool for `solve_many`.
  - Enforces inward joint margins (default 5 deg) matching `SafetyLayer` directly inside `pin_ik`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import queue
import sys
from typing import Callable

import numpy as np

from franka_rsi.core.frames import (
    DEFAULT_TCP_OFFSET,
    PANDA_Q_HI,
    PANDA_Q_LO,
    Q_READY,
    world_vlink_to_base_tcp,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_DIR = REPO_ROOT / "franka_rsi" / "_native"
DEFAULT_URDF_PATH = REPO_ROOT / "config" / "franka_panda.urdf"


def _load_pin_ik_py():
    native_str = str(NATIVE_DIR)
    if native_str not in sys.path:
        sys.path.insert(0, native_str)
    import pin_ik_py  # type: ignore[import-not-found]

    return pin_ik_py


class PinIKSolver:
    """Thread-safe, collision-aware 7-DOF Franka Panda IK engine in `panda_link0` frame."""

    def __init__(
        self,
        urdf_path: str | os.PathLike[str] = DEFAULT_URDF_PATH,
        *,
        base_link: str = "panda_link0",
        tip_link: str = "panda_hand_tcp",
        joint_margin_rad: float = float(np.radians(5.0)),
        speed_timeout_s: float = 0.0015,
        distance_timeout_s: float = 0.005,
        eps: float = 1e-5,
        max_branch_jump: float = 1.2,
        pool_size: int = 4,
        seed: int = 42,
        collision_fn: Callable[[np.ndarray], bool] | None = None,
    ):
        self._mod = _load_pin_ik_py()
        self.urdf_xml = Path(urdf_path).read_text(encoding="utf-8")
        self.base_link = str(base_link)
        self.tip_link = str(tip_link)
        self.joint_margin_rad = float(joint_margin_rad)
        self.speed_timeout_s = float(speed_timeout_s)
        self.distance_timeout_s = float(distance_timeout_s)
        self.eps = float(eps)
        self.max_branch_jump = float(max_branch_jump)
        self.collision_fn = collision_fn

        self.q_lo = PANDA_Q_LO + self.joint_margin_rad
        self.q_hi = PANDA_Q_HI - self.joint_margin_rad

        self._pool_size = max(1, int(pool_size))
        self._speed_pool: queue.LifoQueue = queue.LifoQueue()
        self._dist_pool: queue.LifoQueue = queue.LifoQueue()
        for idx in range(self._pool_size):
            s_inst = self._make_instance(self.speed_timeout_s, "speed", seed + idx)
            d_inst = self._make_instance(self.distance_timeout_s, "distance", seed + 1000 + idx)
            self._speed_pool.put(s_inst)
            self._dist_pool.put(d_inst)

    def _make_instance(self, timeout_s: float, mode: str, rng_seed: int):
        inst = self._mod.PinIK(
            self.base_link,
            self.tip_link,
            self.urdf_xml,
            float(timeout_s),
            float(self.eps),
            mode,
        )
        inst.set_limits(self.q_lo.copy(), self.q_hi.copy())
        inst.set_random_seed(int(rng_seed))
        return inst

    def fk(self, q: np.ndarray) -> np.ndarray:
        """Compute canonical `T_{panda_link0 <- panda_hand_tcp}` via Pinocchio."""
        inst = self._speed_pool.get()
        try:
            return np.asarray(inst.fk(np.asarray(q, dtype=float).reshape(7)), dtype=float)
        finally:
            self._speed_pool.put(inst)

    def _is_valid(
        self,
        q: np.ndarray,
        collision_fn: Callable[[np.ndarray], bool] | None,
    ) -> bool:
        if q is None or q.shape != (7,) or not np.all(np.isfinite(q)):
            return False
        if np.any(q < self.q_lo - 1e-6) or np.any(q > self.q_hi + 1e-6):
            return False
        if collision_fn is not None and bool(collision_fn(q)):
            return False
        return True

    def solve(
        self,
        T_base_tcp: np.ndarray,
        q_seed: np.ndarray | None = None,
        *,
        check_collision: bool = True,
        collision_fn: Callable[[np.ndarray], bool] | None = None,
        allow_branch_jump: bool = False,
    ) -> np.ndarray | None:
        """Solve IK for `T_base_tcp` using Speed-first + Distance fallback + collision filtering."""
        T = np.asarray(T_base_tcp, dtype=float).reshape(4, 4)
        seed = Q_READY.copy() if q_seed is None else np.asarray(q_seed, dtype=float).reshape(7)
        seed = np.clip(seed, self.q_lo, self.q_hi)
        col_fn = (collision_fn if collision_fn is not None else self.collision_fn) if check_collision else None

        # Stage 1: Speed mode (sub-ms typical)
        s_inst = self._speed_pool.get()
        try:
            ok, sols, _errs = s_inst.solve_all(T, seed)
        finally:
            self._speed_pool.put(s_inst)

        if ok and sols:
            valid = [np.asarray(q, dtype=float) for q in sols if self._is_valid(np.asarray(q, dtype=float), col_fn)]
            if valid:
                best = min(valid, key=lambda q: float(np.max(np.abs(q - seed))))
                if allow_branch_jump or float(np.max(np.abs(best - seed))) <= self.max_branch_jump:
                    return best

        # Stage 2: Distance mode (explores full budget for closest collision-free solution)
        d_inst = self._dist_pool.get()
        try:
            ok, sols, _errs = d_inst.solve_all(T, seed)
        finally:
            self._dist_pool.put(d_inst)

        if not ok or not sols:
            return None
        valid = [np.asarray(q, dtype=float) for q in sols if self._is_valid(np.asarray(q, dtype=float), col_fn)]
        if not valid:
            return None
        best = min(valid, key=lambda q: float(np.max(np.abs(q - seed))))
        if (not allow_branch_jump) and float(np.max(np.abs(best - seed))) > self.max_branch_jump:
            return None
        return best

    def solve_many(
        self,
        Ts_base_tcp: list[np.ndarray] | np.ndarray,
        q_seed: np.ndarray | None = None,
        *,
        check_collision: bool = True,
        collision_fn: Callable[[np.ndarray], bool] | None = None,
        allow_branch_jump: bool = True,
    ) -> list[np.ndarray | None]:
        """Batch-solve multiple target poses across the persistent `pin_ik` worker pool."""
        Ts = [np.asarray(T, dtype=float).reshape(4, 4) for T in Ts_base_tcp]
        if not Ts:
            return []
        if len(Ts) == 1 or self._pool_size == 1:
            return [
                self.solve(
                    T,
                    q_seed,
                    check_collision=check_collision,
                    collision_fn=collision_fn,
                    allow_branch_jump=allow_branch_jump,
                )
                for T in Ts
            ]
        with ThreadPoolExecutor(max_workers=self._pool_size) as ex:
            futs = [
                ex.submit(
                    self.solve,
                    T,
                    q_seed,
                    check_collision=check_collision,
                    collision_fn=collision_fn,
                    allow_branch_jump=allow_branch_jump,
                )
                for T in Ts
            ]
            return [f.result() for f in futs]


class UltraLaViRAPinIK:
    """Drop-in `ra._IK` backend for `ultra-lavira-code` backed by `PinIKSolver` + `SafetyLayer`.

    Accepts `ultra-lavira` world-frame virtual-link6 transforms `T_world_vlink` and delegates to
    canonical `PinIKSolver` without modifying any file inside `third_party/ultra-lavira-code`.
    """

    def __init__(
        self,
        solver: PinIKSolver,
        *,
        table_z_in_base: float = 0.0,
        tcp_offset: float = DEFAULT_TCP_OFFSET,
        safety_layer=None,
    ):
        self.solver = solver
        self.table_z_in_base = float(table_z_in_base)
        self.tcp_offset = float(tcp_offset)
        self.safety_layer = safety_layer
        self.calls = 0

    def _safety_collision(self, arm: str):
        if self.safety_layer is None:
            return None

        def _collides(q: np.ndarray) -> bool:
            if self.safety_layer.table_clearance_margin(arm, q) < 0.0:
                return True
            _, why = self.safety_layer.filter({arm: q}, {arm: q})
            return bool(why)

        return _collides

    def solve(self, arm: str, T_world_vlink: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
        self.calls += 1
        T_base_tcp = world_vlink_to_base_tcp(
            T_world_vlink,
            table_z_in_base=self.table_z_in_base,
            tcp_offset=self.tcp_offset,
        )
        return self.solver.solve(
            T_base_tcp,
            q_seed=seed,
            check_collision=self.safety_layer is not None,
            collision_fn=self._safety_collision(arm),
            allow_branch_jump=True,
        )

    def solve_many(
        self,
        arm: str,
        Ts_world_vlink: np.ndarray | list[np.ndarray],
        seed: np.ndarray,
    ) -> list[np.ndarray | None]:
        self.calls += len(Ts_world_vlink)
        Ts_base_tcp = [
            world_vlink_to_base_tcp(
                T,
                table_z_in_base=self.table_z_in_base,
                tcp_offset=self.tcp_offset,
            )
            for T in Ts_world_vlink
        ]
        return self.solver.solve_many(
            Ts_base_tcp,
            q_seed=seed,
            check_collision=self.safety_layer is not None,
            collision_fn=self._safety_collision(arm),
            allow_branch_jump=True,
        )
