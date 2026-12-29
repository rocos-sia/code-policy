"""RSI V10. Isaac and MuJoCo evidence have disjoint readers."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BACKEND = "mujoco_equiv_non_leaderboard"
MODES = dict(offline=0.0, slow=0.125, medium=0.25, realtime=1.0)
METHODS = (
    "brain_only_sync",
    "brain_plus_static_cerebellum",
    "brain_plus_evolved_cerebellum",
    "cerebellum_autonomous_no_online_brain",
)
ABLATION = "evolved_without_descent_guard"
TASKS = ("M1", "M2", "M3", "M4", "M5")
LIB = ROOT / "skill_library/v9_1/v9-1-20261228-2150"
