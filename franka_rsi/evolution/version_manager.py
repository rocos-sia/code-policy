"""SQLite + Git-ready versioned skill library and lineage manager (`skill_registry.db`)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

from franka_rsi.core.types import ObjectNode, SceneGraph

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILL_LIB_DIR = REPO_ROOT / "skill_library"


@dataclass
class SkillRecord:
    skill_name: str
    version: str
    category: str
    description: str
    code_path: str
    manifest_path: str
    preconditions: dict[str, Any]
    postconditions: list[str]
    sim_success_rate: float
    real_success_rate: float | None
    total_trials: int
    parent_version: str | None
    status: str

    def read_code(self) -> str:
        return Path(self.code_path).read_text(encoding="utf-8")


class SkillRegistry:
    """Manages versioned skills in `skill_library/` backed by SQLite `skill_registry.db`."""

    def __init__(self, library_dir: str | Path = DEFAULT_SKILL_LIB_DIR):
        self.library_dir = Path(library_dir).resolve()
        self.library_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.library_dir / "skill_registry.db"
        self._init_db()
        self.sync_from_disk()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS skills (
                    skill_name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    category TEXT NOT NULL,
                    description TEXT NOT NULL,
                    code_path TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    preconditions_json TEXT NOT NULL,
                    postconditions_json TEXT NOT NULL,
                    sim_success_rate REAL NOT NULL DEFAULT 0.0,
                    real_success_rate REAL,
                    total_trials INTEGER NOT NULL DEFAULT 0,
                    parent_version TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (skill_name, version)
                )
                """
            )
            conn.commit()

    def sync_from_disk(self) -> int:
        """Index all `manifest.json` + `policy.py` folders under `primitives/` and `composites/`."""
        count = 0
        for category_dir, category in (("primitives", "primitive"), ("composites", "composite")):
            base = self.library_dir / category_dir
            if not base.is_dir():
                continue
            for manifest_path in sorted(base.glob("*/manifest.json")):
                policy_path = manifest_path.parent / "policy.py"
                if not policy_path.is_file():
                    continue
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._upsert_manifest(m, policy_path, manifest_path, default_category=category)
                count += 1
        return count

    def _upsert_manifest(
        self,
        m: dict[str, Any],
        policy_path: Path,
        manifest_path: Path,
        *,
        default_category: str = "primitive",
        status: str = "active",
    ) -> None:
        metrics = m.get("metrics") or {}
        lineage = m.get("lineage") or {}
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO skills (
                    skill_name, version, category, description, code_path, manifest_path,
                    preconditions_json, postconditions_json, sim_success_rate, real_success_rate,
                    total_trials, parent_version, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(skill_name, version) DO UPDATE SET
                    description=excluded.description,
                    code_path=excluded.code_path,
                    manifest_path=excluded.manifest_path,
                    preconditions_json=excluded.preconditions_json,
                    postconditions_json=excluded.postconditions_json,
                    sim_success_rate=excluded.sim_success_rate,
                    real_success_rate=excluded.real_success_rate,
                    total_trials=excluded.total_trials,
                    parent_version=excluded.parent_version,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    str(m["skill_name"]),
                    str(m.get("version", "1.0")),
                    str(m.get("category", default_category)),
                    str(m.get("description", "")),
                    str(policy_path.resolve()),
                    str(manifest_path.resolve()),
                    json.dumps(m.get("preconditions", {}), ensure_ascii=False),
                    json.dumps(m.get("postconditions", []), ensure_ascii=False),
                    float(metrics.get("simulation_success_rate") or 0.0),
                    metrics.get("real_success_rate"),
                    int(metrics.get("total_trials") or 0),
                    lineage.get("parent"),
                    status,
                    time.time(),
                ),
            )
            conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> SkillRecord:
        return SkillRecord(
            skill_name=row["skill_name"],
            version=row["version"],
            category=row["category"],
            description=row["description"],
            code_path=row["code_path"],
            manifest_path=row["manifest_path"],
            preconditions=json.loads(row["preconditions_json"]),
            postconditions=json.loads(row["postconditions_json"]),
            sim_success_rate=float(row["sim_success_rate"]),
            real_success_rate=row["real_success_rate"],
            total_trials=int(row["total_trials"]),
            parent_version=row["parent_version"],
            status=row["status"],
        )

    def list_skills(self, *, active_only: bool = True) -> list[SkillRecord]:
        q = "SELECT * FROM skills" + (" WHERE status = 'active'" if active_only else "") + " ORDER BY skill_name, version"
        with self._connect() as conn:
            return [self._row_to_record(r) for r in conn.execute(q).fetchall()]

    def get_skill(self, skill_name: str, version: str | None = None) -> SkillRecord | None:
        with self._connect() as conn:
            if version is not None:
                row = conn.execute(
                    "SELECT * FROM skills WHERE skill_name=? AND version=?",
                    (skill_name, version),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM skills WHERE skill_name=? AND status='active' ORDER BY updated_at DESC LIMIT 1",
                    (skill_name,),
                ).fetchone()
        return None if row is None else self._row_to_record(row)

    def register_evolved_skill(
        self,
        *,
        skill_name: str,
        version: str,
        category: str,
        description: str,
        code: str,
        preconditions: dict[str, Any],
        postconditions: list[str],
        sim_success_rate: float,
        total_trials: int,
        parent_version: str | None = None,
        notes: str = "",
    ) -> SkillRecord:
        """Persist a verified evolved skill (keeping parent history intact) and index in SQLite."""
        sub = "composites" if category == "composite" else "primitives"
        folder_name = skill_name if version == "1.0" else f"{skill_name}_v{version.replace('.', '_')}"
        skill_dir = self.library_dir / sub / folder_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        policy_path = skill_dir / "policy.py"
        manifest_path = skill_dir / "manifest.json"

        policy_path.write_text(code, encoding="utf-8")
        manifest = {
            "skill_name": skill_name,
            "version": version,
            "category": category,
            "description": description,
            "preconditions": preconditions,
            "postconditions": postconditions,
            "metrics": {
                "simulation_success_rate": round(float(sim_success_rate), 4),
                "real_success_rate": None,
                "total_trials": int(total_trials),
            },
            "lineage": {
                "parent": parent_version,
                "notes": notes,
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._upsert_manifest(manifest, policy_path, manifest_path, default_category=category, status="active")
        rec = self.get_skill(skill_name, version)
        assert rec is not None
        return rec

    def retrieve_for_grasp(self, scene: SceneGraph, target_id: str) -> list[SkillRecord]:
        """Rank active skills whose geometric preconditions match `target_id` in `scene`."""
        obj: ObjectNode | None = next((o for o in scene.objects if o.id == target_id), None)
        if obj is None:
            return []

        min_w = min(float(obj.dimensions[0]), float(obj.dimensions[1]))
        is_hollow = bool(obj.hollow or obj.geometry == "hollow_cylinder")
        near_obstacle = _is_near_obstacle(obj, scene.obstacles, clearance_m=0.06)

        scored: list[tuple[float, SkillRecord]] = []
        for sk in self.list_skills(active_only=True):
            if sk.skill_name in ("place", "push"):
                continue
            pre = sk.preconditions or {}
            score = 0.0
            if pre.get("near_obstacle") is True:
                if near_obstacle:
                    score += 3.0
                else:
                    continue
            if "hollow" in pre:
                if bool(pre["hollow"]) == is_hollow:
                    score += 2.0
                elif bool(pre["hollow"]) and not is_hollow:
                    continue
                elif not bool(pre["hollow"]) and is_hollow and min_w > float(pre.get("max_min_width_m", 0.068)):
                    continue
            if "max_min_width_m" in pre:
                if min_w <= float(pre["max_min_width_m"]):
                    score += 1.0
                else:
                    continue
            score += float(sk.sim_success_rate)
            scored.append((score, sk))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [sk for _s, sk in scored]


def _is_near_obstacle(obj: ObjectNode, obstacles: list[ObjectNode], clearance_m: float = 0.06) -> bool:
    if not obstacles:
        return False
    ox, oy = float(obj.pose_wxyz[0]), float(obj.pose_wxyz[1])
    orx, ory = 0.5 * float(obj.dimensions[0]), 0.5 * float(obj.dimensions[1])
    for obs in obstacles:
        bx, by = float(obs.pose_wxyz[0]), float(obs.pose_wxyz[1])
        brx, bry = 0.5 * float(obs.dimensions[0]), 0.5 * float(obs.dimensions[1])
        dx = max(0.0, abs(ox - bx) - (orx + brx))
        dy = max(0.0, abs(oy - by) - (ory + bry))
        if (dx * dx + dy * dy) ** 0.5 < clearance_m:
            return True
    return False
