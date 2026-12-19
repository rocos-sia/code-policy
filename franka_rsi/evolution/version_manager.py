"""SQLite + Git-ready versioned skill library and lineage manager (`skill_registry.db`).

Hardening guarantees (P2-02, P1-07):
  - Numeric version parsing (`10.0 > 9.0 > 2.0 > 1.0`) and stable active version selection across restarts.
  - `sync_from_disk()` never clobbers `updated_at` or `status` of already-indexed versions.
  - Strict skill-name validation preventing directory traversal.
  - Task-aware retrieval (`retrieve_for_task`: `grasp` | `push` | `place`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import sqlite3
import time
import tempfile
from contextlib import nullcontext, suppress
from typing import Any

from franka_rsi.core.types import ObjectNode, SceneGraph

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILL_LIB_DIR = REPO_ROOT / "skill_library"
_VALID_SKILL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")


def parse_version_tuple(version: str) -> tuple[int, ...]:
    parts: list[int] = []
    for tok in str(version).strip().lstrip("v").split("."):
        try:
            parts.append(int(tok))
        except ValueError:
            parts.append(0)
    return tuple(parts or [0])


def validate_skill_name(skill_name: str) -> str:
    s = str(skill_name).strip()
    if not _VALID_SKILL_NAME_RE.match(s):
        raise ValueError(f"Invalid skill_name {skill_name!r}: must match ^[A-Za-z][A-Za-z0-9_-]{{0,63}}$")
    return s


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


# Only legacy seed manifests lack an explicit task. Never infer a new
# candidate's task from a name proposed by the policy generator.
_SEED_TASKS = {"grasp_top": "grasp", "grasp_rim": "grasp", "push": "push", "place": "place"}


class TaskConflict(ValueError):
    pass


def _check_task(conn, name, task):
    if task not in ("grasp", "push", "place") or _SEED_TASKS.get(name, task) != task:
        raise TaskConflict(f"Invalid task for skill {name}: {task}")
    rows = conn.execute("SELECT preconditions_json FROM skills WHERE skill_name=?", (name,))
    for row in rows:
        previous = json.loads(row[0]).get("task_type", _SEED_TASKS.get(name, "grasp"))
        if previous != task:
            raise TaskConflict(f"Skill {name} already belongs to task {previous}")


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
        """Index new `manifest.json` + `policy.py` folders without clobbering existing active timestamps/statuses."""
        count = 0
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for category_dir, category in (("primitives", "primitive"), ("composites", "composite")):
                base = self.library_dir / category_dir
                if not base.is_dir():
                    continue
                for manifest_path in sorted(base.glob("*/manifest.json")):
                    if (manifest_path.parent / ".publishing").exists():
                        # Crash between filesystem rename and SQLite commit. Never import an orphan.
                        if not conn.execute(
                            "SELECT 1 FROM skills WHERE manifest_path=?", (str(manifest_path),)
                        ).fetchone():
                            continue
                        (manifest_path.parent / ".publishing").unlink(missing_ok=True)
                    policy_path = manifest_path.parent / "policy.py"
                    if not policy_path.is_file():
                        continue
                    m = json.loads(manifest_path.read_text(encoding="utf-8"))
                    self._upsert_manifest(
                        m,
                        policy_path,
                        manifest_path,
                        default_category=category,
                        conn=conn,
                        status=m.get("status", "active"),
                        preserve_existing_state=True,
                    )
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
        preserve_existing_state: bool = False,
        conn: sqlite3.Connection,
    ) -> None:
        metrics = m.get("metrics") or {}
        lineage = m.get("lineage") or {}
        skill_name = validate_skill_name(str(m["skill_name"]))
        version = str(m.get("version", "1.0"))
        pre = dict(m.get("preconditions", {}))
        pre.setdefault("task_type", _SEED_TASKS.get(skill_name, "grasp"))
        # Called inside BEGIN IMMEDIATE for both publication and disk import.
        _check_task(conn, skill_name, pre["task_type"])
        sql = """
            INSERT INTO skills (
                skill_name, version, category, description, code_path, manifest_path,
                preconditions_json, postconditions_json, sim_success_rate, real_success_rate,
                total_trials, parent_version, status, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        if preserve_existing_state:
            sql += " ON CONFLICT(skill_name, version) DO NOTHING"
        conn.execute(
            sql,
            (
                skill_name,
                version,
                str(m.get("category", default_category)),
                str(m.get("description", "")),
                str(policy_path.resolve()),
                str(manifest_path.resolve()),
                json.dumps(pre, ensure_ascii=False),
                json.dumps(m.get("postconditions", []), ensure_ascii=False),
                float(metrics.get("simulation_success_rate") or 0.0),
                metrics.get("real_success_rate"),
                int(metrics.get("total_trials") or 0),
                lineage.get("parent"),
                status,
                time.time(),
            ),
        )

    def _row_to_record(self, row: sqlite3.Row) -> SkillRecord:
        return SkillRecord(
            skill_name=row["skill_name"],
            version=row["version"],
            category=row["category"],
            description=row["description"],
            code_path=row["code_path"],
            manifest_path=row["manifest_path"],
            preconditions={
                "task_type": _SEED_TASKS.get(row["skill_name"], "grasp"),
                **json.loads(row["preconditions_json"]),
            },
            postconditions=json.loads(row["postconditions_json"]),
            sim_success_rate=float(row["sim_success_rate"]),
            real_success_rate=row["real_success_rate"],
            total_trials=int(row["total_trials"]),
            parent_version=row["parent_version"],
            status=row["status"],
        )

    def list_skills(self, *, active_only: bool = True) -> list[SkillRecord]:
        q = "SELECT * FROM skills" + (" WHERE status = 'active'" if active_only else "")
        with self._connect() as conn:
            recs = [self._row_to_record(r) for r in conn.execute(q).fetchall()]
        recs.sort(key=lambda r: (r.skill_name, parse_version_tuple(r.version)))
        return recs

    def get_skill(self, skill_name: str, version: str | None = None) -> SkillRecord | None:
        with self._connect() as conn:
            if version is not None:
                row = conn.execute(
                    "SELECT * FROM skills WHERE skill_name=? AND version=?",
                    (skill_name, version),
                ).fetchone()
                return None if row is None else self._row_to_record(row)
            rows = conn.execute(
                "SELECT * FROM skills WHERE skill_name=? AND status='active'",
                (skill_name,),
            ).fetchall()
        if not rows:
            return None
        # Numeric semantic version ordering ensures stable active selection across restarts (v10.0 > v9.0 > v2.0)
        rows.sort(key=lambda r: (parse_version_tuple(r["version"]), float(r["updated_at"])), reverse=True)
        return self._row_to_record(rows[0])

    def next_version(self, skill_name: str) -> str:
        with self._connect() as conn:
            rows = conn.execute("SELECT version FROM skills WHERE skill_name=?", (skill_name,)).fetchall()
        if not rows:
            return "1.0"
        max_major = max(parse_version_tuple(r["version"])[0] for r in rows)
        return f"{max_major + 1}.0"

    def accepts_task(self, name: str, task: str) -> bool:
        with self._connect() as conn:
            try:
                _check_task(conn, name, task)
            except TaskConflict:
                return False
            return True

    def register_evolved_skill(
        self,
        *,
        skill_name: str,
        version: str | None = None,
        category: str,
        description: str,
        code: str,
        preconditions: dict[str, Any],
        postconditions: list[str],
        sim_success_rate: float,
        total_trials: int,
        parent_version: str | None = None,
        notes: str = "",
        status: str = "active",
        publish_lock=None,
        cancel_event=None,
    ) -> SkillRecord:
        """Persist a verified evolved skill (keeping parent history intact) and index in SQLite."""
        safe_name = validate_skill_name(skill_name)
        preconditions = {"task_type": "grasp", **preconditions}
        sub = "composites" if category == "composite" else "primitives"
        base = self.library_dir / sub
        base.mkdir(parents=True, exist_ok=True)
        if base.is_symlink():
            raise ValueError("Skill category directory must not be a symlink")
        with tempfile.TemporaryDirectory(dir=self.library_dir) as tmp, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            versions = {
                row[0] for row in conn.execute("SELECT version FROM skills WHERE skill_name=?", (safe_name,))
            }
            if version is None:
                major = max((parse_version_tuple(v)[0] for v in versions), default=0)
                version = f"{major + 1}.0"
            if not re.fullmatch(r"(0|[1-9]\d*)(\.(0|[1-9]\d*))*", version):
                raise ValueError("Invalid numeric version")
            folder = safe_name if version == "1.0" else f"{safe_name}_v{version.replace('.', '_')}"
            final = base / folder
            if version in versions or final.exists() or final.is_symlink():
                raise FileExistsError(f"Immutable skill version: {safe_name} {version}")
            manifest = {
                "skill_name": safe_name,
                "version": version,
                "status": status,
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
            stage = Path(tmp) / "skill"
            stage.mkdir()
            (stage / ".publishing").touch()
            (stage / "policy.py").write_text(code, encoding="utf-8")
            (stage / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
            )
            self._upsert_manifest(
                manifest,
                final / "policy.py",
                final / "manifest.json",
                default_category=category,
                status=status,
                conn=conn,
            )
            with publish_lock if publish_lock is not None else nullcontext():
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Skill publication cancelled")
                stage.rename(final)
                try:
                    conn.commit()
                except BaseException:
                    final.rename(stage)
                    raise
            # If cleanup fails, sync_from_disk verifies the committed row on restart.
            with suppress(OSError):
                (final / ".publishing").unlink(missing_ok=True)
        rec = self.get_skill(safe_name, version)
        assert rec is not None
        return rec

    def retrieve_for_task(self, scene: SceneGraph, target_id: str, task_type: str = "grasp") -> list[SkillRecord]:
        """Retrieve active skills matching `task_type` (`grasp` | `push` | `place`)."""
        t = str(task_type).lower()
        if t not in ("push", "place", "grasp"):
            return []
        obj: ObjectNode | None = next((o for o in scene.objects if o.id == target_id), None)
        if obj is None:
            return []

        min_w = min(float(obj.dimensions[0]), float(obj.dimensions[1]))
        is_hollow = bool(obj.hollow or obj.geometry == "hollow_cylinder")
        near_obstacle = _is_near_obstacle(obj, scene.obstacles, clearance_m=0.06)

        # Deduplicate to latest active version per skill_name
        latest_by_name: dict[str, SkillRecord] = {}
        for sk in self.list_skills(active_only=True):
            pre = sk.preconditions
            if pre.get("task_type") != t or _SEED_TASKS.get(sk.skill_name, t) != t:
                continue
            if pre.get("specialized_for", scene.scene_id) != scene.scene_id:
                continue
            prev = latest_by_name.get(sk.skill_name)
            if prev is None or parse_version_tuple(sk.version) >= parse_version_tuple(prev.version):
                latest_by_name[sk.skill_name] = sk

        scored: list[tuple[float, SkillRecord]] = []
        for sk in latest_by_name.values():
            pre = sk.preconditions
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

    def retrieve_for_grasp(self, scene: SceneGraph, target_id: str) -> list[SkillRecord]:
        return self.retrieve_for_task(scene, target_id, "grasp")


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
