"""Geometry-first Real2Sim object MJCF generator.

Handles single-view RGB-D back-side occlusion pragmatically for rock-solid MuJoCo physics:
  1. Solid objects (`box`, `cylinder`): 2.5D watertight primitives anchored cleanly on `table_height_m`.
  2. Hollow open-top containers (`hollow_cylinder`: cups, bowls, mugs): procedurally builds a
     watertight bottom disk + N-segment ring wall boxes so MuJoCo accurately simulates BOTH
     rim grasping and side grasping without unstable thin-shell point clouds.
  3. Dual-layer geometry output:
       - `contact_geometry`: fine multi-box / primitive contact geoms for MuJoCo physics.
       - `global_collision`: conservatively inflated bounding envelope for collision-free planning.
  4. Optional convex-decomposition mesh path (via `trimesh` / `coacd` when explicitly requested).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from franka_rsi.core.types import ObjectNode

# Conservative physical priors used ONLY in simulation when `mass` / `friction` are unknown (`None`).
DEFAULT_PRIORS: dict[str, tuple[float, tuple[float, float, float]]] = {
    # geometry_kind -> (default_mass_kg, (sliding_fric, torsional_fric, rolling_fric))
    "hollow_cylinder": (0.18, (0.65, 0.01, 0.002)),
    "cylinder": (0.20, (0.65, 0.01, 0.002)),
    "box": (0.15, (0.65, 0.01, 0.002)),
    "mesh": (0.20, (0.65, 0.01, 0.002)),
}

COLOR_RGBA: dict[str, tuple[float, float, float, float]] = {
    "red": (0.85, 0.22, 0.20, 1.0),
    "orange": (0.93, 0.48, 0.14, 1.0),
    "yellow": (0.92, 0.80, 0.18, 1.0),
    "green": (0.20, 0.72, 0.34, 1.0),
    "blue": (0.20, 0.46, 0.86, 1.0),
    "purple": (0.58, 0.30, 0.78, 1.0),
    "pink": (0.90, 0.45, 0.65, 1.0),
    "white": (0.90, 0.90, 0.90, 1.0),
    "black": (0.18, 0.18, 0.20, 1.0),
    "grey": (0.55, 0.55, 0.58, 1.0),
    "unknown": (0.35, 0.60, 0.75, 1.0),
}


@dataclass(frozen=True)
class BuiltObjectXML:
    object_id: str
    body_xml: str
    global_collision_xml: str
    contact_geometry_xml: str
    mass_kg: float
    friction: tuple[float, float, float]


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.6f}" for v in vals)


def _rgba_for(obj: ObjectNode, *, is_obstacle: bool = False) -> tuple[float, float, float, float]:
    if is_obstacle:
        return (0.45, 0.48, 0.52, 0.95)
    color = str((obj.extra or {}).get("color", "unknown")).lower()
    return COLOR_RGBA.get(color, COLOR_RGBA["unknown"])


def _resolve_physics(obj: ObjectNode) -> tuple[float, tuple[float, float, float]]:
    default_mass, default_fric = DEFAULT_PRIORS.get(obj.geometry, (0.18, (0.65, 0.01, 0.002)))
    mass = default_mass if obj.mass is None else max(0.01, float(obj.mass))
    if obj.friction is None:
        fric = default_fric
    elif isinstance(obj.friction, (list, tuple)) and len(obj.friction) == 3:
        fric = (float(obj.friction[0]), float(obj.friction[1]), float(obj.friction[2]))
    else:
        mu = max(0.05, float(obj.friction))
        fric = (mu, 0.01, 0.002)
    return mass, fric


def _hollow_cylinder_geoms(
    obj_id: str,
    outer_radius: float,
    height: float,
    wall_thickness: float,
    mass: float,
    fric: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    n_segments: int = 12,
) -> list[str]:
    """Generate a watertight parametric cup/bowl: bottom disk + `n_segments` wall boxes."""
    r_out = max(0.020, float(outer_radius))
    h = max(0.020, float(height))
    wt = float(np.clip(wall_thickness, 0.003, 0.35 * r_out))
    base_t = min(0.008, 0.25 * h)
    wall_h = max(0.010, h - base_t)

    # Bottom disk rests at z = -h/2 .. -h/2 + base_t
    z_bot = -0.5 * h + 0.5 * base_t
    # Ring walls rest from -h/2 + base_t .. +h/2
    z_wall = -0.5 * h + base_t + 0.5 * wall_h
    r_mid = r_out - 0.5 * wt
    # Slight tangential overlap (1.06x) seals adjacent segments with zero gaps
    seg_len = 2.0 * r_mid * math.tan(math.pi / n_segments) * 1.06

    bot_mass = 0.35 * mass
    seg_mass = (0.65 * mass) / n_segments
    fric_s = _fmt_vec(fric)
    rgba_s = _fmt_vec(rgba)
    condim = "4"
    prio_attr = ' priority="1"' if fric[0] < 0.6 else ""

    lines = [
        f'  <geom name="{obj_id}_bottom" type="cylinder" '
        f'pos="0 0 {z_bot:.6f}" size="{r_out:.6f} {0.5 * base_t:.6f}" '
        f'mass="{bot_mass:.6f}" friction="{fric_s}" condim="{condim}"{prio_attr} '
        f'solref="0.008 1" solimp="0.95 0.99 0.001" rgba="{rgba_s}"/>'
    ]
    for i in range(n_segments):
        ang = 2.0 * math.pi * i / n_segments
        cx = r_mid * math.cos(ang)
        cy = r_mid * math.sin(ang)
        # Rotate box so its X axis is radial (thickness wt) and Y axis is tangential (length seg_len)
        qw = math.cos(0.5 * ang)
        qz = math.sin(0.5 * ang)
        lines.append(
            f'  <geom name="{obj_id}_wall_{i:02d}" type="box" '
            f'pos="{cx:.6f} {cy:.6f} {z_wall:.6f}" quat="{qw:.6f} 0 0 {qz:.6f}" '
            f'size="{0.5 * wt:.6f} {0.5 * seg_len:.6f} {0.5 * wall_h:.6f}" '
            f'mass="{seg_mass:.6f}" friction="{fric_s}" condim="{condim}"{prio_attr} '
            f'solref="0.008 1" solimp="0.95 0.99 0.001" rgba="{rgba_s}"/>'
        )
    return lines


def build_object_mjcf(
    obj: ObjectNode,
    *,
    is_obstacle: bool = False,
    global_inflate_m: float = 0.012,
    hollow_segments: int = 12,
) -> BuiltObjectXML:
    """Build contact + global collision MJCF snippets for a single `ObjectNode`."""
    dx, dy, dz = [max(0.008, float(v)) for v in obj.dimensions[:3]]
    pos = obj.pose_wxyz[:3]
    quat = obj.pose_wxyz[3:7]
    mass, fric = _resolve_physics(obj)
    rgba = _rgba_for(obj, is_obstacle=is_obstacle)
    fric_s = _fmt_vec(fric)
    rgba_s = _fmt_vec(rgba)

    prio_attr = ' priority="1"' if obj.friction is not None else ""
    if obj.geometry == "hollow_cylinder":
        r_out = 0.25 * (dx + dy)
        wt = float(obj.wall_thickness) if obj.wall_thickness is not None else 0.005
        contact_lines = _hollow_cylinder_geoms(
            obj.id, r_out, dz, wt, mass, fric, rgba, n_segments=hollow_segments
        )
        global_geom = (
            f'<geom name="{obj.id}_global_env" type="cylinder" '
            f'pos="{_fmt_vec(pos)}" quat="{_fmt_vec(quat)}" '
            f'size="{r_out + global_inflate_m:.6f} {0.5 * dz + global_inflate_m:.6f}" '
            f'contype="0" conaffinity="0" group="4" rgba="1 0.2 0.2 0.18"/>'
        )
    elif obj.geometry == "cylinder":
        r_out = 0.25 * (dx + dy)
        contact_lines = [
            f'  <geom name="{obj.id}_geom" type="cylinder" '
            f'size="{r_out:.6f} {0.5 * dz:.6f}" '
            f'mass="{mass:.6f}" friction="{fric_s}" condim="4"{prio_attr} '
            f'solref="0.008 1" solimp="0.95 0.99 0.001" rgba="{rgba_s}"/>'
        ]
        global_geom = (
            f'<geom name="{obj.id}_global_env" type="cylinder" '
            f'pos="{_fmt_vec(pos)}" quat="{_fmt_vec(quat)}" '
            f'size="{r_out + global_inflate_m:.6f} {0.5 * dz + global_inflate_m:.6f}" '
            f'contype="0" conaffinity="0" group="4" rgba="1 0.2 0.2 0.18"/>'
        )
    else:
        # Solid 2.5D box (also default safe fallback when mesh_path is absent)
        contact_lines = [
            f'  <geom name="{obj.id}_geom" type="box" '
            f'size="{0.5 * dx:.6f} {0.5 * dy:.6f} {0.5 * dz:.6f}" '
            f'mass="{mass:.6f}" friction="{fric_s}" condim="4"{prio_attr} '
            f'solref="0.008 1" solimp="0.95 0.99 0.001" rgba="{rgba_s}"/>'
        ]
        global_geom = (
            f'<geom name="{obj.id}_global_env" type="box" '
            f'pos="{_fmt_vec(pos)}" quat="{_fmt_vec(quat)}" '
            f'size="{0.5 * dx + global_inflate_m:.6f} {0.5 * dy + global_inflate_m:.6f} {0.5 * dz + global_inflate_m:.6f}" '
            f'contype="0" conaffinity="0" group="4" rgba="1 0.2 0.2 0.18"/>'
        )

    joint_line = "" if is_obstacle else f'  <freejoint name="{obj.id}_freejoint"/>\n'
    body_lines = [
        f'<body name="{obj.id}" pos="{_fmt_vec(pos)}" quat="{_fmt_vec(quat)}">',
        *([] if not joint_line else [joint_line.rstrip("\n")]),
        *contact_lines,
        "</body>",
    ]
    body_xml = "\n".join(body_lines)
    contact_xml = "\n".join(contact_lines)
    return BuiltObjectXML(
        object_id=obj.id,
        body_xml=body_xml,
        global_collision_xml=global_geom,
        contact_geometry_xml=contact_xml,
        mass_kg=mass,
        friction=fric,
    )


def build_object_file_xml(built: BuiltObjectXML) -> str:
    """Wrap a built object snippet as a standalone inspectable MJCF include file."""
    return f"<mujoco>\n  <worldbody>\n{built.body_xml}\n  </worldbody>\n</mujoco>\n"


def maybe_decompose_convex_mesh(mesh_path: str | Path, out_dir: str | Path) -> list[Path]:
    """Optional CoACD convex decomposition hook (used on demand for complex non-primitive meshes)."""
    try:
        import coacd  # type: ignore[import-not-found]
        import trimesh
    except ImportError as exc:
        raise RuntimeError("CoACD convex decomposition requires `coacd` and `trimesh` installed") from exc

    mesh = trimesh.load(str(mesh_path), force="mesh")
    coacd_mesh = coacd.Mesh(mesh.vertices, mesh.faces)
    parts = coacd.run_coacd(coacd_mesh)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, (vs, fs) in enumerate(parts):
        p = out / f"part_{i:02d}.obj"
        trimesh.Trimesh(vs, fs).export(str(p))
        paths.append(p)
    return paths
