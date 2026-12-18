"""Automatic Geometry-first Real2Sim MuJoCo scene generator.

Generates the standardized scene directory layout from a `SceneGraph`:
    <out_dir>/
        world.xml
        scene_graph.json
        robot/
            franka.xml
        objects/
            <obj_id>.xml
        collision/
            global_collision.xml
            contact_geometry.xml
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from franka_rsi.core.types import SceneGraph
from franka_rsi.real2sim.object_builder import build_object_file_xml, build_object_mjcf
from franka_rsi.sim.mujoco_env import MENAGERIE_PANDA_DIR, MENAGERIE_PANDA_XML


@dataclass(frozen=True)
class BuiltScene:
    scene_dir: Path
    world_xml: Path
    scene_graph_json: Path
    robot_xml: Path
    global_collision_xml: Path
    contact_geometry_xml: Path
    object_ids: list[str]
    obstacle_ids: list[str]


def _make_robot_xml_for_scene(dest_robot_xml: Path) -> None:
    """Create `robot/franka.xml` pointing meshdir to Menagerie assets and removing keyframe conflicts."""
    src_xml = MENAGERIE_PANDA_XML.read_text(encoding="utf-8")
    assets_abs = str((MENAGERIE_PANDA_DIR / "assets").resolve())
    # Point meshdir directly to vendored Menagerie assets so scenes work from any directory
    patched = src_xml.replace('meshdir="assets"', f'meshdir="{assets_abs}"', 1)
    # Remove `<keyframe>...</keyframe>` because adding freejoint objects changes total `nq`
    patched = re.sub(r"<keyframe>.*?</keyframe>", "", patched, flags=re.S)
    # Remove inner <option> so world.xml controls integrator/timestep cleanly
    patched = re.sub(r"<option[^/]*/>", "", patched)
    # Mount an eye-in-hand wrist camera on `hand` body looking down along hand +z toward the fingertips
    wrist_cam_tag = (
        '<camera name="cam_wrist_sim" pos="0.065 0.0 -0.010" '
        'xyaxes="0 -1 0 -0.92 0 -0.39" fovy="62"/>\n'
    )
    patched = patched.replace(
        '<body name="left_finger"',
        wrist_cam_tag + '                      <body name="left_finger"',
        1,
    )
    dest_robot_xml.parent.mkdir(parents=True, exist_ok=True)
    dest_robot_xml.write_text(patched, encoding="utf-8")


def build_mujoco_scene(
    scene_graph: SceneGraph,
    out_dir: str | Path,
    *,
    global_inflate_m: float = 0.012,
    hollow_segments: int = 12,
    timestep: float = 0.002,
    table_friction: tuple[float, float, float] = (0.7, 0.01, 0.002),
) -> BuiltScene:
    """Materialize a complete, loadable MuJoCo scene directory from `scene_graph`."""
    scene_dir = Path(out_dir).resolve()
    robot_dir = scene_dir / "robot"
    objects_dir = scene_dir / "objects"
    collision_dir = scene_dir / "collision"
    for d in (scene_dir, robot_dir, objects_dir, collision_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Save canonical scene_graph.json
    sg_path = scene_dir / "scene_graph.json"
    sg_path.write_text(scene_graph.to_json(indent=2), encoding="utf-8")

    # 2. Materialize robot/franka.xml referencing vendored Menagerie meshes
    robot_xml = robot_dir / "franka.xml"
    _make_robot_xml_for_scene(robot_xml)

    # 3. Build manipulable objects (with freejoint) and static obstacles (fixed in worldbody)
    object_bodies: list[str] = []
    global_envs: list[str] = []
    contact_snippets: list[str] = []
    object_ids: list[str] = []
    obstacle_ids: list[str] = []

    for obj in scene_graph.objects:
        built = build_object_mjcf(
            obj,
            is_obstacle=False,
            global_inflate_m=global_inflate_m,
            hollow_segments=hollow_segments,
        )
        (objects_dir / f"{obj.id}.xml").write_text(build_object_file_xml(built), encoding="utf-8")
        object_bodies.append(built.body_xml)
        global_envs.append(built.global_collision_xml)
        contact_snippets.append(f"<!-- {obj.id} -->\n{built.contact_geometry_xml}")
        object_ids.append(obj.id)

    for obs in scene_graph.obstacles:
        built = build_object_mjcf(
            obs,
            is_obstacle=True,
            global_inflate_m=global_inflate_m,
            hollow_segments=hollow_segments,
        )
        (objects_dir / f"{obs.id}.xml").write_text(build_object_file_xml(built), encoding="utf-8")
        object_bodies.append(built.body_xml)
        global_envs.append(built.global_collision_xml)
        contact_snippets.append(f"<!-- obstacle: {obs.id} -->\n{built.contact_geometry_xml}")
        obstacle_ids.append(obs.id)

    global_col_path = collision_dir / "global_collision.xml"
    global_col_path.write_text(
        "<mujoco>\n  <worldbody>\n" + "\n".join("    " + g for g in global_envs) + "\n  </worldbody>\n</mujoco>\n",
        encoding="utf-8",
    )

    contact_geom_path = collision_dir / "contact_geometry.xml"
    contact_geom_path.write_text(
        "<mujoco>\n  <worldbody>\n" + "\n".join(contact_snippets) + "\n  </worldbody>\n</mujoco>\n",
        encoding="utf-8",
    )

    # 4. Assemble world.xml in panda_link0 frame
    tz = float(scene_graph.table_height_m)
    tf_s = " ".join(f"{float(v):.6f}" for v in table_friction)
    bodies_block = "\n".join("    " + line for b in object_bodies for line in b.splitlines())
    global_block = "\n".join("    " + g for g in global_envs)

    world_xml_text = f"""<mujoco model="{scene_graph.scene_id}">
  <option timestep="{float(timestep):.6f}" integrator="implicitfast" cone="elliptic" impratio="10"/>

  <include file="robot/franka.xml"/>

  <statistic center="0.35 0 0.35" extent="1.0"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="135" elevation="-25"/>
  </visual>

  <asset>
    <texture type="2d" name="table_tex" builtin="checker" rgb1="0.46 0.49 0.54" rgb2="0.39 0.42 0.47" width="256" height="256"/>
    <material name="table_mat" texture="table_tex" texrepeat="8 8" reflectance="0.04"/>
  </asset>

  <worldbody>
    <light pos="0.45 0.15 1.8" dir="-0.1 -0.05 -1" diffuse="0.72 0.72 0.72" directional="true"/>
    <geom name="table_plane" type="plane" pos="0 0 {tz:.6f}" size="1.5 1.5 0.05"
          material="table_mat" friction="{tf_s}" condim="4"
          solref="0.008 1" solimp="0.95 0.99 0.001"/>
    <camera name="cam_head_sim" pos="1.18 0.0 {tz + 0.82:.6f}" xyaxes="0 1 0 -0.60 0 0.80" fovy="46"/>
    <camera name="cam_side_sim" pos="0.48 -0.92 {tz + 0.40:.6f}" xyaxes="1 0 0 0 0.34 0.94" fovy="45"/>
    <camera name="cam_top_sim" pos="0.46 0.0 {tz + 0.92:.6f}" xyaxes="0 1 0 -1 0 0" fovy="48"/>

    <!-- Global collision envelopes (group 4, non-contact visualization / planner reference) -->
{global_block}

    <!-- Dynamic objects & static obstacles -->
{bodies_block}
  </worldbody>
</mujoco>
"""
    world_xml_path = scene_dir / "world.xml"
    world_xml_path.write_text(world_xml_text, encoding="utf-8")

    return BuiltScene(
        scene_dir=scene_dir,
        world_xml=world_xml_path,
        scene_graph_json=sg_path,
        robot_xml=robot_xml,
        global_collision_xml=global_col_path,
        contact_geometry_xml=contact_geom_path,
        object_ids=object_ids,
        obstacle_ids=obstacle_ids,
    )
