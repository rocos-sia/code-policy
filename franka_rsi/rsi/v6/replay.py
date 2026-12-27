"""Read-only, chronological video replay of selected recorded Panda trajectories.

Run with MUJOCO_GL=egl. Only forward kinematics are used during playback.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from .lever_env import PHYSICS_HZ, POLICY_HZ, render_frames
from .protocol import LOG, digest, encode, guarded, name, read, rows, sha

_WIDTH, _HEIGHT = 1060, 600
_TEAL, _LIGHT, _GRAY, _RED = "#79edbe", "#f4f7fa", "#b0c0d0", "#ff956e"


def _chosen(episodes):
    """Select first occurrences, counting all attempts in each arm, including failures."""

    def matches(row):
        key = (row["split"], row["arm"])
        if key == ("train", "old"):
            yield "Old library"
        if key == ("train", "generic") and not row["safe_success"]:
            yield "Generic push failure"
        if key == ("publish", "candidate"):
            yield "Publication candidate"
        if key == ("cold", "new"):
            yield "Cold start"
        if key == ("b-acquire-train", "initial") and not row["safe_success"]:
            yield "Slider / initial failure"
        if key == ("b-release", "candidate"):
            yield "Slider / frozen candidate"
        if key == ("b-cold", "new"):
            yield "Slider / cold start"
        if row["split"] == "coupled":
            yield "Mechanical stop / " + row["arm"]
        if row["overload"]:
            yield "Force stop"

    seen, counts = set(), Counter()
    for idx, row in enumerate(episodes, 1):
        key = (row["split"], row["arm"])
        counts[key] += 1
        if not row.get("trace") or row["split"] == "regression":
            continue
        titles = [title for title in matches(row) if title not in seen]
        if titles:
            seen.update(titles)
            yield idx, row, counts[key], " / ".join(titles)


def _source(directory, manifest, row):
    split = name(row["split"])
    if row.get("p2"):
        cases = [row["case_spec"]]
        if (
            sha(directory / "episodes.jsonl")
            != read(directory / "stage.json")["episodes"]
        ):
            raise ValueError("changed episode archive")
    else:
        cases = read(directory / "splits" / f"{split}.json")
        if digest(cases) != manifest["splits"][split]:
            raise ValueError("Changed layout file")
    (layout,) = (case["layout"] for case in cases if case["id"] == row["case"])
    path = (directory / row["trace"]).resolve(strict=True)
    if path.parent != directory / "traces" or path.suffix != ".json":
        raise PermissionError("Replay requires an archived JSON trace")
    trace = read(path)
    if row["trace_sha256"] not in (sha(path), digest(trace)):
        raise ValueError("Trace digest mismatch")
    if sum(len(entry["forces_n"]) for entry in trace) != row["steps"]:
        raise ValueError("Missing physical samples")
    return layout, trace


@lru_cache
def _font(size, bold=False):
    from PIL import ImageFont

    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _overlay(image, clip, row, layout, step, angle, terminal):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (_WIDTH, _HEIGHT), "#111d2b")
    draw = ImageDraw.Draw(canvas)

    def title(x, y, value, size=16, color=_LIGHT, bold=False):
        draw.text((x, y), value, fill=color, font=_font(size, bold), anchor="lt")

    title(22, 18, clip["title"], 25, bold=True)
    title(743, 22, f"MuJoCo   /   Panda   /   {clip['version']}", 16, _GRAY)
    title(
        745, 85, f"{row['split'].upper()}   /   {row['arm'].upper()}", 16, _TEAL, True
    )
    title(745, 118, f"Layout  {row['case']}     Trial  {clip['attempt']}")
    title(745, 149, f"Teacher steps    {row['teacher_steps']}")
    draw.line((745, 190, 1035, 190), fill="#3d5061")
    if "axis" in layout or "slide_goal" in layout:
        title(745, 217, "Carriage position", 16, _GRAY)
        title(745, 247, f"{angle * 1000:+.1f} mm", 38, bold=True)
        title(
            745,
            310,
            f"Goal   {layout.get('slide_goal', layout['goal']) * 1000:+.1f} mm   ±5 mm",
            19,
            _TEAL,
        )
    else:
        title(745, 217, "Lever angle", 16, _GRAY)
        title(745, 247, f"{math.degrees(angle):+.1f}°", 38, bold=True)
        title(
            745, 310, f"Goal    {math.degrees(layout['goal']):+.1f}°   ±5°", 20, _TEAL
        )
    title(
        745, 354, f"Step    {step:4d} / {row['steps']}      {step / PHYSICS_HZ:.2f} s"
    )
    draw.line((745, 398, 1035, 398), fill="#3d5061")
    color = _TEAL if row["safe_success"] else _RED
    title(745, 424, "Episode outcome", 16, _GRAY)
    title(745, 456, row["reason"].replace("_", " ").upper(), 18, color, True)
    title(745, 493, f"Peak    {row['peak_n']:.2f} N    /    15 N limit")
    title(
        22,
        563,
        f"Recorded physics     /     Episode {clip['episode']}     /     "
        f"Marker replay at {POLICY_HZ} Hz     /     Host {clip['host']}",
        15,
        _GRAY,
    )
    if terminal:
        title(745, 563, "Final pose", 15, _GRAY)
    draw.rectangle((0, 540, int(_WIDTH * step / max(1, row["steps"])), 543), fill=_TEAL)
    frame = np.array(canvas)
    frame[60:540, :720] = image
    return frame.tobytes()


def _clip_frames(clip, layout, row, trace):
    step = 0
    render = render_frames
    if "slide_goal" in layout:
        from .coupled_env import render_frames as render
    elif "axis" in layout:
        from .slider_env import render_frames as render
    for i, image in enumerate(render(layout, trace, row["final_qpos"])):
        terminal = i == len(trace)
        qpos = row["final_qpos"] if terminal else trace[i]["qpos"]
        frame = _overlay(image, clip, row, layout, step, qpos[-1], terminal)
        if terminal:
            yield from [frame] * POLICY_HZ
        else:
            yield frame
            step += len(trace[i]["forces_n"])


def render(directory: Path) -> dict:
    """Write a video and its selection record once, without new simulation steps."""
    directory = Path(directory).resolve(strict=True)
    video, sidecar = directory / "replay.mp4", directory / "replay.json"
    if video.exists() or sidecar.exists():
        raise FileExistsError("Replay already archived")
    manifest = read(directory / "manifest.json")
    selected = list(_chosen(rows(directory / "episodes.jsonl")))
    if not selected:
        raise ValueError("No replayable lever samples")
    clips = []
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        output = Path(temp) / video.name
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{_WIDTH}x{_HEIGHT}",
            "-r",
            str(POLICY_HZ),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(output),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as writer:
            with writer.stdin:
                for idx, row, attempt, title in selected:
                    layout, trace = _source(directory, manifest, row)
                    clip = dict(
                        title=title,
                        episode=idx,
                        attempt=attempt,
                        case=row["case"],
                        arm=row["arm"],
                        split=row["split"],
                        host=manifest["host_sha256"][:12],
                        version=manifest["schema"],
                        trace_sha256=row["trace_sha256"],
                        steps=row["steps"],
                        teacher_steps=row["teacher_steps"],
                        reason=row["reason"],
                        frames=len(trace) + POLICY_HZ,
                    )
                    clips.append(clip)
                    for frame in _clip_frames(clip, layout, row, trace):
                        writer.stdin.write(frame)
            if writer.wait():
                raise RuntimeError("Video encoder failed")
        record = dict(
            file=video.name,
            sha256=sha(output),
            clips=clips,
            fps=POLICY_HZ,
            final_pose_hold_s=1,
            new_physics_steps=0,
        )
        (Path(temp) / sidecar.name).write_text(encode(record) + "\n")
        os.link(output, video)
        os.link(Path(temp) / sidecar.name, sidecar)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    root = LOG / name(args.run)
    with guarded(root, read(root / "manifest.json")["library"]):
        print(encode(render(root)))
