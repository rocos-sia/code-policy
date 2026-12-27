"""Render archived Panda joint states with forward kinematics only (MUJOCO_GL=egl)."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


_FPS = 20  # One recorded pose per policy tick, plus the terminal pose.
_W, _H = 1280, 720
_VIEW = (880, 528)
_INK, _WHITE, _MUTED = "#101d28", "#f3f8fb", "#b1c3d0"
_BLUE, _GOOD, _BAD = "#7bd5ff", "#70e5ba", "#ff9b74"


def _select(rows):
    """Pick first examples in log order, never optimize over error magnitude."""

    def first(description, candidates):
        row = next(candidates, None)
        if row is None:
            raise ValueError(f"Missing recorded example for {description}")
        return row

    slides = [r for r in rows if r["kind"] == "slide" and r["layout"]["delay"] == 5]
    frozen = first(
        "250 ms overshoot",
        (
            r
            for r in slides
            if r["day"] == 2
            and r["arm"] == "frozen"
            and not r["safe_success"]
            and r["error_m"] > 0.005
        ),
    )
    probes = [r for r in slides if r["day"] == 3 and r["role"] == "probe"]
    probe1 = first("first probe", iter(probes))
    probe2 = first("second probe", (r for r in probes if r["speed"] != probe1["speed"]))
    active = first(
        "corrected stop",
        (
            r
            for r in slides
            if r["day"] == 3
            and r["role"] == "eval"
            and r["arm"] == "active"
            and r["safe_success"]
        ),
    )
    transfer = [r for r in rows if r["day"] == 5]

    def success(kind):
        return first(
            kind,
            (
                r
                for arm in ("P2", "P1", "P0+K")
                for r in transfer
                if r["kind"] == kind
                and r["arm"] == arm
                and r["role"] == "eval"
                and r["safe_success"]
            ),
        )

    failures = [r for r in transfer if r["kind"] == "cup" and not r["safe_success"]]
    overshoot = first(
        "overshoot",
        (r for r in failures if r["role"] == "stress" and r["error_m"] > 0.010),
    )
    tipping = first(
        "tilt", (r for r in failures if r["role"] == "stress" and r["tilt_deg"] > 12)
    )
    return [
        ("Frozen policy overshoots the target", frozen),
        ("First probe at 250 ms delay", probe1),
        ("Second probe changes the push speed", probe2),
        ("Revised stopping rule reaches the target", active),
        ("The drawer closes on target", success("drawer")),
        ("The cup stays upright", success("cup")),
        ("Stress test   /   Cup overshoot", overshoot),
        ("Stress test   /   Cup reaches the tilt limit", tipping),
    ]


def _trace(directory, row, nq):
    path = (directory / row["trace"]).resolve(strict=True)
    if directory not in path.parents or path.suffix != ".npz":
        raise ValueError("Replay requires an archived NPZ inside the run")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != row["trace_sha256"]:
        raise ValueError(f"Trace digest mismatch for episode {row['id']}")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        poses, forces, tilt, remaining = (
            archive[k] for k in ("qpos", "forces", "tilt", "remaining")
        )
    ticks = len(poses) - 1
    for samples, shape in (
        (poses, (ticks + 1, nq)),
        (forces, (row["steps"],)),
        (tilt, (ticks,)),
        (remaining, (ticks,)),
    ):
        if ticks <= 0 or samples.shape != shape or not np.isfinite(samples).all():
            raise ValueError(f"Invalid samples for episode {row['id']}")
    return poses, tilt, remaining


@lru_cache
def _font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _text(draw, x, y, value, size=18, color=_WHITE, bold=False, right=False):
    draw.text(
        (x, y),
        value,
        fill=color,
        font=_font(size, bold),
        anchor="rm" if right else "lm",
    )


def _outcome(row):
    if row["safe_success"]:
        return "Success", _GOOD
    return row["reason"].replace("_", " ").capitalize(), _BAD


def _signal(draw, samples, tick, cup):
    """Show the logged sensor signal. No estimates from replayed contacts."""
    # Marker readings precede each action. Tilt is the peak during its interval.
    index = tick - 1 if cup else min(tick, len(samples) - 1)
    limit = 12 if cup else 0
    low = min(0, samples.min())
    high = max(1, limit, samples.max())
    x = np.linspace(944, 1248, len(samples))

    def y(v):
        return 392 - (v - low) / (high - low) * 90

    points = list(zip(x, y(samples)))
    _text(
        draw,
        944,
        229,
        "Peak tilt this tick" if cup else "Delayed distance left",
        color=_MUTED,
    )
    value = f"{samples[index]:.1f}°" if cup else f"{samples[index]:+.1f} mm"
    _text(draw, 944, 267, value if index >= 0 else "—", 30, _BLUE, True)
    draw.line((944, y(limit), 1248, y(limit)), fill=_BAD if cup else _MUTED)
    draw.line(points, fill="#47647a", width=3)
    if index >= 0:
        draw.line(points[: index + 1], fill=_BLUE, width=3)
        draw.circle(points[index], 5, fill=_WHITE)
    _text(
        draw,
        944,
        418,
        "12° tilt limit" if cup else "0 mm at target",
        16,
        _BAD if cup else _MUTED,
    )


def _frame(photo, clip, tick, samples):
    image = Image.new("RGB", (_W, _H), _INK)
    image.paste(photo, (32, 108))
    draw = ImageDraw.Draw(image)
    label = (
        f"DAY {clip['day']}    /    {clip['kind'].upper()}    /    EPISODE {clip['id']}"
    )
    _text(draw, 32, 29, label, 17, _BLUE, True)
    _text(draw, 32, 71, clip["title"], 34, bold=True)
    _text(draw, 1248, 32, "PANDA    /    MuJoCo    /    V7", 17, _MUTED, True, True)
    _text(draw, 1248, 73, f"{clip['number']:02}   /   08", 21, right=True)
    _text(
        draw, 944, 120, f"{clip['arm']}   /   {clip['role']}".upper(), 19, _BLUE, True
    )
    for y, name, value in (
        (159, "Sensor delay", f"{clip['delay_ms']} ms"),
        (190, "Push speed", f"{clip['speed'] * 1000:g} mm/tick"),
        (556, "Final error", f"{clip['error_m'] * 1000:+.1f} mm"),
        (591, "Peak force", f"{clip['peak_n']:.2f} N"),
    ):
        _text(draw, 944, y, name, color=_MUTED)
        _text(draw, 1248, y, value, bold=True, right=True)
    cup = clip["kind"] == "cup"
    _signal(draw, samples, tick, cup)
    draw.line((944, 444, 1248, 444), fill="#47647a")
    _text(draw, 944, 470, "EPISODE OUTCOME", 16, _MUTED, True)
    status, color = _outcome(clip)
    _text(draw, 944, 509, status, 27, color, True)
    if cup:
        _text(draw, 944, 626, "Max tilt", color=_MUTED)
        _text(draw, 1248, 626, f"{clip['tilt_deg']:.1f}°", bold=True, right=True)
    draw.line((32, 650, 912, 650), fill="#47647a", width=4)
    draw.line((32, 650, 32 + 880 * tick / clip["ticks"], 650), fill=_BLUE, width=4)
    _text(draw, 32, 684, f"Recorded joint states   /   {_FPS} Hz", color=_MUTED)
    phase = "Final pose" if tick == clip["ticks"] else "Playback"
    _text(draw, 912, 684, f"{phase}    {tick} / {clip['ticks']} ticks", right=True)
    _text(draw, 944, 684, "Positive error = overshoot", 17, _MUTED)
    return image.tobytes()


def _preview(clips, photos):
    """Four comparisons, with all eight source episode IDs and outcomes."""
    page = Image.new("RGB", (1864, 1232), _INK)
    draw = ImageDraw.Draw(page)
    panels = (
        ("A", "Frozen policy overshoots at 250 ms delay", [0]),
        ("B", "Two probe speeds and a revised stop", [1, 2, 3]),
        ("C", "Closing the drawer", [4]),
        ("D", "Cup transfer and the 12° tilt limit", [5, 6, 7]),
    )
    for panel, (letter, title, indices) in enumerate(panels):
        x, y = 32 + panel % 2 * 920, 30 + panel // 2 * 600
        lead = clips[indices[0]]
        label = f"{letter}     /     DAY {lead['day']}     /     {lead['kind'].upper()}"
        _text(draw, x, y + 12, label, 18, _BLUE, True)
        _text(draw, x, y + 55, title, 32, bold=True)
        width = (880 + 8) // len(indices) - 8
        for i in indices:
            clip = clips[i]
            center = (0.67, 0.50) if letter in ("B", "D") else (0.50, 0.50)
            shot = ImageOps.fit(photos[i], (width, 396), centering=center)
            page.paste(shot, (x, y + 91))
            status, color = _outcome(clip)
            error = f"{1000 * clip['error_m']:+.1f} mm"
            speed = f"{1000 * clip['speed']:g} mm/tick"
            if letter == "B":
                name = "Probe" if clip["role"] == "probe" else "Revised"
                label = f"#{clip['id']}  {name}  {speed}"
                metric = f"Error  {error}"
            elif letter == "D":
                label = f"#{clip['id']}   {clip['arm']}"
                metric = f"{clip['tilt_deg']:.1f}°    /   {error}"
            else:
                label = f"#{clip['id']}   {clip['arm']}   /   {clip['role']}     ·     {speed}"
                metric = (
                    f"Final error  {error}     /     Peak force  {clip['peak_n']:.2f} N"
                )
            _text(draw, x, y + 518, label, 17 if letter in ("B", "D") else 19, _MUTED)
            _text(draw, x, y + 552, metric, 21, color, True)
            if letter != "B":
                _text(draw, x + width, y + 518, status, 17, color, True, True)
            x += width + 8
    return page


def _write_clip(writer, directory, title, row, number, start):
    from .physics import model_for

    layout = row["layout"]
    model = model_for(layout, visual=True)
    poses, tilt, remaining = _trace(directory, row, model.nq)
    ticks = len(poses) - 1
    keys = (
        "id",
        "day",
        "kind",
        "phase",
        "arm",
        "role",
        "speed",
        "safe_success",
        "steps",
        "reason",
        "peak_n",
        "error_m",
        "tilt_deg",
        "trace",
        "trace_sha256",
    )
    clip = {k: row[k] for k in keys}
    key_tick = int(np.argmax(tilt)) + 1 if row["tilt_deg"] > 12 else ticks
    clip.update(
        number=number,
        title=title,
        start_frame=start,
        ticks=ticks,
        keyframe=start + key_tick,
        frames=len(poses) + _FPS,
        delay_ms=layout["delay"] * 1000 // _FPS,
    )
    samples = tilt if row["kind"] == "cup" else 1000 * remaining
    data, camera, options = mj.MjData(model), mj.MjvCamera(), mj.MjvOption()
    camera.lookat[:] = (np.array(layout["pivot"]) + layout["start"]) / 2 + [0, 0, 0.028]
    camera.azimuth, camera.elevation, camera.distance = {
        "slide": (102, -21, 0.40),
        "cup": (97, -19, 0.42),
        "drawer": (52, -30, 0.51),
    }[row["kind"]]
    options.geomgroup[3] = 0  # Panda collision meshes
    with mj.Renderer(model, width=_VIEW[0], height=_VIEW[1]) as renderer:
        for tick, pose in enumerate(poses):
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera, scene_option=options)
            photo = Image.fromarray(renderer.render())
            if tick == key_tick:
                key_photo = photo.copy()
            frame = _frame(photo, clip, tick, samples)
            writer.write(frame)
        for _ in range(_FPS):
            writer.write(frame)
    return clip, key_photo


def render(directory: Path) -> dict:
    """Archive video, four-panel summary and provenance once for a completed run."""
    directory = Path(directory).resolve(strict=True)
    video, preview, sidecar = "replay.mp4", "replay-preview.png", "replay.json"
    for name in (video, preview, sidecar):
        if (directory / name).exists():
            raise FileExistsError(f"Replay already archived: {name}")
    source = (directory / "episodes.jsonl").read_bytes()
    selected = _select([json.loads(line) for line in source.splitlines()])
    with tempfile.TemporaryDirectory(dir=directory) as work:
        temp = Path(work)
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
            f"{_W}x{_H}",
            "-r",
            str(_FPS),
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
            "17",
            "-movflags",
            "+faststart",
            str(temp / video),
        ]
        clips, photos, frames = [], [], 0
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as writer:
                for number, (title, row) in enumerate(selected, 1):
                    clip, photo = _write_clip(
                        writer, directory, title, row, number, frames
                    )
                    clips.append(clip)
                    photos.append(photo)
                    frames += clip["frames"]
            if encoder.wait():
                raise RuntimeError("Video encoder failed")
        _preview(clips, photos).save(temp / preview)
        record = dict(
            file=video,
            sha256=hashlib.sha256((temp / video).read_bytes()).hexdigest(),
            preview=preview,
            preview_sha256=hashlib.sha256((temp / preview).read_bytes()).hexdigest(),
            episodes_sha256=hashlib.sha256(source).hexdigest(),
            clips=clips,
            frames=frames,
            fps=_FPS,
            final_pose_hold_s=1,
            new_physics_steps=0,
        )
        (temp / sidecar).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        for name in (video, preview, sidecar):
            os.link(temp / name, directory / name)
    return record
