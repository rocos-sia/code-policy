"""Replay archived trajectories with MuJoCo position transforms only (MUJOCO_GL=egl)."""

from __future__ import annotations

from contextlib import ExitStack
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
from PIL import Image, ImageDraw, ImageFont

from ..v7 import physics


_FPS = physics.POLICY_HZ
_HZ = physics.PHYSICS_HZ
_STRIDE = _HZ // _FPS
_SIZE = 1536, 864
_VIEW = 960, 600
_BG, _PAPER, _MUTED, _GRID = "#101a24", "#f5f8fa", "#b8cad8", "#425462"
_BLUE, _GOLD, _GOOD, _BAD = "#86d7ff", "#ffcc77", "#72ecc1", "#ff967c"
_TITLES = (
    "The latch holds after release",
    "Early release lets the spring pull the latch back",
    "Late release drives the latch into the stop",
    "Same setup, two programs",
)


class _Take:
    """One recording, with a fixed camera and an explicitly managed EGL context."""

    def __init__(self, path, row, stack):
        layout = row["layout"]
        kind = layout["kind"]
        if kind == "latch":
            from .latch_env import model_for
        else:
            model_for = physics.model_for
        self.model = model_for(layout, visual=True)
        self.row = row
        source = (path / row["trace"]).resolve(strict=True)
        if path not in source.parents or source.suffix != ".npz":
            raise ValueError("Replay requires a local archived trace")
        blob = source.read_bytes()
        self.digest = hashlib.sha256(blob).hexdigest()
        if row.get("trace_sha256", self.digest) != self.digest:
            raise ValueError(f"Trace digest mismatch for {source.name}")
        with np.load(io.BytesIO(blob), allow_pickle=False) as trace:
            self.qpos, self.force, checks = (
                trace[k] for k in ("qpos", "forces", "checks")
            )
        steps = row["steps"]
        self.ticks = (steps + _STRIDE - 1) // _STRIDE
        for samples, shape in (
            (self.qpos, (self.ticks + 1, self.model.nq)),
            (self.force, (steps,)),
            (checks, (steps, 3)),
        ):
            if steps <= 0 or samples.shape != shape or not np.isfinite(samples).all():
                raise ValueError(f"Invalid replay samples in {source.name}")
        if not np.isclose(self.force.max(), row["peak_n"]):
            raise ValueError(f"Peak force disagrees with {source.name}")
        self.error = checks[:, 0] * 1000
        self.data = mj.MjData(self.model)
        self.camera = mj.MjvCamera()
        height = 0.012 if kind == "latch" else 0.028
        self.camera.lookat[:] = (np.array(layout["pivot"]) + layout["start"]) / 2 + [
            0,
            0,
            height,
        ]
        self.camera.azimuth, self.camera.elevation, self.camera.distance = {
            "slide": (102, -21, 0.40),
            "cup": (97, -19, 0.42),
            "drawer": (52, -30, 0.51),
            "latch": (97, -16, 0.28),
        }[kind]
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0  # Panda collision meshes
        self.renderer = stack.enter_context(
            mj.Renderer(self.model, width=_VIEW[0], height=_VIEW[1])
        )

    def photo(self, tick):
        # In a matched pair, keep the shorter episode at its actual last pose.
        if tick <= self.ticks:
            self.data.qpos[:] = self.qpos[tick]
            mj.mj_fwdPosition(self.model, self.data)
            self.renderer.update_scene(
                self.data, camera=self.camera, scene_option=self.options
            )
            self.last = Image.fromarray(self.renderer.render())
        return self.last


@lru_cache
def _font(size, bold):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def _text(draw, x, y, value, size=21, color=_PAPER, bold=False, right=False):
    draw.text(
        (x, y),
        value,
        fill=color,
        font=_font(size, bold),
        anchor="rm" if right else "lm",
    )


def _outcome(draw, x, y, row, size):
    status = row["reason"].replace("_", " ").capitalize()
    color = _GOOD if row["reason"] == "success" else _BAD
    _text(draw, x, y, status, size, color, True, True)


def _settings(row):
    program = row.get("program")
    if not isinstance(program, dict):
        return "Reference program"
    speed, margin = program.get("speed"), program.get("margin")
    parts = []
    if speed is not None:
        parts.append(f"Push  {1000 * speed:.3g} mm/tick")
    if margin is not None:
        parts.append(f"Margin  {1000 * margin:.3g} mm")
    return "     /     ".join(parts) or "Reference program"


def _chart(draw, top, samples, step, *, force=False):
    """Plot every physics sample, including peaks between consecutive joint poses."""
    left, right = 1112, 1492
    label, unit, color = (
        ("Contact force", "N", _GOLD) if force else ("Target error", "mm", _BLUE)
    )
    low = 0 if force else min(-5, samples.min())
    limit = physics.FORCE_LIMIT_N if force else 0
    high = max(limit * 1.2, 8, np.ceil(samples.max()))
    value = "—"
    if step:
        current = samples[step - 1]
        value = f"{current:.2f} N" if force else f"{current:+.1f} mm"
    _text(draw, 1040, top, label, 24, bold=True)
    _text(draw, right, top, value, 27, color, True, True)
    _text(
        draw,
        1040,
        top + 36,
        f"{limit:g} {unit} limit" if force else "0 mm at target",
        19,
        _MUTED,
    )
    _text(
        draw,
        right,
        top + 36,
        f"Peak  {samples.max():.2f} N" if force else "Positive = overshoot",
        19,
        _MUTED,
        right=True,
    )

    def y(v):
        return top + 206 - 127 * (v - low) / (high - low)

    for level in (high, low):
        draw.line((left, y(level), right, y(level)), fill=_GRID)
        _text(draw, left - 12, y(level), f"{level:.1f}", 17, _MUTED, right=True)
    for x in range(left, right, 12):
        draw.line(
            (x, y(limit), x + 6, y(limit)), fill=_BAD if force else _GOOD, width=2
        )
    points = list(zip(np.linspace(left, right, len(samples)), y(samples)))
    draw.line(points, fill="#576c7c", width=3)
    if step:
        x, v = points[step - 1]
        draw.line((x, y(low), x, y(high)), fill=_MUTED)
        draw.line(points[:step], fill=color, width=3)
        draw.circle((x, v), 5, fill=_PAPER)
    _text(draw, left, top + 232, "0 s", 17, _MUTED)
    _text(draw, right, top + 232, f"{len(samples) / _HZ:g} s", 17, _MUTED, right=True)


def _timeline(draw, left, width, take, step):
    steps = take.row["steps"]
    right = left + width
    draw.line((left, 760, right, 760), fill=_GRID, width=5)
    draw.line((left, 760, left + width * step / steps, 760), fill=_BLUE, width=5)
    phase = "Final pose" if step == steps else "Playback"
    _text(
        draw,
        right,
        803,
        f"{phase}    {step / _HZ:.3f} / {steps / _HZ:.3f} s",
        21,
        right=True,
    )


def _frame(takes, number, tick):
    page = Image.new("RGB", _SIZE, _BG)
    draw = ImageDraw.Draw(page)
    row = takes[0].row
    delay = row["layout"]["delay"] * 1000 // _FPS
    task = row["layout"]["kind"].upper()
    _text(
        draw,
        44,
        36,
        f"0{number}   /   04       {task}      ·      {delay} ms sensor delay",
        20,
        _BLUE,
        True,
    )
    _text(
        draw, 1492, 36, "PANDA     /     MuJoCo     /     V7.1", 19, _MUTED, True, True
    )
    _text(draw, 44, 91, _TITLES[number - 1], 42, bold=True)
    if len(takes) == 1:
        take = takes[0]
        step = min(tick * _STRIDE, row["steps"])
        page.paste(take.photo(tick), (44, 132))
        _outcome(draw, 1492, 91, row, 30)
        _chart(draw, 160, take.error, step)
        _chart(draw, 451, take.force, step, force=True)
        _timeline(draw, 44, _VIEW[0], take, step)
        _text(draw, 44, 803, _settings(row), 22, _MUTED)
        contact = row["first_contact"]
        _text(draw, 1040, 803, "First contact", 21, _MUTED)
        _text(
            draw,
            1492,
            803,
            "—" if contact is None else f"{contact / _HZ:g} s",
            right=True,
        )
    else:
        for i, take in enumerate(takes):
            x = 44 + i * 736
            row = take.row
            step = min(tick * _STRIDE, row["steps"])
            _text(draw, x, 161, str(row["arm"]), 30, _BLUE, True)
            _outcome(draw, x + 712, 161, row, 26)
            page.paste(
                take.photo(tick).resize((712, 445), Image.Resampling.LANCZOS), (x, 191)
            )
            _text(draw, x, 676, _settings(row), 22, _MUTED)
            error = f"{take.error[step - 1]:+.1f} mm" if step else "—"
            _text(draw, x, 721, f"Target error   {error}", 23, _BLUE, True)
            _text(
                draw,
                x + 712,
                721,
                f"Peak   {row['peak_n']:.2f} N",
                23,
                _GOLD,
                True,
                True,
            )
            _timeline(draw, x, 712, take, step)
    return page


def _chapter(path, writer, rows, number, start):
    with ExitStack() as stack:
        takes = [_Take(path, row, stack) for row in rows]
        ticks = max(take.ticks for take in takes)
        for tick in range(ticks + 1):
            page = _frame(takes, number, tick)
            frame = page.tobytes()
            writer.write(frame)
        for _ in range(_FPS * 2):
            writer.write(frame)
        record = dict(
            title=_TITLES[number - 1],
            start_frame=start,
            terminal_frame=start + ticks,
            frames=ticks + 1 + _FPS * 2,
            recordings=[
                dict(t.row, trace_sha256=t.digest, ticks=t.ticks) for t in takes
            ],
        )
    return record, page


def render(path: Path) -> dict:
    """Archive three latch episodes and a synchronized U0/U1 comparison."""
    path = Path(path).resolve(strict=True)
    video, preview, sidecar = "replay.mp4", "replay-preview.png", "replay.json"
    for name in (video, preview, sidecar):
        if (path / name).exists():
            raise FileExistsError(f"Replay already archived: {name}")
    source = (path / "replay_input.json").read_bytes()
    success, early, late, u0, u1 = json.loads(source)
    if any(row["layout"]["kind"] != "latch" for row in (success, early, late)):
        raise ValueError("The first three replay chapters require latch recordings")
    if (
        success["reason"] != "success"
        or early["reason"] == "success"
        or late["peak_n"] <= physics.FORCE_LIMIT_N
    ):
        raise ValueError("The latch recordings do not match the chapter outcomes")
    if u0["case"] != u1["case"] or u0["layout"] != u1["layout"]:
        raise ValueError("Replay comparison requires a matching case and layout")
    groups = [[success], [early], [late], [u0, u1]]
    with tempfile.TemporaryDirectory(dir=path) as work:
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
            f"{_SIZE[0]}x{_SIZE[1]}",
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
        sheet = Image.new("RGB", (2 * _SIZE[0] + 4, 2 * _SIZE[1] + 4), _GRID)
        chapters, frames = [], 0
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as writer:
                for i, rows in enumerate(groups):
                    chapter, final = _chapter(path, writer, rows, i + 1, frames)
                    chapters.append(chapter)
                    frames += chapter["frames"]
                    sheet.paste(
                        final, (i % 2 * (_SIZE[0] + 4), i // 2 * (_SIZE[1] + 4))
                    )
            if encoder.wait():
                raise RuntimeError("Video encoding failed")
        sheet.save(temp / preview)
        record = dict(
            file=video,
            preview=preview,
            sha256=hashlib.sha256((temp / video).read_bytes()).hexdigest(),
            preview_sha256=hashlib.sha256((temp / preview).read_bytes()).hexdigest(),
            input_sha256=hashlib.sha256(source).hexdigest(),
            chapters=chapters,
            frames=frames,
            fps=_FPS,
            duration_s=frames / _FPS,
            final_pose_hold_s=2,
            new_physics_steps=0,
        )
        (temp / sidecar).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        for name in (video, preview, sidecar):
            os.link(temp / name, path / name)
    return record
