"""Read-only MuJoCo replay from episodes.jsonl and its recorded state arrays.

Use MUJOCO_GL=egl on headless hosts. Requires ffmpeg, Noto Sans CJK SC
and DejaVu Sans. No control policy, reset, or physics integration is used.
"""

from __future__ import annotations

from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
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
from ..v7_1 import latch_env
from . import cam_detent_env


_FPS, _HZ = physics.POLICY_HZ, physics.PHYSICS_HZ
_STRIDE = _HZ // _FPS
_LIMIT = physics.FORCE_LIMIT_N
_PAGE, _VIEW = (1920, 1080), (896, 504)
_COLUMNS = (48, 976)
_INK, _PAPER, _GRID, _MUTED = "#0d1821", "#f4f8fa", "#344856", "#b3c7d5"
_BLUE, _GOLD, _GOOD, _BAD = "#78d6ff", "#ffcb78", "#79e6bb", "#ff927e"
_TASKS = dict(drawer="抽屉", cup="滑杯", latch="弹簧门闩", cam_detent="柔性凸轮门闩")
_TITLES = ("短程微探测中的主动释放", "柔性凸轮门闩的两次越顶", "同一配置下的控制行为")
_OUTCOMES = dict(success="成功", timeout="超时", force_limit="超力停机", tilt_limit="倾角超限")


def _select(rows):
    """Illustrative contrasts only. Choose differing eval outcomes in either direction."""
    fixtures, probes, baseline, children = {}, [[], []], {}, []
    for row in rows:
        kind, arm = row["kind"], row["arm"]
        if kind not in _TASKS:
            continue
        if row["split"] == "fixture" and row["role"] == "reference" and kind == "cam_detent":
            fixtures[arm] = row
        if row["role"] == "support" and row["feedback"].get("valid"):
            spring = kind in ("latch", "cam_detent")
            f = row["feedback"]
            if (spring and f["post_release_disp"] < 0) or (
                not spring and f["post_release_disp"] > 0 and f["raw_disp"] > 0
            ):
                probes[spring].append(row)
        if row["split"] == "sealed" and row["role"] == "eval":
            key = kind, row["case"], row["index"]
            if arm == "U0":
                baseline[key] = row
            elif arm.startswith("chain-"):
                children.append((key, row))
    pairs = [
        (baseline[k], r) for k, r in children if k in baseline and baseline[k]["layout"] == r["layout"]
    ]
    if not pairs or not all(probes):
        raise ValueError("Need two valid opposite probes and a matching U0/U1 eval")
    success, late = fixtures.get("success"), fixtures.get("late")
    if not (
        success
        and late
        and success["layout"] == late["layout"]
        and success["safe_success"]
        and success["peak_n"] <= _LIMIT
        and late["reason"] == "force_limit"
        and late["peak_n"] > _LIMIT
    ):
        raise ValueError("Need matched cam lock and force-limit fixtures")

    def contrast(pair):
        a, b = pair
        return (
            a["safe_success"] != b["safe_success"],
            a["kind"] == "cam_detent",
            a["reason"] != b["reason"],
            abs(a["peak_n"] - b["peak_n"]),
        )

    coast = max(probes[0], key=lambda r: r["feedback"]["raw_disp"])
    spring = min(probes[1], key=lambda r: r["feedback"]["post_release_disp"])
    return (coast, spring), (success, late), max(pairs, key=contrast)


class _Take:
    """An episode and its fixed projection. The final tick can span <10 physics steps."""

    def __init__(self, path, row):
        self.row = row
        self.layout = row["layout"]
        self.kind = row["kind"]
        self.steps = row["steps"]
        self.ticks = (self.steps + _STRIDE - 1) // _STRIDE
        self.release = row["feedback"]["release_tick"] if row["role"] == "support" else 0
        source = (path / row["trace"]).resolve(strict=True)
        if path not in source.parents or source.suffix != ".npz":
            raise ValueError("Expected a local trace")
        raw = source.read_bytes()
        self.digest = sha256(raw).hexdigest()
        if row.get("trace_sha256", self.digest) != self.digest:
            raise ValueError(f"Trace digest mismatch for {source.name}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
            self.qpos, self.force, checks, obs = (trace[k] for k in ("qpos", "forces", "checks", "obs"))
        engine = {"cam_detent": cam_detent_env, "latch": latch_env}.get(self.kind, physics)
        self.model = engine.model_for(self.layout, visual=True)
        for values, shape in (
            (self.qpos, (self.ticks + 1, self.model.nq)),
            (self.force, (self.steps,)),
            (checks, (self.steps, 3)),
            (obs, (self.ticks, 10)),
        ):
            if self.steps <= 0 or values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid replay samples in {source.name}")
        if not np.isclose(row["peak_n"], self.force.max()) or not 0 <= self.release < self.ticks:
            raise ValueError(f"Replay metadata mismatch in {source.name}")
        self.error = checks[:, 0] * 1000
        self.travel = (self.qpos[:, 9] - self.qpos[0, 9]) * 1000
        self.marker = (obs[:, 3] - self.layout["start"][0]) * 1000
        self.last_tick = None

    def open(self, stack):
        self.data = mj.MjData(self.model)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0  # Exclude Panda's collision meshes.
        self.renderer = stack.enter_context(mj.Renderer(self.model, _VIEW[1], _VIEW[0]))
        self.camera = mj.MjvCamera()
        azimuth, elevation, distance, z = {
            "drawer": (53, -18, 0.42, 0.006),
            "cup": (97, -19, 0.38, 0.028),
            "latch": (97, -16, 0.28, 0.012),
            "cam_detent": (262, -13, 0.273, 0.009),
        }[self.kind]
        self.camera.azimuth, self.camera.elevation, self.camera.distance = azimuth, elevation, distance
        center = (np.array(self.layout["pivot"]) + self.layout["start"]) / 2
        self.camera.lookat[:] = center + [0, 0, z]

    def _cutaway(self):
        # Hide the occluding ram on the temporary rendering scene only. The
        # wedge, follower, shaft and flexure are the original MuJoCo elements.
        camera = mj.MjvCamera()
        camera.lookat[:] = np.array(self.layout["pivot"]) + [0.008, 0.011, -0.034]
        camera.azimuth, camera.elevation, camera.distance = 270, -90, 0.060
        self.renderer.update_scene(self.data, camera=camera, scene_option=self.options)
        visible = {self.model.geom(n).id for n in ("cam", "follower", "shaft")}
        target = self.model.site("target").id
        for g in self.renderer.scene.geoms:
            if (g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid not in visible) or (
                g.objtype == mj.mjtObj.mjOBJ_SITE and g.objid == target
            ):
                g.rgba[3] = 0
        return Image.fromarray(self.renderer.render()).resize((256, 144), Image.Resampling.LANCZOS)

    def photo(self, tick):
        if tick != self.last_tick:
            self.data.qpos[:] = self.qpos[tick]
            mj.mj_fwdPosition(self.model, self.data)
            self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.options)
            self.image = Image.fromarray(self.renderer.render())
            if self.kind == "cam_detent" and self.row["role"] != "support":
                self.image.paste(_INK, (14, 14, 274, 162))
                self.image.paste(self._cutaway(), (16, 16))
            self.last_tick = tick
        return self.image


@lru_cache
def _font(size, bold, latin):
    if latin:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(name, size)
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(name, size, index=2)


def _text(d, x, y, text, size=26, color=_PAPER, bold=False, right=False):
    latin = text.isascii() or text.startswith(("U₀", "U₁"))
    d.text((x, y), text, fill=color, font=_font(size, bold, latin), anchor="rm" if right else "lm")


def _chart(d, box, take, topic, tick, span, limits, small=False):
    """A shared pair of axes. Plot all force samples, including inter-pose transients."""
    left, top, right, bottom = box
    lo, hi = limits
    size = 18 if small else 22
    start, end = span
    duration = take.steps / _HZ
    step = min(tick * _STRIDE, take.steps)

    def x(sec):
        return left + (right - left) * (sec - start) / (end - start)

    def y(value):
        return bottom - (bottom - top) * (value - lo) / (hi - lo)

    for value in (lo, hi):
        d.line((left, y(value), right, y(value)), _GRID, 2)
        _text(d, left - 10, y(value), f"{value:g}", size, _MUTED, right=True)
    _text(d, left, bottom + 32, f"{start:g} s", size, _MUTED)
    _text(d, right, bottom + 32, f"{end:g} s", size, _MUTED, right=True)
    if topic == 0:
        d.line((x(0), top, x(0), bottom), _PAPER, 2)
        _text(d, x(0) - 8, bottom + 31, "释放", size, _PAPER, right=True)
    else:
        reference = y(_LIMIT if topic == 1 else 0)
        for i in range(left, right, 16):
            d.line((i, reference, i + 8, reference), _BAD if topic == 1 else _GOOD, 2)

    def line(times, values, color):
        points = list(zip(x(times - take.release / _FPS), y(values)))
        if points:
            d.line(points, color, 3 if small else 4)
            d.circle(points[-1], 5, color)

    if topic == 0:
        times = np.minimum(np.arange(tick + 1) / _FPS, duration)
        line(times, take.travel[: tick + 1], _BLUE)
        count = min(tick + 1, take.ticks)
        line(times[:count], take.marker[:count], _GOLD)
    elif step:
        line(np.arange(1, step + 1) / _HZ, (take.force if topic == 1 else take.error)[:step], _BLUE)


def _scale(takes, topic):
    if topic == 0:
        high = max(max(t.travel.max(), t.marker.max()) for t in takes)
        return -2, 5 * np.ceil(high / 5)
    if topic == 1:
        return 0, 5 * np.ceil(max(t.force.max() for t in takes) / 5)
    return 10 * np.floor(min(t.error.min() for t in takes) / 10), max(
        10, 10 * np.ceil(max(t.error.max() for t in takes) / 10)
    )


def _status(t):
    return _OUTCOMES.get(t.row["reason"], t.row["reason"]), _GOOD if t.row["safe_success"] else _BAD


def _labels(topic, right):
    return (("延迟前冲", "弹簧回弹"), ("脱离后锁定", "释放过晚，撞击止挡"), ("U₀", "U₁"))[topic][right]


def _frame(takes, topic, frame, span, limits):
    page = Image.new("RGB", _PAGE, _INK)
    d = ImageDraw.Draw(page)
    _text(d, 48, 60, f"0{topic + 1}  /  03", 27, _BLUE, True)
    _text(d, 245, 58, _TITLES[topic], 45, bold=True)
    _text(d, 1872, 60, "FRANKA PANDA    /    MuJoCo    /    V7.2", 25, _MUTED, True, True)
    d.line((48, 107, 1872, 107), _GRID, 2)
    for i, (x, t) in enumerate(zip(_COLUMNS, takes)):
        right = x + _VIEW[0]
        tick = max(0, min(t.ticks, frame + t.release))
        step = min(tick * _STRIDE, t.steps)
        _text(d, x, 146, _labels(topic, i), 33, bold=True)
        if topic == 0:
            label = f"{_TASKS[t.kind]}    /    标记延迟 {1000 * t.layout['delay'] // _FPS} ms"
            _text(d, right, 146, label, 26, _MUTED, right=True)
        else:
            if topic == 2:
                _text(d, x + 80, 147, t.row["arm"] if i else "基线", 26, _MUTED)
            if tick == t.ticks:
                result, color = _status(t)
                _text(d, right, 146, result, 29, color, True, True)
        page.paste(t.photo(tick), (x, 185))
        if topic == 0:
            _text(d, x, 738, "物体位移  (mm)", 26, _BLUE, True)
            _text(d, x + 234, 738, "延迟观测", 26, _GOLD, True)
            if tick == t.ticks:
                _text(d, right, 738, _estimate(t), 25, right=True)
        else:
            _text(d, x, 738, "总接触力  (N)" if topic == 1 else "目标误差  (mm)", 26, _BLUE, True)
            _text(
                d,
                x + 248,
                738,
                f"安全上限 {_LIMIT:g} N" if topic == 1 else "目标 0 mm",
                25,
                _BAD if topic == 1 else _GOOD,
            )
            if step:
                peak = t.force[:step].max()
                _text(
                    d, right, 738, f"峰值   {peak:.2f} N", 28, _BAD if peak > _LIMIT else _PAPER, True, True
                )
        _chart(d, (x + 65, 793, right, 930), t, topic, tick, span, limits)
        phase = "终帧" if tick == t.ticks else "回放"
        _text(d, right, 1032, f"{phase}   {step / _HZ:.3f} s", 24, _MUTED, right=True)
        foot = (
            "以释放指令为零点   /   位移沿推进方向计量",
            "参考回合   /   左上角为凸轮与弹性从动件俯视图",
            f"{_TASKS[t.kind]}    /    配置 {str(t.row['case'])[:10]}    /    终评 {t.row['index']}",
        )
        _text(d, x, 1032, foot[topic], 23, _MUTED)
    d.line((48, 992, 1872, 992), _GRID, 2)
    return page


def _estimate(t):
    f = t.row["feedback"]
    return f"释放后观测 {1000 * f['raw_disp']:+.2f} mm    校正后 {1000 * f['post_release_disp']:+.2f} mm"


def _preview(sheet, takes, topic, span, limits):
    d = ImageDraw.Draw(sheet)
    if topic == 0:
        _text(d, 48, 54, "释放后的运动与锁定", 42, bold=True)
        _text(d, 1872, 54, "FRANKA PANDA    /    MuJoCo    /    V7.2", 25, _MUTED, True, True)
        for y in (104, 558):
            d.line((48, y, 1872, y), _GRID, 2)
        d.line((960, 126, 960, 1044), _GRID, 2)
        for i, (x, t) in enumerate(zip(_COLUMNS, takes)):
            _text(d, x, 155, "AB"[i], 33, _BLUE, True)
            _text(d, x + 57, 155, f"短程释放后的{_labels(topic, i)}", 31, bold=True)
            _text(
                d,
                x + 896,
                155,
                f"{_TASKS[t.kind]}    /    延迟 {1000 * t.layout['delay'] // _FPS} ms",
                23,
                _MUTED,
                right=True,
            )
            sheet.paste(t.image.resize((464, 261), Image.Resampling.LANCZOS), (x, 205))
            _text(d, x + 503, 228, "物体位移 (mm)", 22, _BLUE, True)
            _text(d, x + 896, 228, "延迟观测", 22, _GOLD, True, True)
            _chart(d, (x + 521, 277, x + 896, 400), t, topic, t.ticks, span, limits, True)
            _text(d, x, 507, _estimate(t), 27, bold=True)
        return
    x = _COLUMNS[topic - 1]
    _text(d, x, 609, "CD"[topic - 1], 33, _BLUE, True)
    _text(d, x + 57, 609, _TITLES[topic], 31, bold=True)
    _text(d, x + 896, 609, "参考回合" if topic == 1 else _TASKS[takes[0].kind], 24, _MUTED, right=True)
    for i, t in enumerate(takes):
        left = x + 456 * i
        sheet.paste(t.image.resize((440, 248), Image.Resampling.LANCZOS), (left, 658))
        _text(d, left, 949, _labels(topic, i), 26, bold=True)
        if topic == 2 and i:
            _text(d, left + 60, 949, t.row["arm"], 23, _MUTED)
        result, color = _status(t)
        _text(d, left + 440, 949, result, 25, color, True, True)
        _text(d, left, 1010, f"峰值   {t.force.max():.2f} N", 25, _MUTED)
        if topic == 2:
            _text(d, left + 440, 1010, f"误差   {t.error[-1]:+.1f} mm", 23, _MUTED, right=True)


def render(path: Path) -> dict:
    """Write two media files and their provenance once. Never call a simulator runner."""
    path = Path(path).resolve(strict=True)
    video, preview, sidecar = "replay.mp4", "replay-preview.png", "replay.json"
    for name in (video, preview, sidecar):
        if (path / name).exists():
            raise FileExistsError(name)
    ledger = (path / "episodes.jsonl").read_bytes()
    groups = _select(json.loads(line) for line in ledger.splitlines())
    sheet = Image.new("RGB", _PAGE, _INK)
    chapters, frames = [], 0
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
            f"{_PAGE[0]}x{_PAGE[1]}",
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
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as writer:
                for topic, rows in enumerate(groups):
                    takes = [_Take(path, row) for row in rows]
                    start = -max(t.release for t in takes)
                    last = max(t.ticks - t.release for t in takes)
                    span = (start / _FPS, last / _FPS)
                    limits = _scale(takes, topic)
                    with ExitStack() as stack:
                        for t in takes:
                            t.open(stack)
                        for frame in range(start, last + 1):
                            rgb = _frame(takes, topic, frame, span, limits).tobytes()
                            writer.write(rgb)
                    for _ in range(2 * _FPS):
                        writer.write(rgb)
                    _preview(sheet, takes, topic, span, limits)
                    count = last - start + 1 + 2 * _FPS
                    chapters.append(
                        dict(
                            title=_TITLES[topic],
                            start_frame=frames,
                            frames=count,
                            terminal_frame=frames + last - start,
                            release_frame=frames - start if topic == 0 else None,
                            recordings=[
                                dict(
                                    t.row,
                                    trace_sha256=t.digest,
                                    ticks=t.ticks,
                                    first_frame=frames - start - t.release,
                                )
                                for t in takes
                            ],
                        )
                    )
                    frames += count
            if encoder.wait():
                raise RuntimeError("Replay encoding failed")
        sheet.save(temp / preview)
        record = dict(
            file=video,
            preview=preview,
            sha256=sha256((temp / video).read_bytes()).hexdigest(),
            preview_sha256=sha256((temp / preview).read_bytes()).hexdigest(),
            input="episodes.jsonl",
            input_sha256=sha256(ledger).hexdigest(),
            selection="Illustrations: largest raw forward and corrected return, matched reference, "
            "then discordant eval outcome in either direction, preferring cam and larger peak gaps.",
            frames=frames,
            fps=_FPS,
            duration_s=frames / _FPS,
            final_pose_hold_s=2,
            new_physics_steps=0,
            chapters=chapters,
        )
        (temp / sidecar).write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
        for name in (video, preview, sidecar):
            os.link(temp / name, path / name)
    return record
