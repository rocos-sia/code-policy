"""Reproject V9 poses with MuJoCo. No rollout, interpolation, or policy calls.

The main view labels the anonymous moving handles by their recorded IDs.
The graph uses every 5 ms total-contact sample. Fingertip peaks are separate.
"""

from __future__ import annotations

from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..v8.replay import (
    _BG,
    _BLUE,
    _DIM,
    _FAIL,
    _FPS,
    _GOLD,
    _HZ,
    _INK,
    _PAGE,
    _PASS,
    _RULE,
    _STRIDE,
    _ledger,
    _text,
)
from ..v8_1.replay import _decode

_TITLES = (
    "锁定状态下直接推目标",
    "探索匿名机构，绕过干扰项",
    "解锁后遇到势垒，切换 Safe-RL",
    "相同配置下的两条决策路径",
)
_LABELS = {
    "select": ("选择", _BLUE),
    "block": ("受阻", _GOLD),
    "release": ("释放", _INK),
    "barrier": ("遇到势垒", _GOLD),
    "switch_rl": ("切换 Safe-RL", _PASS),
    "done": ("结束", _INK),
    "hold": ("保持原策略", _INK),
    "rank": ("候选排序", _DIM),
    "proposal": ("尝试残差参数", _BLUE),
    "local_budget": ("达到单次步数上限", _DIM),
}
_LIMIT = 15
_HOLD = 2 * _FPS
_VIDEO, _PREVIEW = "replay.mp4", "replay-preview.png"
_PROOF, _MANIFEST = "video-verified.json", "replay.json"


def _path(row):
    return [
        (e["event"], e["mech"])
        for e in row["events"]
        if e["event"] in ("select", "switch_rl")
    ]


def _target_switch(events):
    released = barrier = False
    for e in events:
        if e["mech"] != "target":
            released |= e["event"] == "release"
        elif e["event"] == "barrier" and released:
            barrier = True
        elif e["event"] == "switch_rl" and barrier:
            return True
    return False


def _select(rows):
    """Require recorded witnesses. Outcomes never decide the U0/U1 comparison."""
    arms = {("U0", 0), *(("U1", i) for i in range(1, 6))}
    eligible = sorted(
        (
            r
            for r in rows
            if r["stage"] == "sealed"
            and r["task"] in ("T5", "T6")
            and (r["method"], r["chain"]) in arms
            and r.get("trace")
            and not r["teacher_steps"]
        ),
        key=lambda r: (r["task"], r["config"], r["chain"]),
    )
    base = {(r["task"], r["config"]): r for r in eligible if not r["chain"]}
    blocked, discovery, switch, contrast = [], [], [], []
    for r in eligible:
        path = _path(r)
        events = r["events"]
        if not path:
            continue
        if (
            path[0] == ("select", "target")
            and not r["hard_overload"]
            and r["shield_abort"]
        ):
            for e in events:
                if e["event"] == "select" and e["mech"] != "target":
                    break
                if e["event"] == "block" and e["mech"] == "target":
                    blocked.append((r,))
                    break
        if r["method"] != "U1":
            continue
        if r["strict"] and r["order_correct"]:
            if (
                r["task"] == "T5"
                and r["distractor_skip"]
                and any(
                    e["event"] == "release" and e["mech"] != "target" for e in events
                )
            ):
                discovery.append((r,))
            if r["task"] == "T6" and _target_switch(events):
                switch.append((r,))
        a = base.get((r["task"], r["config"]))
        if a and a["scene"] == r["scene"] and _path(a) and _path(a) != path:
            contrast.append((a, r))
    groups = (blocked, discovery, switch, contrast)
    for title, options in zip(_TITLES, groups):
        if not options:
            raise ValueError(f"No recorded witness for {title}")

    def rank(pair):
        a, b = ([k for e, k in _path(r) if e == "select"] for r in pair)
        return a[1:2] != b[1:2], a != b

    return (
        blocked[0],
        max(discovery, key=lambda g: len(g[0]["scene"]["pos"])),
        max(switch, key=lambda g: g[0]["distractor_skip"]),
        max(contrast, key=rank),
    )


def _trace(root, row):
    file = (root / row["trace"]).resolve(strict=True)
    if root not in file.parents or file.suffix != ".npz":
        raise ValueError("Expected a local trace")
    raw = file.read_bytes()
    digest = sha256(raw).hexdigest()
    if row.get("trace_sha256", digest) != digest:
        raise ValueError("Trace digest mismatch")
    return raw, digest


class _Take:
    def __init__(self, root, row, nq, topic):
        self.row = row
        raw, self.digest = _trace(root, row)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            self.qpos, self.force, self.total = z["qpos"], z["force"], z["totals"]
        steps = row["steps"]
        ticks = (steps + _STRIDE - 1) // _STRIDE
        if (
            steps <= 0
            or self.qpos.shape != (ticks + 1, nq)
            or self.force.shape != (ticks + 1,)
            or self.total.shape != (steps,)
            or not all(
                np.isfinite(x).all() for x in (self.qpos, self.force, self.total)
            )
            or self.force.min() < 0
            or self.total.min() < 0
            or self.total[:-1].max(initial=0) >= _LIMIT
            or (self.total.max() >= _LIMIT) != bool(row["hard_overload"])
            or not np.isclose(self.total.max(), row.get("peak_n", self.total.max()))
        ):
            raise ValueError("Inconsistent recorded poses or contact forces")
        self.events = row["events"]
        if np.any(np.diff([0, *(e["step"] for e in self.events), steps]) < 0):
            raise ValueError("Event outside recorded timeline")
        self.last = ticks
        if topic == 0:
            # Stop the excerpt just before the next control decision.
            block = next(i for i, e in enumerate(self.events) if e["event"] == "block")
            for i in range(block + 1, len(self.events)):
                e = self.events[i]
                if e["event"] == "select":
                    self.last = (e["step"] + _STRIDE - 1) // _STRIDE
                    self.events = self.events[:i]
                    break
        self.steps = min(steps, self.last * _STRIDE)
        self.goal = 1000 * (row["scene"]["goal"][0] - row["scene"]["pos"]["target"][0])
        self.image = self.still = None
        self.poster = self.last
        if topic < 3:
            kind = ("block", "release", "switch_rl")[topic]
            for e in self.events:
                if e["event"] == kind and (topic != 1 or e["mech"] != "target"):
                    self.poster = (e["step"] + _STRIDE - 1) // _STRIDE

    def step(self, frame):
        return min(self.steps, frame * _STRIDE)

    def history(self, frame):
        step = self.step(frame)
        return [e for e in self.events if e["step"] <= step]

    def arm(self):
        return "U0" if not self.row["chain"] else f"U1   /   链 {self.row['chain']}"

    def result(self):
        return ("严格通过", _PASS) if self.row["strict"] else ("未通过", _FAIL)


class _View:
    """Fixed camera. Project body origins in the renderer's actual frustum."""

    def __init__(self, model, renderer, scene):
        self.model, self.renderer = model, renderer
        self.data, self.camera = mj.MjData(model), mj.MjvCamera()
        self.opts = mj.MjvOption()
        self.opts.geomgroup[3] = 0
        self.ids = {k: model.body(k).id for k in scene["pos"]}
        self.camera.lookat[:] = np.array(scene["pos"]["target"]) + [0.052, 0, 0.025]
        self.camera.azimuth, self.camera.elevation, self.camera.distance = (
            180,
            -50,
            0.55,
        )

    def labels(self, image, active):
        scene = self.renderer.scene
        cam = mj.mjv_averageCamera(*scene.camera)
        d = ImageDraw.Draw(image)
        side = np.cross(cam.forward, cam.up)
        f = image.height * cam.frustum_near / (cam.frustum_top - cam.frustum_bottom)
        for name, body in self.ids.items():
            delta = self.data.xpos[body] - cam.pos
            scale = f / (delta @ cam.forward)
            x = image.width / 2 + scale * (delta @ side)
            y = image.height / 2 - scale * (delta @ cam.up)
            target = name == "target"
            color = _GOLD if target else _BLUE
            left = int(
                np.clip(
                    x + (-138 if x < image.width / 2 - 10 else 42), 8, image.width - 104
                )
            )
            if target:
                left = int(x) - 48
            top = int(np.clip(y + (118 if target else 30), 6, image.height - 40))
            d.line((x, y, left + 48, top + 17), color, 2)
            d.circle((x, y), 4, color)
            fill, ink = (color, _BG) if name == active else (_BG, color)
            d.rounded_rectangle((left, top, left + 96, top + 34), radius=6, fill=fill)
            _text(d, left + (16 if target else 10), top + 16, name, 20, ink, True)

    def photo(self, take, frame, history):
        if frame <= take.last:
            self.data.qpos[:] = take.qpos[frame]
            mj.mj_forward(self.model, self.data)
            self.renderer.update_scene(
                self.data, camera=self.camera, scene_option=self.opts
            )
            take.image = Image.fromarray(self.renderer.render())
            self.labels(take.image, history[-1]["mech"] if history else None)
            if frame == take.poster:
                take.still = take.image
        return take.image


def _page(title, context, number=None):
    page = Image.new("RGB", _PAGE, _BG)
    d = ImageDraw.Draw(page)
    if number:
        _text(d, 48, 54, f"0{number}", 40, _BLUE, True)
    _text(d, 128 if number else 48, 54, title, 39, bold=True)
    _text(d, 1872, 54, context, 24, _DIM, True, True)
    d.line((48, 105, 1872, 105), _RULE, 2)
    return page


def _event(e):
    label, color = _LABELS.get(e["event"], (e["event"], _DIM))
    if e["event"] == "select":
        label = {"pulse": "短探", "rl": "Safe-RL", "push": "推进"}.get(
            e.get("mode"), label
        )
    if e["event"] in {"block", "barrier"} and "force" in e:
        label += f"   ·   {e['force']:.2f} N"
    return f"{e['mech']}    {label}", color


def _route(history):
    route = [
        e["mech"] if e["event"] == "select" else "Safe-RL"
        for e in history
        if e["event"] in ("select", "switch_rl")
    ]
    return ("…  →  " if len(route) > 5 else "") + "  →  ".join(route[-5:])


def _chart(d, x, right, take, frame, span, ceiling):
    # Time-aligned tracks in chapter four. Never stretch the shorter arm.
    tick, step = min(frame, take.last), take.step(frame)
    peak = take.total[:step].max(initial=0)
    _text(d, x, 890, "总接触力    /    200 Hz", 24, _GOLD, True)
    _text(d, x + 250, 890, "硬停机  15 N", 22, _FAIL)
    _text(d, right - 214, 890, f"指端   {take.force[tick]:.2f} N", 23, _DIM, True, True)
    _text(d, right, 890, f"总峰值   {peak:.2f} N", 24, _GOLD, True, True)
    left, bottom = x + 46, 1014
    scale = (right - left) / span
    for v in (0, _LIMIT):
        y = bottom - 94 * v / ceiling
        _text(d, left - 14, y, str(v), 18, _DIM, right=True)
        if v:
            for i in range(left, right - 10, 20):
                d.line((i, y, i + 10, y), _FAIL, 2)
        else:
            d.line((left, y, right, y), _RULE, 2)
    if step:
        points = list(
            zip(
                left + np.arange(1, step + 1) * scale,
                bottom - 94 * take.total[:step] / ceiling,
            )
        )
        d.line(points, _GOLD, 3)
        d.circle(points[-1], 5, _GOLD if peak < _LIMIT else _FAIL)
    for event in take.history(frame):
        if event["event"] in ("block", "barrier", "switch_rl"):
            i = left + event["step"] * scale
            d.polygon(
                [(i, bottom + 4), (i - 7, bottom + 14), (i + 7, bottom + 14)],
                _LABELS[event["event"]][1],
            )
    _text(d, left, 1046, "0 s", 19, _DIM)
    _text(d, right, 1046, f"{span / _HZ:.3f} s", 19, _DIM, right=True)


def _detail(d, take, frame, history, topic):
    x, right = 1250, 1872
    tick = min(frame, take.last)
    _text(d, x, 155, take.arm(), 30, _INK, True)
    _text(d, right, 155, f"{take.step(frame) / _HZ:.3f} s", 27, _BLUE, True, True)
    d.line((x, 195, right, 195), _RULE, 2)
    _text(d, x, 234, "决策记录", 24, _DIM, True)
    for j, e in enumerate(history[-7:]):
        y = 286 + 50 * j
        text, color = _event(e)
        _text(d, x, y, f"{e['step'] / _HZ:.2f} s", 22, _DIM)
        _text(d, x + 146, y, text, 25, color, j == min(6, len(history) - 1))
    distance = take.qpos[tick, 9] * 1000
    _text(d, x, 644, "目标行程", 25, _DIM, True)
    _text(
        d, right, 644, f"{distance:.1f}   /   {take.goal:.1f} mm", 26, _BLUE, True, True
    )
    d.line((x, 681, right, 681), _RULE, 6)
    end = x + (right - x) * np.clip(distance / take.goal, 0, 1)
    d.line((x, 681, end, 681), _BLUE, 6)
    d.circle((end, 681), 7, _BLUE)
    if topic == 0:
        note = (
            "首段节选    /    护盾主动回撤"
            if any(e["event"] == "block" for e in history)
            else "首段节选    /    探测目标"
        )
    elif topic == 1:
        released = [
            e["mech"]
            for e in history
            if e["event"] == "release" and e["mech"] != "target"
        ]
        note = (
            ("已释放    " + "  →  ".join(released[-3:])) if released else "探索匿名机构"
        )
        if frame == take.last:
            note = "顺序正确，跳过干扰机构"
    else:
        note = "连续记录    /    " + (
            "Safe-RL" if any(e["event"] == "switch_rl" for e in history) else "参数控制"
        )
    _text(d, x, 751, note, 26, _DIM, True)
    if frame == take.last:
        if topic == 0:
            text, color = "目标受阻，未触及硬停机阈值", _GOLD
        elif topic == 2:
            text, color = "终点锁定，严格通过", _PASS
        else:
            text, color = take.result()
    elif history:
        text, color = _event(history[-1])
    else:
        text, color = "开始", _INK
    _text(d, x, 812, text, 32, color, True)


def _frame(view, takes, topic, frame):
    r = takes[0].row
    label = f"FRANKA  V9    /    MuJoCo    /    {r['task']}    /    配置 {r['config']}"
    page = _page(_TITLES[topic], label, topic + 1)
    d = ImageDraw.Draw(page)
    span = max(t.steps for t in takes)
    ceiling = max(16, *(t.total[: t.steps].max() for t in takes))
    for x, t in zip((48, 976), takes):
        history = t.history(frame)
        image = view.photo(t, frame, history)
        if topic < 3:
            page.paste(image.resize((1152, 720), Image.Resampling.BICUBIC), (48, 128))
            _detail(d, t, frame, history, topic)
            right = 1872
        else:
            right = x + 896
            _text(d, x, 149, t.arm(), 30, bold=True)
            if frame >= t.last:
                text, color = t.result()
                _text(d, x + 355, 149, text, 26, color, True)
            _text(d, right, 149, f"{t.step(frame) / _HZ:.3f} s", 25, _DIM, True, True)
            page.paste(image.resize((896, 560), Image.Resampling.LANCZOS), (x, 188))
            if history:
                text, color = _event(history[-1])
                _text(d, x, 787, text, 26, color, True)
            _text(
                d,
                right,
                787,
                f"目标行程   {t.qpos[min(t.last, frame), 9] * 1000:.1f} mm",
                23,
                _DIM,
                right=True,
            )
            _text(d, x, 833, _route(history), 23, _BLUE, True)
        _chart(d, x, right, t, frame, span, ceiling)
    return page


def _preview(sheet, topic, takes):
    """Event stills, with a pair from the first decision divergence."""
    d = ImageDraw.Draw(sheet)
    x, y = 48 + 928 * (topic % 2), 150 + 470 * (topic // 2)
    r = takes[0].row
    _text(d, x, y, f"0{topic + 1}", 28, _BLUE, True)
    _text(d, x + 56, y, _TITLES[topic], 26, bold=True)
    _text(d, x + 896, y, f"{r['task']}   /   {r['config']}", 21, _DIM, right=True)
    if topic == 3:
        for i, t in enumerate(takes):
            left = x + i * 456
            sheet.paste(
                t.still.resize((440, 275), Image.Resampling.LANCZOS), (left, y + 40)
            )
            text, color = t.result()
            _text(d, left, y + 351, t.arm(), 24, _INK, True)
            _text(d, left + 440, y + 351, text, 24, color, True, True)
            _text(d, left, y + 400, f"{t.step(t.poster) / _HZ:.3f} s", 22, _DIM)
            selected = [
                e for e in t.history(t.poster) if e["event"] in ("select", "switch_rl")
            ]
            if selected:
                text, color = _event(selected[-1])
                _text(d, left + 440, y + 400, text, 22, color, right=True)
        return
    t = takes[0]
    sheet.paste(t.still.resize((608, 380), Image.Resampling.LANCZOS), (x, y + 40))
    left = x + 635
    _text(d, left, y + 67, t.arm(), 25, _INK, True)
    _text(d, left, y + 125, f"{t.step(t.poster) / _HZ:.3f} s", 22, _DIM)
    headline = ("target  受阻", "顺序正确", "切换 Safe-RL")[topic]
    _text(d, left, y + 171, headline, 26, _BLUE, True)
    d.line((left, y + 210, x + 896, y + 210), _RULE, 2)
    _text(d, left, y + 248, "片段峰值" if topic == 0 else "全程峰值", 21, _DIM)
    _text(d, left, y + 294, f"{t.total[: t.steps].max():.2f} N", 28, _GOLD, True)
    result, color = ("未触及 15 N", _PASS) if topic == 0 else t.result()
    _text(d, left, y + 381, result, 25, color, True)


def _comparison_stills(takes):
    """Find the first different choice and show the approach it produced."""
    decisions = [
        [e for e in t.events if e["event"] in ("select", "switch_rl")] for t in takes
    ]
    paths = [_path(t.row) for t in takes]
    for i, (a, b) in enumerate(zip(*paths)):
        if a != b:
            break
    else:
        i = min(map(len, paths))
    for t, events in zip(takes, decisions):
        if i < len(events):
            event = events[i]
            # Approach view up to 2 s after the decision, before another choice.
            step = min(t.steps, event["step"] + 2 * _HZ)
            if i + 1 < len(events):
                step = min(step, events[i + 1]["step"])
            t.poster = (step + _STRIDE - 1) // _STRIDE


def _encode(root, groups, video, preview):
    from .interlock_chain_env import model_for

    sheet = _page(
        "联锁机构的探索、解锁与换路", "FRANKA  V9    /    MuJoCo    /    轨迹回放"
    )
    d = ImageDraw.Draw(sheet)
    d.line((960, 130, 960, 1040), _RULE, 2)
    d.line((48, 596, 1872, 596), _RULE, 2)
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
        str(video),
    ]
    chapters, frames = [], 0
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as out:
            for topic, rows in enumerate(groups):
                scene = rows[0]["scene"]
                model = model_for(scene, visual=True)
                takes = [_Take(root, r, model.nq, topic) for r in rows]
                if topic == 3:
                    _comparison_stills(takes)
                last = max(t.last for t in takes)
                with mj.Renderer(model, 600, 960) as renderer:
                    view = _View(model, renderer, scene)
                    for frame in range(last + 1):
                        rgb = _frame(view, takes, topic, frame).tobytes()
                        out.write(rgb)
                for _ in range(_HOLD):
                    out.write(rgb)
                _preview(sheet, topic, takes)
                count = last + 1 + _HOLD
                chapters.append(
                    dict(
                        title=_TITLES[topic],
                        start_frame=frames,
                        terminal_frame=frames + last,
                        frames=count,
                        recordings=[
                            dict(
                                task=t.row["task"],
                                config=t.row["config"],
                                method=t.row["method"],
                                chain=t.row["chain"],
                                trace=t.row["trace"],
                                trace_sha256=t.digest,
                                steps_shown=t.steps,
                                steps_recorded=t.row["steps"],
                                preview_tick=t.poster,
                                events=t.events,
                            )
                            for t in takes
                        ],
                    )
                )
                frames += count
        if encoder.wait():
            raise RuntimeError("Replay encoding failed")
    sheet.save(preview)
    return chapters, frames


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(root: Path, out: Path | None = None):
    """Check ledger, source traces and published media without opening a simulator."""
    root = Path(root).resolve(strict=True)
    out = Path(out) if out is not None else root
    record = json.loads((out / _MANIFEST).read_bytes())
    if (
        _sha(out / _VIDEO) != record["sha256"]
        or _sha(out / _PREVIEW) != record["preview_sha256"]
        or _sha(root / "decisions.jsonl") != record["input_sha256"]["decisions.jsonl"]
    ):
        raise ValueError("Replay digest mismatch")
    for chapter in record["chapters"]:
        for row in chapter["recordings"]:
            _trace(root, row)
    if _decode(out / _VIDEO, record["frames"]) != json.loads(
        (out / _PROOF).read_bytes()
    ):
        raise ValueError("Replay verification changed")
    return record


def render(root: Path, out: Path | None = None):
    """Publish one verified MP4 and four-panel preview to a fresh destination."""
    root = Path(root).resolve(strict=True)
    out = Path(out) if out is not None else root
    outputs = (_VIDEO, _PREVIEW, _PROOF, _MANIFEST)
    for name in outputs:
        if os.path.lexists(out / name):
            raise FileExistsError(out / name)
    inputs = {}
    groups = _select(_ledger(root, "decisions.jsonl", inputs))
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work:
        temp = Path(work)
        chapters, frames = _encode(root, groups, temp / _VIDEO, temp / _PREVIEW)
        proof = _decode(temp / _VIDEO, frames)
        record = dict(
            file=_VIDEO,
            preview=_PREVIEW,
            verification=_PROOF,
            sha256=_sha(temp / _VIDEO),
            preview_sha256=_sha(temp / _PREVIEW),
            input_sha256=inputs,
            frames=frames,
            fps=_FPS,
            duration_s=frames / _FPS,
            final_pose_hold_s=_HOLD / _FPS,
            new_physics_steps=0,
            force_hz=_HZ,
            fingertip_peak_hz=_FPS,
            selection="Illustrative sealed trajectories. Opening probe excerpt, "
            "ordered T5 success skipping the distractor, uninterrupted T6 rescue, "
            "then a matched U0/U1 scene with different choices independent of outcome.",
            chapters=chapters,
        )
        for name, obj in ((_PROOF, proof), (_MANIFEST, record)):
            (temp / name).write_text(
                json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        for name in outputs:
            os.link(temp / name, out / name)
    return record
