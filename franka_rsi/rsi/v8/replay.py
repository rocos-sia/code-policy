"""Pair recorded V8 final episodes and render their saved poses without integration.

Use MUJOCO_GL=egl on headless hosts. Requires ffmpeg and Noto Sans CJK SC.
"""

from __future__ import annotations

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

_FPS, _HZ = 20, 200
_STRIDE = _HZ // _FPS
_PAGE, _VIEW = (1920, 1080), (896, 504)
_COLUMNS = (48, 976)
_BG, _INK, _DIM, _RULE = "#0c1824", "#f5f9fc", "#b0c2d4", "#344c60"
_BLUE, _GOLD, _PASS, _FAIL = "#80dfff", "#fcce7e", "#78e3ba", "#ff9987"
_TASKS = dict(
    nonlinear_slot="非线性滑槽",
    ratchet_peg="棘轮插合",
    drawer_v8="抽屉",
    latch_v8="弹簧门闩",
)
_ROUTES = dict(
    parametric_law="纯参数控制",
    residual_bc="Residual BC",
    residual_dagger="Residual DAgger",
    residual_es_rl="Residual ES-RL",
)
_CHAINS = {f"chain-{i}" for i in range(1, 6)}
_RESULTS = dict(
    success="成功",
    timeout="超时",
    force_limit="超力停机",
    bounds="越界",
    forbidden_collision="碰撞",
)


def _ledger(root, name, digests):
    digest = sha256()
    with (root / name).open("rb") as source:
        for line in source:
            digest.update(line)
            yield json.loads(line)
    digests[name] = digest.hexdigest()


def _select(episodes, decisions):
    """Select illustrations, never infer aggregate success from a replay."""

    def key(r):
        return r["task"], r["config"], r["method"]

    choices = {key(r): r for r in decisions if r["split"] == "Sealed"}
    groups = {}
    for ep in episodes:
        if ep["split"] != "Sealed" or ep["stage"] != "final" or key(ep) not in choices:
            continue
        task, config, method = key(ep)
        if task not in _TASKS or ep["layout"] not in (20, 21) or not ep.get("trace"):
            continue
        decision = choices[key(ep)]
        groups.setdefault((task, config, ep["layout"]), {})[method] = dict(
            ep,
            route=decision["route"],
            strict=decision["strict"],
            total_steps=decision["steps"],
            teacher_steps=decision["teacher_steps"],
        )

    pairs = {"nonlinear_slot": [], "ratchet_peg": [], "route": []}
    for (task, _, _), rows in sorted(groups.items()):
        a = rows.get("always_parametric")
        if task in pairs and a and a["route"] == "parametric_law":
            candidates = {"always_dagger": "residual_dagger"}
            if task == "ratchet_peg":
                candidates.update(
                    always_bc="residual_bc", always_es_rl="residual_es_rl"
                )
            for method, route in candidates.items():
                b = rows.get(method)
                if b and b["route"] == route and a["case"] == b["case"]:
                    pairs[task].append((a, b))
        a = rows.get("U0")
        for method, b in sorted(rows.items()):
            if a and method in _CHAINS and a["case"] == b["case"]:
                pairs["route"].append((a, b))

    def score(pair):
        a, b = pair
        if a["method"] == "always_parametric":
            return (
                a["reason"] != "success" and b["reason"] == "success",
                b["reason"] == "success",
                b["route"] == "residual_dagger",
                a["reason"] == "timeout",
                b["strict"],
            )
        return (
            a["route"] != b["route"],
            (a["reason"] == "success") != (b["reason"] == "success"),
            a["reason"] == "timeout" or b["reason"] == "timeout",
            a["strict"] != b["strict"],
        )

    for name, options in pairs.items():
        if not options:
            raise ValueError(f"No matched V8 replay for {name}")
    return [max(options, key=score) for options in pairs.values()]


class _Take:
    def __init__(self, root, row, nq):
        self.row = row
        self.steps = row["steps"]
        self.ticks = (self.steps + _STRIDE - 1) // _STRIDE
        path = (root / row["trace"]).resolve(strict=True)
        if root not in path.parents or path.suffix != ".npz":
            raise ValueError("Expected a local trace")
        raw = path.read_bytes()
        self.digest = sha256(raw).hexdigest()
        if row.get("trace_sha256", self.digest) != self.digest:
            raise ValueError(f"Trace digest mismatch for {path.name}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as trace:
            self.qpos, self.force = trace["qpos"], trace["forces"]
        if (
            self.steps <= 0
            or self.qpos.shape != (self.ticks + 1, nq)
            or self.force.shape != (self.steps,)
            or not np.isfinite(self.qpos).all()
            or not np.isfinite(self.force).all()
            or not np.isclose(self.force.max(), row["peak_n"])
        ):
            raise ValueError(f"Invalid trace for {path.name}")
        self.travel = self.qpos[:, 9] * 1000
        self.goal = row["case"]["distance"] * 1000
        # Preserve the timestamp of a partial last tick and every inter-pose force peak.
        self.times = np.minimum(np.arange(self.ticks + 1) * _STRIDE, self.steps) / _HZ
        self.force_times = np.arange(1, self.steps + 1) / _HZ
        self.image = None

    def result(self):
        reason = self.row["reason"]
        if reason == "success":
            return _RESULTS[reason], _PASS
        label = _RESULTS.get(reason, reason)
        if self.row["task"] == "ratchet_peg":
            retreat = self.travel.max() - self.travel[-1]
            if retreat >= 1:
                label += f"  ·  回退 {retreat:.1f} mm"
            elif (
                reason == "timeout"
                and self.travel[-1] < self.goal
                and np.ptp(self.travel[-11:]) < 1
            ):
                label += "  ·  卡滞"
        return label, _FAIL


class _Scene:
    """Both sides share the same geometry, camera, renderer and projection."""

    def __init__(self, model, renderer, row):
        self.model = model
        self.data = mj.MjData(model)
        self.renderer = renderer
        self.opts = mj.MjvOption()
        self.opts.geomgroup[3] = 0  # Panda collision geometry
        self.camera = mj.MjvCamera()
        case = row["case"]
        self.camera.lookat[:] = (np.array(case["start"]) + case["pivot"]) / 2
        self.camera.azimuth, self.camera.elevation = {
            "nonlinear_slot": (103, -27),
            "ratchet_peg": (257, -19),
            "drawer_v8": (53, -18),
            "latch_v8": (97, -16),
        }[row["task"]]
        self.camera.distance = 0.41 if row["task"] == "drawer_v8" else 0.28
        self.inset = row["task"] in ("nonlinear_slot", "ratchet_peg")
        if self.inset:
            slot = row["task"] == "nonlinear_slot"
            self.left = 624 if slot else 16
            self.close = mj.MjvCamera()
            self.close.azimuth = 90 if slot else 270
            self.close.elevation, self.close.distance = -90, 0.064
            self.shoe = model.geom("cam" if slot else "bead").id
            self.pins = {model.body(name).id for name in ("pin", "early")}

    def _cutaway(self, image):
        # Follow the shoe from above. Hide occluders only in the temporary
        # visualization scene, keeping both spring followers at recorded poses.
        self.close.lookat[:] = self.data.geom_xpos[self.shoe] + [0, 0.006, 0]
        self.renderer.update_scene(self.data, camera=self.close, scene_option=self.opts)
        for g in self.renderer.scene.geoms:
            if g.objtype == mj.mjtObj.mjOBJ_GEOM:
                if (
                    g.objid != self.shoe
                    and self.model.geom_bodyid[g.objid] not in self.pins
                ):
                    g.rgba[3] = 0
            elif (
                g.objtype == mj.mjtObj.mjOBJ_SITE and not self.model.site(g.objid).name
            ):
                g.rgba[3] = 0
        insert = Image.fromarray(self.renderer.render()).resize(
            (256, 144), Image.Resampling.LANCZOS
        )
        image.paste(_BG, (self.left - 2, 14, self.left + 258, 162))
        image.paste(insert, (self.left, 16))

    def photo(self, take, frame):
        if frame <= take.ticks:
            self.data.qpos[:] = take.qpos[frame]
            mj.mj_fwdPosition(self.model, self.data)
            self.renderer.update_scene(
                self.data, camera=self.camera, scene_option=self.opts
            )
            take.image = Image.fromarray(self.renderer.render())
            if self.inset:
                self._cutaway(take.image)
        return take.image


@lru_cache
def _font(size, bold):
    name = "NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"
    return ImageFont.truetype(name, size, index=2)


def _text(d, x, y, text, size=26, color=_INK, bold=False, right=False):
    d.text((x, y), text, color, font=_font(size, bold), anchor="rm" if right else "lm")


def _page(title):
    image = Image.new("RGB", _PAGE, _BG)
    d = ImageDraw.Draw(image)
    _text(d, 48, 54, title, 42, bold=True)
    _text(
        d, 1872, 54, "FRANKA PANDA     /     MuJoCo     /     V8", 25, _DIM, True, True
    )
    d.line((48, 105, 1872, 105), _RULE, 2)
    return image


def _label(take):
    route = _ROUTES.get(take.row["route"], take.row["route"])
    method = take.row["method"]
    if method.startswith("chain-"):
        return f"U1    /    {method}    /    {route}"
    return f"U0    /    {route}" if method == "U0" else route


def _chart(d, x, y, times, values, color, span, limits, goal=None):
    lo, hi = limits
    right, bottom = x + 837, y + 79

    def scale(v):
        return bottom - 79 * (v - lo) / (hi - lo)

    for v in limits:
        d.line((x, scale(v), right, scale(v)), _RULE, 2)
        _text(d, x - 10, scale(v), f"{v:g}", 19, _DIM, right=True)
    if goal is not None:
        for i in range(x, right, 18):
            d.line((i, scale(goal), i + 9, scale(goal)), _PASS, 2)
    if len(times):
        points = list(zip(x + 837 * times / span, scale(values)))
        d.line(points, color, 4)
        d.circle(points[-1], 5, color)


def _frame(scene, takes, title, frame):
    page = _page(title)
    d = ImageDraw.Draw(page)
    span = max(t.steps for t in takes) / _HZ
    travel = (
        10 * np.floor(min(t.travel.min() for t in takes) / 10),
        10 * np.ceil(max(max(t.travel.max(), t.goal + 1) for t in takes) / 10),
    )
    force = (0, max(5, 5 * np.ceil(max(t.force.max() for t in takes) / 5)))
    for x, t in zip(_COLUMNS, takes):
        right = x + _VIEW[0]
        tick = min(t.ticks, frame)
        step = min(t.steps, tick * _STRIDE)
        _text(d, x, 146, _label(t), 30, bold=True)
        if tick == t.ticks:
            result, color = t.result()
            _text(d, right, 146, result, 27, color, True, True)
        page.paste(scene.photo(t, frame), (x, 183))
        _text(d, x, 725, f"推进位移   {t.travel[tick]:.1f} mm", 25, _BLUE, True)
        _text(d, right, 725, f"目标   {t.goal:.1f} mm", 25, _PASS, right=True)
        _chart(
            d,
            x + 59,
            759,
            t.times[: tick + 1],
            t.travel[: tick + 1],
            _BLUE,
            span,
            travel,
            t.goal,
        )
        _text(d, x, 874, "总接触力", 25, _GOLD, True)
        peak = t.force[:step].max(initial=0)
        _text(d, right, 874, f"峰值   {peak:.2f} N", 25, _GOLD, right=True)
        _chart(d, x + 59, 908, t.force_times[:step], t.force[:step], _GOLD, span, force)
        r = t.row
        _text(d, x, 1033, f"配置 {r['config']}    /    布局 {r['layout']}", 23, _DIM)
        if r["method"].startswith("always_"):
            _text(d, x + 332, 1033, "小窗为接触件俯视图", 22, _DIM)
        else:
            _text(
                d,
                x + 322,
                1033,
                f"总步数 {r['total_steps']}    教师 {r['teacher_steps']}",
                22,
                _DIM,
            )
        phase = "终帧" if tick == t.ticks else "回放"
        _text(
            d,
            right,
            1033,
            f"{phase}   {step / _HZ:.3f} s    /    {span:.3f} s",
            23,
            _DIM,
            right=True,
        )
    return page


def _preview(sheet, topic, takes):
    d = ImageDraw.Draw(sheet)
    r = takes[0].row
    detail = (
        f"{_TASKS[r['task']]}    /    配置 {r['config']}    /    布局 {r['layout']}"
    )
    if topic < 2:
        x = _COLUMNS[topic]
        _text(d, x, 150, "AB"[topic], 31, _BLUE, True)
        _text(d, x + 53, 150, detail, 28, bold=True)
        for i, t in enumerate(takes):
            left = x + i * 456
            sheet.paste(
                t.image.resize((440, 248), Image.Resampling.LANCZOS), (left, 194)
            )
            _text(d, left, 477, _label(t), 24, bold=True)
            result, color = t.result()
            _text(d, left, 523, result, 23, color, True)
            _text(
                d,
                left + 440,
                523,
                f"{t.travel[-1]:.1f} / {t.goal:.1f} mm",
                21,
                _DIM,
                right=True,
            )
        return
    d.line((48, 565, 1872, 565), _RULE, 2)
    d.line((960, 127, 960, 1040), _RULE, 2)
    for i, (x, t) in enumerate(zip(_COLUMNS, takes)):
        _text(d, x, 614, "CD"[i], 31, _BLUE, True)
        _text(d, x + 53, 614, _label(t), 28, bold=True)
        sheet.paste(t.image.resize((560, 315), Image.Resampling.LANCZOS), (x, 659))
        result, color = t.result()
        left = x + 591
        _text(d, left, 681, "本次终评", 22, _DIM)
        _text(d, left, 727, result, 26, color, True)
        _text(d, left, 800, "全流程严格判定", 22, _DIM)
        passed = t.row["strict"]
        _text(
            d,
            left,
            845,
            "通过" if passed else "未通过",
            26,
            _PASS if passed else _FAIL,
            True,
        )
        _text(d, left, 913, f"总步数    {t.row['total_steps']}", 23)
        _text(d, left, 959, f"教师步数    {t.row['teacher_steps']}", 23)
        _text(d, x, 1020, detail, 23, _DIM)


def _encode(root, groups, video, preview):
    from .world import model_for

    sheet = _page("控制路线与终评结果    /    同配置回放")
    chapters, frames = [], 0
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
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as writer:
            for topic, pair in enumerate(groups):
                row = pair[0]
                task = _TASKS[row["task"]]
                title = f"0{topic + 1}    /    {task}" + (
                    "    ·    U0 与 U1 的路线选择" if topic == 2 else ""
                )
                model = model_for(row["case"], visual=True)
                takes = [_Take(root, ep, model.nq) for ep in pair]
                last = max(t.ticks for t in takes)
                with mj.Renderer(model, _VIEW[1], _VIEW[0]) as renderer:
                    scene = _Scene(model, renderer, row)
                    for frame in range(last + 1):
                        rgb = _frame(scene, takes, title, frame).tobytes()
                        writer.write(rgb)
                for _ in range(2 * _FPS):
                    writer.write(rgb)
                _preview(sheet, topic, takes)
                count = last + 1 + 2 * _FPS
                chapters.append(
                    dict(
                        title=title,
                        start_frame=frames,
                        frames=count,
                        terminal_frame=frames + last,
                        recordings=[
                            dict(t.row, trace_sha256=t.digest, ticks=t.ticks)
                            for t in takes
                        ],
                    )
                )
                frames += count
        if encoder.wait():
            raise RuntimeError("Replay encoding failed")
    sheet.save(preview)
    return chapters, frames


def render(root: Path) -> dict:
    """Publish the video, four-panel preview and trace provenance once."""
    root = Path(root).resolve(strict=True)
    video, preview, sidecar = "replay.mp4", "replay-preview.png", "replay.json"
    for name in (video, preview, sidecar):
        if os.path.lexists(root / name):
            raise FileExistsError(name)
    inputs = {}
    groups = _select(
        _ledger(root, "episodes.jsonl", inputs),
        _ledger(root, "decisions.jsonl", inputs),
    )
    with tempfile.TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        chapters, frames = _encode(root, groups, temp / video, temp / preview)
        record = dict(
            file=video,
            preview=preview,
            input_sha256=inputs,
            sha256=sha256((temp / video).read_bytes()).hexdigest(),
            preview_sha256=sha256((temp / preview).read_bytes()).hexdigest(),
            selection="Matched Sealed finals. Prefer parameter failure vs residual success, "
            "DAgger first with BC or ES-RL also eligible for the ratchet. Fall back to "
            "observed outcomes if unavailable. U0 vs U1 prefers different routes and "
            "discordant results in either direction.",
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
            os.link(temp / name, root / name)
    return record
