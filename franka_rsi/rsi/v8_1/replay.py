"""Offline V8.1 replay. Only recorded poses and force samples drive the display."""

from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from ..v8 import replay as v8
from ..v8.replay import (
    _BG,
    _BLUE,
    _COLUMNS,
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
    _VIEW,
    _text,
)

_PARAM, _SAFE, _ES = "parametric_law", "safe_residual_rl", "unshielded_es_rl"
_CHAINS = {f"chain-{i}" for i in range(1, 6)}
_ROUTE = {_PARAM: "纯参数", _SAFE: "Safe-RL", _ES: "无护盾 ES-RL"}
_PHASE = {"train": "训练", "validate": "验证", "retry": "重试", "final": "终评"}
_RESULT = dict(v8._RESULTS, shield_abort="护盾停机", stall="卡滞")
_TITLES = ("零教师探索与超力保护", "欺骗性中段势垒", "欺骗性双齿棘轮")
_LIMIT = 15


def _select(episodes, decisions):
    """Find witnessed comparisons. Do not synthesize a missing failure or rescue."""

    def key(row):
        return tuple(row[k] for k in ("stage", "task", "config", "perturbation"))

    choices = {(key(d), d["method"]): d for d in decisions}
    groups = {}
    for ep in episodes:
        if ep["stage"] not in ("gate", "sealed") or not ep.get("trace"):
            continue
        group, method = key(ep), ep["method"]
        decision = choices.get((group, method))
        if decision is None or decision["teacher_steps"] or ep.get("teacher_steps"):
            continue
        groups.setdefault(group, {}).setdefault(method, []).append(
            dict(ep, decision=decision)
        )

    gate, rescue, ratchet = [], [], []
    for (stage, task, _, _), arms in sorted(groups.items()):
        if stage == "gate":
            for a in arms.get(_ES, []):
                if (a["phase"], a["route"], a["reason"]) != (
                    "train",
                    _ES,
                    "force_limit",
                ):
                    continue
                for b in arms.get(_SAFE, []):
                    if (
                        b["route"] == _SAFE
                        and b["reason"] == "success"
                        and not b["decision"]["hard_overload"]
                    ):
                        gate.append((a, b))
            continue

        for method in sorted(_CHAINS & arms.keys()):
            rows = arms[method]
            d = rows[0]["decision"]
            if (
                task == "C"
                and d["switched"]
                and d["rescued"]
                and not d["hard_overload"]
                and d["initial"] == _PARAM
                and d["final"] == _SAFE
                and d["strict"]
            ):
                for i, a in enumerate(rows):
                    if (
                        a["phase"] == "validate"
                        and a["route"] == _PARAM
                        and a["reason"] in ("shield_abort", "stall")
                    ):
                        rescue.extend(
                            (a, b)
                            for b in rows[i + 1 :]
                            if b["phase"] in ("retry", "final")
                            and b["route"] == _SAFE
                            and b["reason"] == "success"
                        )
            if task == "D":
                for a in arms.get("U0", []):
                    for b in rows:
                        if (
                            a["phase"] == b["phase"] == "final"
                            and a["layout"] == b["layout"]
                            and a["scene"] == b["scene"]
                            and a["route"] == a["decision"]["final"]
                            and b["route"] == d["final"]
                        ):
                            ratchet.append((a, b))

    for name, pairs in zip(_TITLES, (gate, rescue, ratchet)):
        if not pairs:
            raise ValueError(f"No recorded comparison for {name}")

    def gate_rank(pair):
        a, b = pair
        return b["decision"]["strict"], b["phase"] == "final", a["scene"] == b["scene"]

    def rescue_rank(pair):
        a, b = pair
        return (
            a["reason"] == "shield_abort",
            b["phase"] == "retry",
            a["scene"] == b["scene"],
        )

    def ratchet_rank(pair):
        a, b = pair
        da, db = a["decision"], b["decision"]
        # Prefer different trajectories of route selection in either direction.
        return (
            da["switched"] != db["switched"],
            a["route"] != b["route"],
            da["initial"] != db["initial"],
            da["strict"] != db["strict"],
            a["reason"] != b["reason"],
        )

    return (
        max(gate, key=gate_rank),
        max(rescue, key=rescue_rank),
        max(ratchet, key=ratchet_rank),
    )


class _Take(v8._Take):
    def __init__(self, root, row, nq):
        super().__init__(root, dict(row, case=row["scene"]), nq)
        self.row = row
        if (
            self.force.min() < 0
            or np.any(self.force[:-1] >= _LIMIT)
            or (self.force[-1] >= _LIMIT) != (row["reason"] == "force_limit")
        ):
            raise ValueError("Recorded forces disagree with the safety stop")

    def result(self):
        reason = self.row["reason"]
        return _RESULT.get(reason, reason), _PASS if reason == "success" else _FAIL


class _Scene(v8._Scene):
    """Use V8's pose-only camera, bounded to the active MuJoCo visual objects."""

    def __init__(self, model, renderer, row):
        kind = "ratchet_peg" if row["task"] == "D" else "nonlinear_slot"
        super().__init__(model, renderer, {"case": row["scene"], "task": kind})

    def _cutaway(self, image):
        self.close.lookat[:] = self.data.geom_xpos[self.shoe] + [0, 0.006, 0]
        self.renderer.update_scene(self.data, camera=self.close, scene_option=self.opts)
        scene = self.renderer.scene
        for i in range(scene.ngeom):
            g = scene.geoms[i]
            if g.objtype == mj.mjtObj.mjOBJ_GEOM and 0 <= g.objid < self.model.ngeom:
                if (
                    g.objid != self.shoe
                    and self.model.geom_bodyid[g.objid] not in self.pins
                ):
                    g.rgba[3] = 0
            elif g.objtype == mj.mjtObj.mjOBJ_SITE and 0 <= g.objid < self.model.nsite:
                if not self.model.site(g.objid).name:
                    g.rgba[3] = 0
        detail = Image.fromarray(self.renderer.render()).resize(
            (256, 144), Image.Resampling.LANCZOS
        )
        image.paste(_BG, (self.left - 2, 14, self.left + 258, 162))
        image.paste(detail, (self.left, 16))


def _page(title):
    page = Image.new("RGB", _PAGE, _BG)
    d = ImageDraw.Draw(page)
    _text(d, 48, 54, title, 41, bold=True)
    _text(d, 1872, 54, "FRANKA PANDA    /    MuJoCo    /    V8.1", 25, _DIM, True, True)
    d.line((48, 105, 1872, 105), _RULE, 2)
    return page


def _label(row, topic):
    route = _ROUTE[row["route"]]
    if topic == 0:
        if row["route"] == _SAFE:
            route = f"带护盾 {route}"
        return f"{route}    ·    {_PHASE[row['phase']]}"
    if topic == 1:
        return f"{_PHASE[row['phase']]}    /    {route}"
    d = row["decision"]
    method = row["method"]
    arm = "U0" if method == "U0" else f"U1  ·  {method}"
    path = f"{_ROUTE[d['initial']]}   →   {route}" if d["switched"] else f"保持 {route}"
    return f"{arm}    /    {path}"


def _context(row, *, layout=True):
    stage = "Gate" if row["stage"] == "gate" else "Sealed"
    label = f"{stage}  {row['task']}    /    配置 {row['config']}"
    return label + (f"    /    布局 {row['layout']}" if layout else "")


def _frame(scenes, takes, topic, title, frame):
    page = _page(title)
    d = ImageDraw.Draw(page)
    span = max(t.steps for t in takes) / _HZ
    ceiling = max(20, 5 * np.ceil(max(t.force.max() for t in takes) / 5))
    for x, scene, t in zip(_COLUMNS, scenes, takes):
        right = x + _VIEW[0]
        tick, step = min(t.ticks, frame), min(t.steps, frame * _STRIDE)
        _text(d, x, 145, _label(t.row, topic), 30, bold=True)
        if tick == t.ticks:
            result, color = t.result()
            _text(d, right, 145, result, 28, color, True, True)
        page.paste(scene.photo(t, frame), (x, 183))
        _text(
            d,
            x,
            724,
            f"行程   {t.travel[tick]:.1f}  /  {t.goal:.1f} mm",
            25,
            _BLUE,
            True,
        )
        _text(
            d,
            right,
            724,
            f"{step / _HZ:.3f} s    /    {t.steps / _HZ:.3f} s",
            24,
            _DIM,
            right=True,
        )
        d.line((x, 760, right, 760), _RULE, 5)
        pos = x + _VIEW[0] * np.clip(t.travel[tick] / t.goal, 0, 1)
        d.line((x, 760, pos, 760), _BLUE, 5)
        d.circle((pos, 760), 7, _BLUE)
        peak = t.force[:step].max(initial=0)
        _text(d, x, 807, "总接触力    /    200 Hz", 25, _GOLD, True)
        _text(d, x + 366, 807, "停机阈值   15 N", 23, _FAIL)
        _text(d, right, 807, f"峰值   {peak:.2f} N", 25, _GOLD, True, True)
        # Synchronous horizontal axes include every 5 ms sample, even if the
        # terminal pose is captured between two control boundaries.
        left, bottom = x + 59, 938
        for value in (0, _LIMIT, ceiling):
            y = bottom - 90 * value / ceiling
            if value == _LIMIT:
                for i in range(left, right - 9, 18):
                    d.line((i, y, i + 9, y), _FAIL, 2)
            else:
                d.line((left, y, right, y), _RULE, 2)
            _text(d, left - 12, y, f"{value:g}", 18, _DIM, right=True)
        if step:
            points = list(
                zip(
                    left + (right - left) * t.force_times[:step] / span,
                    bottom - 90 * t.force[:step] / ceiling,
                )
            )
            d.line(points, _GOLD, 3)
            d.circle(points[-1], 5, _FAIL if peak >= _LIMIT else _GOLD)
        _text(d, left, 967, "0 s", 18, _DIM)
        _text(d, right, 967, f"{span:.3f} s", 18, _DIM, right=True)
        event = t.row.get("event")
        if event and event["t"] <= step / _HZ:
            trigger = left + (right - left) * event["t"] / span
            d.line((trigger, bottom - 90, trigger, bottom), _BLUE, 2)
            _text(d, x + 356, 967, f"护盾开始卸载   {event['t']:.3f} s", 19, _BLUE)
        _text(d, x, 1023, _context(t.row), 22, _DIM)
        decision = t.row["decision"]
        if topic == 0:
            note = f"教师 {decision['teacher_steps']} 步    /    全程超力 {decision['hard_overload']} 次"
        elif topic == 1:
            note = f"U1   ·   {t.row['method']}    /    纯参数  →  Safe-RL"
        else:
            note = f"全程 {decision['steps']} 步    /    严格判定 " + (
                "通过" if decision["strict"] else "未通过"
            )
        _text(d, right, 1023, note, 22, _INK, right=True)
    return page


def _preview(sheet, topic, takes):
    """Two paired panels above and separate U0/U1 panels below."""
    d = ImageDraw.Draw(sheet)
    if topic < 2:
        x = _COLUMNS[topic]
        _text(d, x, 150, f"0{topic + 1}", 31, _BLUE, True)
        _text(d, x + 62, 150, _TITLES[topic], 28, bold=True)
        _text(
            d, x + 896, 150, _context(takes[0].row, layout=False), 22, _DIM, right=True
        )
        for i, t in enumerate(takes):
            left = x + 456 * i
            sheet.paste(
                t.image.resize((440, 248), Image.Resampling.LANCZOS), (left, 190)
            )
            _text(d, left, 476, _label(t.row, topic), 24, bold=True)
            _text(d, left + 440, 476, f"布局 {t.row['layout']}", 20, _DIM, right=True)
            result, color = t.result()
            _text(d, left, 522, result, 24, color, True)
            _text(
                d, left + 440, 522, f"峰值 {t.force.max():.2f} N", 22, _GOLD, right=True
            )
        return
    d.line((48, 566, 1872, 566), _RULE, 2)
    d.line((960, 130, 960, 1040), _RULE, 2)
    for i, (x, t) in enumerate(zip(_COLUMNS, takes)):
        _text(d, x, 615, f"0{i + 3}", 31, _BLUE, True)
        _text(d, x + 62, 615, _label(t.row, topic), 28, bold=True)
        sheet.paste(t.image.resize((560, 315), Image.Resampling.LANCZOS), (x, 657))
        left = x + 590
        decision = t.row["decision"]
        result, color = t.result()
        _text(d, left, 682, "本次终评", 22, _DIM)
        _text(d, left, 727, result, 27, color, True)
        _text(d, left, 787, "全流程严格判定", 22, _DIM)
        passed = decision["strict"]
        _text(
            d,
            left,
            832,
            "通过" if passed else "未通过",
            27,
            _PASS if passed else _FAIL,
            True,
        )
        _text(d, left, 893, f"峰值    {t.force.max():.2f} N", 22, _GOLD)
        _text(d, left, 945, f"全程    {decision['steps']} 步", 22)
        _text(d, x, 1020, f"{_TITLES[topic]}    /    {_context(t.row)}", 23, _DIM)


def _encode(root, groups, video, preview):
    from .world import model_for

    sheet = _page("零教师学习、失败恢复与路线切换")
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
        with encoder.stdin as writer:
            for topic, pair in enumerate(groups):
                title = f"0{topic + 1}    /    {_TITLES[topic]}"
                scenes, takes = [], []
                with ExitStack() as stack:
                    for row in pair:
                        # Matching configurations can have different recorded layouts.
                        model = model_for(row["scene"], visual=True)
                        takes.append(_Take(root, row, model.nq))
                        if scenes and scenes[0].model is model:
                            scenes.append(scenes[0])
                        else:
                            renderer = stack.enter_context(
                                mj.Renderer(model, _VIEW[1], _VIEW[0])
                            )
                            scenes.append(_Scene(model, renderer, row))
                    last = max(t.ticks for t in takes)
                    for frame in range(last + 1):
                        rgb = _frame(scenes, takes, topic, title, frame).tobytes()
                        writer.write(rgb)
                for _ in range(2 * _FPS):
                    writer.write(rgb)
                _preview(sheet, topic, takes)
                count = last + 1 + 2 * _FPS
                chapters.append(
                    dict(
                        title=title,
                        start_frame=frames,
                        terminal_frame=frames + last,
                        frames=count,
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


def _decode(video, frames):
    """ffprobe counts decoded frames. Reject partial or error-concealed reads."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,duration,nb_read_frames",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stderr:
        raise ValueError(result.stderr)
    report = json.loads(result.stdout)
    (stream,) = report["streams"]
    if (
        stream["codec_name"] != "h264"
        or (stream["width"], stream["height"]) != _PAGE
        or stream["r_frame_rate"] != f"{_FPS}/1"
        or int(stream["nb_read_frames"]) != frames
        or not np.isclose(float(stream["duration"]), frames / _FPS)
    ):
        raise ValueError("Decoded video does not match the recorded timeline")
    return report


_VIDEO, _PREVIEW = "replay.mp4", "replay-preview.png"
_PROOF, _MANIFEST = "video-verified.json", "replay.json"


def verify(root: Path) -> dict:
    """Verify a published replay in place, without rendering or rewriting it."""
    root = Path(root)
    record = json.loads((root / _MANIFEST).read_bytes())
    hashes = {_VIDEO: record["sha256"], _PREVIEW: record["preview_sha256"]}
    for name in ("episodes.jsonl", "decisions.jsonl"):
        hashes[name] = record["input_sha256"][name]
    for name, digest in hashes.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Replay digest mismatch for {name}")
    if _decode(root / _VIDEO, record["frames"]) != json.loads(
        (root / _PROOF).read_bytes()
    ):
        raise ValueError("Changed video verification")
    return record


def render(root: Path) -> dict:
    """Publish once after successful full decode. Never run a policy or a rollout."""
    root = Path(root).resolve(strict=True)
    outputs = (_VIDEO, _PREVIEW, _PROOF, _MANIFEST)
    for name in outputs:
        if os.path.lexists(root / name):
            raise FileExistsError(name)
    inputs = {}
    groups = _select(
        v8._ledger(root, "episodes.jsonl", inputs),
        v8._ledger(root, "decisions.jsonl", inputs),
    )
    with tempfile.TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        chapters, frames = _encode(root, groups, temp / _VIDEO, temp / _PREVIEW)
        proof = _decode(temp / _VIDEO, frames)
        record = dict(
            file=_VIDEO,
            preview=_PREVIEW,
            verification=_PROOF,
            input_sha256=inputs,
            sha256=sha256((temp / _VIDEO).read_bytes()).hexdigest(),
            preview_sha256=sha256((temp / _PREVIEW).read_bytes()).hexdigest(),
            selection="Illustrative outcomes. Gate pairs ES training overload and safe success "
            "by configuration. Sealed C pairs a failed validation with the same chain's "
            "rescue. Sealed D matches U0 and U1 final scenes, preferring different switch "
            "decisions in either direction.",
            frames=frames,
            fps=_FPS,
            duration_s=frames / _FPS,
            final_pose_hold_s=2,
            new_physics_steps=0,
            force_hz=_HZ,
            chapters=chapters,
        )
        for name, obj in ((_PROOF, proof), (_MANIFEST, record)):
            (temp / name).write_text(
                json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        for name in outputs:
            os.link(temp / name, root / name)
    return record
