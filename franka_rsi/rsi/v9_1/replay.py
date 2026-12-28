"""Post-seal V9.1 illustrations. Only reproject recorded poses, never integrate."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import ImageDraw, Image

from ..v8.replay import (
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
from ..v9.replay import (
    _View,
    _chart,
    _event,
    _page,
    _path,
    _route,
    _sha,
    _trace,
)

_LEGACY = "v9_legacy_no_guard"
_HOLD = 2 * _FPS
_VIDEO, _PREVIEW = "replay.mp4", "replay-preview.png"
_PROOF, _MANIFEST = "video-verified.json", "replay.json"


def _renewals(tip, contacts, force):
    """The first loaded command after unloading must revisit a loaded body."""
    seen = set()
    for tick in range(1, len(force)):
        i = (tick - 1) * _STRIDE
        j = tick * _STRIDE
        if force[tick - 1] < 0.25 <= force[tick]:
            peak = i + int(tip[i:j].argmax())
            if contacts[peak] in seen:
                yield tick, peak, int(contacts[peak])
        seen.update(contacts[i:j][(tip[i:j] >= 0.25) & (contacts[i:j] >= 0)])


class _Take:
    """Frame zero is the initial pose. Tick k ends command k-1, even on a partial tick."""

    def __init__(self, root, row):
        self.row, self.events = row, row["events"]
        self.steps = n = row["steps"]
        self.last = k = (n + _STRIDE - 1) // _STRIDE
        if not row["trace_sha256"]:
            raise ValueError("Missing trace digest")
        raw, self.digest = _trace(root, row)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            self.qpos, self.force, self.total = z["qpos"], z["force"], z["totals"]
            tip, contacts, clock = z["tip_force"], z["contacts"], z["clock"]
            self.guard, travel = z["guard"], z["travel"]
            self.gates = z["gates"] if row["task"] == "T7" else None
        if (
            n <= 0
            or self.qpos.ndim != 2
            or self.qpos.shape[1] <= 9
            or len(self.qpos) != k + 1
            or self.force.shape != (k + 1,)
            or self.guard.shape != (k, 8)
            or any(a.shape != (n,) for a in (tip, contacts, clock, travel, self.total))
            or not all(
                np.isfinite(a).all()
                for a in (self.qpos, self.guard, self.total, tip, travel)
            )
            or not np.allclose(clock, np.arange(1, n + 1) / _HZ, rtol=0, atol=1e-8)
            or not np.allclose(
                self.force, np.r_[0, np.maximum.reduceat(tip, np.arange(0, n, _STRIDE))]
            )
            or min(self.total.min(), tip.min()) < 0
            or np.any(tip > self.total + 1e-8)
            or not np.isin(contacts, np.arange(-1, len(row["scene"]["pos"]))).all()
            or not np.allclose(
                self.qpos[1:, 9],
                travel[np.minimum(np.arange(1, k + 1) * _STRIDE, n) - 1],
            )
            or not np.isin(self.guard[:, 0], [0, 1]).all()
            or self.total[:-1].max(initial=0) >= 15
            or (self.total[-1] >= 15) != bool(row["hard_overload"])
            or not np.isclose(self.total.max(), row["peak_n"])
            or (row["reason"] == "force_limit") != bool(row["hard_overload"])
            or (row["reason"] == "success") != bool(row["strict"])
            or (row["method"] == _LEGACY and self.guard[:, 0].any())
        ):
            raise ValueError("Inconsistent recorded poses, clock or forces")
        if self.gates is not None and (
            self.gates.shape != (n, 2)
            or not np.isin(self.gates, [0, 1]).all()
            or np.any(self.gates[1:] < self.gates[:-1])
            or np.any(self.gates[:, 1] > self.gates[:, 0])
            or (row["strict"] and not self.gates[-1].all())
        ):
            raise ValueError("Inconsistent T7 detent record")
        if np.any(np.diff([0, *(e["step"] for e in self.events), n]) < 0):
            raise ValueError("Event outside recorded timeline")
        scene = row["scene"]
        self.goal = 1000 * (scene["goal"][0] - scene["pos"]["target"][0])
        self.limited = (self.guard[:, 0] > 0) & (self.guard[:, 4] > self.guard[:, 5])
        self.renewals = [
            dict(
                tick=t,
                peak_step=i + 1,
                body_id=b,
                tip_n=float(tip[i]),
                total_n=float(self.total[i]),
                travel_mm=float(1000 * travel[i]),
                limited=bool(self.limited[t - 1]),
            )
            for t, i, b in _renewals(tip, contacts, self.force)
        ]
        self.mid = [
            e
            for e in self.renewals
            if e["body_id"] == 0
            and 0.05 * self.goal < e["travel_mm"] < 0.95 * self.goal
        ]
        self.poster = self.last
        self.image = self.still = None

    def step(self, frame):
        return min(self.steps, _STRIDE * frame)

    def history(self, frame):
        step = self.step(frame)
        return [e for e in self.events if e["step"] <= step]

    def arm(self):
        if self.row["method"] == "U0":
            return "U0"
        mode = "V9 对照" if self.row["method"] == _LEGACY else "U1"
        return f"{mode}   /   链 {self.row['chain']}"

    def result(self):
        if self.row["hard_overload"]:
            return "超力硬停", _FAIL
        return ("严格通过", _PASS) if self.row["strict"] else ("未通过", _FAIL)

    def recording(self):
        keys = (
            "task",
            "config",
            "method",
            "chain",
            "trace",
            "trace_sha256",
            "steps",
            "events",
            "reason",
            "peak_n",
            "strict",
        )
        return dict(
            {key: self.row[key] for key in keys},
            steps_shown=self.steps,
            steps_recorded=self.steps,
            preview_tick=self.poster,
            preview_step=self.step(self.poster),
            renewed_contacts=self.renewals,
            limited_commands=int(self.limited.sum()),
            detent_release_steps=[
                int(np.argmax(col)) + 1 if col.any() else None for col in self.gates.T
            ]
            if self.gates is not None
            else [],
        )


def _matched(a, b):
    return all(a[k] == b[k] for k in ("task", "config", "perturbation", "scene"))


def _select(root, rows):
    """Illustrative examples only. Never choose the U0/U1 comparison by outcome."""
    eligible = sorted(
        (
            r
            for r in rows
            if r["stage"] == "sealed"
            and r["task"] in ("T5", "T6", "T7")
            and r.get("trace")
            and not r["teacher_steps"]
            and _path(r)
        ),
        key=lambda r: (r["task"], r["config"], r["chain"]),
    )
    baseline = {
        r["config"]: r for r in eligible if r["method"] == "U0" and r["chain"] == 0
    }
    legacy = {(r["config"], r["chain"]): r for r in eligible if r["method"] == _LEGACY}
    pairs, vaults, contrasts = [], [], []
    for r in eligible:
        if r["method"] != "U1" or r["chain"] not in range(1, 6):
            continue
        a = legacy.get((r["config"], r["chain"]))
        if (
            r["task"] in ("T6", "T7")
            and a
            and _matched(a, r)
            and all(a[key] == r[key] for key in ("policy_sha256", "knowledge_sha256"))
        ):
            pairs.append((a, r))
        if r["task"] == "T7":
            vaults.append(r)
        b = baseline.get(r["config"])
        if b and _matched(b, r):
            contrasts.append((b, r))
    if not pairs or not vaults or not contrasts:
        raise ValueError("Missing matched sealed replay witnesses")

    # Prefer actual target recontact at 5–95% travel, including a truncated final
    # control interval. If unavailable, show and label what was actually recorded.
    def safety_pair():
        for a, b in sorted(
            pairs,
            key=lambda pair: (
                -pair[0]["hard_overload"],
                -pair[1]["strict"],
                pair[0]["task"],
            ),
        ):
            left, right = _Take(root, a), _Take(root, b)
            impact = next((e for e in left.mid if e["tick"] == left.last), None)
            target = impact["travel_mm"] if impact else right.goal / 2
            if right.mid:
                right.poster = min(
                    right.mid,
                    key=lambda e: (not e["limited"], abs(e["travel_mm"] - target)),
                )["tick"]
            elif impact:
                right.poster = int(np.argmin(np.abs(right.qpos[:, 9] * 1000 - target)))
            score = (
                bool(a["hard_overload"] and impact),
                a["hard_overload"],
                b["strict"],
                any(e["limited"] for e in right.mid),
                bool(right.mid),
                bool(right.limited.any()),
            )
            yield score, left, right
            if all(score) or not a["hard_overload"]:
                break

    _, left, right = max(safety_pair(), key=lambda v: v[0])
    ordered = sorted(
        vaults,
        key=lambda r: (
            -r["strict"],
            -r["order_correct"],
            r["config"] == right.row["config"],
            -r["distractor_skip"],
        ),
    )
    vault = _Take(root, ordered[0])
    if vault.gates[-1].all():
        vault.poster = (int(np.argmax(vault.gates[:, 1])) + _STRIDE) // _STRIDE

    def different(pair):
        p, q = map(_path, pair)
        return p[1:2] != q[1:2], p != q

    contrast = tuple(_Take(root, r) for r in max(contrasts, key=different))
    # The still must be strictly before the next choice, otherwise the two
    # labels can show a shared next decision instead of the divergence.
    p, q = (_path(t.row) for t in contrast)
    first = next(
        (i for i, (a, b) in enumerate(zip(p, q)) if a != b), min(len(p), len(q))
    )
    for t in contrast:
        times = [
            e["step"] // _STRIDE
            for e in t.events
            if e["event"] in ("select", "switch_rl")
        ]
        if first < len(times):
            t.poster = min(t.last, times[first] + 2 * _FPS)
            if first + 1 < len(times):
                t.poster = max(times[first], min(t.poster, times[first + 1] - 1))
    return ((left,), (right,), (vault,), contrast)


def _title(topic, t):
    if topic == 0:
        if t.row["hard_overload"]:
            if any(e["tick"] == t.last for e in t.mid):
                return "中段再接触，触发 15 N 硬停"
            return "未启用再接触保护，触发 15 N 硬停"
        return "未启用再接触保护的同配置实录"
    if topic == 1:
        if t.row["strict"] and any(e["limited"] for e in t.mid):
            return "RecontactGuard 限幅后再接触，越障成功"
        if t.row["strict"]:
            return "同配置下启用 RecontactGuard，越障成功"
        return "同配置下的 RecontactGuard 实录"
    if topic == 2:
        return (
            "双峰保险箱，连续解锁并锁定"
            if t.row["strict"] and t.row["order_correct"]
            else "双峰保险箱，单时钟完整轨迹"
        )
    return "U0 与 U1 在同一配置下的自主组合决策"


def _zoom(d, t, step):
    """A rolling 500 ms view makes a single 5 ms spike legible."""
    x, right, bottom = 1250, 1872, 735
    _text(d, x, 547, "总接触力   /   近 500 ms", 23, _DIM, True)
    start = max(0, step - _HZ // 2)
    samples = t.total[start:step]
    peak = samples.max(initial=0)
    _text(
        d,
        right,
        547,
        f"峰值   {peak:.2f} N",
        23,
        _FAIL if peak >= 15 else _GOLD,
        True,
        True,
    )
    top = max(16, t.total.max())
    for v in (0, 15):
        y = bottom - 136 * v / top
        _text(d, x, y, str(v), 20, _FAIL if v else _DIM)
        d.line((x + 42, y, right, y), _FAIL if v else _RULE, 2)
    if step:
        pts = [
            (right - (step - i - 1) * 5.8, bottom - value * 136 / top)
            for i, value in enumerate(samples, start)
        ]
        d.line(pts, _GOLD, 3)
        d.circle(pts[-1], 5, _FAIL if peak >= 15 else _GOLD)


def _detail(d, t, frame, topic):
    x, right = 1250, 1872
    step, history = t.step(frame), t.history(frame)
    arm = f"{_LEGACY}   /   链 {t.row['chain']}" if topic == 0 else t.arm()
    _text(d, x, 157, arm, 29, _INK, True)
    _text(d, right, 157, f"{step / _HZ:.3f} s", 27, _BLUE, True, True)
    d.line((x, 196, right, 196), _RULE, 2)
    label, color = _event(history[-1]) if history else ("开始", _INK)
    _text(d, x, 237, label, 26, color, True)
    distance = t.qpos[frame, 9] * 1000
    _text(d, x, 302, "目标行程", 23, _DIM)
    _text(d, right, 302, f"{distance:.1f}   /   {t.goal:.1f} mm", 26, _BLUE, True, True)
    end = x + (right - x) * np.clip(distance / t.goal, 0, 1)
    d.line((x, 340, right, 340), _RULE, 5)
    d.line((x, 340, end, 340), _BLUE, 5)
    d.circle((end, 340), 7, _BLUE)
    if topic == 2:
        for j, s in enumerate(("第一处弹簧卡点", "第二处弹簧卡点")):
            clear = step and t.gates[step - 1, j]
            y = 398 + 64 * j
            _text(d, x, y, s, 24, _DIM)
            _text(
                d,
                right,
                y,
                "已回弹脱离" if clear else "未脱离",
                25,
                _PASS if clear else _DIM,
                True,
                True,
            )
    else:
        limited = frame and t.limited[frame - 1]
        _text(d, x, 395, "RecontactGuard", 25, _INK, True)
        state = (
            "未启用"
            if topic == 0
            else (
                f"限幅中   /   累计 {t.limited[:frame].sum()} 次"
                if limited
                else f"累计限幅   {t.limited[:frame].sum()} 次"
            )
        )
        _text(d, right, 395, state, 24, _PASS if limited else _DIM, True, True)
        _text(d, x, 458, "轴向指令", 24, _DIM)
        if frame and t.guard[frame - 1].any():
            request, sent = t.guard[frame - 1, 4:6] * 1000
            action = f"{request:+.2f}   →   {sent:+.2f} mm"
        else:
            action = "—"
        _text(d, right, 458, action, 24, _BLUE if limited else _DIM, True, True)
    d.line((x, 503, right, 503), _RULE, 2)
    _zoom(d, t, step)
    count = sum(e["tick"] <= frame and e["body_id"] == 0 for e in t.renewals)
    _text(d, x, 811, f"目标再接触    {count} 次", 24, _INK, True)
    if frame == t.last:
        label, color = t.result()
        _text(d, right, 811, label, 29, color, True, True)
    elif any(e["tick"] == frame and e["body_id"] == 0 for e in t.renewals):
        _text(d, right, 811, "再接触", 27, _GOLD, True, True)


def _frame(view, takes, topic, frame):
    r = takes[0].row
    context = (
        f"FRANKA  V9.1    /    MuJoCo    /    {r['task']}    /    配置 {r['config']}"
    )
    page = _page(_title(topic, takes[0]), context, topic + 1)
    d = ImageDraw.Draw(page)
    span = max(t.steps for t in takes)
    ceiling = max(16, *(t.total.max() for t in takes))
    for x, t in zip((48, 976), takes):
        history = t.history(frame)
        image = view.photo(t, frame, history)
        if topic < 3:
            page.paste(image.resize((1152, 720), Image.Resampling.BICUBIC), (48, 128))
            _detail(d, t, frame, topic)
            right = 1872
        else:
            right = x + 896
            _text(d, x, 149, t.arm(), 29, bold=True)
            if frame >= t.last:
                text, color = t.result()
                _text(d, x + 355, 149, text, 26, color, True)
            _text(d, right, 149, f"{t.step(frame) / _HZ:.3f} s", 25, _DIM, True, True)
            page.paste(image.resize((896, 560), Image.Resampling.LANCZOS), (x, 188))
            if history:
                text, color = _event(history[-1])
                _text(d, x, 787, text, 26, color, True)
            distance = t.qpos[min(t.last, frame), 9] * 1000
            _text(d, right, 787, f"目标行程   {distance:.1f} mm", 23, _DIM, right=True)
            _text(d, x, 833, _route(history), 23, _BLUE, True)
        _chart(d, x, right, t, frame, span, ceiling)
    return page


def _preview(sheet, topic, takes):
    d = ImageDraw.Draw(sheet)
    x, y = 48 + 928 * (topic % 2), 150 + 470 * (topic // 2)
    t = takes[0]
    _text(d, x, y, f"0{topic + 1}", 28, _BLUE, True)
    _text(d, x + 56, y, _title(topic, t), 26, bold=True)
    _text(
        d, x + 896, y, f"{t.row['task']}   /   {t.row['config']}", 21, _DIM, right=True
    )
    if topic == 3:
        for i, take in enumerate(takes):
            left = x + i * 456
            sheet.paste(
                take.still.resize((440, 275), Image.Resampling.LANCZOS), (left, y + 40)
            )
            text, color = take.result()
            _text(d, left, y + 351, take.arm(), 24, _INK, True)
            _text(d, left + 440, y + 351, text, 24, color, True, True)
            _text(d, left, y + 400, f"{take.step(take.poster) / _HZ:.3f} s", 22, _DIM)
            selected = [
                e
                for e in take.history(take.poster)
                if e["event"] in ("select", "switch_rl")
            ]
            if selected:
                text, color = _event(selected[-1])
                _text(d, left + 440, y + 400, text, 22, color, right=True)
        return
    sheet.paste(t.still.resize((608, 380), Image.Resampling.LANCZOS), (x, y + 40))
    left = x + 635
    _text(d, left, y + 64, t.arm(), 24, _INK, True)
    _text(d, left, y + 117, f"{t.step(t.poster) / _HZ:.3f} s", 22, _DIM)
    if topic == 2:
        note = f"卡点脱离   {int(t.gates[t.step(t.poster) - 1].sum())} / 2"
    else:
        note = f"指端   {t.force[t.poster]:.2f} N"
    _text(d, left, y + 170, note, 24, _BLUE, True)
    d.line((left, y + 210, x + 896, y + 210), _RULE, 2)
    _text(d, left, y + 245, "全程总接触力峰值", 21, _DIM)
    _text(d, left, y + 294, f"{t.total.max():.2f} N", 29, _GOLD, True)
    label, color = t.result()
    _text(d, left, y + 380, label, 27, color, True)


def _encode(groups, video, preview):
    from .interlock_chain_env import model_for

    sheet = _page(
        "再接触保护与双峰保险箱", "FRANKA  V9.1    /    MuJoCo    /    封存轨迹回放"
    )
    d = ImageDraw.Draw(sheet)
    d.line((960, 130, 960, 1040), _RULE, 2)
    d.line((48, 596, 1872, 596), _RULE, 2)
    cmd = [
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
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as out:
            for topic, takes in enumerate(groups):
                scene = takes[0].row["scene"]
                model = model_for(scene, visual=True)
                if any(t.qpos.shape[1] != model.nq for t in takes):
                    raise ValueError("Recorded joint count differs from visual model")
                with mj.Renderer(model, 600, 960) as renderer:
                    view = _View(model, renderer, scene)
                    for frame in range(max(t.last for t in takes) + 1):
                        rgb = _frame(view, takes, topic, frame).tobytes()
                        out.write(rgb)
                for _ in range(_HOLD):
                    out.write(rgb)
                _preview(sheet, topic, takes)
        if encoder.wait():
            raise RuntimeError("Replay encoding failed")
    sheet.save(preview)


def _plan(root):
    inputs = {}
    groups = _select(root, _ledger(root, "decisions.jsonl", inputs))
    chapters, frames = [], 0
    for topic, takes in enumerate(groups):
        last = max(t.last for t in takes)
        count = last + 1 + _HOLD
        chapters.append(
            dict(
                title=_title(topic, takes[0]),
                start_frame=frames,
                terminal_frame=frames + last,
                frames=count,
                recordings=[t.recording() for t in takes],
            )
        )
        frames += count
    return groups, dict(
        file=_VIDEO,
        preview=_PREVIEW,
        verification=_PROOF,
        input_sha256=inputs,
        frames=frames,
        fps=_FPS,
        duration_s=frames / _FPS,
        final_pose_hold_s=_HOLD / _FPS,
        new_physics_steps=0,
        force_hz=_HZ,
        fingertip_peak_hz=_FPS,
        selection="Illustrative sealed recordings only. Prefer same-chain matched legacy "
        "impact and guarded success with target recontact at 5–95% travel, then ordered "
        "T7 success. U0/U1 contrast selected by different choices independent of outcome.",
        chapters=chapters,
    )


def verify(root: Path, out: Path | None = None):
    """Reconstruct the selection and timeline without creating any simulation."""
    root = Path(root).resolve(strict=True)
    out = Path(out) if out is not None else root
    _, record = _plan(root)
    record.update(sha256=_sha(out / _VIDEO), preview_sha256=_sha(out / _PREVIEW))
    if record != json.loads((out / _MANIFEST).read_bytes()):
        raise ValueError("Replay manifest or digest mismatch")
    if _decode(out / _VIDEO, record["frames"]) != json.loads(
        (out / _PROOF).read_bytes()
    ):
        raise ValueError("Replay verification changed")
    return record


def render(root: Path, out: Path | None = None):
    """Publish only after decoding all frames. Never overwrite source or prior media."""
    root = Path(root).resolve(strict=True)
    out = Path(out) if out is not None else root
    outputs = (_VIDEO, _PREVIEW, _PROOF, _MANIFEST)
    for name in outputs:
        if os.path.lexists(out / name):
            raise FileExistsError(out / name)
    groups, record = _plan(root)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as work:
        temp = Path(work)
        _encode(groups, temp / _VIDEO, temp / _PREVIEW)
        proof = _decode(temp / _VIDEO, record["frames"])
        record.update(sha256=_sha(temp / _VIDEO), preview_sha256=_sha(temp / _PREVIEW))
        for name, obj in ((_PROOF, proof), (_MANIFEST, record)):
            (temp / name).write_text(
                json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        for name in outputs:
            os.link(temp / name, out / name)
    return record
