"""Target identity from visible markings. All coordinates in m, RGB order, optical z depth."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..v10_ruabench.visual_servo import EYE, FWD, RIGHT, UP


def target_number(prompt):
    s = unicodedata.normalize("NFKC", prompt).lower()
    for words in (
        "zero one two three four five six seven eight nine",
        "zeroth first second third fourth fifth sixth seventh eighth ninth",
    ):
        for i, word in enumerate(words.split()):
            s = re.sub(r"\b" + word + r"\b", str(i), s)
    s = s.translate(str.maketrans("零一二三四五六七八九", "0123456789"))
    pattern = r"(?:(?:\b(?:parcel|package|box)\b|包裹|箱子?)\s*(?:number(?:ed)?|no\.?|编号)?\s*#?\s*|#\s*|第\s*)([0-9])(?!\d)|(?<!\d)([0-9])(?:st|nd|rd|th)?\s*(?:号|个|parcel|box|package|包裹)|^\s*([0-9])\s*$"
    found = {int(next(g for g in groups if g)) for groups in re.findall(pattern, s)}
    if len(found) != 1:
        raise ValueError("require one explicit parcel ID")
    return found.pop()


@dataclass
class Camera:
    K: np.ndarray
    base_from_camera: np.ndarray
    plane_z: float = 0.038

    def __post_init__(self):
        self.K = np.asarray(self.K, float)
        self.base_from_camera = np.asarray(self.base_from_camera, float)
        t = self.base_from_camera
        if (
            self.K.shape != (3, 3)
            or t.shape != (4, 4)
            or not np.isfinite(self.K).all()
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
            or min(self.K[0, 0], self.K[1, 1]) <= 0
        ):
            raise ValueError("calibration")

    @classmethod
    def standard(cls, shape):
        h, w = shape[:2]
        f = 0.5 * h / np.tan(np.deg2rad(21))
        t = np.eye(4)
        t[:3, :3] = np.column_stack((RIGHT, -UP, FWD))
        t[:3, 3] = EYE
        return cls([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], t)

    def unproject(self, uv, depth=None):
        t = self.base_from_camera
        ray = t[:3, :3] @ np.linalg.solve(self.K, [*uv, 1])
        if depth is None:
            if abs(ray[2]) < 1e-7:
                return None
            depth = (self.plane_z - t[2, 3]) / ray[2]
        if not 0 < depth < 10:
            return None
        return t[:3, 3] + ray * depth


def normalize(mask):
    x, y, w, h = cv2.boundingRect(mask)
    small = cv2.resize(
        mask[y : y + h, x : x + w], (26, 38), interpolation=cv2.INTER_AREA
    )
    return small.astype(np.float32) / 255


def holes(mask):
    contours, h = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    return (
        sum(
            int(c[3] >= 0 and cv2.contourArea(cnt) > 2)
            for cnt, c in zip(contours, h[0])
        )
        if h is not None
        else 0
    )


@lru_cache(1)
def templates():
    bank = []
    labels = []
    topology = []
    for n in range(10):
        masks = []
        for face in (0, 1, 2, 3, 4, 5):
            for thickness in (1, 2, 4, 6):
                im = np.zeros((88, 84), np.uint8)
                cv2.putText(
                    im, str(n), (9, 68), face, 2.45, 255, thickness, cv2.LINE_AA
                )
                masks.append(im)
        for family in (
            "DejaVuSans",
            "DejaVuSans-Bold",
            "DejaVuSerif",
            "DejaVuSansMono",
        ):
            font = Path("/usr/share/fonts/truetype/dejavu") / (family + ".ttf")
            if font.exists():
                im = Image.new("L", (90, 96))
                ImageDraw.Draw(im).text(
                    (5, 0), str(n), font=ImageFont.truetype(str(font), 74), fill=255
                )
                masks.append(np.asarray(im))
        for m in masks:
            binary = cv2.threshold(m, 100, 255, cv2.THRESH_BINARY)[1]
            b = normalize(binary)
            bank.append(b.ravel())
            labels.append(n)
            topology.append(holes(binary))
    mat = np.array(bank)
    return mat, np.sum(mat * mat, axis=1), np.array(labels), np.array(topology)


def classify(mask):
    mat, norm, labels, topology = templates()
    v = normalize(mask).ravel()
    sim = (2 * (mat @ v)) / (norm + v @ v + 1e-6) - 0.055 * np.abs(
        topology - holes(mask)
    )
    scores = np.zeros(10)
    np.maximum.at(scores, labels, sim)
    a, b = np.argsort(scores)[-2:]
    return int(b), float(scores[b]), float(scores[b] - scores[a])


def _glyph(crop):
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    if int(gray.max()) - int(gray.min()) < 25:
        return None, 0.0, None
    masks = [cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]]
    for level in (55, 196):
        masks.append(cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)[1])
    best = (0.0, None, None)
    seen = set()
    for m in masks:
        for a in (m, 255 - m):
            _, components, stats, _ = cv2.connectedComponentsWithStats(a)
            for i, (x, y, b, g, size) in enumerate(stats[1:], 1):
                if not (
                    0.18 * h <= g <= 0.95 * h
                    and g >= 7
                    and 0.08 * g <= b < 2.5 * g
                    and b < 0.88 * w
                    and size >= 10
                ):
                    continue
                dist = np.hypot((x + b / 2) / w - 0.5, (y + g / 2) / h - 0.5)
                if dist > 0.32 or (x, y, b, g, size) in seen:
                    continue
                seen.add((x, y, b, g, size))
                mask = np.uint8(components[y : y + g, x : x + b] == i) * 255
                if size > b * g * 0.91:
                    continue
                n, score, margin = classify(mask)
                conf = score - 0.22 * dist - 0.45 * max(0.0, 0.084 - margin)
                if conf > best[0]:
                    best = (float(conf), n, (x + (b - 1) / 2, y + (g - 1) / 2))
    return best[1], best[0], best[2]


def ocr(crop):
    return _glyph(crop)[:2]


@dataclass
class Parcel:
    bbox: tuple
    number: int | None
    confidence: float
    xyz: np.ndarray


def detect(rgb, depth=None, camera=None):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("RGB uint8")
    camera = camera or Camera.standard(rgb.shape)
    h, w = rgb.shape[:2]
    if depth is not None:
        depth = np.asarray(depth, float)
        if depth.shape != (h, w):
            raise ValueError("unaligned depth")
    edge = np.maximum.reduce([cv2.Canny(channel, 28, 80) for channel in cv2.split(rgb)])
    background = np.median(
        np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]), axis=0
    )
    diff = np.abs(rgb.astype(np.float32) - background.astype(np.float32)).max(2)
    masks = [np.uint8(diff > 32) * 255, edge]
    if depth is not None:
        valid = np.isfinite(depth) & (depth > 0)
        if valid.any():
            masks.insert(
                0,
                np.uint8(valid & (depth < np.percentile(depth[valid], 85) - 0.007))
                * 255,
            )
    boxes = []
    for m in masks:
        closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, b, g = cv2.boundingRect(c)
            if (
                min(g, b) < 13
                or not 0.34 < b / g < 4
                or b * g > 0.32 * w * h
                or cv2.contourArea(c) < b * g * 0.48
            ):
                continue
            boxes.append((x, y, b, g))
    candidates = []
    for x, y, b, g in sorted(set(boxes), key=lambda r: -r[2] * r[3])[:80]:
        u = x + (b - 1) * 0.5
        v = y + (g - 1) * 0.5
        if any(
            abs(u - X - (B - 1) * 0.5) < B * 0.33
            and abs(v - Y - (G - 1) * 0.5) < G * 0.33
            for X, Y, B, G in [p.bbox for p in candidates]
        ):
            continue
        number, conf, center = _glyph(rgb[y : y + g, x : x + b])
        if center and conf >= 0.69 and abs(camera.base_from_camera[2, 2]) < 0.8:
            # Project the printed top-face centre, not the full vertical sidewall.
            u = x + center[0]
            v = y + center[1]
        z = None
        if depth is not None:
            patch = depth[
                max(0, round(v) - 3) : round(v) + 4, max(0, round(u) - 3) : round(u) + 4
            ]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if valid.size:
                z = float(np.median(valid))
        xyz = camera.unproject((u, v), z)
        if xyz is None:
            continue
        candidates.append(
            Parcel((x, y, b, g), number if conf >= 0.69 else None, conf, xyz)
        )
    return candidates


@dataclass
class Binding:
    parcel: Parcel
    velocity: np.ndarray
    intercept: np.ndarray


class Tracker:
    def __init__(self, vision_hook=None):
        self.history = []
        self.target = None
        self.hook = vision_hook
        self.pool = ThreadPoolExecutor(1) if vision_hook else None
        self.pending = None

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=False, cancel_futures=True)

    def bind(self, prompt, rgb, depth=None, camera=None, now=0.0, lead=0.2):
        target = target_number(prompt)
        if not np.isfinite([now, lead]).all() or not 0 <= lead <= 2:
            raise ValueError("clock")
        if self.target != target or (
            self.history
            and (now < self.history[-1][0] or now - self.history[-1][0] > 0.6)
        ):
            self.history = []
            self.target = target
            self.pending = None
        self.parcels = detect(rgb, depth, camera)
        matches = [p for p in self.parcels if p.number == target]
        if not matches and self.pool:
            if self.pending:
                future, stamp, points = self.pending
                if future.done():
                    self.pending = None
                    if now - stamp < 0.3 and future.exception() is None:
                        answers = future.result()
                        if isinstance(answers, list) and len(answers) == len(points):
                            matches = [
                                p
                                for p in self.parcels
                                if p.number is None
                                and any(
                                    n == target and np.linalg.norm(p.xyz - x) < 0.018
                                    for x, n in zip(points, answers)
                                )
                            ]
            if not matches and not self.pending:
                uncertain = [p for p in self.parcels if p.number is None]
                if uncertain:
                    crops = [
                        rgb[y : y + g, x : x + b].copy()
                        for x, y, b, g in [p.bbox for p in uncertain]
                    ]
                    self.pending = (
                        self.pool.submit(self.hook, crops),
                        now,
                        [p.xyz for p in uncertain],
                    )
        if len(matches) != 1:
            return None
        p = matches[0]
        if self.history:
            stamp, last = self.history[-1]
            if np.linalg.norm(last - p.xyz) > 0.02 + 0.15 * (now - stamp):
                return None
            if stamp == now:
                self.history.pop()
        self.history = (self.history + [(now, p.xyz)])[-20:]
        t = np.array([a for a, _ in self.history])
        v = np.zeros(3)
        if np.ptp(t) > 0.09:
            dt = t - t.mean()
            v = np.clip(
                dt @ np.array([x for _, x in self.history]) / (dt @ dt), -0.12, 0.12
            )
        return Binding(p, v, p.xyz + lead * v)
