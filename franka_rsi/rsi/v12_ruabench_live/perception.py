"""Zero-privilege pure-RGB perception, 3D BEV homography OCR, and multi-parcel conveyor tracker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    label,
    map_coordinates,
)

# Public standard RUABench Panda external camera in Panda base frame (base=[-0.56, 0, 0.852]).
CAM_EYE = np.array([1.91, 0.0, 0.698], dtype=np.float64)
CAM_TGT = np.array([0.41, 0.0, 0.198], dtype=np.float64)
CAM_FWD = (CAM_TGT - CAM_EYE) / np.linalg.norm(CAM_TGT - CAM_EYE)
CAM_RIGHT = np.cross(CAM_FWD, np.array([0.0, 0.0, 1.0]))
CAM_RIGHT = CAM_RIGHT / np.linalg.norm(CAM_RIGHT)
CAM_UP = np.cross(CAM_RIGHT, CAM_FWD)
CAM_VFOV_DEG = 42.0

# Public conveyor geometry in Panda base frame: x=0.66, half_x=0.14, surface z=-0.012.
BELT_X_CENTER = 0.66
BELT_Z_SURFACE = -0.012
PARCEL_Z_TOP = 0.034
PARCEL_Z_MID = 0.013

# Public wire-basket geometry in Panda base frame: center=[0.34, -0.04], floor=-0.052, rim=+0.046.
BASKET_XY = np.array([0.34, -0.04], dtype=np.float64)
Reading = tuple[int | None, float, float]

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)


def parse_target_number(prompt: str) -> int | None:
    """Extract target parcel integer (1..6) from official natural-language instruction."""
    for pat in (
        r"(?:parcel|package|box|item|number|#)\s*(\d+)",
        r"(\d+)\s*号",
    ):
        m = re.search(pat, prompt, flags=re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 9:
                return val
    return None


def project_base_to_uv(
    pt_base: np.ndarray, width: int = 640, height: int = 480
) -> tuple[float, float, float]:
    """Project 3D Panda-base point into main_rgb pixel (u, v, depth)."""
    v = np.asarray(pt_base, dtype=np.float64) - CAM_EYE
    z = float(np.dot(v, CAM_FWD))
    if z <= 1e-6:
        return -1.0, -1.0, z
    fy = (height / 2.0) / float(np.tan(np.deg2rad(CAM_VFOV_DEG / 2.0)))
    u = width / 2.0 + fy * float(np.dot(v, CAM_RIGHT)) / z
    vv = height / 2.0 - fy * float(np.dot(v, CAM_UP)) / z
    return u, vv, z


def unproject_uv_to_plane(
    u: float, v: float, z_plane: float, width: int = 640, height: int = 480
) -> np.ndarray | None:
    """Intersect main_rgb pixel ray with horizontal plane z = z_plane in Panda base frame."""
    fy = (height / 2.0) / float(np.tan(np.deg2rad(CAM_VFOV_DEG / 2.0)))
    dx = (u - width / 2.0) / fy
    dy = (height / 2.0 - v) / fy
    ray = CAM_FWD + dx * CAM_RIGHT + dy * CAM_UP
    if abs(ray[2]) < 1e-6:
        return None
    t = (z_plane - CAM_EYE[2]) / ray[2]
    if t <= 0:
        return None
    return CAM_EYE + t * ray


def sample_birdseye(
    img_rgb: np.ndarray,
    cx: float,
    cy: float,
    z: float = PARCEL_Z_TOP,
    half_x: float = 0.085,
    half_y: float = 0.060,
    size: int = 80,
) -> np.ndarray:
    """Right-handed inverse-perspective bird's-eye warp (looking down -Z, UP=-X, RIGHT=+Y)."""
    h, w = img_rgb.shape[:2]
    fy = (h / 2.0) / float(np.tan(np.deg2rad(CAM_VFOV_DEG / 2.0)))
    xs = np.linspace(cx - half_x, cx + half_x, size)
    ys = np.linspace(cy - half_y, cy + half_y, size)
    yg, xg = np.meshgrid(ys, xs)
    zg = np.full_like(xg, z)
    vx, vy, vz = xg - CAM_EYE[0], yg - CAM_EYE[1], zg - CAM_EYE[2]
    depth = vx * CAM_FWD[0] + vy * CAM_FWD[1] + vz * CAM_FWD[2]
    u = (
        w / 2.0
        + fy * (vx * CAM_RIGHT[0] + vy * CAM_RIGHT[1] + vz * CAM_RIGHT[2]) / depth
    )
    v = h / 2.0 - fy * (vx * CAM_UP[0] + vy * CAM_UP[1] + vz * CAM_UP[2]) / depth
    out = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        out[:, :, c] = map_coordinates(
            img_rgb[:, :, c], [v, u], output=np.float32, order=1, mode="nearest"
        )
    return out.astype(np.uint8)


class DigitClassifier:
    """Contrast-normalized glyph matching for front, wrist and rectified views."""

    def __init__(self, size: int = 24):
        self.size = size
        fonts = [
            ImageFont.truetype(p, 48) for p in _FONT_CANDIDATES if Path(p).exists()
        ]
        fonts = fonts[:2] or [ImageFont.load_default()]
        templates = []
        for digit in range(1, 7):
            items = []
            for font in fonts:
                im = Image.new("L", (84, 84))
                ImageDraw.Draw(im).text(
                    (42, 42), str(digit), font=font, fill=255, anchor="mm"
                )
                for angle in range(0, 360, 15):
                    rot = im.rotate(angle, resample=Image.BILINEAR)
                    items.append(
                        self._encode(gaussian_filter(np.asarray(rot, float), 1.0))
                    )
            templates.append(items)
        self.templates = np.asarray(templates, dtype=np.float32)

    def _encode(self, ink: np.ndarray) -> np.ndarray:
        # Normalize the two axes independently. The oblique main view compresses
        # a held glyph to ~10 rows, so a fixed pixel pad changes its apparent size.
        ys, xs = np.where(ink > 0.32 * ink.max())
        crop = ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        resized = Image.fromarray(crop.astype(np.float32)).resize(
            (self.size, self.size), Image.BILINEAR
        )
        vec = np.array(resized).ravel()
        vec -= vec.mean()
        return vec / max(float(np.linalg.norm(vec)), 1e-6)

    def _match(self, ink: np.ndarray) -> tuple[int | None, float, float]:
        if np.count_nonzero(ink) < 10:
            return None, 0.0, 0.0
        vec = self._encode(ink)
        scores = np.einsum("ijk,k->ij", self.templates, vec).max(axis=1)
        first, second = np.argsort(scores)[-2:][::-1]
        score, margin = float(scores[first]), float(scores[first] - scores[second])
        return int(first + 1), score, margin

    def classify_sticker_patch(
        self, patch_rgb: np.ndarray, *, erode_iters: int = 2
    ) -> tuple[int | None, float, float]:
        """Match ink enclosed by a neutral sticker, abstaining on fragmented print."""
        white = (patch_rgb.min(axis=2) > 190) & (np.ptp(patch_rgb, axis=2) < 34)
        if white.sum() < 55:
            return None, 0.0, 0.0
        inside = binary_erosion(binary_fill_holes(white), iterations=erode_iters)
        gray = patch_rgb.mean(axis=2)
        ink = inside & (gray < 165)
        if ink.sum() < 10 or gray[ink].min() > 125:
            return None, 0.0, 0.0
        lbl, _ = label(ink, structure=np.ones((3, 3)))
        counts = np.bincount(lbl.ravel())[1:]
        if counts.max() < 0.80 * ink.sum():
            return None, 0.0, 0.0
        return self._match(np.where(ink, 225 - gray, 0.0))

    def find_digit_in_roi(
        self,
        img_rgb: np.ndarray,
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        *,
        prefer_center: bool = True,
        shadow: bool = False,
        curved: bool = False,
        seam: bool = False,
    ) -> tuple[int | None, float, float]:
        """Use local contrast and a neutral surround to reject edges and barcodes."""
        patch = img_rgb[y0:y1, x0:x1, :3]
        if not patch.size:
            return None, 0.0, 0.0
        gray = patch.mean(axis=2)
        ph, pw = gray.shape
        best = (None, 0.0, 0.0)
        best_rank = -np.inf
        # A shaded sticker can be darker than a lit glyph's antialiased edges.
        # Segment the deep ink first, then include its soft fringe in the match.
        cutoff = 150.0
        if shadow or curved:
            # Estimate paper exposure near the projected face, away from the fingers.
            core = gray[ph // 4 : ph - ph // 4, pw // 4 : pw - pw // 4]
            cutoff = np.clip(0.5 * np.percentile(core, 85), 38, 80 if seam else 110)
        lbl, _ = label(gray < cutoff, structure=np.ones((3, 3)))
        for i, (sy, sx) in enumerate(find_objects(lbl), 1):
            bh, bw = sy.stop - sy.start, sx.stop - sx.start
            if not (6 <= bh <= 75 and 4 <= bw <= 75 and 0.30 <= bw / bh <= 2.2):
                continue
            if not (0 < sx.start and sx.stop < pw and 0 < sy.start and sy.stop < ph):
                continue
            box = (
                slice(max(0, sy.start - 4), sy.stop + 4),
                slice(max(0, sx.start - 4), sx.stop + 4),
            )
            component = lbl[box] == i
            if not (18 <= component.sum() <= 0.85 * bw * bh):
                continue
            fringe = binary_dilation(component)
            halo = binary_dilation(fringe, iterations=3) & ~fringe
            if halo.sum() < 18:
                continue
            surround = np.median(patch[box][halo], axis=0)
            level = float(surround.mean())
            min_paper = 68 if shadow else (150 if curved else 175)
            if surround.min() < min_paper or np.ptp(surround) > 34:
                continue
            if gray[box][component].min() > 0.52 * level:
                continue
            ink = np.where(fringe, np.maximum(0, level * 0.90 - gray[box]), 0)
            digit, score, margin = self._match(ink)
            cx, cy = (sx.start + sx.stop) / 2, (sy.start + sy.stop) / 2
            rank = score + 0.5 * margin
            if prefer_center:
                rank -= 0.25 * np.hypot(cx / pw - 0.5, cy / ph - 0.5)
            if shadow and abs(cy / ph - 0.5) > 0.28:
                continue
            if score >= 0.55 and margin >= 0.04 and rank > best_rank:
                best_rank = rank
                best = digit, score, margin
        return best


@dataclass
class BeltDetection:
    xy: np.ndarray  # [x_base, y_base]
    area: int
    shape_hint: str  # "carton" | "tube"
    has_top_label: bool
    digit: int | None = None
    score: float = 0.0
    margin: float = 0.0
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class TrackedParcel:
    track_id: int
    x: float
    y: float
    last_t: float
    vy: float = 0.022
    shape_hint: str = "carton"
    has_top_label: bool = False
    digit_votes: dict[int, float] = field(default_factory=dict)
    seen_frames: int = 0
    missed_frames: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)
    status: str = "unknown"  # unknown, target, skip, inspected_skip or unread
    separation_attempts: int = 0

    def age(self, now: float) -> float:
        return now - self.history[-1][0] if self.history else float("inf")

    def settled(self, now: float, *, fitted: bool = False) -> bool:
        """Require sustained, predictable motion before committing to a grasp."""
        if self.missed_frames or self.age(now) > 0.35 or len(self.history) < 5:
            return False
        t, y = self.history[-1]
        if t - self.history[0][0] < 0.45 - 1e-8 or abs(self.vy) > 0.040:
            return False
        if fitted:
            # The velocity is a least-squares fit. Its intercept at t is the
            # mean projected position. Using the last noisy pixel as the
            # intercept instead can double the residual during revalidation.
            y = sum(pos + self.vy * (t - stamp) for stamp, pos in self.history) / len(
                self.history
            )
        return all(
            abs(pos + self.vy * (t - stamp) - y) < 0.007 for stamp, pos in self.history
        )

    def best_digit(self) -> tuple[int | None, float, float]:
        if not self.digit_votes:
            return None, 0.0, 0.0
        ranked = sorted(self.digit_votes.items(), key=lambda kv: kv[1], reverse=True)
        d1, v1 = ranked[0]
        v2 = ranked[1][1] if len(ranked) > 1 else 0.0
        return d1, v1, v1 - v2


@lru_cache(maxsize=1)
def _digit_classifier() -> DigitClassifier:
    # Templates are immutable and shared across episode resets.
    return DigitClassifier()


class BeltPerception:
    """Zero-privilege conveyor parcel detector, top/inspect OCR, and belt speed tracker."""

    def __init__(self) -> None:
        self.ocr = _digit_classifier()
        self._belt_mask: np.ndarray | None = None
        self._belt_rows = slice(None)
        self._last_image_t: float | None = None
        self.tracks: list[TrackedParcel] = []
        self.obstacles: list[
            tuple[float, float]
        ] = []  # unresolved (center Y, half-width)
        self._next_id = 1
        self.vy_est = 0.022  # refined online from observed parcel motion
        self._vy_samples: list[float] = []

    def _get_belt_mask(self, h: int, w: int) -> np.ndarray:
        if self._belt_mask is not None and self._belt_mask.shape == (h, w):
            return self._belt_mask
        fy = (h / 2.0) / float(np.tan(np.deg2rad(CAM_VFOV_DEG / 2.0)))
        # CAM_RIGHT is parallel to Y. X and Z thus vary only by image row.
        dx = (np.arange(w)[None, :] - w / 2.0) / fy
        dy = (h / 2.0 - np.arange(h)[:, None]) / fy
        rx = CAM_FWD[0] + dy * CAM_UP[0]
        ry = dx * CAM_RIGHT[1]
        rz = CAM_FWD[2] + dy * CAM_UP[2]
        valid = rz < -0.05
        t = np.where(
            valid, (PARCEL_Z_MID - CAM_EYE[2]) / np.where(valid, rz, -1.0), -1.0
        )
        px = CAM_EYE[0] + t * rx
        py = CAM_EYE[1] + t * ry
        # Strict inner belt corridor excludes metal rails (x=0.52, x=0.80) and distractors off belt.
        mask = valid & (px >= 0.555) & (px <= 0.765) & (py >= -0.62) & (py <= 0.62)
        rows = np.flatnonzero(mask.any(axis=1))
        if len(rows):
            self._belt_rows = slice(max(0, rows[0] - 2), rows[-1] + 3)
        self._belt_mask = mask
        return mask

    @staticmethod
    def _split_bodies(mask, raw, chroma, warm, x0, y0, width, height):
        """Recover distinct bodies joined by dilation, including mixed groups."""
        # A carton beside a tube can have tube-like *mean* color. Use each
        # undilated body's own material and center, never the merged centroid.
        ids, _ = label(mask & raw)
        bodies = []
        for i, (sy, sx) in enumerate(find_objects(ids), 1):
            body = ids[sy, sx] == i
            material = body & warm[sy, sx]
            if material.sum() < 120 or body.shape[0] < 0.05 * height:
                continue
            if not 0.03 * height <= np.median(body.sum(axis=1)) <= 0.085 * height:
                return []
            ys, xs = np.where(body)
            center = unproject_uv_to_plane(
                x0 + sx.start + xs.mean(),
                y0 + sy.start + ys.mean(),
                PARCEL_Z_MID,
                width,
                height,
            )
            if center is None:
                return []
            tube = chroma[sy, sx][material].mean() > 58
            bodies.append(
                BeltDetection(
                    xy=np.array([BELT_X_CENTER, center[1]]),
                    area=len(xs),
                    shape_hint="tube" if tube else "carton",
                    has_top_label=False,
                    bbox=(x0 + sx.start, y0 + sy.start, x0 + sx.stop, y0 + sy.stop),
                )
            )
        bodies.sort(key=lambda d: d.xy[1])
        if len(bodies) not in (2, 3) or sum(d.area for d in bodies) < 0.9 * raw.sum():
            return []
        if any(
            not 0.042 <= b.xy[1] - a.xy[1] <= 0.085 for a, b in zip(bodies, bodies[1:])
        ):
            return []
        return bodies

    @staticmethod
    def _split_contact(mask, red, chroma, warm, x0, y0, width, height):
        """Find persistent dark seams in a single connected pair or triple."""
        left = mask.argmax(axis=1)
        right = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)
        span = right - left + 1
        size = int(np.median(span))
        if not 0.084 * height <= size <= 0.19 * height:
            return []
        rows = np.flatnonzero(abs(span - size) <= 0.15 * size)
        if len(rows) < 0.04 * height:
            return []
        # Normalize each row to its observed edges. The camera sees slanted
        # sides off axis. A printed stroke seldom runs the length of a body.
        cols = left[rows, None] + np.linspace(0, 1, size) * (span[rows, None] - 1)
        index = rows[:, None], np.rint(cols).astype(int)
        profile = np.median(red[index], axis=0)
        count = 3 if size > 0.135 * height else 2
        edges = [0]
        for k in range(1, count):
            lo, hi = (round(size * (k + delta) / count) for delta in (-0.26, 0.26))
            seam = lo + int(profile[lo:hi].argmin())
            offset = round(0.40 * size / count)
            if min(profile[seam - offset], profile[seam + offset]) - profile[seam] < 24:
                return []
            edges.append(seam)
        edges.append(size)
        bodies = []
        for a, b in zip(edges, edges[1:]):
            if not 0.038 * height <= b - a <= 0.088 * height:
                return []
            material = warm[index][:, a:b]
            if material.sum() < 80:
                return []
            tube = chroma[index][:, a:b][material].mean() > 58
            xs = cols[:, a:b]
            center = unproject_uv_to_plane(
                x0 + xs.mean(), y0 + rows.mean(), PARCEL_Z_MID, width, height
            )
            if center is None:
                return []
            bodies.append(
                BeltDetection(
                    xy=np.array([BELT_X_CENTER, center[1]]),
                    area=int(material.sum()),
                    shape_hint="tube" if tube else "carton",
                    has_top_label=False,
                    bbox=(
                        int(x0 + xs.min()),
                        int(y0),
                        int(x0 + xs.max() + 1),
                        int(y0 + len(mask)),
                    ),
                )
            )
        return bodies

    def detect_belt(self, main_rgb: np.ndarray) -> list[BeltDetection]:
        """Detect beige/cardboard parcels on conveyor belt in main_rgb."""
        self.obstacles.clear()
        h, w = main_rgb.shape[:2]
        mask_full = self._get_belt_mask(h, w)
        rows = self._belt_rows
        belt_mask = mask_full[rows]
        r, g, b = main_rgb[rows, :, :3].astype(np.int16).transpose(2, 0, 1)

        # Warm beige carton / yellow-tan tube pixels OR bright white top stickers on belt.
        # Explicitly exclude dark gray belt, metallic rail gray, and saturated red Jell-O distractor.
        warm = (r > 135) & (g > 105) & (r - b > 18) & (r - g < 58) & (b > 50)
        white = (r > 205) & (g > 205) & (b > 205) & (np.abs(r - b) < 25)
        raw = belt_mask & (warm | white)
        fg = binary_dilation(raw, iterations=2)
        fg = binary_fill_holes(fg)

        lbl, _ = label(fg)
        dets: list[BeltDetection] = []
        for i, sl in enumerate(find_objects(lbl), 1):
            mask = lbl[sl] == i
            area = int(mask.sum())
            if area < 220 or area > 7500:
                continue
            ys_l, xs_l = np.where(mask)
            # Filter out huge robot gripper pixels (very bright pure white spanning upper rows)
            body = warm[sl] & mask
            warm_px = int(body.sum())
            if warm_px < 120:
                continue
            cx_px = float(sl[1].start + xs_l.mean())
            cy_px = float(rows.start + sl[0].start + ys_l.mean())
            pt = unproject_uv_to_plane(cx_px, cy_px, PARCEL_Z_MID, w, h)
            if pt is None:
                continue
            if not (0.56 <= pt[0] <= 0.76 and -0.60 <= pt[1] <= 0.58):
                continue
            # Exclude stickers, end caps and the dilation halo from body color.
            chroma = (r[sl] - b[sl])[body]
            shape_hint = "tube" if chroma.mean() > 58.0 else "carton"
            # Two rolling tubes can touch and form a single component. A tube
            # wider than the open fingers cannot be safely grasped at its centroid.
            tube = shape_hint == "tube"
            if np.median(mask.sum(axis=1)) > (0.075 if tube else 0.095) * h:
                bounds = sl[1].start, rows.start + sl[0].start, w, h
                bodies = self._split_bodies(
                    mask, raw[sl] & mask, r[sl] - b[sl], body, *bounds
                )
                if not bodies:
                    bodies = self._split_contact(
                        mask, r[sl], r[sl] - b[sl], body, *bounds
                    )
                if bodies:
                    dets.extend(bodies)
                else:
                    # A merged silhouette still occupies space even when it
                    # provides no reliable grasp centers or label ownership.
                    depth = (pt - CAM_EYE) @ CAM_FWD
                    half = (
                        mask.shape[1] * depth * np.tan(np.deg2rad(CAM_VFOV_DEG / 2)) / h
                    )
                    self.obstacles.append((float(pt[1]), float(half)))
                continue
            # Foreshortening can split a single digit into disconnected strokes.
            # Detect the presence of ink independently of the digit decision.
            bev = sample_birdseye(
                main_rgb, BELT_X_CENTER, float(pt[1]), half_x=0.06, half_y=0.06, size=64
            )
            white = (bev.min(axis=2) > 190) & (np.ptp(bev, axis=2) < 28)
            inside = binary_fill_holes(white)
            gray = bev.mean(axis=2)
            has_label = bool(white.sum() >= 100 and (inside & (gray < 165)).sum() >= 10)
            digit, sc, marg = None, 0.0, 0.0
            if has_label and shape_hint == "carton":
                d, sc, marg = self.ocr.classify_sticker_patch(bev)
                if sc >= 0.70 and marg >= 0.10:
                    digit = d
            dets.append(
                BeltDetection(
                    xy=np.array([BELT_X_CENTER, float(pt[1])], dtype=np.float64),
                    area=area,
                    shape_hint=shape_hint,
                    has_top_label=has_label,
                    digit=digit,
                    score=sc,
                    margin=marg,
                    bbox=(
                        sl[1].start,
                        rows.start + sl[0].start,
                        sl[1].stop,
                        rows.start + sl[0].stop,
                    ),
                )
            )
        dets.sort(key=lambda d: d.xy[1], reverse=True)
        return dets

    def read_held_parcel_digit(
        self,
        main_rgb: np.ndarray,
        center: np.ndarray | None = None,
        *,
        tube: bool = False,
    ) -> tuple[int | None, float, float]:
        """Look only at the held face, excluding the arm and basket wires."""
        h, w = main_rgb.shape[:2]
        if center is None:
            # Nominal face center at the inspection pose, in Panda base coordinates.
            center = np.array([0.69, 0.0, 0.28])
        u, v, depth = project_base_to_uv(center, w, h)
        if depth <= 0:
            return None, 0.0, 0.0
        # Allow for a rolled sticker displaced from the central meridian.
        r = round(h * (0.078 if tube else 0.055) / depth)
        x, y = round(u), round(v)
        return self.ocr.find_digit_in_roi(
            main_rgb, max(0, y - r), y + r, max(0, x - r), x + r, shadow=True
        )

    def read_wrist_tube_pair(
        self, wrist_rgb: np.ndarray
    ) -> tuple[Reading, Reading] | None:
        """Resolve adjacent bodies in wrist order (+Y first for a down-facing hand)."""
        h, w = wrist_rgb.shape[:2]
        y0, x0 = h // 4, w // 3
        patch = wrist_rgb[y0 : 3 * h // 4, x0 : w - x0, :3]
        r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
        tan = (r > 140) & (g > 100) & (r - b > 50) & (r - g < 60) & (b > 50)
        bodies, _ = label(tan)
        boxes = []
        for i, (sy, sx) in enumerate(find_objects(bodies), 1):
            dy, dx = sy.stop - sy.start, sx.stop - sx.start
            if (
                dy >= 0.15 * h
                and 2.2 * dx <= dy <= 5.5 * dx
                and (bodies[sy, sx] == i).sum() >= 0.42 * dx * dy
            ):
                boxes.append((sx.start + x0, sx.stop + x0, sy.start + y0, sy.stop + y0))
        if len(boxes) != 2:
            return None
        a, b = sorted(boxes)
        gap = b[0] - a[1]
        overlap = min(a[3], b[3]) - max(a[2], b[2])
        if not (
            0 <= gap <= 0.8 * min(a[1] - a[0], b[1] - b[0])
            and overlap >= 0.7 * max(a[3] - a[2], b[3] - b[2])
        ):
            return None
        # One pixel of seam context lets a glyph at the edge pass the
        # enclosed-component test. A component touching the boundary is rejected.
        split = (a[1] + b[0]) // 2
        return (
            self.ocr.find_digit_in_roi(
                wrist_rgb, a[2], a[3], a[0] - 2, split + 1, curved=True, seam=True
            ),
            self.ocr.find_digit_in_roi(
                wrist_rgb, b[2], b[3], split - 1, b[1] + 2, curved=True, seam=True
            ),
        )

    def read_wrist_top_digit(
        self, wrist_rgb: np.ndarray, *, aligned: bool = False
    ) -> tuple[int | None, float, float]:
        """When aligned, only the narrow strip between the fingers can vote."""
        h, w = wrist_rgb.shape[:2]
        half = 0.055 if aligned else 0.40
        box = (
            int(h * 0.32),
            int(h * 0.73),
            int(w * (0.5 - half)),
            int(w * (0.5 + half)),
        )
        reading = self.ocr.find_digit_in_roi(wrist_rgb, *box)
        if aligned and reading[0] is None:
            # A bright threshold can join a curved glyph to the body shadow.
            reading = self.ocr.find_digit_in_roi(wrist_rgb, *box, curved=True)
        return reading

    def belt_recent(self, now: float, max_age: float) -> bool:
        return (
            self._last_image_t is not None and 0 <= now - self._last_image_t <= max_age
        )

    def propagate(self, now: float) -> None:
        """Advance each tracked parcel by its own estimated velocity (handles rolling tubes!)."""
        for tr in self.tracks:
            dt = now - tr.last_t
            if dt > 0.0:
                tr.y += tr.vy * dt
                tr.last_t = now
        self.tracks = [t for t in self.tracks if -0.75 <= t.y <= 0.72]

    def update_tracks(
        self,
        dets: list[BeltDetection],
        now: float,
        target_num: int | None,
        *,
        exclude_y: float | None = None,
    ) -> list[TrackedParcel]:
        """Associate at image time. Only distinct images count as observations."""
        if self._last_image_t is not None and now <= self._last_image_t:
            return self.tracks
        self._last_image_t = now
        self.propagate(now)
        dets = [
            d for d in dets if exclude_y is None or abs(d.xy[1] - exclude_y) >= 0.12
        ]

        # A delayed frame can predate the previous state prediction. Compare at
        # exposure time, then propagate the corrected tracks once to state time.
        edges = []
        for tr in self.tracks:
            predicted = tr.y + tr.vy * (now - tr.last_t)
            gap = now - tr.history[-1][0] if tr.history else 0.0
            gate = min(0.090, 0.035 + 0.10 * max(0, gap))
            for i, det in enumerate(dets):
                dy = abs(float(det.xy[1]) - predicted)
                if (tr.status != "unknown" or tr.digit_votes) and (
                    tr.shape_hint != det.shape_hint or dy > 0.032
                ):
                    continue
                if dy < gate:
                    penalty = 0.020 if tr.shape_hint != det.shape_hint else 0.0
                    edges.append((dy + penalty, tr.track_id, i, tr, predicted))

        matches = {}
        used = set()
        for _, track_id, i, tr, predicted in sorted(edges):
            if track_id not in used and i not in matches:
                matches[i] = tr, predicted
                used.add(track_id)

        for i, det in enumerate(dets):
            y = float(det.xy[1])
            if i in matches:
                tr, predicted = matches[i]
                if tr.history and now - tr.history[-1][0] > 0.65:
                    tr.history.clear()
                    tr.vy = self.vy_est
                tr.y = 0.25 * predicted + 0.75 * y if tr.history else y
                tr.last_t = now
                tr.shape_hint = det.shape_hint
            else:
                tr = TrackedParcel(
                    track_id=self._next_id,
                    x=float(det.xy[0]),
                    y=y,
                    last_t=now,
                    vy=self.vy_est,
                    shape_hint=det.shape_hint,
                )
                self._next_id += 1
                self.tracks.append(tr)
                used.add(tr.track_id)

            tr.seen_frames += 1
            tr.missed_frames = 0
            tr.has_top_label |= det.has_top_label
            # Grazing-angle OCR never establishes identity. Keep raw measurements
            # separate from arm-time predictions, especially for rolling tubes.
            tr.history.append((now, y))
            tr.history = [(t, pos) for t, pos in tr.history if now - t <= 1.0]
            if len(tr.history) >= 4 and now - tr.history[0][0] >= 0.25:
                ts, ys = np.asarray(tr.history).T
                ts = ts - ts.mean()
                tr.vy = float(np.clip(ts @ (ys - ys.mean()) / (ts @ ts), -0.14, 0.14))
                if tr.shape_hint == "carton" and 0.005 <= tr.vy <= 0.05:
                    self._vy_samples.append(tr.vy)
                    self._vy_samples = self._vy_samples[-40:]
                    self.vy_est = float(np.median(self._vy_samples))

        kept = []
        for tr in self.tracks:
            obscured = exclude_y is not None and abs(tr.y - exclude_y) <= 0.14
            if tr.track_id not in used and not obscured:
                tr.missed_frames += 1
            # Miss counts are diagnostic. Preserve a released parcel's verdict
            # across the finger occlusion, still requiring a tight spatial match.
            ttl = 1.5 if tr.status in ("inspected_skip", "unread") else 0.50
            if not tr.missed_frames or tr.age(now) < ttl:
                kept.append(tr)
        self.tracks = kept
        return self.tracks

    def remove_track(self, track_id: int | None) -> None:
        if track_id is not None:
            self.tracks = [t for t in self.tracks if t.track_id != track_id]

    def register_returned_parcel(
        self,
        y_place: float,
        now: float,
        *,
        confirmed: bool = True,
        shape: str = "carton",
    ) -> None:
        """Only a previously unread parcel is eligible for a fresh top-side check."""
        # The lifted track has already been removed. Do not transfer its
        # non-target status to a different nearby parcel.
        self.tracks.append(
            TrackedParcel(
                track_id=self._next_id,
                x=BELT_X_CENTER,
                y=y_place,
                last_t=now,
                vy=self.vy_est,
                shape_hint=shape,
                status="inspected_skip" if confirmed else "unread",
                history=[(now, y_place)],
            )
        )
        self._next_id += 1
