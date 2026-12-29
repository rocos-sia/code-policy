"""Offline pose reprojection and paired interval chart. No stepping or unsealing."""

import csv
import json
import subprocess
import cv2
import mujoco as mj
import numpy as np
from .recount import rows
from .plant import env, model

INK = (245, 244, 236)
AQUA = (174, 219, 89)
GOLD = (84, 181, 251)


def text(a, s, x, y, size=0.55, color=INK, weight=1):
    cv2.putText(
        a, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA
    )


def chart(root):
    data = list(csv.DictReader((root / "effects.csv").open()))
    a = np.full((810, 1440, 3), (39, 29, 21), np.uint8)
    text(a, "V11    /    Sealed contact trials", 55, 72, 1.1, INK, 2)
    text(
        a,
        "60 paired configurations     3 strata     10,000 bootstrap draws     95% intervals",
        55,
        114,
        0.65,
        AQUA,
    )
    for i, (metric, title, scale) in enumerate(
        [
            ("strict", "Strict pass (%)", 100),
            ("R_strict", "Change from U0 (pp)", 100),
            ("R_steps", "Steps saved vs U0", 1),
        ]
    ):
        x = 265 + 393 * i
        text(a, title, x, 186, 0.69, INK, 2)
        group = [r for r in data if r["metric"] == metric]
        span = (
            max(
                [abs(float(r[k]) * scale) for r in group for k in ["lower", "upper"]]
                + [1]
            )
            * 1.1
        )

        def pos(v):
            return int(x + 125 + v * 125 / span)

        cv2.line(a, (pos(0), 211), (pos(0), 704), (91, 80, 65), 1)
        for j, r in enumerate(group):
            y = 237 + 55 * j
            if not i:
                text(
                    a,
                    r["method"]
                    .replace("frozen_no_learning", "Frozen")
                    .replace("hand_tool_selector", "Hand selector"),
                    55,
                    y + 5,
                    0.65,
                )
            mean, lo, hi = [float(r[k]) * scale for k in ("mean", "lower", "upper")]
            color = GOLD if r["method"] == "U1" else AQUA
            cv2.line(a, (pos(lo), y), (pos(hi), y), color, 3)
            cv2.circle(a, (pos(mean), y), 6, color, -1, cv2.LINE_AA)
            text(a, f"{mean:.1f}", x + 257, y + 6, 0.55, color)
    text(
        a,
        "U1 averages five chains before resampling. Unsolved or unsafe trials cost 18,000 steps.",
        55,
        765,
        0.63,
    )
    cv2.imwrite(str(root / "effects.png"), a)


class Camera:
    def __init__(self, root, r, e):
        self.r = r
        self.e = e
        with np.load(root / e["file"], allow_pickle=False) as z:
            self.q = z["qpos"]
            self.f = z["totals"]
        c = r["scene"]
        self.m = env.model_for(c, True) if "pos" in c else model(json.dumps(c), True)
        self.d = mj.MjData(self.m)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = (
            np.mean(list(c["pos"].values()), 0) if "pos" in c else c["start"]
        )
        self.cam.distance = 0.55 if "pos" in c else 0.32
        self.cam.azimuth = 110
        self.cam.elevation = -26
        self.renderer = mj.Renderer(self.m, height=300, width=640)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3] = 0

    def frame(self, t):
        i = round((len(self.q) - 1) * t)
        self.d.qpos[:] = self.q[i]
        mj.mj_forward(self.m, self.d)
        self.renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        out = np.full((380, 640, 3), (39, 29, 21), np.uint8)
        out[40:340] = self.renderer.render()[:, :, ::-1]
        peak = max(self.f[: max(1, i * 10)])
        text(
            out,
            f"{self.e['role']}   /   peak {peak:.2f} N   /   {self.e['reason']}",
            16,
            366,
            0.53,
            AQUA,
        )
        cv2.line(out, (0, 340), (round(639 * t), 340), GOLD, 3)
        return out


def render(root):
    chart(root)
    rr = list(rows(root / "decisions.jsonl"))
    f1 = [r for r in rr if r["split"] == "F1" and r["arm"] == "U0"]
    b = max(
        f1,
        key=lambda r: (
            int(r["strict"] and bool(r["winner"])),
            r["initial"]["retreats"] == 3,
            r["initial"]["retreats"],
        ),
    )
    sealed = [r for r in rr if r["split"] == "sealed"]
    a, c = max(
        (
            (x, y)
            for x in sealed
            if x["arm"] == "U0"
            for y in sealed
            if y["arm"].startswith("chain") and x["seed"] == y["seed"]
        ),
        key=lambda xy: (
            int(
                xy[0]["first"] != xy[1]["first"] and xy[0]["strict"] != xy[1]["strict"]
            ),
            xy[1]["strict"] - xy[0]["strict"],
            xy[0]["charge"] - xy[1]["charge"],
        ),
    )
    shots = [
        Camera(root, b, b["initial"]),
        Camera(root, b, b["last"]),
        Camera(root, a, a["last"]),
        Camera(root, c, c["last"]),
    ]
    (root / "replay.json").write_text(
        json.dumps([dict(key=s.r["key"], episode=s.e["file"]) for s in shots], indent=2)
    )
    cards = [cv2.imread(str(root / f"binding-{i}.png")) for i in (1, 2, 3)]
    if any(im is None for im in cards):
        raise ValueError("Run perception self-test with --output first")
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x760",
            "-r",
            "15",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            str(root / "replay.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i in range(180):
            t = min(i / 155, 1)
            top = []
            for j, s in enumerate(shots[:2]):
                v = s.frame(t)
                label = (
                    f"F1   /   baseline    {s.e['retreats']} retreats"
                    if not j
                    else "F1   /   " + str(b["winner"] or "last attempt")
                )
                text(v, label, 15, 28, 0.64, INK, 2)
                top.append(v)
            left = np.full_like(top[0], (39, 29, 21))
            text(
                left,
                "F3   /   paired search    " + str(a["seed"]),
                15,
                28,
                0.62,
                INK,
                2,
            )
            for j, s in enumerate(shots[2:]):
                v = s.frame(t)
                x = 320 * j
                left[47:294, x : x + 320] = cv2.resize(v[40:340, 126:514], (320, 247))
                text(
                    left,
                    f"{s.r['arm']}   strict {s.r['strict']}   {s.r['steps']} steps",
                    x + 8,
                    320,
                    0.49,
                    AQUA,
                )
                text(left, s.r["first"], x + 8, 352, 0.44)
            right = np.full_like(left, (39, 29, 21))
            text(right, "C-TR-01    /    local RGB-D fixture", 15, 28, 0.62, INK, 2)
            right[42:362] = cv2.resize(cards[i // 60], (640, 320))
            frame = np.vstack((np.hstack(top), np.hstack([left, right])))
            frame[:, 638:642] = frame[378:382, :] = [76, 61, 49]
            if i == 138:
                cv2.imwrite(str(root / "replay-preview.png"), frame)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        for s in shots:
            s.renderer.close()
        if proc.wait():
            raise RuntimeError("encoder")
