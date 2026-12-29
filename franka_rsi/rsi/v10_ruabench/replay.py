"""Render measured qpos only, without rollout or interpolation."""

import csv
import json
from functools import lru_cache
import subprocess
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont
from . import METHODS, ABLATION, BACKEND
from . import parcels, vault
from .recount import load

COLORS = ["#b44627", "#8165bb", "#007c68", "#2264aa"]
NAMES = ["Synchronous", "Static loop", "Evolved loop", "Autonomous"]


def chart(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name):
        with (root / f"{name}.csv").open() as f:
            return list(csv.DictReader(f))

    rows = read("four_mode_summary")
    effects = read("effects")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), height_ratios=[1.4, 1])
    fig.subplots_adjust(
        top=0.78, bottom=0.1, left=0.09, right=0.97, wspace=0.35, hspace=0.52
    )
    for col, metric in enumerate(("SR", "Score", "AT_Score")):
        ax = axes[0, col]
        ax.set_title(
            ["Success rate (%)", "Milestone score", "AT-Score"][col],
            loc="left",
            weight="bold",
        )
        for j, m in enumerate(METHODS):
            group = [r for r in rows if r["method"] == m]
            x = np.arange(4)
            ax.plot(
                x,
                [float(r[metric]) for r in group],
                color=COLORS[j],
                lw=2,
                marker="osD^"[j],
                ls="--" if j == 3 else "-",
                label=NAMES[j],
                mfc="white" if j == 3 else COLORS[j],
            )
            ax.fill_between(
                x,
                *[[float(r[metric + k]) for r in group] for k in ("_lo", "_hi")],
                alpha=0.09,
                color=COLORS[j],
            )
        ax.set_xticks(x, ["Offline", "Slow", "Medium", "Real-Time"])
        ax.set_ylim(0, 106 if col < 2 else 80)
        a = axes[1, col]
        a.set_title(
            "Real-Time minus Offline  /  " + ("pp" if col == 0 else "points"),
            loc="left",
            fontsize=11,
        )
        a.axvline(0, c="#778899", ls=":")
        for j, m in enumerate(METHODS):
            r = next(
                r
                for r in effects
                if r["method"] == m
                and r["reference"] == "same_method_offline"
                and r["metric"] == metric
            )
            v, l, h = [float(r[k]) for k in ("difference", "lo", "hi")]
            a.plot([l, h], [-j] * 2, color=COLORS[j], lw=3)
            a.scatter(v, -j, c=COLORS[j], zorder=4, s=48)
            a.text(h + 1, -j, f"{v:+.1f}", va="center", fontsize=10)
        a.set_yticks([0, -1, -2, -3], NAMES if not col else [""] * 4)
        a.set(xlim=(-35, 13), ylim=(-3.5, 0.5))
        for b in (a, ax):
            b.spines[["top", "left", "right"]].set_visible(False)
            b.grid(axis="x" if b is a else "y", color="#e0e6ee")
            b.set_axisbelow(True)
            b.tick_params(length=0, pad=7)
    fig.text(
        0.055,
        0.93,
        "RSI V10    /    Four timing modes",
        size=22,
        weight="bold",
        color="#122944",
    )
    fig.text(
        0.96, 0.935, 'backend="' + BACKEND + '"', ha="right", size=13, color="#aa3d20"
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="center",
        bbox_to_anchor=(0.5, 0.87),
        ncol=4,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.055,
        0.025,
        "960 episodes   •   5 tasks × 12 layouts per condition   •   95% paired bootstrap intervals, 10,000 resamples within task   •   Offline AT uses simulation time",
        size=11,
    )
    fig.savefig(root / "effects.png", dpi=165)
    plt.close(fig)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


class View:
    def __init__(self, root, row, width):
        self.row = row
        with np.load(root / row["trace"], allow_pickle=False) as t:
            self.q = t["qpos"]
            self.force = np.maximum.accumulate(t["totals"])
            self.orders = t["order"] if "order" in t else None
        is_vault = row["task"] == "M5"
        m = (
            vault.env.model_for(row["config"], True)
            if is_vault
            else parcels.build(row["config"])
        )
        self.m = m
        self.data = mj.MjData(m)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.lookat[:] = [0.42, 0.025, 0.17] if is_vault else [0, -0.025, 0.045]
        self.cam.distance = 0.44 if is_vault else (0.53 if width < 500 else 0.40)
        self.cam.elevation = -46 if is_vault else -54
        self.cam.azimuth = 132 if is_vault else 90
        self.renderer = mj.Renderer(m, height=328, width=width)
        self.last = None

    def frame(self, sec):
        step = min(round(sec * 200), self.row["steps"])
        j = len(self.q) - 1 if step == self.row["steps"] else step // 10
        if self.last != j:
            self.data.qpos[:] = self.q[j]
            mj.mj_forward(self.m, self.data)
            self.renderer.update_scene(self.data, camera=self.cam)
            self.img = Image.fromarray(self.renderer.render())
            self.last = j
        return self.img, step


def demo(root):
    # A supplemental counterexample with the distractor outside the stale grasp.
    rows = []
    for method in (METHODS[0], METHODS[2]):
        row, t, c = parcels.run("M1", 10, method, 40, demo=True)
        path = f"demo-{method}.npz"
        np.savez_compressed(root / path, **t, backend=np.array(BACKEND))
        rows.append(
            dict(
                row,
                task="M1",
                method=method,
                layout="wide",
                mode="realtime",
                config=c,
                trace=path,
                backend=BACKEND,
                excluded=True,
            )
        )
    (root / "demo.json").write_text(json.dumps(rows, indent=2))


def replay(root):
    rows = load(root) + json.loads((root / "demo.json").read_text())

    def view(t, i, m, w=375):
        return View(
            root,
            next(
                r
                for r in rows
                if (r["task"], r["layout"], r["method"], r["mode"])
                == (t, i, m, "realtime")
            ),
            w,
        )

    views = [
        view("M1", "wide", METHODS[0]),
        view("M1", "wide", METHODS[2]),
        view("M2", 0, METHODS[2], 760),
        view("M5", 0, ABLATION),
        view("M5", 0, METHODS[2]),
        view("M1", 10, METHODS[3], 760),
    ]

    def compose(t, preview=False):
        canvas = Image.new("RGB", (1600, 1000), "#101d2e")
        draw = ImageDraw.Draw(canvas)

        def text(x, y, s, sz=20, c="#e7eef6", bold=False):
            draw.text((x, y), s, font=font(sz, bold), fill=c)

        text(30, 16, "RSI V10   /   REAL-TIME", 31, bold=True)
        text(850, 20, 'backend="' + BACKEND + '"', 23, "#ffcf79", True)
        for i, title in enumerate(
            (
                "01   Conveyor   /   2 s per plan   •   demo only",
                "02   Order switch   /   orange to blue",
                "03   Vault   /   adjacent contact",
                "04   Autonomous   /   no online brain",
            )
        ):
            text(30 + 790 * (i % 2), 78 + 447 * (i // 2), title, 23, "#93dbd1", True)
        for i, (v, x, y, label) in enumerate(
            zip(
                views,
                [30, 415, 820, 30, 415, 820],
                [119] * 3 + [566] * 3,
                ["Sync", "Predictive", "Evolved", "Guard off", "Guard on", "Compiled"],
            )
        ):
            sec = (
                [5.55, 3.85, 3.05, 9.66, 10.3, 1.55][i]
                if preview
                else (
                    min(t, 8.0)
                    if i not in (3, 4)
                    else (
                        t * 2 if t < 4 else 8 + (t - 4) if t < 9 else 13 + (t - 9) * 2.5
                    )
                )
            )
            img, step = v.frame(sec)
            canvas.paste(img, (x, y))
            r = v.row
            end = step == r["steps"]
            color = "#fc987c" if end and r["reason"] != "success" else "#69e2bd"
            score = max(s for k, s in r["events"] if k <= step)
            peak = v.force[max(0, step - 1)]
            text(
                x,
                y + 336,
                f"{label}   {step / 200:.2f} s    {peak:.2f} N peak",
                18,
                bold=True,
            )
            note = r["reason"].replace("_", " ").upper() if end else "RUNNING"
            if i == 2:
                n = v.orders[min(step // 10, len(v.orders) - 1)]
                draw.rectangle((x + 12, y + 12, x + 225, y + 50), fill="#142334")
                text(
                    x + 21,
                    y + 17,
                    f"ORDER   0{n + 1}  " + ("BLUE" if n else "ORANGE"),
                    17,
                    "#82c3ff" if n else "#ffc17a",
                    True,
                )
            if (
                not end
                and i in (0, 1, 2)
                and any(a * 10 <= step < b * 10 for a, b, *_ in r["plans"])
            ):
                note = "PLANNING"
            text(x, y + 362, f"{note}    /    {score} points", 18, color, True)
        text(
            30,
            964,
            "MuJoCo poses   •   M1 wide spacing demo (excluded), M2 #0, M5 regression 159170875, M1 #10   •   Separate clocks, vault sped up outside 8–13 s",
            17,
            "#a6bfd5",
        )
        return canvas

    try:
        compose(0, True).save(root / "replay-preview.png")
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x1000",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(root / "replay.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(346):
                proc.stdin.write(compose(i / 20).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("ffmpeg failed")
    finally:
        for v in views:
            v.renderer.close()
