"""Paired task-level inference and offline reporting for the L5 experiment."""

from collections import Counter
from pathlib import Path

import numpy as np


_ARMS = ["v0", *(f"U{i}" for i in range(6))]
_GAIN_LABELS = {f"U{i}->U{i + 1}": f"R{i}" for i in range(5)}
_RESAMPLES = 10_000
_SEED = 0


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(len(denominator), np.nan), where=denominator > 0)


def _estimates(rows, indices):
    """Each row of indices is a whole sample, with the original sample first."""

    def total(key):
        return np.array([row[key] for row in rows])[indices].sum(axis=1)

    n = len(rows)
    steps = total("adaptation_steps")
    safe_sr = total("safe_sr") / n
    calls, wasted = total("calls"), total("wasted_calls")
    peaks = [
        [trial["peak_force_n"] for trial in row["trials"] if trial["peak_force_n"] is not None]
        for row in rows
    ]
    force_sum = np.array([sum(p) for p in peaks])[indices].sum(axis=1)
    force_count = np.array([len(p) for p in peaks])[indices].sum(axis=1)
    force_max = np.array([max(p, default=-np.inf) for p in peaks])[indices].max(axis=1)
    return {
        "sr": total("sr") / n,
        "safe_sr": safe_sr,
        "adaptation_steps": steps / n,
        "total_adaptation_steps": steps,
        "efficiency": _ratio(1000 * safe_sr, steps / n),
        "mean_peak_force_n": _ratio(force_sum, force_count),
        "max_peak_force_n": np.where(force_count > 0, force_max, np.nan),
        "overloads": total("overloads"),
        "teacher_steps": total("teacher_steps"),
        "calls": calls,
        "wasted_calls": wasted,
        "waste_rate": _ratio(wasted, calls),
    }


def _point_and_ci(values):
    point = values[0].item() if np.isfinite(values[0]) else None
    samples = values[1:]
    valid = samples[np.isfinite(samples)]
    return point, np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else [None, None]


def _layouts(row):
    return [trial.get("layout_id", trial.get("trial_index", i)) for i, trial in enumerate(row["trials"])]


def summarize(arms: dict) -> dict:
    """Match tasks before sampling. All arms and metrics share the same draws."""
    names = _ARMS[: len(arms)]
    if len(names) < 5 or set(arms) != set(names) or not arms["v0"]:
        raise ValueError("Expected nonempty v0 and consecutive U0 through U3, U4 or U5 evaluations")
    tasks = sorted(arms["v0"])
    for name, arm in arms.items():
        if arm.keys() != arms["v0"].keys():
            raise ValueError(f"Unmatched task set in {name}")
        for task in tasks:
            if not arm[task]["trials"] or _layouts(arm[task]) != _layouts(arms["v0"][task]):
                raise ValueError(f"Unmatched layouts in {name} for {task}")

    n = len(tasks)
    draws = np.random.default_rng(_SEED).integers(n, size=(_RESAMPLES, n))
    indices = np.vstack([np.arange(n), draws])
    estimates = {name: _estimates([arms[name][t] for t in tasks], indices) for name in names}
    scores = {}
    for name, metrics in estimates.items():
        score = {"ci95": {}}
        for key, values in metrics.items():
            score[key], score["ci95"][key] = _point_and_ci(values)
        scores[name] = score

    comparisons = {}
    gains = {}
    pairs = list(zip(names, names[1:]))
    pairs.extend((start, names[-1]) for start in ("U2", "U0", "v0") if start != names[-2])
    for before, after in pairs:
        pair = f"{before}->{after}"
        changes = {}
        for key, values in estimates[after].items():
            diff = values - estimates[before][key]
            delta, bounds = _point_and_ci(diff)
            changes[key] = {"delta": delta, "ci95": bounds}
        comparisons[pair] = changes
        if pair in _GAIN_LABELS:
            safe = changes["safe_sr"]
            gains[_GAIN_LABELS[pair]] = {
                "delta_pp": 100 * safe["delta"],
                "ci95_pp": [100 * b for b in safe["ci95"]],
            }
    return {
        "scores": scores,
        "paired_bootstrap": {
            "resamples": _RESAMPLES,
            "seed": _SEED,
            "unit": "task",
            "comparisons": comparisons,
        },
        "recursive_gains": gains,
    }


_COLUMNS = [
    {"sr": "SR", "safe_sr": "Safe-SR", "adaptation_steps": "适应步数 / 任务", "efficiency": "效率"},
    {"mean_peak_force_n": "平均峰值 (N)", "max_peak_force_n": "最大峰值 (N)", "overloads": "超载次数"},
    {
        "total_adaptation_steps": "适应总步数",
        "teacher_steps": "教师步数",
        "calls": "调用数",
        "wasted_calls": "无效调用数",
        "waste_rate": "浪费率",
    },
]
_RATES = {"sr", "safe_sr", "waste_rate"}


def _format(key, value, bounds, signed=False):
    if value is None:
        return "—"
    scale = 100 if key in _RATES else 1
    digits = 3 if key == "efficiency" else 1 if key in _RATES or key == "adaptation_steps" else 2
    if key in ("calls", "wasted_calls", "teacher_steps", "total_adaptation_steps", "overloads"):
        digits = 0
    sign = "+" if signed else ""
    lo, hi = bounds
    return f"{scale * value:{sign}.{digits}f} [{scale * lo:.{digits}f}, {scale * hi:.{digits}f}]"


def _table(lines, header, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "／").replace("\n", " ") for c in cells) + " |"

    lines.extend([line(header), line(["---"] + ["---:"] * (len(header) - 1))])
    lines.extend(line(row) for row in rows)
    lines.append("")


def _counts(counts):
    return "、".join(f"{k} × {v}" for k, v in sorted(counts.items())) or "无"


def _markdown(report):
    scores = report["scores"]
    last = _ARMS[len(scores) - 1]
    boot = report["paired_bootstrap"]
    comparisons = boot["comparisons"]
    tasks = report["arms"]["v0"]
    layouts = {len(row["trials"]) for row in tasks.values()}
    design = (
        f"{len(tasks)} 个任务，每任务 {layouts.pop()} 个布局" if len(layouts) == 1 else f"{len(tasks)} 个任务"
    )
    budget, library = report["budget"], report["library"]
    lines = [
        "# L5 递归改进评估",
        "",
        f"{report['backend']} · MuJoCo {report['mujoco']} · {design}。"
        "本评估测量交接阶段，未覆盖完整搬运流程。",
        "",
    ]
    for before in ("v0", "U0", "U2"):
        change = comparisons[f"{before}->{last}"]["safe_sr"]
        delta = _format("safe_sr", change["delta"], change["ci95"], signed=True)
        lines.append(f"- {last} 相对 {before} 的 Safe-SR 变化为 {delta} 个百分点。")
    lines.extend(
        [
            "",
            "区间包含零时，数据无法确定变化方向。从 U3 起，候选未晋级时沿用上一代策略。"
            "单次终点评估无法证明持续改进。",
            "",
            "![各代安全成功率、适应开销、接触力与候选筛选](l5_curves.png)",
            "",
            "## 评估与计费",
            "",
            f"- v0 直接评估。其余各代使用独立于测试布局的名义支持集，每任务预算为 {budget['steps']} 步、"
            f"{budget['calls']} 次调用。适应步数包含初始校准、训练、教师演示及验证，排除最终评分和共享预训练库。",
            f"- 共享预训练库共 {library['steps']} 步，其中教师步数为 {library['teacher_steps']}。",
            "- SR 和 Safe-SR 对任务等权平均。效率为 Safe-SR（比例）乘 1000 后除以每任务平均适应步数。"
            "浪费率为被拒且无诊断价值或未完成的干预调用数除以总调用数。",
            "- 峰值按最终试验汇总，缺测值不计入力的均值和最大值。超载次数统计最终试验，支持集超载另列。",
            f"- 方括号为配对 bootstrap 的 95% 百分位区间。以整个任务为单位有放回抽样 {boot['resamples']:,} 次"
            f"（种子 {boot['seed']}），所有版本共享抽样索引，并保留任务内全部布局。每次重算各指标及其配对差值。"
            "分母为零或无观测值时显示 —，区间仅使用可计算的重复样本。",
            "",
            "## 各版本结果",
            "",
        ]
    )
    for columns in _COLUMNS:
        header = [label + (" (%)" if key in _RATES else "") for key, label in columns.items()]
        _table(
            lines,
            ["版本", *header],
            ([name, *(_format(k, s[k], s["ci95"][k]) for k in columns)] for name, s in scores.items()),
        )
    last_gain = len(scores) - 3
    lines.extend(
        [
            "## 配对变化",
            "",
            f"箭头后者减前者。R0 至 R{last_gain} 定义为 Rᵢ = 100 × [Safe-SR(Uᵢ₊₁) − Safe-SR(Uᵢ)]，"
            f"其中 i 取 0 至 {last_gain}，成功率按比例代入。",
            "",
        ]
    )
    for columns in _COLUMNS:
        header = [label + (" (百分点)" if key in _RATES else "") for key, label in columns.items()]
        rows = []
        for pair, changes in comparisons.items():
            label = pair.replace("->", " → ")
            if "safe_sr" in columns and pair in _GAIN_LABELS:
                label = f"{_GAIN_LABELS[pair]} · {label}"
            rows.append(
                [label, *(_format(k, changes[k]["delta"], changes[k]["ci95"], True) for k in columns)]
            )
        _table(lines, ["比较", *header], rows)

    lines.extend([
        "## 课程与候选筛选", "",
        "内部训练与保留验证逐布局检查安全成功是否丢失。新干预及独立评分必须零超限。"
        "Safe-SR 持平时要求效率不降，两组至少一项严格提高。初始 v0 支持回合在策略决策之前，"
        "其超限另行记录。候选未晋升时同一源码仍接受独立复测。", "",
    ])
    if report["backend"] == "mock":
        lines.extend(["mock 按内部超限、失败及开销排序，从预设的通用工具组合中选择改写。", ""])
    waves = []
    for wave in report["waves"]:
        rejected = Counter(a["reason"] for a in wave["attempts"] if not a["promoted"])
        waves.append(
            [
                wave["wave"],
                wave["target_axis"],
                wave["accepted"],
                wave["candidates"] - wave["accepted"],
                int(wave["promoted"]),
                sum(rejected.values()),
                _counts(wave["rejection_reasons"]),
                _counts(rejected),
            ]
        )
    _table(
        lines, ["轮次", "目标", "课程通过", "课程拒绝", "候选晋级", "候选拒绝", "课程拒因", "候选拒因"], waves
    )
    decisions = []
    for wave in report["waves"]:
        for attempt in wave["attempts"]:
            for split, title in (("training", "累积训练"), ("validation", "保留验证")):
                if split not in attempt:
                    continue
                gate = attempt[split]
                before, after = gate["before"], gate["after"]
                decisions.append([wave["wave"], attempt["attempt"], title,
                                  f"{before['safe_sr']:.2%} → {after['safe_sr']:.2%}",
                                  f"{before['efficiency']:.3f} → {after['efficiency']:.3f}",
                                  after["tool_overloads"], after["overloads"], len(gate["forgotten"])])
    if decisions:
        _table(lines, ["轮次", "尝试", "分组", "Safe-SR", "效率", "工具超限", "评分超限", "遗忘布局"], decisions)
    lines.extend(
        [
            "## 失败记录与完整性",
            "",
            f"- 支持集超载（含初始校准）为 {_counts(report['support_overloads'])}。",
            f"- 失败分类为 {_counts(report['failure_counts'])}。",
            f"- 盲测集{'已' if report['blind_test_frozen'] else '未'}冻结，"
            f"失败记录{'全部保留' if report['retain_all_failures'] else '未全部保留'}。",
            "- 同一回合可能同时失败和超限。失败证据见 [failure_kb.json](failure_kb.json)，"
            "历次内部调用见 [improvement_history.json](improvement_history.json)。"
            "被拒源码、差异和原因保留在 [rejected_candidates/](rejected_candidates/)。",
            f"- SHA-256 `{report['integrity']['sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def _plot(report, path):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import MaxNLocator

    families = fontManager.get_font_names()
    font = next(
        (f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "SimHei") if f in families),
        None,
    )

    def label(zh, en):
        return zh if font else en

    names = _ARMS[: len(report["scores"])]
    scores = [report["scores"][name] for name in names]
    x = np.arange(len(scores))
    blue, green, orange, gray = "#285C8E", "#087765", "#B95218", "#68788B"
    with mpl.rc_context(
        {
            "font.family": font or "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#BFC9D4",
            "axes.titlepad": 13,
        }
    ):
        fig = Figure(figsize=(12, 7.6), dpi=180, layout="constrained")
        FigureCanvasAgg(fig)
        (safe, steps), (force, gates) = fig.subplots(2, 2)
        for ax in (safe, steps, force, gates):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E4EAF0", lw=0.8)
        for ax in (safe, steps, force):
            ax.set_xticks(x, names)
            ax.set_xlim(-0.55, len(x) - 0.45)

        safe.set_title(label("A   安全成功率与 95% 区间", "A   Safe-SR and 95% CI"), loc="left")
        rates = np.array([s["safe_sr"] for s in scores]) * 100
        lower, upper = np.array([s["ci95"]["safe_sr"] for s in scores]).T * 100
        safe.vlines(x, lower, upper, color=green, lw=1.5)
        safe.plot(x, lower, "_", color=green)
        safe.plot(x, upper, "_", color=green)
        safe.plot(x[1:], rates[1:], "o-", color=green)
        safe.plot(x[0], rates[0], "D", color=gray)
        safe.set(ylim=(-4, 104), yticks=np.arange(0, 101, 20), ylabel="Safe-SR (%)")

        steps.set_title(
            label("B   平均适应步数与 95% 区间", "B   Mean adaptation steps and 95% CI"), loc="left"
        )
        steps.bar(x, [s["adaptation_steps"] for s in scores], color=blue, width=0.58)
        lower, upper = np.array([s["ci95"]["adaptation_steps"] for s in scores]).T
        steps.vlines(x, lower, upper, color="#182F46")
        steps.plot(x, lower, "_", color="#182F46")
        steps.plot(x, upper, "_", color="#182F46")
        steps.set_ylabel(label("步数 / 任务", "Steps per task"))
        steps.set_ylim(bottom=0)

        force.set_title(
            label("C   最终试验接触力与超载", "C   Final trial contact peaks and overloads"), loc="left"
        )
        force.set_ylabel(label("接触力峰值 (N)", "Peak force (N)"))
        force.plot(x, [s["max_peak_force_n"] for s in scores], "o-", color=blue, label=label("最大", "Max"))
        force.plot(
            x, [s["mean_peak_force_n"] for s in scores], "s--", color=green, label=label("均值", "Mean")
        )
        force.set_ylim(0, max(s["max_peak_force_n"] or 1 for s in scores) * 1.3)
        counts = force.twinx()
        counts.set_ylabel(label("超载次数", "Overloads"), color=orange)
        counts.tick_params(axis="y", colors=orange)
        counts.yaxis.set_major_locator(MaxNLocator(integer=True))
        counts.set_ylim(0, max(1, max(s["overloads"] for s in scores) * 1.4))
        counts.bar(x, [s["overloads"] for s in scores], color=orange, alpha=0.3, width=0.52)
        force.legend(loc="upper left", ncol=2, frameon=False)

        gates.set_title(
            label("D   每轮筛选结果（通过 / 拒绝）", "D   Screening by wave (pass / reject)"), loc="left"
        )
        for i, wave in enumerate(report["waves"]):
            accepted = wave["accepted"]
            promoted = sum(a["promoted"] for a in wave["attempts"])
            for offset, passed, total, color in [
                (0, accepted, wave["candidates"], green),
                (1, promoted, len(wave["attempts"]), blue),
            ]:
                y = 3 * i + offset
                if total:
                    gates.barh(y, 100, color="#E1E6ED")
                    gates.barh(y, 100 * passed / total, color=color)
                gates.text(103, y, f"{passed} / {total - passed}", va="center", fontsize=9)
        categories = [label("课程", "Course"), label("候选", "Candidate")]
        gates.set_yticks(
            [3 * i + j for i in range(len(report["waves"])) for j in (0, 1)],
            [f"W{w['wave']} · {category}" for w in report["waves"] for category in categories],
        )
        gates.invert_yaxis()
        gates.set(xlim=(0, 132), xticks=[0, 25, 50, 75, 100], xlabel=label("占比 (%)", "Share (%)"))
        gates.grid(False)
        gates.legend(
            [mpl.patches.Patch(color=c) for c in (green, blue, "#E1E6ED")],
            [label("课程通过", "Course pass"), label("候选晋级", "Promotion"), label("拒绝", "Rejected")],
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            frameon=False,
        )
        fig.savefig(path)


def render(report: dict, output: Path) -> None:
    """Write the human-readable report and its companion chart from one snapshot."""
    output.mkdir(parents=True, exist_ok=True)
    _plot(report, output / "l5_curves.png")
    (output / "report.md").write_text(_markdown(report), encoding="utf-8")
