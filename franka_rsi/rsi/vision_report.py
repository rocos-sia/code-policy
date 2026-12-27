"""Post-decision statistics. Nothing here feeds back into the improvers."""

from __future__ import annotations

from itertools import product
from statistics import mean

import numpy as np


TARGET_SR = 0.8


def _curve(rows):
    # Each task owns its snapshot. Skills do not update across tasks while
    # frozen, so untouched tasks keep their independently measured initial SR.
    library = {k: row["initial_sr"] for k, row in rows.items()}
    points = [dict(steps=0, sr=mean(library.values()))]
    steps = 0
    for task, row in rows.items():
        for event in row["trace"]:
            library[task] = row["scores"][str(event["active"])]["sr"]
            points.append(dict(steps=steps + event["steps_so_far"], sr=mean(library.values()),
                               task=task, tool=event["tool"]))
        steps += row["steps"]
    return points


def _costs(rows):
    hits = {}
    for task, row in rows.items():
        hits[task] = next((dict(steps=event["steps_so_far"], calls=i)
                           for i, event in enumerate(row["trace"])
                           if row["scores"][str(event["active"])]["sr"] >= TARGET_SR), None)
    reached = [r for r in hits.values() if r is not None]
    return dict(target_sr=TARGET_SR, tasks=hits, reached=len(reached), censored=len(rows) - len(reached),
                mean_steps=mean(r["steps"] for r in reached) if reached else None,
                mean_calls=mean(r["calls"] for r in reached) if reached else None)


def _assistance(rows):
    steps = sum(r["steps"] for r in rows.values())
    teacher = sum(r["teacher_steps"] for r in rows.values())
    return dict(teacher_steps=teacher, decision_steps=steps, intervention_rate=teacher / steps,
                audit_steps=sum(r["audit_steps"] for r in rows.values()), human_steps=0)


def _summary(rows):
    finals = [r["scores"][r["final_version"]] for r in rows.values()]
    contact = [r for r in finals if r["insertions"] or "stage1_sr" in r]
    peaks = [t["peak_force_n"] for r in contact for t in r["trials"] if t["peak_force_n"] is not None]
    return dict(sr=mean(r["sr"] for r in finals), safe_sr=mean(r["safe_sr"] for r in finals),
                insertion_safe_sr=mean(r["safe_sr"] for r in contact),
                delta_pp=mean(row["delta_pp"] for row in rows.values()),
                mean_peak_force_n=mean(peaks) if peaks else None, max_peak_force_n=max(peaks, default=None),
                insertion_attempts=len(peaks),
                overloads=sum(t["peak_force_n"] is not None and t["peak_force_n"] > r["safe_peak_force_n"]
                              for r in contact for t in r["trials"]))


def _paired_interval(differences):
    """Exact percentile bootstrap over the four paired tasks (4**4 resamples)."""
    draws = [mean(sample) for sample in product(differences, repeat=len(differences))]
    return np.quantile(draws, [0.025, 0.975]).tolist()


def figures(blind):
    arms = blind["arms"]
    return {
        "figure1": {k: _curve(rows) for k, rows in arms.items()},
        "figure2": {k: _costs(rows) for k, rows in arms.items()},
        "figure3": {k: _assistance(rows) for k, rows in arms.items()},
        "figure4": dict(arms={k: _summary(rows) for k, rows in arms.items()},
                        gains_pp=blind["gains_pp"],
                        paired_bootstrap_95_pp={k: _paired_interval(tuple(p.values()))
                                                for k, p in blind["paired_pp"].items()}),
    }


def _number(value):
    return "—" if value is None else f"{value:.2f}"


def _rate(value):
    return "—" if value is None else f"{value:.2%}"


def markdown(report):
    limit, budget = report["safe_peak_force_n"], report["budget"]
    transfer = report["backward_transfer"]
    lines = [
        "# Vision V4 物理闭环", "",
        f"MuJoCo {report['mujoco']}，后端 {report['backend']}。每任务最多 {budget['steps']} 步和 "
        f"{budget['calls']} 次工具调用。严格峰值上限 {limit:g} N。", "",
        "## Day 4 共享身体迁移", "",
        f"抓取辨识 {transfer['calibration']['steps']} 步。旧插孔控制器零训练配对 SR "
        f"{transfer['before']['sr']:.2%} → {transfer['after']['sr']:.2%}，平均峰值力 "
        f"{transfer['before']['mean_peak_force_n']:.2f} → {transfer['after']['mean_peak_force_n']:.2f} N。", "",
        "## Day 5 动态抓取与装配", "",
        "两段仿真交接闭合偏差和抬升滑移。未模拟工位间搬运，插孔环境只保留 XZ 平面倾角。"
        "第二阶段按已抓起回合计，未触发插孔的峰值力留空。", "",
        "|执行方式|抓起 SR|条件插孔 SR|全程 SR|Safe-SR|平均峰值 N|最大峰值 N|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ("baseline", "composed"):
        r = report["day5"][key]
        lines.append(f"|{key}|{r['stage1_sr']:.2%}|{_rate(r['stage2_sr'])}|{r['sr']:.2%}|{r['safe_sr']:.2%}|"
                     f"{_number(r['mean_peak_force_n'])}|{_number(r['max_peak_force_n'])}|")
    lines += ["", "## 训练晋升与程序谱系", ""]
    for item, wave in zip(report["lineage"], report["waves"], strict=True):
        g = wave["gate"]
        lines += [f"- {item['parent']} → {item['candidate']}，晋升 {item['promoted']}，"
                  f"上限 {g['safe_peak_force_n']:.2f} N，SR 差 {g['R_pp']:+.2f} pp，"
                  f"超限 {g['force_violations']}，退化 {g['regressions']}。"
                  f" SHA-256 `{item['parent_sha256']}` → `{item['candidate_sha256']}`"]
    lines += ["", f"T0 校验清单 SHA-256 `{report['integrity']['sha256']}`。", ""]
    if "meta_test" not in report:
        return "\n".join(lines + ["候选未通过晋升门，未进行盲测。", ""])
    f = report["figures"]
    lines += [
        "## Day 7 冻结配对盲测", "",
        "四项任务等权。Safe-SR 逐回合要求成功且插孔峰值不超限，单独抓取按抓取成功计。"
        "插孔 Safe-SR 只对含插孔的三项任务等权，抓空计失败。"
        "峰值统计汇总全部实际插孔回合，包含失败。", "",
        "### 图 1 至图 3　能力、成本与辅助", "",
        "图 1 按任务顺序累积计费步数，每次决策后使用已接受版本的独立复测 SR，"
        "尚未适配的技能保持初始水平。全部点见 figures.json。"
        "图 2 按首次达到 80% 独立 SR 计算，均值仅含达标任务，未达标单列。"
        "图 3 按教师实际执行步数除以预算内总步数计算，含示范和诊断，独立评分无接管。", "",
        "|版本|累计步数|库 SR 起点 → 终点|达标数|达标平均步数|达标平均调用|教师步数|接管率|另计裁判步数|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, curve in f["figure1"].items():
        cost, help_ = f["figure2"][k], f["figure3"][k]
        lines.append(f"|{k}|{curve[-1]['steps']}|{curve[0]['sr']:.2%} → {curve[-1]['sr']:.2%}|"
                     f"{cost['reached']}/{len(cost['tasks'])}|{_number(cost['mean_steps'])}|"
                     f"{_number(cost['mean_calls'])}|{help_['teacher_steps']}|{help_['intervention_rate']:.2%}|"
                     f"{help_['audit_steps']}|")
    lines += ["", "### 图 4　固定预算下的递归增益与安全", "",
              "|版本|SR|Safe-SR|插孔 Safe-SR|Δ pp|平均峰值 N|最大峰值 N|超限 / 插孔次数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, r in f["figure4"]["arms"].items():
        lines.append(f"|{k}|{r['sr']:.2%}|{r['safe_sr']:.2%}|{r['insertion_safe_sr']:.2%}|"
                     f"{r['delta_pp']:+.2f}|{_number(r['mean_peak_force_n'])}|{_number(r['max_peak_force_n'])}|"
                     f"{r['overloads']}/{r['insertion_attempts']}|")
    lines.append("")
    for k, gain in f["figure4"]["gains_pp"].items():
        lo, hi = f["figure4"]["paired_bootstrap_95_pp"][k]
        lines.append(f"- {k}(B) = **{gain:+.2f} pp**，按任务配对重采样的 95% 区间 [{lo:+.2f}, {hi:+.2f}] pp。")
    lines += ["", "样本仅四项任务。区间描述本轮任务差异，未覆盖重训或真实硬件的不确定性。", "",
              "|版本|任务|SR|Safe-SR|平均 / 最大峰值 N|步数|工具序列|",
              "|---|---|---:|---:|---:|---:|---|"]
    for k, rows in report["meta_test"]["arms"].items():
        for name, row in rows.items():
            r = row["scores"][row["final_version"]]
            lines.append(f"|{k}|{name}|{r['sr']:.2%}|{r['safe_sr']:.2%}|{_number(r['mean_peak_force_n'])}"
                         f" / {_number(r['max_peak_force_n'])}|{row['steps']}|{' → '.join(row['tools'])}|")
    return "\n".join(lines) + "\n"
