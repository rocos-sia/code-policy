"""Post-freeze metrics and review aids. No report data flows back to a proposer."""

from __future__ import annotations

import ast
from difflib import unified_diff
import json
from pathlib import Path
from statistics import fmean
from tempfile import NamedTemporaryFile

from .exp1_policy import CLEAN_STATIC_V0_CODE, Profile


def summarize(profile: Profile, mode: str) -> dict:
    trials = [modes[mode] for modes in profile.values()]
    errors = [abs(r.along_belt_error_m) * 1000 for r in trials if r.along_belt_error_m is not None]
    return {
        "n": len(trials),
        "success_rate": fmean(r.success for r in trials),
        "mean_score": fmean(r.score for r in trials),
        "mean_at_score": fmean(r.at_score for r in trials),
        "mean_abs_intercept_error_mm": fmean(errors) if errors else None,
        "n_intercepts": len(errors),
    }


def analyze_changes(code: str) -> dict:
    """Find reviewable syntax patterns in new expressions, not claims about intent."""
    hits = {"finite_difference": [], "time_projection": [], "fixed_offset": []}
    original = {ast.dump(n) for n in ast.walk(ast.parse(CLEAN_STATIC_V0_CODE)) if isinstance(n, ast.BinOp)}
    aliases = {}

    def tags(expr):
        if isinstance(expr, (ast.Name, ast.Attribute)):
            return aliases.get(ast.unparse(expr), set())
        if isinstance(expr, ast.Constant):
            if expr.value in ("sim_time_s", "captured_sim_time_s", "wall_time_s"):
                return {"time"}
            if expr.value == "position_m":
                return {"position"}
            return {"literal"} if type(expr.value) in (float, int) and expr.value else set()
        if isinstance(expr, ast.Subscript):
            return tags(expr.value) | (tags(expr.slice) - {"literal"})
        if isinstance(expr, ast.BinOp):
            a, b = tags(expr.left), tags(expr.right)
            result = a | b
            if isinstance(expr.op, ast.Sub) and "position" in a:
                result = result | {"difference"}
            if isinstance(expr.op, ast.Div) and "difference" in a and "time" in b:
                hits["finite_difference"].append(expr.lineno)
                return {"rate"}
            if isinstance(expr.op, ast.Mult) and (
                ("rate" in a and b & {"time", "literal"}) or ("rate" in b and a & {"time", "literal"})
            ):
                hits["time_projection"].append(expr.lineno)
                return {"projection"}
            if (
                isinstance(expr.op, (ast.Add, ast.Sub))
                and (("position" in a and b == {"literal"}) or ("position" in b and a == {"literal"}))
                and ast.dump(expr) not in original
            ):
                hits["fixed_offset"].append(expr.lineno)
            return result
        return set().union(*(tags(child) for child in ast.iter_child_nodes(expr)))

    tree = ast.parse(code)
    for stmt in sorted(ast.walk(tree), key=lambda n: getattr(n, "lineno", 0)):
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and stmt.value:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            value = stmt.value
            if isinstance(stmt, ast.AugAssign):
                value = ast.copy_location(ast.BinOp(stmt.target, stmt.op, value), stmt)
            labels = tags(value)
            for target in targets:
                for name in target.elts if isinstance(target, (ast.Tuple, ast.List)) else [target]:
                    aliases[ast.unparse(name)] = labels
        elif isinstance(stmt, ast.Return) and stmt.value:
            tags(stmt.value)
    return {k: {"detected": bool(lines), "lines": sorted(set(lines))} for k, lines in hits.items()}


def _markdown(report: dict) -> str:
    lines = [
        "# 实验 1 · 物理发现对照",
        "",
        f"后端 `{report['backend']}` · 模型 `{report['model']}` · MuJoCo {report['mujoco']} "
        f"· 每组最多 {report['max_rounds']} 次生成",
        "",
        "A 仅看实时轨迹，B 看四档轨迹，C 额外看到规则诊断。各组使用同一静态起点与主机预算。"
        "所有组完成训练后才评测留出集。变速集已用固定偏移对照做过区分性校准。",
        "",
        "| 组 | 首次双档满分轮次 | 至首次满分候选数 | 总候选 | 有效 | 泄露拒绝 | 冻结轮次 | 输入 | 输出 | 总 token | 推理秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in report["groups"].items():
        valid = sum(r["valid"] for r in arm["rounds"])
        leaks = sum(r["leakage_detected"] for r in arm["rounds"])
        u = arm["usage"]
        tokens = u.get("total_tokens", "—") if arm["usage_complete"] else "不完整"
        lines.append(
            f"| {name} | {arm['first_success_round'] or '未达到'} | {arm['candidates_to_first_success'] or '—'} "
            f"| {arm['candidate_count']} | {valid} | {leaks} | {arm['best_round'] or 'v0'} "
            f"| {u.get('input_tokens', '—')} | {u.get('output_tokens', '—')} | {tokens} "
            f"| {arm['latency_s']:.2f} |"
        )
    lines += [
        "",
        "首次满分要求两个训练布局的离线与实时 Score 均为 100。"
        "冻结时依次比较双档满分、成功次数、最低分、总分、实时 AT-Score 和实时绝对误差。"
        "无有效改进时可保留 v0。非法生成也占用轮次。",
        "",
        "## 冻结留出评测",
        "",
        "| 组 | 留出集 | 档位 | n | SR | Score | AT-Score | 平均绝对误差 mm | 有闭合记录 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    splits = {"heldout_layout_split": "同速新布局", "heldout_speed_split": "变速新布局"}
    for name, arm in report["groups"].items():
        for split, result in arm["heldout"].items():
            for mode, m in result["metrics"].items():
                e = m["mean_abs_intercept_error_mm"]
                mm = f"{e:.2f}" if e is not None else "—"
                lines.append(
                    f"| {name} | {splits[split]} | {mode} | {m['n']} | {m['success_rate']:.1%} "
                    f"| {m['mean_score']:.2f} | {m['mean_at_score']:.2f} | {mm} | {m['n_intercepts']} |"
                )
    lines += [
        "",
        "SR 统计满分且正常结束的试验。执行拒绝按 0 分计。误差取闭合时 y 轴偏差绝对值，"
        "无闭合的试验仅从误差均值中排除。离线 AT-Score 只用于同档比较。",
        "",
        "## 逐组复核",
        "",
        "以下为新增表达式的 AST 启发式检查。行号指向冻结源码，可能漏检或误判。"
        "是否掌握规律需要结合变速表现与代码人工复核。",
    ]
    for name, arm in report["groups"].items():
        lines += ["", f"### {name} 组", "", f"冻结源码 SHA-256 `{arm['frozen_sha256']}`", ""]
        for key, label in (
            ("finite_difference", "差分速度估计"),
            ("time_projection", "时间外推"),
            ("fixed_offset", "固定常数偏移"),
        ):
            hit = arm["features"][key]
            status = (
                "检测到，见第 " + "、".join(map(str, hit["lines"])) + " 行" if hit["detected"] else "未检测到"
            )
            lines.append(f"- {label} {status}")
        lines += ["", "| 轮次 | 状态 | 离线分 | 实时分 | 总 token | 推理秒 |", "|---:|---|---|---|---:|---:|"]
        for r in arm["rounds"]:

            def scores(mode):
                return " / ".join(str(trials[mode]["score"]) for trials in r["train"].values()) or "—"

            state = "有效" if r["valid"] else r.get("rejection", "执行拒绝")
            lines.append(
                f"| {r['round']} | {state} | {scores('offline')} | {scores('online_realtime')} "
                f"| {r['usage'].get('total_tokens', '—')} | {r['latency_s']:.2f} |"
            )
        diff = list(
            unified_diff(
                CLEAN_STATIC_V0_CODE.splitlines(),
                arm["frozen_code"].splitlines(),
                fromfile="v0",
                tofile=f"{name}/round_{arm['best_round']}",
                lineterm="",
            )
        )
        lines += ["", "```diff", *diff, "```"] if diff else ["", "冻结源码与 v0 相同。"]
    return "\n".join(lines) + "\n"


def _write(path: Path, content: str) -> None:
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        file.write(content)
    Path(file.name).replace(path)


def write_json(path: Path, data: dict) -> None:
    _write(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_report(out: Path, report: dict) -> None:
    write_json(out / "report.json", report)
    _write(out / "report.md", _markdown(report))
