"""Host-side reporting. Use the independent reconstruction for every aggregate."""

import csv

from .protocol import read, rows, save
from .recount import recount


def report(path):
    audit = recount(path)
    manifest = read(path / "manifest.json")
    stage = read(path / "stage.json")
    history = rows(path / "decisions.jsonl")
    episodes = rows(path / "episodes.jsonl")
    save(path / "audit.json", audit)
    with (path / "comparisons.csv").open("w", newline="") as f:
        fields = [
            "split",
            "arm",
            "case",
            "safe_success",
            "overload",
            "peak_n",
            "steps",
            "teacher_steps",
            "reason",
            "first_contact",
            "angle_deg",
            "error_deg",
            "position_m",
            "error_m",
            "velocity_m_s",
            "lever_success",
            "slide_success",
            "jammed",
            "dropped",
            "unit",
            "wall_seconds",
            "velocity_deg_s",
            "detached",
            "stable_steps",
            "trace",
        ]
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(episodes)
    with (path / "retention.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["layout", "K0", "K1", "lost", "new_overload", "peak_before", "peak_after"]
        )
        core = {
            (r["case"], r["arm"]): r for r in episodes if r["split"] == "regression"
        }
        for case, arm in core:
            if arm == "K1":
                a, b = core[case, "K0"], core[case, "K1"]
                writer.writerow(
                    [
                        case,
                        a["safe_success"],
                        b["safe_success"],
                        a["safe_success"] and not b["safe_success"],
                        b["overload"] and not a["overload"],
                        a["peak_n"],
                        b["peak_n"],
                    ]
                )
    lines = [
        f"# Franka RSI V6.2 · {path.name}",
        "",
        f"当前状态 `{stage['stage']}`。{stage.get('reason', '')}",
        f"基线 `{manifest['host']['git']}`，T0 共 {len(manifest['t0'])} 项。宿主 SHA-256 为 `{manifest['host_sha256']}`。",
        f"技能库位于 `skill_library/branches/{manifest['library']}/`，快照为 `{stage['snapshot']}`。",
        "",
        "## 能力边界",
        "",
        "工程短行程 32°–65° 已被通用直推覆盖，开发检查 10/10，不计新技能。V6.1 测试双向长弧 90°–120°，起终点均在行程内。"
        "从静止开始，200 Hz 物理、20 Hz 策略，仿真结构化标记有噪声和时延，未验证原始 RGB-D 或真机。",
        "力为每个物理步所有活动接触点三维力范数之和，含正常闭爪。超过 15 N 立即中止。"
        "8 秒内须有真实指杆接触，随后脱离、角误差和角速度各不超过 5° 和 5°/s，连续 60 步。",
        "old 执行原库 v1.0 push 并将位姿指令投影到位置接口。generic 补偿接触半径，pursuit 每帧重算方向，gentle 另限接触增量至 3 mm。"
        "masked 排除整个新动作及派生依赖后回到原库。K0/K1 在同一批旧任务上默认检索执行，旧组合仍为双场景交接。",
        "",
        "## 逐组核算",
        "",
        "|分区与方法|安全成功|配置均值|超限|峰值 N|物理步|教师步|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in audit["groups"].items():
        peak = "缺测" if r["peak_n"] is None else f"{r['peak_n']:.3f}"
        lines.append(
            f"|{key}|{r['safe']}/{r['n']}|{r['safe_sr']:.1%}|{r['overloads']}|{peak}|{r['steps']}|{r['teacher_steps']}|"
        )
    lines += [
        "",
        "## 学习与发布",
        "",
        "P0 为工程实现的本地改进器。参考教师只评可行性，diagnostic 是现成教师的单独工具测试，排除在排名之外。"
        "程序合成使用有限语法和真实支持集反馈，没有在线模型请求。",
    ]
    for event in history:
        if "plan" in event and event["actor"] == "P0":
            p = event["plan"]
            lines.append(
                f"- {p['stage']} → {p['route']}。{p['stop'] or p['prediction']}"
            )
        if "selected" in event:
            lines.append(f"- 冻结候选 `{event['selected']}`，详见同名 JSON。")
    if (path / "release.json").is_file():
        lines += [
            "",
            f"锁定版本 `{read(path / 'release.json')['version']}`。发布门要求 30 回合中安全成功至少 80%，"
            "比最强对照高至少 20 个百分点，候选零超限，旧核心无丢失或新增超限。",
        ]
    paired = audit["paired"]
    if "gain_over_best" in paired:
        lines.append(
            f"本次配对增益 {paired['gain_over_best'] * 100:+.1f} 个百分点，"
            f"旧布局丢失 {len(paired['lost'])}，新增超限 {len(paired['new_overloads'])}。"
        )
    cold = [r for r in episodes if r["split"] == "cold" and r["arm"] == "new"]
    if cold and "cold_gain" in paired:
        r = cold[0]
        lines += [
            "",
            "## 跨进程复用",
            "",
            f"每个布局都从空工作目录启动独立解释器，Landlock 只读快照。相对屏蔽组增益 {paired['cold_gain'] * 100:+.1f} 个百分点。"
            f"首回合 {r['case']}，进程 {r['retrieval']['pid']}，自动命中 `{r['retrieval']['selected']}`。",
            f"首个 TCP 增量 {r['first_action']} m。第 {r['first_contact']} 步接触，终角 {r['angle_deg']:.3f}°，"
            f"误差 {r['error_deg']:.3f}°，角速度 {r['velocity_deg_s']:.3f}°/s，脱离 {r['detached']}，稳定 {r['stable_steps']} 步。",
        ]
    t = audit["totals"]
    lines += [
        "",
        "## 成本与证据",
        "",
        f"总计 {t['n']} 回合，{t['steps']} 物理步，支持集 {t['support_steps']} 步，教师子集 {t['teacher_steps']} 步，"
        f"支持集调用 {t['calls']} 次。活跃实验墙钟 {audit['ledger']['elapsed']:.2f} 秒。剩余预算 `{audit['remaining']}`。",
        "逐回合见 comparisons.csv 与 episodes.jsonl，原始力和关节记录在 traces/，旧核心仅有分阶段摘要。"
        "独立复核可运行 `python recount.py`。所有异常和拒绝保留在本目录。"
        "工程开发、软件回归、审计与录像不计入学习成绩。",
        "",
        "本次属于内部留出的开发试跑。正式终点未开启，独立确认数量为 0。"
        "技能 B、连续组合、遗忘、改进器父子比较及正式分层区间均未运行。",
    ]
    if audit.get("phase2"):
        lines[1:1] = [""] + second_phase(path, audit, episodes)
        lines[-1] = "本次属于内部留出的开发试跑。正式终点未开启，独立确认数量为 0。"
    (path / "report.md").write_text("\n".join(lines) + "\n")
    return audit


def second_phase(path, audit, episodes):
    from collections import defaultdict

    def fraction(key):
        r = audit["groups"][key]
        return f"{r['safe']}/{r['n']}"

    paired = audit["phase2"]["paired"]
    costs = audit["phase2"]["costs"]
    gate = read(path / "b-gate.json")
    meta = read(path / "meta-lock.json")
    snapshots = read(path / "skill_lineage.json")
    retained = defaultdict(dict)
    for row in episodes:
        if row["split"].startswith("retain-") and row["arm"] in ("K0", "K1", "K2"):
            retained[row["case"]][row["arm"]] = row
    old = defaultdict(lambda: [0, 0, 0, 0])
    with (path / "retention.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "family",
                "layout",
                "K0",
                "K1",
                "K2",
                "loss01",
                "loss12",
                "worst_change",
                "overload0",
                "overload1",
                "overload2",
                "rollback",
                "reason0",
                "reason1",
                "reason2",
                "peak0",
                "peak1",
                "peak2",
            ]
        )
        for case, rr in retained.items():
            group = [rr[k] for k in ("K0", "K1", "K2")]
            family = group[0]["case_spec"]["family"]
            ok = [int(r["safe_success"]) for r in group]
            for i, n in enumerate(ok + [1]):
                old[family][i] += n
            writer.writerow(
                [
                    family,
                    case,
                    *ok,
                    ok[0] > ok[1],
                    ok[1] > ok[2],
                    min(0, ok[1] - ok[0], ok[2] - ok[1]),
                    *[r["overload"] for r in group],
                    any(h["event"] == "rollback" for h in snapshots["K2"]["history"]),
                    *[r["reason"] for r in group],
                    *[r["peak_n"] for r in group],
                ]
            )
    c = [r for r in episodes if r["split"] == "coupled" and r["arm"] == "default"]

    def composition(rows):
        a = sum(r["lever_success"] for r in rows)
        b = sum(r["lever_success"] and r["slide_success"] for r in rows)
        return (
            f"拨杆 {a}/{len(rows)}，拨杆成功后滑动 {b}/{a}，全程 {sum(r['safe_success'] for r in rows)}/{len(rows)}，"
            f"卡滞 {sum(r['jammed'] for r in rows)}，两物件受关节约束，掉落不适用。峰值 {max(r['peak_n'] for r in rows):.3f} N，共 {sum(r['steps'] for r in rows)} 步。"
        )

    lines = [
        "|五问|内部开发结果|",
        "|---|---|",
        f"|学会几项|开发发布 {1 + int(gate['passed'])} 项。正式独立确认 0。内层本地程序搜索，宿主审查发布。|",
        f"|能否重启|A 发布 {fraction('publish/candidate')}，冷启动 {fraction('cold/new')}，屏蔽 {fraction('cold/masked')}。B 发布验证 {fraction('b-release/candidate')}，冷启动 {fraction('b-cold/new')}，屏蔽 {fraction('b-cold/masked')}。|",
        f"|积累与遗忘|K₁ 到 K₂ 成功转失败 {audit['phase2']['retention_losses']}。设备迁移见下表。|",
        f"|改进器变化|{meta['diff']}。R(B) 为 {paired['comparisons']['P1-P0']['mean']:+.3f}，95% 区间 {paired['comparisons']['P1-P0']['ci95']}。|",
        "|证据范围|单进化种子、内部留出。未做第二轮独立验证。下一步将探针与停止规则拆开做配对析因试验。|",
        "",
        "## 连续记忆与迁移",
        "",
        f"K₂ 默认部署版本为 {snapshots['K2']['published']}。B 开发筛选 {fraction('b-screen/selected')}，对最强基线增益 {gate['gain_pp']:.1f} 个百分点，发布门通过为 {gate['passed']}。",
        "B 为双向被动直线关节，位置和速度上限分别为 5 mm 和 5 mm/s。设备标定以 A 独立参考点拟合，在第二布局复核。零更新测旧推或直接复用 A。有限适配均用相同通用初始策略与改进器。",
        "",
        "|目标|K₀|K₁|K₂|",
        "|---|---:|---:|---:|",
    ]
    for fam, (a, b, d, n) in old.items():
        lines.append(f"|{fam}|{a}/{n}|{b}/{n}|{d}/{n}|")
    lines += [
        "",
        "|设备|库|标定|零更新|适配|学习步|达标计费步|",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in read(path / "transfer.json"):
        lines.append(
            f"|{r['device']['device']}|{r['arm']}|{r['body_applied']}|{r['zero']['safe_sr']:.1%}|{r['adapted']['safe_sr']:.1%}|{r['costs']['steps']}|{r['charged']}|"
        )
    lines += ["", "## 单场景机械止挡", "", composition(c)]
    for kind in ("diagnostic", "blocked"):
        rr = [r for r in episodes if r["split"] == "coupled" and r["arm"] == kind]
        if rr:
            lines.append(
                (
                    "未发布学生的工程诊断。"
                    if kind == "diagnostic"
                    else "跳过拨杆的止挡对照。"
                )
                + composition(rr)
            )
    lines += [
        "",
        "## 学习方法配对比较",
        "",
        "同一 K₀、空任务记忆、相同初始权重及上限。配置为配对重采样单位，各含三个布局。按种子和配置分层重采样 10,000 次。学习成本包含验证，未过支持验证或终评未达标按 120,000 步计费。教师步是物理步子集。",
        "",
        "|方法|初始|终评|超限|Δ|最差配置 Δ|物理步|观测样本|教师步|调用|批次秒|未达标|达标计费步|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, m in paired["arms"].items():
        cost = costs[arm]
        lines.append(
            f"|{arm}|{m['initial_successes']}/{m['n']}|{m['final_successes']}/{m['n']}|{m['overloads']}|{m['delta']:+.3f}|{m['worst_config_delta']:+.3f}|{cost['steps']}|{cost['samples']}|{cost['teacher']}|{cost['calls']}|{cost['wall_seconds']:.2f}|{cost['failed']}/10|{cost['cost_to_goal']}|"
        )
    for arm, v in paired["comparisons"].items():
        lines.append(f"\n{arm} 的配对差值为 {v['mean']:+.4f}，95% 区间 {v['ci95']}。")
    lines += [
        "",
        "元更新证据及同一失败状态上的前后决策见 meta-evidence.json 和 meta-lock.json。P₂ 尝试仅使用 A，详见 next-update.json。旧 L5 接口不支持 B，以下为已知旧开发题的兼容结果，沿用旧峰值后判及双场景交接。",
    ]
    for arm, r in audit["phase2"]["legacy"].items():
        lines.append(f"\n{arm} 限力内 {r['safe']}/{r['n']}，超限 {r['overloads']}。")
    lines += [
        "",
        "总物理账包含旧协议预训练与兼容对照。旧协议试验明细单独列于 legacy.json。V6 各学习单元见 accounts.json。只用结构化标记、仿真 Panda 和本地计算。",
        "",
    ]
    return lines
