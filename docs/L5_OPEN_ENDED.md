# L5 内部课程与一次性外部评估

在仓库根目录执行以下命令。若目标目录非空，程序会自动创建新的子目录并输出实际报告路径。已有档案不会被覆盖。

```bash
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
PYTHON=/home/rocos/miniconda3/envs/franka-gpt/bin/python
"$PYTHON" -m franka_rsi.main l5-evolve --backend mock --output-dir logs/l5-open-ended/mock-u5
```

实跑需要已登录的 Codex CLI，会消耗模型额度。每轮最多请求 `--max-attempts` 次。加 `--fast` 可选择快速服务层。

```bash
"$PYTHON" -m franka_rsi.main l5-evolve --backend codex --model gpt-6.3-astra \
  --reasoning-effort high --waves 3 --max-attempts 3 --budget-steps 30000 --max-calls 3 \
  --output-dir logs/l5-open-ended/codex-u5
```

## 训练与晋升

1. 主机验证 U0、U1、U2 的内容和父哈希。固定 V4 演示库只训练一次。初始训练与保留验证各覆盖三类任务，种子分离。筛选时 v0 和特权教师各跑五个配对布局。要求 v0 安全成功率低于 50%，教师至少达到 80% 且没有卡死。
2. 每波在累积训练池上重新测量，按最弱轴生成三个难度档。课程只用 `training_kb.json`，保留验证、候选审核和外部结果都不会进入该文件。课程无需加载外部参数。封存后才逐阶段检查近重复，若发现冲突则中止，禁止据此重抽。
3. 每个内部任务用两个布局评价改进器。mock 按超限、剩余失败和开销等信号决定优先改写的域，使用预设的通用工具组合。Codex 在空目录中接收父程序、匿名训练轨迹、失败指纹、预算及公开契约。决策代码经 AST 检查后进入独立沙箱。
4. 分别在累积训练集和保留集逐布局检查。已有安全成功必须保住。新工具调用的训练、验证以及最终独立回合都必须零超限。初始 v0 支持回合先于策略决策，超限归档并单列。优先比较 Safe-SR，持平时要求效率不降，至少一组有严格增益。失败后保留候选源码、差异、原因，耗尽尝试则沿用父版本。
5. `freeze.json` 固定各代哈希、库、预算和 T0 清单。每个版本从相同的未适配技能开始。外部每项三个配对布局，独立评分只运行一次，对每项任务整体重采样一万次。沿用父版本时同样独立重跑，空 diff 表示没有晋升。

## 可观测性与局限

V4 的名义恒速校准可能提前达标。线性外推无法表达加速度，固定接触残差也未覆盖多种倾斜和间隙。新跟踪器从带时间戳的视觉位置拟合二次轨迹，在独立静止标定台用相机与 TCP 对齐、夹爪开度测量闭合时刻。插入通过实际腕力矩和局部位姿估计孔中心、校正偏斜。缺少腕力通道时需先付费启用传感器。装配依然在两段 MuJoCo 场景之间传递实测抓取误差，未模拟中间搬运。

`report.json` 给出每臂原始评分、工具轨迹、统计量和配对区间。`improvement_history.json` 保留内部测量。`failure_kb.json` 汇总失败证据，超限与任务失败可能来自同一回合。候选拒绝在 `rejected_candidates/` 可独立复核。正式实跑应事先确定预算与重试次数，避免依据外部结果调整训练策略。
