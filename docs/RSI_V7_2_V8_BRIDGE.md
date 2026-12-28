# V7.2 → V8　保留接口与尚未验证的假设

**当前结论**　保留微探工具和配对核算，暂缓 V8 主实验。V7.2 在 [报告](RSI_V7_2_REPORT.md) 中给出了物理节步证据。严格达标率相对 U₀ 的配对区间包含零。下表是后续实验可沿用的边界。

| 接口 | 可输入 | 输出及用途 |
|---|---|---|
| [ActiveShortProbe](../franka_rsi/rsi/v7_2/probe.py) | 目标短行程 m、控制周期推进行程上限 m、公开标记、TCP 与上窗工具力 | 20 Hz 的 TCP 增量和主动结束标志。宿主持续独立检查每个 5 ms 步 |
| [measure](../franka_rsi/rsi/v7_2/probe.py) | 公开观测序列、接触、释放和到达撤手位置的时刻 | 释放前速度 m/s、原始和滞后校正位移 m、等效停止时间 s、估计标记滞后 s、工具力裕量 N、分段力残差 N |
| [update](../franka_rsi/rsi/v7_2/learner.py) | 仅本配置有效支持记录、公开先验和已冻结策略 | 带符号的位移对速度斜率 s、标定处置、风险、所选残差族与证据列表 |
| [residual](../franka_rsi/rsi/v7_2/learner.py) | 力曲线摘要、残差阈值 N | `linear` 或 `piecewise`，修正值 N。当前修正的是末段推力，未学习未知势垒的完整势能曲线 |
| [decide](../franka_rsi/rsi/v7_2/learner.py) | 仅 `distance/time/tau/ci/uncertainty`、局部支持回调和参评策略 | 冻结的外部动作参数和更新日志。验证及终评由宿主另行执行 |
| [proposals / gate](../franka_rsi/rsi/v7_2/evolve.py) | 本链 Dev 经验和提案种子，另以 Promo 配对成绩作选择 | 记录候选、选择原因和对照成本。保留从同一父代重启的能力 |

## 可以直接运行的接口核对

在仓库根目录执行。只读取第一条链的 Dev 公开记录，用相同参数重建该次局部拟合，不进行物理步进。

~~~python
import json
from pathlib import Path
from franka_rsi.rsi.v7_2.learner import update

home = Path("skill_library/v7_2/v72-20261228-0036")
policy = json.loads((home / "U0.json").read_text())
with (home / "chain-1/experience.jsonl").open() as f:
    example = next(map(json.loads, f))
samples = [s for s in example["support"] if s["valid"]]
assert samples
assert update(samples, example["public"], policy) == example["model"]
~~~

## 需要新数据回答的问题

- **预测什么时间的位移。** 短窗的标记延迟校正 MAE 为 0.417 mm，和最终状态相比为 1.593 mm。保持两个标签独立，分别评估短期响应与撤手后的稳定终态。接近噪声范围时可增加不确定性输出。
- **是否需要第二种速度。** 本次父代首条模型预测第二条位移的 MAE 达 1.136 mm，零位移基准为 0.861 mm。可在新 Dev 中固定布局、分别改变速度与行程，交叉留出未拟合速度。保留第二脉冲增加的真实物理成本。
- **分段项是否带来收益。** 目前 480 次 U₁ 部署有 331 次启用分段项，凸轮 120 次全部触发。支持阶段未碰到末端势垒。后续可在安全行程内设置早期非线性，对照恒定、线性和分段模型，预先规定评价误差和动作风险。触发次数本身不能回答因果问题。
- **如何处理达标率天花板。** 先用独立开发集估计父子不一致率，再确定新封存集规模和主终点。U₀ 与 U₁ 在本次卡扣和凸轮中均为 24/24。若继续沿用相同难度，单独增加链数无法解决配置内缺少差异的问题。

V7.2 的全局锁和部署库保持原样。下一研究可直接读取 Dev 经验及冻结策略作为历史输入。已揭盲结果可作诊断，不再具备独立确认资格。此文档不启动 V8，也不添加任何新门禁。
