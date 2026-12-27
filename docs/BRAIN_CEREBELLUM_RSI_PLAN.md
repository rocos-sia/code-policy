# Embodied RSI: Recursive Self-Improvement through an Evolving Robot Cerebellum（具身递归自改进：通过持续进化的机器人小脑实现自主能力增长）

**v2 设计定稿 · 2026-12-26**　研究对象是改进器。检验它能否把一次物理失败中学到的诊断方法，转化为下一类任务上更快、更少遗忘的学习过程。

| 证据等级 | 本仓库可核对的内容 | 结论边界 |
|---|---|---|
| v1 MVP 已验证 | 简化 MuJoCo Pick Parcel，固定 mock 改进器，单布局、单代策略 v0 → v1，四档配对与两项实时对照，见 §3、§5 | 支持该布局的时序诊断与预测补偿。没有产生改进器 $U_1$ |
| v2 已落地的接口 | [contracts.py](../franka_rsi/rsi/contracts.py)、[boundary.py](../franka_rsi/rsi/boundary.py) 和[契约测试](../tests/test_rsi_architecture_contracts.py)，见 §6–§8 | 约束消息、扣费、写路径、源代码与哈希。现有 CLI 仍跑 v1，未接入新进化运行器 |
| v2 待实现、待验证 | 四模块运行器、主动干预、残差与记忆、元进化、盲测调度和 Day 1–5 对照，见 §6–§9 | 未取得跨域递归增益、RUABench、ManiSkill、Isaac Sim 或真机成绩 |

## 1. 研究主线与三层相互作用

### 1.1 组件定位

| 组件 | 在具身 RSI 中解决的问题 | 观测量或可交付物 |
|---|---|---|
| RSI | 改进方法本身能否跨失败域学得更快 | 同预算后续增益、每回合增益、遗忘率 |
| Brain–Cerebellum | 慢速语义决策与常驻快速反馈如何协作 | 指令、短块、守卫、首动作时间 |
| Code Policy | 给诊断和局部修改提供可读、可复现的反馈程序 | 小脑源码哈希、阶段、预测误差与局部差异 |
| Residual Learning | 解释清楚的模型仍有系统残差时，能否用有界修正补偿 | 可选特征、权重和修正幅值，关闭残差做消融 |
| Continual Learning | 新问题修复后，旧技能能否保留 | 冻结旧样例的配对回放和逐技能退化率 |
| Short/Long-Term Memory | 哪些片段只用于本次诊断，哪些知识可跨任务复用 | 失败窗口、可追溯的参数、规则及回归样例 |
| World Model | 哪些可辨识物理量能预测干预结果 | 由公开历史估计运动、时延与滑移起点，报告预测残差 |
| RUABench | 冻结后检验组合迁移和时间压力 | Panda 32+10 隔离评测，单系统 2,520 回合 |
| Franka | 检验数字孪生结论能否通过受监督的现场验收 | 坐标、碰撞、急停、Shadow 与双门部署记录 |

### 1.2 进化的对象、更新式和数据流

- **Level 1** 的小脑 $\theta_k=(P_k,r_{\psi_k},b_k,w_k,S_k)$ 包含反馈代码、可选残差（默认零）、共享身体估计、局部世界预测参数和技能库快照。执行时 $P_k$ 从公开历史生成目标，残差只能在许可的动作空间中修正，合成结果仍通过同一 T0 协议和安全核。程序状态按回合重置。
- **Level 2** 的大脑在任务内拆解意图，在回合间调用 $U_{\phi_k}$。$\phi_k$ 是四份可执行、可修改、可版本化的程序及其谱系引用。$D_k$ 仅含训练区公开观测、经宿主脱敏的失败与对照摘要、允许检索的记忆和剩余预算。固定的推理基座与工具权限不参加搜索。
- **Level 3** 的 $M$ 从多任务、多失败域的改进历史 $\mathcal H_k$ 生成下一版改进器。$M$ 本轮不自写，没有直接修改小脑或评测器的权限。历史包含失败的尝试，禁止只保留成功候选。

$$
\theta_{k+1} = U_{\phi_k}(\theta_k, D_k), \quad
\phi_{k+1} = M(\phi_k, \mathcal{H}_k), \quad
\mathbb{E}_{\mathcal{T}_{\text{new}}}[\Delta(U_{\phi_{k+1}}, B) - \Delta(U_{\phi_k}, B)] > 0
$$

前两式表示**经 T0 验收后**的更新。提案被拒绝时该层保持原值，已花费预算照记。第三式是待检验假设。一次 $U$ 调用可在 $B$ 内由宿主分阶段补充 $D_k$。先在固定 $\phi_k$ 下积累多个任务的轨迹，再用 $\mathcal H_k$ 评估 $M$ 的提案。刷新 $\phi$ 时不继承实验组特有的 $\theta$、缓存或私有记忆。

```text
公开传感器 → θ.tick → 短块 → T0 安全控制 → 物理环境 → 公开传感器
                      训练回合结束 → T0 摘要 D_k
       Uφ.A 提议干预 → T0 计费和配对执行 → Uφ.B 归因 → Uφ.C 局部提案
           → T0 验证与旧技能回放 → 接收 θ′ 或保留 θ → Uφ.D 经验提案
           → T0 审核入库与记账 → H_k → M 提议 φ′ → T0 元回归 → 下一轮
盲测评分器 → 封存日志，整批完成后揭盲（无返回训练区的边）
```

### 1.3 研究问题与可证伪条件

| 问题 | 固定项与干预 | 预注册判别 |
|---|---|---|
| RQ1　常驻预测能否减少动态拦截误差 | 同布局、轨迹、执行器、等待和截止时间，交叉切换预测与首帧等待 | 主指标为同等待下配对绝对误差下降，另报有符号误差、错窗率和 SR。若收益只来自取消等待或误差改善区间下界不大于零，不支持预测增益 |
| RQ2　主动差分能否把补丁投到正确模块 | 等总回合、修改次数、推理预算和基座，比较只看实时失败、固定四档、主动干预。用独立标注或预注册单故障注入计归因正确率 | 首次根因与最小目标域均正确的比例、通过旧技能门的有效补丁率都须提高，安全拒绝率不升。弃权计入分母。任一不满足则不支持归因改进 |
| RQ3　改进器进化能否提高新域学习效率 | 重置至共同 $\theta_0$、技能库、记忆和预算，配对比较 $U_0,U_1$，撤回新增规则消融 | §3.4 的 $R(B)$ 下界须超过预注册阈值，且通过 §7 元门控。仅终局策略变强、仅迁移成功或提高预算均不足以成立 |

三项检验都应提前登记样本量、配对单位、置信区间和实际最小效应。单布局报告只用于验证流程与测量口径。样本不足时记录为证据不足，不能据此宣告有效。

### 1.4 执行时分工

下表按控制周期分工。上面的 Level 按被更新的程序分层，脊髓和裁判始终属于 T0。

| 层次 | 时序与职责 | 可写状态和权限边界 |
|---|---|---|
| 大脑 | GPT / VLM 慢系统。任务开始、订单变化、持续失配、`NEED_BRAIN` 等事件触发。拆解意图、选择程序、发指令和规划恢复 | 写目标、候选代码与有版本的计划。不得直接写电机、读裁判或解除急停 |
| 小脑 | Reactive Code Policy，目标 10–50 Hz 感知和状态更新，20 Hz 动作目标。估速、预测、局部跟踪和阶段切换 | 单回合实例保存短历史与阶段，只能输出短动作块或守卫事件。超时或非法输出由宿主拒绝 |
| 脊髓 | 数百至上千 Hz 伺服、阻抗、限速、关节边界、碰撞检查和急停锁存。本仿真为 200 Hz | 可信控制器拥有执行权。不可变安全核、固件、时钟、裁判、沙箱与回归门均在进化范围外 |
| 感觉系统 | 异步 RGB-D、关节、夹爪与可用的公开力觉，按各自采集时钟对齐 | 标定、同步、检测与跟踪。当前协议传入同帧三维估计与本体状态。未来力觉接入需显式版本升级 |
| 长期可塑性 | 回合结束后运行 RSI。复盘、分配失败责任、提出局部补丁、配对回归、冻结或回滚 | 策略库与改进器分开版本化。训练反馈进入受控实验记录，盲测期间两个版本都禁止写入 |

### 1.5 相关工作与差异化（沿用 v1 文献定位）

**待检验的主张**是，跨时序模式的配对实验能否帮助定位程序化快环（Programmatic Cerebellum）的失效原因，并指导下一轮修改。需要分别验证控制器能否改善实时执行、跨时序归因（Cross-Timing Credit Assignment）能否选对修改对象，以及改进器自身能否提高后续迭代的收益。下表左侧为 2026 年公开论文，右侧为拟验证的问题。

| 工作 | 已有贡献 | 本方案的区分实验 |
|---|---|---|
| [DSDyn-VLA](https://arxiv.org/abs/2609.39198) | 慢环结合光流与未来状态规划动作块，快环用强化学习策略实时修正残差。 | 固定上层计划，比较启用和关闭可编辑快环时的执行误差与错过时窗率。 |
| [RUIBench](https://arxiv.org/abs/2611.31115) | 在共享感知与控制条件下，以 30 个任务比较 13 种机器人接口，考察动作抽象和交互方式。 | 固定接口、感知和动作权限，单独测量快环修改的收益，排除接口变化的影响。 |
| [Explicit Intelligence](https://arxiv.org/abs/2612.26639) | 在数字孪生中离线迭代嵌套状态图，部署预编译参数化技能，结合技能内纠偏和外环视觉恢复。 | 比较同一程序在不同时序模式下的失败位置，再检验针对该位置的局部修改能否消除失败。 |
| [LiveRUA](https://arxiv.org/abs/2612.34811) | 解耦冻结的规划器、异步监视器和可中断执行器，保留变量以支持抢占后的重规划。 | 分开记录局部纠偏完成、停机后重规划完成和只成功停机三类结果。 |
| [GigaEvo-Robotics](https://arxiv.org/abs/2612.02290) | 在相同任务配置上配对评估父子控制器，用质量多样性搜索积累可复用技能、经验和规划器。 | 将版本与时序模式交叉配对，比较使用跨模式证据和仅用单模式反馈时的补丁收益。 |
| [RoboRSIBench](https://arxiv.org/html/2612.25122v1) | 在 30 个任务的三层技能依赖图上，冻结练习所得经验，以隔离的单次考试区分直接练习与前置技能迁移。 | 分别检验冻结技能向未见组合的迁移，以及更新后的改进器能否从同一起点学得更快。 |
| [RUA-Arena](https://arxiv.org/html/2612.37516v1) | 用练习、冻结、迁移协议对比七套智能体执行框架，覆盖五类分布变化和组合划分，并计入实际耗时。 | 保持任务动力学与仿真截止时间不变，改变推理期间的仿真推进速率，测量同一修改对时间压力的敏感性。 |

**证据边界。** 同一布局离线成功、实时失败只能提示对时延敏感。需再做受控延迟注入或单模块替换来验证归因。借鉴[改进机制与任务能力的区分](https://arxiv.org/abs/2611.37168)，本方案将 True RSI 的验证限定为新旧改进器从同一控制器和技能库出发，在同等预算、独立新任务上比较后续增益。仅有冻结技能的迁移收益，仍不足以证明改进器自身进步。

**RUABench 的 Panda 口径。** [原论文 §3.2.1、附录 E.2 表 19](https://arxiv.org/html/2612.25287v1) 将单臂 Panda 平行夹爪划为 32 个原子工作流和 10 个留出组合任务。原子工作流可以包含多个动作。组合任务使用已有技能，阶段间物理状态和时钟连续。“未见”指相对论文中端到端策略微调集留出的组合，无法据此断言基础模型从未接触这些任务。本方案若沿用该称谓，须在冻结前隔离组合任务及其反馈。

按[原论文 §3.3.1、§5.1](https://arxiv.org/html/2612.25287v1)，每个配置有 15 个固定随机布局（三种背景各 5 个），推理时离线暂停或在线按实时的 1/8、1/4、1 倍推进。单个冻结系统完整跑一遍 Panda 子集需 **(32 + 10) × 15 × 4 = 2,520 个仿真回合**，其中组合任务占 600 回合，实时模式下的组合任务占 150 回合。该数为协议推算，不含练习、重复试验和消融。

## 2. 三后端共同协议

### 2.1 类型与数据流

[protocol.py](../franka_rsi/cerebellum/protocol.py) 是唯一字段定义。以下为 Python 类型摘录，省略 `_Message` 基类的编解码、枚举属性和构造校验。所有数据类均为 `frozen=True`。Python 端的元组经 JSON 传输为数组，枚举传值字符串。

```python
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

class TimingMode(str, Enum):
    OFFLINE = "offline"
    ONLINE_SLOW = "online_slow"
    ONLINE_MEDIUM = "online_medium"
    ONLINE_REALTIME = "online_realtime"

class GuardEvent(str, Enum):
    RUNNING = "RUNNING"
    DONE = "DONE"
    NEED_BRAIN = "NEED_BRAIN"
    ABORT = "ABORT"

@dataclass(frozen=True)
class BrainDirective:
    target_id: str = "parcel_0"
    basket_id: str = "basket"

@dataclass(frozen=True)
class ObservedObject:
    object_id: str
    position_m: tuple[float, float, float]

@dataclass(frozen=True)
class CerebellumObs:
    sim_time_s: float
    captured_sim_time_s: float
    wall_time_s: float
    q: tuple[float, ...]
    dq: tuple[float, ...]
    tcp_pose_wxyz: tuple[float, ...]
    gripper_width_m: float
    objects: tuple[ObservedObject, ...]

@dataclass(frozen=True)
class ShortActionChunk:
    mode: str
    actions: tuple[tuple[float, ...], ...]

@dataclass(frozen=True)
class CerebellumStep:
    event: GuardEvent
    chunk: ShortActionChunk | None = None
    phase: str = "IDLE"

class Cerebellum(Protocol):
    def reset(self, directive: BrainDirective) -> None: ...
    def tick(self, obs: CerebellumObs) -> CerebellumStep: ...
```

- `reset` 是一次回合的边界，清空历史。目标与容器 ID 不同。ID 由公开指令、检测和跟踪得到，必须允许丢检。`objects` 最多 128 项，同帧 ID 唯一。所有三维估计在 `panda_link0` 系中，单位为米，共享 `captured_sim_time_s`。多相机接入先对齐采集时间，再融合检测框及深度点云。不得将上次有效检测重新盖上当前时间。
- `sim_time_s` 为物理时钟，真机映射到回合开始后的机器人时间。`wall_time_s` 是回合已用墙钟秒数。`0 ≤ captured_sim_time_s ≤ sim_time_s`，`frame_age_s` 为二者之差，属派生属性。`q`、`dq` 为当前七关节位置与速度，单位 rad、rad/s。`tcp_pose_wxyz` 按 `[x,y,z,qw,qx,qy,qz]` 排列，四元数单位化。`gripper_width_m` 为双指总开度。
- **隔离真值**　禁止传入仿真器的物体位姿数组、速度、接触、抓持标志、奖励、未来订单和时序档位。小脑仅能对带采集时间的可见位置做差分。回合结束后，宿主才向训练改进器提供归因摘要。正式盲测对改进器封闭。
- **短块**　每块 $H\in\{1,2,4\}$。`joint_abs` 为 Panda `[H,8]`，前七列是绝对关节角，最后一列总开度在 `[0,0.08]` m。`tcp_abs` 和 `tcp_delta` 为 `[H,4]`，前三列为基座系位置或相对每行执行前实测 TCP 的基座系平移增量，每轴分别限 ±1 m、±0.05 m，最后一列均为绝对总开度。MVP 的 TCP 行为固定俯抓，yaw 为 $\pi/2$。关节范围用 `PANDA_Q_LO/HI`，执行时再收紧到 IK 裕量并做碰撞和步长检查。
- **守卫**　仅 `RUNNING` 必须且允许附带一个动作块。`DONE` 请求独立验收。`NEED_BRAIN` 停止提交新块并上报慢系统，当前 MVP 终止该回合。`ABORT` 触发宿主锁存。`phase` 只用于日志，不能改变评分。标签长 1–80 字符。
- **进程边界**　宿主实现上述 `Cerebellum` 接口。子进程只定义 `CerebellumPolicy.reset(self, directive)` 与 `tick(self, obs)`，输入为字典，前者返回 `None`，后者返回字典。每个回合新进程，回合内保留实例。`to_dict()` / `from_dict()` 配合 `_send_json` / `_recv_json`，拒绝多余字段、重复 JSON 键、非有限数、布尔冒充数字、深度超过 16 或超过 65,536 字节的消息。

合法单步返回如下。

```json
{"event":"RUNNING","phase":"PREGRASP","chunk":{"mode":"tcp_abs","actions":[[0.48,-0.1,0.15,0.08]]}}
```

### 2.2 后端对齐和执行语义

| 后端 | 观测与动作适配 | 控制和取消 |
|---|---|---|
| MuJoCo / ManiSkill | 当前仅 MuJoCo 已实现。ManiSkill 适配器按同一基座系及 SI 单位导出带时间的估计，转换控制器动作单位 | 200 Hz 物理、20 Hz 目标。当前执行完短块再决策。后续平滑取消应减速到保持位，再从实测状态重规划 |
| RUABench Isaac Sim | 只消费官方公开 RGB-D、标定及本体数据。把 TCP 目标换系并在客户端生成可提交的关节行，核对夹爪宽度映射 | 原生 `InteractiveBridge` 不支持中途覆盖已提交块。只提交一个短块，等待块边界再规划，不预排长队 |
| Franka 真机 | 标定时钟与手眼外参，监控丢帧和估计置信度。经 Shadow 和既有部署门后才允许受控执行 | 独立底层控制与硬件保护。常规取消使用有界减速和保持。急停由操作员按既有流程恢复，策略无权清锁 |

**三个必须保留的约束**

1. 本仓库 `panda_hand_tcp` 在 RUABench `panda_hand` 的局部 $+z$ 方向偏移 **103.4 mm**。以 $W,B,H$ 依次表示世界、基座和手掌，$T_{A\leftarrow B}$ 把 B 中的列向量变到 A。使用 [frames.py 的 T_hand_tcp](../franka_rsi/core/frames.py) 且只应用一次偏移。

   $$T_{H\leftarrow TCP}=\operatorname{Trans}(0,0,0.1034),\qquad T_{W\leftarrow H}=T_{W\leftarrow B}\,T_{B\leftarrow TCP}\,T_{H\leftarrow TCP}^{-1}.$$

   适配测试必须在非单位基座姿态和俯抓姿态下正反变换，验证末端及双指对称中心，避免把局部轴当成世界轴。
2. 按[官方动作接口](https://ruabench.github.io/docs/policy-integration.html)与[论文附录 B 的队列语义](https://arxiv.org/html/2612.25287v1)，控制块内按开环执行。单个已发块的名义占用分别为 50、100、200 ms 仿真时间，另计获取下一观测和决策的开销。在接触和订单切换窗口优先 `H=1`。
3. **平滑取消与安全急停分离**。普通重规划不能调用 `stop()`。MuJoCo 和真机均保留不可由生成代码修改的安全核，只有安全事件触发急停。批次切换、重新 `reset` 和新策略均不得隐式恢复。当前 MVP 在块边界替换目标，未新增真机取消 API。

### 2.3 时钟、时延与过期帧

[SimulationClock](../franka_rsi/cerebellum/clock.py) 每 5 ms 物理时间步进一次。`capture()` 标记物理采样时刻，`advance_wall(seconds, step)` 计入等待与计算，`advance_control(step)` 每行执行 10 个物理子步。独立保存各档时钟，不能给静态场景加时间标签来模拟在线模式。

| `TimingMode` 值 | `realtime_factor` | 墙钟等待 2 s 的物理增量 | 0.022 m/s 位移 | 每行动作的名义墙钟时间 |
|---|---:|---:|---:|---:|
| `offline` | `None` | 0 s | 0.00 cm | 0.05 s |
| `online_slow` | 0.125 | 0.25 s | 0.55 cm | 0.40 s |
| `online_medium` | 0.25 | 0.50 s | 1.10 cm | 0.20 s |
| `online_realtime` | 1.0 | 2.00 s | 4.40 cm | 0.05 s |

默认使用确定性虚拟墙钟，按累计纳秒调度，保留不足一个物理步的余数。在线 `clock_lag_s = max(0, ρ × wall_time_s − sim_time_s)`，离线为零。离线冻结推理期物理，动作期仍执行动力学。真实模式用单调时钟和绝对截止时间，`advance_wall(0, step)` 补算实际计算消耗，显式延迟额外计入。每回合在场景和策略加载完成后起钟。20 Hz 是动作目标采样率，串行感知与推理会降低实际重规划频率。报告时间戳、帧龄、延迟和时钟滞后，基础设施失步应独立标记，不能将其归因为策略缺陷。

## 3. v1 跨时序归因、实测与递归增益定义

### 3.1 配对设计与决策矩阵

以 `(任务, 指令, 布局, 背景, 初始关节状态, 扰动种子)` 为配对键。四档使用相同策略哈希、物理步长、执行预算和相机标定。初始化后拍第一帧，等待慢系统，再让小脑看到带原采集时间的位置及当前本体状态。动作期间不冻结物理。每档重启实例，隔离策略内存。正式对照保持同一候选的四档调用规则一致，随机化四档执行顺序以控制设备负载。

下表为诊断优先级与代表性剖面，列中的分数是示例。判为 `incomplete_profile` 的拒绝或缺档运行不能拿来拟合补丁。

| Offline | Slow | Medium | Real-Time | 证据与主因 | 在训练集中的反事实检验 |
|---:|---:|---:|---:|---|---|
| 100 | 100 | 100 | 100 | 四档都成功，`none` | 冻结该版，扩大留出验证 |
| 0 | 0 | 0 | 0 | 离线未抓起，`geometry_logic_error` | 校核坐标变换、接近高度、目标选择、IK 与阶段守卫 |
| 100 | 100 | 100 或 35 | 0 | 离线成功，实时未抓起，沿带负误差随时间压力扩大，`timing_lead_deficit` | 固定延迟只换估速和拦截段，再只消除等待 |
| 35 | 35 | 35 | 35 | 曾有双指带离，释放未稳定，`contact_slip` | 检查摩擦、握持时间、运输加速度与篮沿相碰，改变单个因素 |
| 100 | 100 | 60 | 0 | 无上述失配，决策过长或耗尽预算，`blocking_decision_overhead` | 缓存指令、并行感知、移除大脑阻塞，核对首动作时间 |

[CrossTimingDiagnoser](../franka_rsi/cerebellum/cross_timing_rsi.py) 先判四档是否全成功。若离线失败，按是否曾抓起区分接触问题和几何逻辑问题。否则，实时得分低于离线且未抬起时，要求四次均测到误差、实时误差低于 −20 mm、较离线再落后超过 10 mm，且相邻档反向波动不超过 2 mm，才优先归为提前量不足。剩余情况依次检查抓起后未稳定释放、峰值决策延迟至少 50 ms 或实时预算耗尽、其他几何逻辑问题。标签是待验证的首要假设，单独的分数下降不能证明因果关系。

### 3.2 预测和干预

v0 保存初帧位置，按 PREGRASP → DESCEND → GRASP → LIFT → PLACE → LOWER → RELEASE → RETRACT 推进。v1 在闭合前使用最近至多六帧的首末位置，使用采集时刻之差而非 RPC 到达时间，首末帧间距超过 40 ms 才更新。设 $t_o$ 为最新采样、$t_i$ 为窗口起点、$t$ 为当前物理时间，$t_c$ 为预计接触时间。

$$
\hat{\mathbf v}=\frac{\mathbf p(t_o)-\mathbf p(t_i)}{t_o-t_i},\quad
\hat T_{\rm reach}=\max(0,0.65-(t-t_{\rm start}))+0.06,\quad
t_c=t+\hat T_{\rm reach},\quad
\hat{\mathbf p}(t_c)=\mathbf p(t_o)+\hat{\mathbf v}(t_c-t_o).
$$

这里 0.65 s 来自本策略从首次 tick 到闭合命令的时间表，0.06 s 为该夹爪的接触延迟估计。接近期间逐帧更新预测，闭合后锁定运输起点，避免把已被手带动的运动当成传送带速度。新任务需要用执行历史重新标定到达时间。实时消融是 `{静态, 预测} × {首帧等待, 常驻}`。比较同等待条件下的误差、同估计器下的耗时和两者交互。报告应主动披露仅去掉阻塞便能成功的情况。

### 3.3 v1 单代闭环的实测边界

以下数据来自仓库已有的 `logs/pick-parcel-rsi/virtual/report.md` 与 `logs/pick-parcel-rsi/monotonic/report.md`（对应目录有 `report.json`，日志不纳入 Git）。两次均为 MuJoCo 3.3.6、mock、同一布局、0.022 m/s、12 s 仿真预算、每 tick 注入 0.01 s。每列每行各 **1 次**，表内依次为 **Score / AT-Score / 固定 +y 轴误差 mm**，四舍五入到三位。两次均只有实时 v0 失败，其余行单次成功。单调钟是本机计时的仿真，不能外推到硬件。

| 策略与时序 | 虚拟墙钟 | 单调墙钟 |
|---|---:|---:|
| v0 offline | 100 / 51.375 / −15.381 | 100 / 50.222 / −15.381 |
| v0 online_slow | 100 / 71.002 / −21.223 | 100 / 70.918 / −21.340 |
| v0 online_medium | 100 / 68.885 / −27.181 | 100 / 67.766 / −27.294 |
| v0 online_realtime，等待 2 s | 0 / 0 / −59.694 | 0 / 0 / −60.393 |
| v1 offline | 100 / 67.981 / +0.183 | 100 / 66.750 / +0.183 |
| v1 online_slow | 100 / 73.183 / −0.126 | 100 / 73.028 / −0.190 |
| v1 online_medium | 100 / 73.167 / −0.645 | 100 / 73.114 / −0.666 |
| v1 online_realtime，常驻 | 100 / 72.525 / +0.279 | 100 / 72.336 / −0.281 |
| 实时 `v1_with_delay`，等待 2 s | 100 / 55.848 / −0.745 | 100 / 55.995 / −1.112 |
| 实时 `v0_resident`，常驻 | 100 / 72.498 / −15.694 | 100 / 72.559 / −16.386 |

两份报告的诊断均为 `timing_lead_deficit`，门控均通过。虚拟钟下保留原等待，预测将绝对误差从 59.694 mm 降到 0.745 mm。单独移除等待也能成功，但仍落后 15.694 mm。这里的 0.06 s 是参考策略中的估计值，尚无主动实验识别夹爪时延的证据。两次报告均由固定 `_mock_proposer` 选取预写候选，未更新 $U$。

### 3.4 True RSI 的可检验定义

固定评估函数 $J_c$，以 $\theta_{U,B}$ 表示从共同起点 $\theta_0$ 按预注册停止规则、在预算 $B$ 内适应后的程序。每项新任务 $c$ 在不相交的适应与冻结评分布局上运行，$\Delta_c(U,B)=J_c(\theta_{U,B})-J_c(\theta_0)$。§1 中的 $\Delta$ 为单任务随机增益。按 §9 先对每个家族内的任务取平均，再对家族等权取期望。

$$
R(B)=\mathbb E_{c\sim\mathcal T_{\mathrm{new}}}
\big[\Delta_c(U_{\phi_{k+1}},B)-\Delta_c(U_{\phi_k},B)\big].
$$

预注册实时 Score 为 $J$，并报告 SR、AT-Score、失败类别、无效补丁率和安全拒绝率。$B$ 同时约束调用次数、token、候选数、物理回合和墙钟，先触顶者停止。基座模型、温度、可用工具和反馈通道保持一致，单列构造 $U_1$ 的费用与摊销曲线。使用按任务家族聚类的配对 bootstrap 区间，预先指定主预算和最低实际增益。只有 $R(B)$ 的 95% 区间下界超过预设阈值、离线能力和安全不退化、移除新增改进规则会削弱收益时，才支持这一轮递归增益。下一轮用独立问题复验 $U_2$，不得沿用已揭盲问题调优。当前 mock 为固定规则改进器，无法单独证明 True RSI。

## 4. 防泄露设计与三层验证

### 4.1 分区、预算与冻结

**开发区**　先仅用本地 MuJoCo 小任务做机制验证、时延注入和安全回归。可在独立 ManiSkill 工程场景检验迁移。当前实际开发场景限于两件长方体包裹、一个固定篮、一个已知目标 ID。没有使用 RUABench 评测回合或官方训练轨迹。

**训练区**　在 RUABench Panda 平行夹爪上只允许[任务编号表](https://ruabench.github.io/docs/task-id-map.html)中 1G 第 01–32 项的**训练布局**用于进化。第 33–42 项为[十个留出组合](https://ruabench.github.io/docs/embodiments.html)，禁止输入它们的目标指令、阶段组合、场景、演示、日志和奖励。固定数据发布版本，保存编号到任务 ID 的清单和布局哈希，升级版本后重审分区。即使任务相同，训练、调参与盲测的布局、物体初态、背景实例和种子也不能重复。区分留出背景实例与完全未见的背景类别，后者需要单列外部测试。

训练前登记每个任务允许的布局数 $L$、代数 $G$、每代候选数 $K$、重试规则、每次调用的 token 上限、总费用、并发和总墙钟。单次父代基准加每代新候选全配对需要 $32L(1+GK)\times4$ 个回合，另记额外对照与被拒绝的候选。用逐任务台账公开实际消耗、无效尝试和人工干预。MVP 默认每次 CLI 使用一个布局、一个固定父代、一次模型调用、一个候选、两版各四档及两个实时对照，共十回合，mock 无外部推理费用。不得把此预算外推为完整训练成本。

**冻结线**　完成开发后，锁定模型及推理参数、提示、技能库、策略、改进器、视觉权重、阈值、标定及运行镜像，产出只读哈希清单。盲测进程只加载冻结制品，每回合隔离缓存，允许同回合状态，不允许跨回合写回或读取裁判。服务端保管成绩，全部完成后统一揭盲。不得按测试表现换档、换版本、调参或择优重跑。按预先规定的基础设施故障规则记录无效回合并保留原日志。

**盲测区**　每个冻结系统对每个 `任务 × 测试布局 × 时序` 仅执行一次。所有方法在同一清单上配对，原子与组合分开统计。

| Panda 分组 | 配置 | 每配置留出布局 | 单档 | 四档 |
|---|---:|---:|---:|---:|
| 原子任务的留出布局和背景 | 32 | 15 | 480 | 1,920 |
| 未见组合任务 | 10 | 15 | 150 | 600 |
| 合计 | 42 | 15 | 630 | **2,520** |

报告先对每配置布局求均值，再在配置间等权平均，保留原始回合结果、失败分布和置信区间。公开预训练数据可见性、训练任务、模型调用、沙箱拒绝、时钟异常和预算。凡在原子任务上进化过的系统均单列训练后泛化表，不混入零样本榜单。

### 4.2 三阶段目标

三阶段均指 **Panda Real-Time** 的 Score / SR 研发目标。迭代过程使用内部验证集估计，不通过三次揭盲筛选模型。正式 2,520 回合只在最终冻结后进行。以下数字不代表当前成绩。

| 阶段 | 主要能力 | 目标 |
|---|---|---|
| I | 统一公开观测与短块，建立静态与反应式基线 | 20 / 10% |
| II | 引入感知历史、时延补偿、跨时序补丁门控 | 30 / 20% |
| III | 验证事件恢复、组合迁移和独立改进器增益 | 40+ / 30%+ |

### 4.3 真机验证与消融

真实 Franka 先经过数字孪生回放、既有 Shadow 及人工监督的部署验收。每个任务在同一套标定、感知权限、起始状态分布、扰动计划和安全控制下跑四组。预注册各条件的配对重复次数和停止规则，随机化顺序。硬件运行只有真实时间，关闭在线模型时物理时钟仍连续。

| 任务 | 控制变量 | 特有终点 |
|---|---|---|
| 传送带抓放 | 带速、初始相位、延迟 | 首次拦截误差、抓起率、稳定入篮率 |
| 移动容器投放 | 轨迹、容器速度、释放高度 | 释放时相、落点偏差、稳定落入率 |
| 动态订单变更 | 改单时刻、目标相似度、已提交短块长度 | 错单率、切换耗时、旧目标最后一次动作 |
| 抓取中途扰动恢复 | 可控扰动类型、时刻、幅度 | 安全恢复率、恢复时间、放弃及急停次数 |

| 组别 | 在线 GPT | 小脑 | 要区分的因素 |
|---|---|---|---|
| A | 开 | 固定原语、无持续纠偏 | 慢系统基线 |
| B | 开 | 初始反应程序，冻结改进器 | 快环反馈增益 |
| C | 开，事件触发 | 训练后冻结的预测与恢复程序 | 相对 B 的策略进化增益 |
| D | **关闭** | 与 C 相同，纯小脑离线运行，预载指令 | 相对 C 的在线语义推理贡献 |

D 组只能接收和其他组相同的公开事件，遇到无法解析的新指令应请求升级并记为未完成，不得提前读取订单。全组同时报告 SR、Score、决策延迟分位数、任务用时、重规划次数、人工介入与安全事件。安全事件不作为普通失败自动重试。

## 5. v1 仓库映射与最小闭环验收

### 5.1 实现地图

| 组件 | 代码路径（相对 `franka_rsi/`） | 责任 |
|---|---|---|
| 坐标与执行 | `core/frames.py`、`adapters/pin_ik_solver.py`、`sim/mujoco_env.py` | TCP 变换、PinIK 逆解与 FK、重力补偿、指端机械限位及碰撞检查 |
| 感知与现场适配 | `adapters/perception_adapter.py`、`adapters/realsense_camera.py`、`adapters/ultra_lavira_env.py` | 后续对接视觉和 Shadow，当前实验没有启动相机和真机 |
| 协议与时钟 | `cerebellum/protocol.py`、`cerebellum/clock.py` | 严格数据契约、帧时戳、虚拟与真实墙钟 |
| 隔离 | `agent/sandbox.py`、`cerebellum/sandbox.py` | 复用安全内置函数、seccomp、资源限制和限长 JSON。使用独立解释器，禁用任意导入与反射。看门狗覆盖写入、半帧读取及执行，失败关闭管道、终止并等待回收 |
| 物理驱动与裁判 | `sim/pick_parcel_env.py` | 场景构造、侧向深度扫描、短块跟随、接触与稳态判断、时序遥测 |
| 大脑与回归 | `agent/llm_client.py`、`cerebellum/cross_timing_rsi.py`、`main.py` | mock 规则选择或 OpenAI / Codex 生成，静态检查、隔离评测、四档门控与报告 |
| 既有发布链路 | `agent/evolution_loop.py`、`evolution/regression_gate.py`、`evolution/discrepancy_gate.py`、`evolution/episode_manager.py`、`evolution/version_manager.py` | 既有技能进化、差异门、部署和版本管理保持独立。MVP 只写实验目录，不注册、不自动发布 |

### 5.2 物理模型和感知边界

载入仓库 Menagerie Panda XML 的临时副本，资产目录只读，增加桌面、速度伺服滑台、两件自由刚体和带四壁篮底。仿真步长 0.005 s。带面高 45 mm，默认沿 $+y$ 以 0.022 m/s 平动。初始化赋予两件 55 g 包裹与带面相同的速度，此后只靠接触、摩擦和重力。禁止焊接、抓持吸附、运行中改写包裹状态或按时刻自动判分。

使用 PinIKSolver 的 `panda_hand_tcp` 解。为减少冗余自由度对摩擦接触的影响，用同一 FK 将本工作区俯抓解在第三关节 −0.33 rad 的姿态上精修，复核残差、分支跳变、碰撞和关节限位。每控制周期最大关节指令变化 0.04 rad，十个子步线性插值。单指实际机械范围为 `[0,0.04]` m。该冗余姿态与几何参数只适用于本实验。

侧向扫描用 `mj_multiRay` 取得带标签的可见深度返回，按最近表面、已知箱体尺寸及带平面恢复中心。篮底中心是标定常量。这里的理想分割标签和固定尺寸先验使实验可以集中检验时序。未实现真实视觉识别、任意朝向的 6D 估计，亦未覆盖[官方 Pick Parcel](https://ruabench.github.io/docs/pick-parcel.html)的多件异形包裹和翻面读码。迁移到 Isaac Sim 时必须由公开传感器重建 ID 和三维位置，不能使用模拟器几何标签。

### 5.3 可审计的计分和遥测

在每个物理步后由宿主计算以下阶梯，几何范围使用旋转后包围盒半尺寸 $|R|h$。只有 35 分的抓起事实是历史条件，其余条件必须在终局仍成立。

| 分值 | 判据 |
|---:|---|
| 0 | 未证实抓起目标，空闭合或只碰撞均不给分 |
| 35 | 两指同时接触目标，目标最低点高出带面 15 mm 以上 |
| 60 | 目标完全位于篮内，水平半宽 85 mm，最高点不超过 98 mm 篮沿，最低点允许 2 mm 接触容差 |
| 75 | 与篮底接触且无机械臂或手指接触，线速低于 0.01 m/s、角速低于 0.1 rad/s，持续 20 个子步 |
| 90 | 同时满足干扰包裹未接触机器人、带面真实支撑且投影完整在带内 |
| 100 | 两件均稳定持续 60 个子步，即 0.30 s。目标相对篮底静止，干扰件相对匀速带的速度误差低于 0.005 m/s 且角速低于 0.1 rad/s |

`success` 要求终局 100 分且在预算内 `DONE`。SR 是成功数除以回合数。按[评测协议](https://ruabench.github.io/docs/evaluation-protocol.html)，在线墙钟预算 $T=B_{\rm sim}/\rho$，MVP 默认 $B_{\rm sim}=12$ s，官方 Pick Parcel 为 160 s。提前结束后将已达到的累计进度保持到截止时间。令实际阶梯分为 $s(t)$，第 $k$ 次创新高的时间和分数增量为 $t_k,\Delta s_k$。

$$
\mathrm{AT\text{-}Score}
=\frac{1}{T}\int_0^T\max_{0\le u\le t}s(u)\,dt
=\sum_k\Delta s_k(1-t_k/T).
$$

官方只统计在线 AT-Score。为便于本地调试，离线也以 12 s 墙钟预算计算，推理照计耗时但冻结世界。时间缩紧或延迟变化时，必须披露预算，禁止横比不同预算的绝对 AT-Score。

记录 `first_action_sim_time_s` 和 `grasp_attempt_sim_time_s`。在发出闭合指令后首次发生目标与机器人接触，或空夹时总开度首次不大于箱宽 38 mm，记录 $\mathbf e=\mathbf p_{TCP}-\mathbf p_{\rm parcel}$ 为 `intercept_error_vec_m`，`along_belt_error_m` 为 $\mathbf e\cdot\hat{\mathbf y}$，负值表示落后。未尝试则记为 `null`。逐步记录时间、帧龄、决策延迟、时钟滞后、阶段和事件。终局位置与速度、里程碑及误差均属于裁判日志，不回流给当回合策略。

### 5.4 验收门与复现

1. 使用同布局四档验证 2 s 物理位移、分数步余量、真实墙钟开销及离线冻结。
2. 静态检查拒绝文件、网络、反射、动态执行和非白名单导入。验证常驻实例、JSON 限长、单步超时、异常与正常退出后的进程回收。可信依赖启动上限 10 s，策略加载、重置及单步默认各 0.25 s。
3. v0 离线实际抓放至少 90 分，实时抓空为 0，且显著落后。诊断应为 `timing_lead_deficit`。大脑读取四档摘要和父代码后提出候选，候选源码只在沙箱内执行。
4. 逐档 Score 和已有成功不得退化，v1 四档必须正常 `DONE`。实时 Score 至少提高 25 分，AT-Score 至少提高 10 分，实时常驻与保留原等待的两项均须成功且沿带绝对误差小于 10 mm。任何一项未通过都拒绝发布。
5. `report.json` 存放参数、代码、遥测、归因、对照、回归判断和拒绝原因。`report.md` 汇总结果。进程以 0 表示通过，以 1 表示门控拒绝。使用 `--real-clock` 检验实测墙钟开销。若改用 `--backend openai` 或 `--backend codex`，沿用现有客户端和凭据配置，仅在回合间生成候选。
6. 回归测试见 [tests/test_brain_cerebellum_rsi.py](../tests/test_brain_cerebellum_rsi.py)。测试输出限于 `tmp_path`，全套回归、静态检查、受保护目录与数据库内容一致性同时验收。

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PATH="/home/rocos/miniconda3/envs/franka-gpt/bin:$PATH"
run_dir=$(mktemp -d)
python -m franka_rsi.main pick-parcel-rsi --backend mock --output-dir "$run_dir/virtual"
python -m franka_rsi.main pick-parcel-rsi --backend mock --real-clock --output-dir "$run_dir/monotonic"
PYTHONNOUSERSITE=1 /home/rocos/miniconda3/envs/franka-gpt/bin/pytest -q tests/
ruff check --select E9,F franka_rsi tests skill_library
git diff --check
```

## 6. Level 2 的 Self-Improver 契约

### 6.1 线协议与计费

[contracts.py](../franka_rsi/rsi/contracts.py) 只定义消息和接口。下表是逐字段索引，由 [test_rsi_architecture_contracts.py](../tests/test_rsi_architecture_contracts.py) 与源码比对。所有数据类为 `frozen=True, slots=True`，构造时校验。`to_dict()` 输出枚举值和数组，`from_dict()` 要求字段集合完全相等，嵌套对象同样检查。可空字段也须显式传 `null`。拒绝非有限数、布尔冒充数字、未登记的枚举和无限制参数字典。传输层沿用受限 JSON 及独立进程，不能把程序对象、文件句柄或模拟器实例交给候选。

| 消息 | 字段（顺序与源码一致） | 语义 |
|---|---|---|
| `BudgetLedger` | `episodes, code_edits, diagnostic_experiments, inference_ms` | 四维整数额度、余额或费用 |
| `InterventionSpec` | `kind, value` | 一个公开旋钮及一个设置 |
| `DiagnosticPlan` | `hypothesis, interventions` | 单假设，1–2 个不同实验 |
| `TelemetrySummary` | `trace_id, phase, signed_error_m, observed_speed_m_s, frame_age_s, decision_latency_s, lifted, released_stable, success, closure_delay_s, slip_before_release` | 脱敏训练摘要。误差、观测速率、开度响应延迟和释放前滑移缺失用空值，不能填零 |
| `DifferentialEvidence` | `baseline_id, plan, outcomes` | 基线引用、原计划与按实验顺序排列的独立摘要 |
| `CausalDiagnosis` | `root_cause, confidence, evidence_chain, target_scope` | 一个根因、[0,1] 置信度、1–16 条证据与一个最小修改域 |
| `PatchProposal` | `target_scope, kind, patch, assertions, budget_cap` | 单域提案、1–16 条验证要求和局部预算上限 |
| `MemoryArtifact` | `kind, key, value` | 可辨识参数为数值，其余为文本或样例引用 |
| `MemoryUpdate` | `artifacts` | 1–64 项，以类型和键去重 |
| `ImprovementRecord` | `failure, evidence, diagnosis, proposal, validation, regression_passed` | 原始失败、差分、诊断、补丁、独立验证与旧技能门结论 |
| `SelfImproverBundle` | `generation, parent_hash, experiment_designer, credit_assigner, patch_synthesizer, memory_consolidator` | 代号、父摘要与 A–D 的源码 SHA-256 |
| `MetaEvaluationRecord` | `bundle_hash, task_id, failure_domain, budget, spent, diagnosis_accuracy, initial_score, final_score, success_rate, forgetting_rate` | 一版改进器在一项任务、一个失败域上的计费及结果 |
| `MetaEvolutionProposal` | `parent, candidate, rationale, expected_gain_per_episode` | 相邻两代、可反驳的理由和每回合预期增益 |

| 封闭枚举 | 线值 |
|---|---|
| `EvolutionTier` | `t0, level1, level2, level3` |
| `InterventionKind` | `timing_mode, target_speed, target_direction, observation_delay, stationary, closure_lead, grip_force` |
| `TargetScope` | `body_model.gripper_latency, body_model.camera_latency, cerebellum.predictor, cerebellum.state_machine, cerebellum.contact_policy, residual.input_features` |
| `RootCause` | `gripper_latency, camera_latency, timing_lead_deficit, geometry_logic_error, blocking_decision_overhead, contact_slip, feature_gap` |
| `PatchKind` | `parameter_update, local_ast, state_machine_refactor, attach_residual` |
| `MemoryArtifactKind` | `physical_parameter, diagnostic_rule, regression_case, failure_pattern` |

| Protocol 入口 | 形参（省略 self） | 返回值 |
|---|---|---|
| `ExperimentDesigner.design` | `failure, policy_version, remaining, memory` | `DiagnosticPlan` 或空 |
| `CreditAssigner.assign` | `failure, evidence` | `CausalDiagnosis` 或空 |
| `PatchSynthesizer.synthesize` | `diagnosis, policy_source, parameters, memory, remaining` | `PatchProposal` 或空 |
| `MemoryConsolidator.consolidate` | `record` | `MemoryUpdate` 或空 |
| `SelfImprover.bundle` | 只读属性 | `SelfImproverBundle`，该接口继承上述四个阶段 |
| `MetaEvolver.propose` | `parent, history, patterns, budget` | `MetaEvolutionProposal` 或空 |

**计费规则。** T0 独占账本。每一维为 $[0,2^{53}-1]$ 的整数，按物理回合、提交修改次数、诊断实验数、推理墙钟毫秒计量。诊断既扣实验也扣回合，独立重放另扣回合。失败、超时、静态拒绝及回滚保留已发生费用。推理按宿主单调钟向上取毫秒，固定模型调用数、token、并发及总时限等附加约束由外层单独限额，不能由四维余额推得。某操作所需任一额度不足即拒绝该操作。

`BudgetLedger.debit` 返回新余额，拒绝负数、超支及少计诊断回合。`assert_within` 逐维比较上限，`assert_successor` 相对可信现值拒绝任何余额反增。恢复时宿主还须核对运行 ID、最新检查点和原始扣费日志。冻结数据类不能证明账本来源，候选自报的余额不具有效力。下例为接口用法，数字只说明单位。

```python
from franka_rsi.rsi.contracts import BudgetLedger, DiagnosticPlan, InterventionSpec

remaining = BudgetLedger(12, 3, 4, 5000)
plan = DiagnosticPlan("方向翻转时固定轴误差是否反号", (
    InterventionSpec("target_direction", -1),
))
plan.assert_affordable(remaining)
after = remaining.debit(episodes=1, diagnostic_experiments=1, inference_ms=120)
remaining.assert_successor(after)
```

### 6.2 模块 A · `ExperimentDesigner` 主动物理诊断实验设计器

`design` 读取失败 `TelemetrySummary`（含阶段）、当前策略版本、剩余 `BudgetLedger` 和检索到的 `MemoryArtifact` 元组。先写可反驳的预测，再选能区分候选根因的干预。宿主调用 `DiagnosticPlan.assert_affordable`，检查后端能力与场景安全包络。每个 `InterventionSpec` 都相对同一基线单独改变一个因素，两个实验不能串接成一次多因素试验。没有可执行的判别实验时返回 `None`。

| 公开干预 | `value` 的线单位与范围 | 控制条件 |
|---|---|---|
| `timing_mode` | §2 的四个 `TimingMode` 值，决定 $\rho$ | 只改推理期时间压力，不能把档位传给小脑 |
| `target_speed` | 速率 $(0,0.1]$ m/s | 保留方向，记录公开轨迹估计 |
| `target_direction` | 固定轴方向 −1 或 +1 | 保留速率和相位 |
| `observation_delay` | 附加延迟 [0,2] s | 保留原采集时间，区分相机滞后和计算等待 |
| `stationary` | `null` | 静止对照，保留任务几何 |
| `closure_lead` | 相对提前量 [−0.5,0.5] s | 正值提前，保持轨迹与夹持力不变 |
| `grip_force` | $(0,8]$ N | 保持闭合时刻与运输轨迹，仅限支持此公开控制的实验台 |

这些是 v2 的**请求范围**，不授予执行权限。当前 `PickParcelEnv` 只允许正带速，不能通过此契约执行静止或反向试验。`run` 的决策等待也不等于独立的传感器延迟。缺少控制能力时拒绝，不改写仿真真值、不绕过 T0、不打开作弊开关。新控制需另行构建受审核实验台，冻结其裁判和接口后再用。

拟议 $U_0$ 优先切换时序或静止对照。$U_1$ 可从跨任务归因历史学习按“候选解释的预测分歧 / 预计回合成本”排序，例如先变速再反向。两者先固定小脑取得可比较的差分证据，最后才提补丁，因而能把试改代码的盲搜转为可复验的物理假设检验。

### 6.3 模块 B · `CreditAssigner` 物理因果差分归因器

`assign` 读取原失败摘要和 `DifferentialEvidence`，核对基线 ID、版本、布局及控制变量。宿主只释放允许的训练摘要。速度取自可见位置，误差沿**固定基座轴**计算，反向时不能连坐标轴一起翻转。用简化模型 $e_y(v)\approx b-v\,\delta\tau$ 区分固定几何偏差 $b$ 与总滞后 $\delta\tau$。

$$
\hat b=\frac{e_y(v)+e_y(-v)}{2},\qquad
\widehat{\delta\tau}=-\frac{e_y(v)-e_y(-v)}{2v},\quad |v|>v_{\min}.
$$

$v_{\min}$、误差容差和允许的相位偏差由开发区噪声预注册。总滞后可含观测、推理、到达和闭合时延。速度相关性本身不能辨识单项。下表每行是候选判据，只有补充对照支持时才输出对应 `CausalDiagnosis`。

| 差分证据与排除项 | `root_cause` | 唯一 `target_scope` |
|---|---|---|
| 静止成功运动失败，去偏后速度翻倍误差约翻倍、反向反号。同等待下只换预测段可消除误差 | `timing_lead_deficit` | `cerebellum.predictor` |
| 预测到达和帧龄已校正，闭合提前扫描使零交点与公开的夹爪开度响应延迟一致，换速度仍成立 | `gripper_latency` | `body_model.gripper_latency` |
| 固定闭合时刻，独立注入观测延迟 $d$ 得到 $\Delta e_y\approx-vd$，校正采集时刻后额外偏差消失 | `camera_latency` | `body_model.camera_latency` |
| 静止也失败，反向后误差同号且阶段守卫提前跳转。先排除外参、IK 和硬件异常 | `geometry_logic_error` | `cerebellum.state_machine` |
| 帧龄匹配后长决策仍耗尽窗口，移除阻塞转移才恢复 | `blocking_decision_overhead` | `cerebellum.state_machine` |
| 已抓起，释放指令前滑落，保持路径仅改变许可夹持力可复现差异。排除主动释放和篮沿碰撞 | `contact_slip` | `cerebellum.contact_policy` |
| 解析项已校准，跨布局仍有系统残差，单特征消融能复现且恢复该特征可消除 | `feature_gap` | `residual.input_features` |

`evidence_chain` 按“轨迹引用、干预、观察差、被排除的假设、待复验预测”记录。置信度在独立诊断基准校准。缺帧、冲突或无法区分多个作用域时弃权。新一轮如需额外对照须重新计费。安全、外参和时钟故障交给可信宿主处置，不能选一个邻近域代修。

### 6.4 模块 C · `PatchSynthesizer` 定向补丁与推理预算路由

`synthesize` 读取诊断、当前小脑源文本、身体参数项、检索上下文与余额。高置信、单参数可辨识时优先解析更新。局部逻辑错误只给小范围推理额度。涉及跨阶段或残差的高成本修改需额外回放预算，证据不足或余额不足应停止。

| `PatchKind` 线值 | 允许的范围和载荷 |
|---|---|
| `parameter_update` | 仅两种身体时延，`patch` 是 [0,2] s 的新值。分别映射 `tau_grip`、`tau_cam` |
| `local_ast` | 预测器、状态机、接触策略三者中的一个子树。文本只作为待审差异 |
| `state_machine_refactor` | 仅状态机，列出原有守卫可达性、终止与超时断言 |
| `attach_residual` | 仅 `residual.input_features`。限定公开特征、输出上限、禁用回退和消融 |

`PatchProposal.assert_applicable` 对齐诊断的唯一目标域，校验 `budget_cap` 不超过余额。该上限是本次尝试的开销约束，不能为自己增发预算。运行器还须在父版副本上比对实际 AST 和参数差异，限定改动节点、依赖及候选数量。超域、整文件替换、删除既有守卫或改评测规则直接拒绝。`assertions` 是供宿主映射到白名单检查的声明，禁止当程序执行，也不能替换固定断言。沙箱验证、配对重放、四档和跨技能旧例全部通过后才追加新版本，否则保留父版和失败记录。**这些运行器步骤仍待实现**，消息本身不能证明补丁内容遵守声明。

### 6.5 模块 D · `MemoryConsolidator` 经验巩固和检索

**短期**仅保存回合内观测和阶段历史，以及由训练宿主截取的失败前后关键窗口（采集时间、命令、夹爪开度和误差）。回合实例重置时清除在线状态。离线复盘只按 `trace_id` 引用受权窗口。**长期**保存跨技能共享估计、经重放确认的规则与只增回归样例，检索按阶段、物理条件、适用范围、证据质量和来源版本排序，排除相互冲突或已过期条目。

`consolidate` 以 `ImprovementRecord` 为输入。`MemoryUpdate` 是待审增量，宿主按 `(kind, key)` 合并，以源轨迹、版本和独立复验记录保留来源。相同证据只计一次，同键冲突并列留档，复验前保留原值。`MemoryUpdate.assert_supported_by` 检查记录，验证失败或旧技能门拒绝时只允许提交失败模式，不得污染共享估计。

| 记忆类型 | 长期流向 |
|---|---|
| `physical_parameter` | `tau_grip`、`tau_cam` 为 [0,2] s，`slip_onset_m_s2` 为 [0,100] m/s² 的估计滑移起始加速度。按装置和标定版本分组复验 |
| `diagnostic_rule` | 提炼“相位、干预、可重现响应、最小域”的通用规则，写入可追溯检索库 |
| `regression_case` | 沉淀脱敏重放样例引用，旧门禁与已有样例只读，新增样例由 T0 审核 |
| `failure_pattern` | 向 Level 3 汇聚高成本、反复误诊、负迁移和无效补丁模式，去除具体答案与测试实例标识 |

## 7. Level 3 元进化与防退化

### 7.1 改进历史、候选和适应度

`MetaEvolver.propose` 接收父 `SelfImproverBundle`、跨任务的 `MetaEvaluationRecord` 元组、经审核的失败模式与预算。$\mathcal H_k$ 按改进器哈希、任务与失败域关联训练轨迹、源证据、每次诊断命中标记、补丁差异和门控拒绝原因。记录中 `diagnosis_accuracy` 为任务内根因及域同时正确的比例，`spent.episodes`、`spent.code_edits`、`spent.diagnostic_experiments`、`spent.inference_ms` 逐项结算。准确率的参考标签由独立诊断基准提供，未知标签单列。遗忘率为初始通过的固定旧例中本轮失效的比例。若无已通过旧例或无标签，则先补齐基准，不能以零代替。

**有限预算下的单位效率增益（Sample-Efficiency as Fitness）。** 对同一任务 $i$，$J$ 为冻结评分布局的实时 Score，$n_i$ 为全部适应回合，含诊断、验证、失败和回归，独立最终计分回合预先固定并另列。所有组统一计费。只比较 $n_i\ge1$ 且四维消耗 $\preceq B$ 的记录，零尝试、拒绝和超支另入原始审计表，不得靠删除困难任务提高排名。零尝试任务在汇总中按无改进计，超支候选淘汰。

$$
g_i(U,B)=\frac{J_i(\theta_{U,B})-J_i(\theta_0)}{n_i},\qquad
F_B(U)=\frac{1}{|\mathcal F|}\sum_{f\in\mathcal F}
\frac{1}{|I_f|}\sum_{i\in I_f}g_i(U,B).
$$

`gain_per_episode` 实现 $g_i$，$\mathcal F$ 为任务家族集，$I_f$ 为该家族的配对任务。分数允许负增益，SR、准确率与遗忘率采用 [0,1]。按家族等权以防单一易题主导。$F_B$ 用于开发区排序，最终仍需绝对增益 $R(B)$ 与成功率门，防止通过提前停止提高比值。

1. 按失败域分层，将高费用或误判聚类到 A–D，例如 A 选错对照、B 混淆两类时延、C 过早重构、D 召回过期参数。优先提出单模块修改，锁住其余三份哈希，登记假设与撤回实验。
2. 在预注册元搜索预算内产生 `MetaEvolutionProposal`，记录理由和 `expected_gain_per_episode`。预期值仅是预测。宿主校验程序摘要、语法、入参和出参，在历史诊断集和独立开发验证域上等起点评估所有候选，再按合格候选的 $F_B$ 排序。
3. 没有候选过门时保留父版。更新后封存谱系，单列元搜索、推理和实验总成本。Day 5 或 Panda 最终盲测成绩不反馈给候选选择器。

### 7.2 四道防线

| 防线 | 强制规则与拒绝条件 | 本次落地范围 |
|---|---|---|
| ① 禁止答案进入程序 | 禁止按任务 ID、具体物体坐标、已知带速分支或背答案。受信清单提供禁用字面量，另审特征来源、常量用途、跨域反事实和留出表现。发现泄露或跨域失败即一票否决 | AST 拒绝危险语法、特权名、已知禁用常量及部分常量拼接。静态筛查无法证明任意程序没有隐蔽编码 |
| ② 冻结 T0 | 外部只读保存 SHA-256 清单。最小路径白名单、受限子进程、只读挂载和独立宿主写入。前后不一致立即隔离，拒绝入库 | 路径预检及前后校验可调用。运行时挂载和提案落盘由后续宿主负责 |
| ③ 元回归 | 历史诊断准确率逐域不降。开发留出验证域要求配对宏平均回合数和代码修改次数均更少、SR 更高、遗忘更低，$F_B$ 更高，且离线与安全不退化。任一条件不满足不升级 | 已有记录与单任务效率计算。元门执行器待建，旧门不替代该门 |
| ④ 不可覆盖谱系 | $U_0\to U_1\to U_2$ 按内容寻址追加，保留父指针、源码、实验、种子、预算、T0 清单和记忆快照。一键回滚只切换受信活动指针并恢复配套快照，不删历史、不返还费用 | `bundle_hash` 对规范 JSON 取 SHA-256，创始代为 0 且无父，子代严格加 1、匹配父哈希且至少变一份源码。持久化、指针切换和回滚命令待建 |

## 8. T0 与可写边界矩阵

[boundary.py](../franka_rsi/rsi/boundary.py) 中的 `T0_IMMUTABLE_PATHS`、`LEVEL1_MUTABLE_PREFIXES`、`LEVEL2_MUTABLE_PREFIXES` 是唯一路径清单。传给 `assert_write_allowed(tier, rel_path, blind_test_frozen=False)` 的 `tier` 是**写入目标层**，由可信宿主从操作类型确定。提案者不能自己授予权限。未列入允许前缀的文件一律禁止进化写入。

### 8.1 T0 绝对不可变冻结内核

| 仓库相对路径 | 冻结符号与职责 |
|---|---|
| `third_party/`、`config/` | 上游驱动、仿真资产、IK 绑定与 Panda 模型配置，全树只读 |
| `franka_rsi/core/frames.py`、`franka_rsi/core/types.py`、`franka_rsi/core/robot_env.py` | `T_hand_tcp`、关节范围、`RobotState`、`RobotEnv.stop`、`RobotAPI`，固定坐标和执行通道 |
| `franka_rsi/adapters/pin_ik_solver.py`、`franka_rsi/adapters/ultra_lavira_env.py` | `PinIKSolver`、`validate_real_cell_config`、`UltraLaViRAEnvAdapter._send_safe_q`、`stop`、`estop_latched`、`clear_estop`。策略没有解锁权 |
| `franka_rsi/sim/mujoco_env.py`、`franka_rsi/sim/pick_parcel_env.py`、`franka_rsi/sim/evaluator.py` | `MuJoCoEnv.check_collision`、`stop` 和急停锁存，`PickParcelEnv._reject`、`execute_chunk`、`_grade`、`EpisodeResult` 与 `evaluate_skill_code`，物理状态和裁判专属 |
| `franka_rsi/sim/peg_in_hole_env.py`、`franka_rsi/rsi/peg_in_hole_tools.py` | 插销入孔的仿真环境、教师特权信息边界、训练工具与无教师独立评测 |
| `franka_rsi/cerebellum/protocol.py`、`franka_rsi/cerebellum/clock.py` | `Cerebellum`、动作约束、守卫、`TimingMode` 与 `SimulationClock` |
| `franka_rsi/cerebellum/sandbox.py`、`franka_rsi/agent/sandbox.py` | `validate_policy_code`、`CerebellumSandbox`、`validate_skill_code`、`_restrict_worker`、`_send_json`、`_recv_json`，隔离、限时与消息校验 |
| `franka_rsi/cerebellum/cross_timing_rsi.py`、`franka_rsi/main.py` | 冻结整个 v1 基线，包括 `CrossTimingDiagnoser`、`_mock_proposer`、`_gate`、`CerebellumEvolutionEngine.run` 与 CLI。新实验在副本分支上生成策略 |
| `franka_rsi/agent/evolution_loop.py`、`franka_rsi/agent/llm_client.py` | 既有 `SelfEvolutionEngine` 和 `create_llm_backend`，固定工具入口和权限 |
| `franka_rsi/evolution/regression_gate.py`、`franka_rsi/evolution/discrepancy_gate.py`、`franka_rsi/evolution/episode_manager.py` | `evaluate_regression_gate`、`diagnose_and_calibrate_episode`、`deploy_with_dual_gate`。旧技能回归、差异校验和部署门不可修改 |
| `franka_rsi/evolution/version_manager.py`、`skill_library/primitives/`、`skill_library/skill_registry.db` | `SkillRegistry` 和原始技能/数据库受保护。v2 候选不能注册、覆盖或迁移原库 |
| `franka_rsi/rsi/contracts.py`、`franka_rsi/rsi/boundary.py` | 基础消息合约、`BudgetLedger.debit` 与余额校验、`BoundaryEnforcer` 盲测锁、程序筛查、写路径和完整性校验本身 |
| `franka_rsi/rsi/toolbox.py` | 技能、教师和学习工具合约，学习决策、可实现性检查、评测与按父技能计算的单位预算收益 |
| `franka_rsi/rsi/hidden_fault_suite.py`、`franka_rsi/rsi/dynamic_tools.py`、`franka_rsi/rsi/contact_tools.py` | 实验 3 与实验 4 的隐藏场景划分、物理探针、训练及独立评测 |
| `franka_rsi/rsi/tool_executor.py`、`franka_rsi/rsi/improver_sandbox.py`、`franka_rsi/rsi/meta_rsi.py` | 宿主计费、匿名状态、改进器隔离、元回归门控和冻结盲测 |
| `franka_rsi/rsi/body_memory.py`、`franka_rsi/rsi/compositional_assembly.py` | 身体记忆读写、跨任务辨识、组合物理评测与位姿交接 |
| `franka_rsi/rsi/vision_tasks.py`、`franka_rsi/rsi/vision_rsi_loop.py`、`franka_rsi/rsi/vision_report.py` | V4 任务划分、预算、力安全晋升门、冻结对照和四图统计 |
| `franka_rsi/rsi/task_registry.py`、`franka_rsi/rsi/ruabench_bridge.py`、`franka_rsi/rsi/ruabench_snapshot.json` | L5 冻结任务、物理执行器、Panda 目录及离线快照 |
| `franka_rsi/rsi/l5_policies.json`、`franka_rsi/rsi/scene_generator.py`、`franka_rsi/rsi/solvability.py` | 已晋升策略快照、场景隔离和双重物理准入 |
| `franka_rsi/rsi/capability_kb.py`、`franka_rsi/rsi/curriculum.py` | 能力测量、失败归档、盲测与课程调度 |
| `franka_rsi/rsi/l5_evolution.py`、`franka_rsi/rsi/l5_evaluation.py` | 内部训练与保留验证隔离、候选晋升、单次冻结盲测与物理计费 |
| `franka_rsi/rsi/l5_tools.py`、`franka_rsi/rsi/l5_contact.py` | 公开传感器校准、接触控制与工具调用审计 |
| `franka_rsi/rsi/l5_report.py` | 整任务配对重采样、置信区间和审计报告 |
| `franka_rsi/rsi/exp1_discovery.py`、`franka_rsi/rsi/exp1_policy.py`、`franka_rsi/rsi/exp1_codex.py`、`franka_rsi/rsi/exp1_report.py` | 实验 1 的主机计费、分组反馈边界、隔离提案、冻结调度和统计口径 |
| `franka_rsi/__init__.py`、`franka_rsi/core/__init__.py`、`franka_rsi/adapters/__init__.py`、`franka_rsi/sim/__init__.py`、`franka_rsi/cerebellum/__init__.py`、`franka_rsi/agent/__init__.py`、`franka_rsi/evolution/__init__.py`、`franka_rsi/rsi/__init__.py` | 冻结上述包的导入入口 |

### 8.2 提案、写权限与盲测冻结锁（Blind-Test Freeze Lock）

| 目标 | 提案者 | 唯一允许的目标与内容 |
|---|---|---|
| T0 | 无 | 上表所有文件对 Level 1/2/3 均拒绝。新增计费、盲测调度及元回归执行器须在启用前经独立审查加入 T0 清单 |
| Level 1 | $U_\phi$ | `franka_rsi/rsi/candidates/` 仅小脑候选程序，`franka_rsi/rsi/models/` 仅可辨识身体与世界估计及经审记忆，`franka_rsi/rsi/residuals/` 仅残差代码、特征与权重，`skill_library/branches/` 仅技能分支与回放样例 |
| Level 2 | $M$ | `franka_rsi/rsi/improvers/` 仅 `ExperimentDesigner` / `CreditAssigner` / `PatchSynthesizer` / `MemoryConsolidator` 版本源码，`franka_rsi/rsi/lineage/` 仅追加谱系提案。接收决定由 T0 保管 |
| 盲测冻结 | 无 | RUABench 10 个未见组合、原子正式评分和 Day 5 留出评分均锁死，Level 1/2/3 写权限全为零，禁止跨回合记忆、缓存、模型或谱系写回 |

没有 Level 3 自写区。Level 1 与 Level 2 不得交叉写入。宿主绑定 `BoundaryEnforcer(repo_root, blind_test_frozen=True)` 后，逐次传 `False` 也无法解冻。普通写入要求仓库内相对文件路径，禁止绝对路径、歧义分隔符、`..`、符号链接与多硬链接目标。违规抛 `PermissionError`。这是写前检查，检查到落盘之间必须由可信宿主保持路径稳定，配合隔离目录、只读挂载与排他创建。前缀许可本身不检查内容或保证版本只增。

**源码检查。** `validate_self_improver_source(module_name, source_code, forbidden_literals=...)` 接收 A–D 类名或对应蛇形模块名。复用小脑沙箱的 AST 子集、禁用名和数学函数表，只允许公开 `math` 导入。阻断动态执行、反射、文件和网络入口、`_mujoco`、`mj_data`、`ground_truth`、`blind_test`、部分 1G 留出编号写法及显式清单中的字符串或数字。清单由 T0 持有，不注入 $U$ 的提示或诊断日志。检查失败抛 `ValueError`，不执行源码。运行时仍须以无特权输入、独立子进程和跨域门防泄露。

**完整性。** `compute_t0_manifest_hashes(repo_root)` 对已安装的清单文件按仓库相对路径计算 SHA-256，递归覆盖清单目录中的全部文件。首次封存前独立确认必需依赖、数据版本和文件齐备，清单由可信端在仓库外只读保存。运行前后 `verify_t0_integrity(repo_root, expected_hashes)` 要求文件集合及摘要完全相同，否则抛 `ValueError`。`BoundaryEnforcer.guarded_run` 在进入和退出（含异常）均验证同一份基准，不能在运行后重新生成基准。日志仅由独立评分端写入隔离存储。

### 8.3 目录与依赖演进

```text
franka_rsi/
├── core/  adapters/  sim/            已有坐标、安全、感知、物理与裁判
├── cerebellum/                       已有协议、时钟、沙箱与 v1 闭环
├── agent/  evolution/                既有模型入口、回归、部署、版本管理
└── rsi/
    ├── __init__.py                   本次，导入不触发实验
    ├── contracts.py                  本次，线协议、预算与六个 Protocol
    ├── toolbox.py                    学习工具合约与改进历史
    ├── peg_in_hole_tools.py          插销入孔的训练和评测工具
    ├── boundary.py                   本次，写入、盲测、AST 和完整性守卫
    ├── runner.py  gates.py           规划 T0，受信计费、实验调度与元回归
    ├── blind_eval.py  meta.py        规划 T0，封存评分、固定 M 的调用与候选隔离
    ├── candidates/ models/ residuals/ 规划 Level 1 版本制品
    ├── improvers/<hash>/             规划 Level 2 四份独立源码
    │   ├── experiment_designer.py
    │   ├── credit_assigner.py
    │   ├── patch_synthesizer.py
    │   └── memory_consolidator.py
    └── lineage/                      规划 Level 2，按父哈希追加
skill_library/branches/               规划 Level 1，与原注册库隔离
```

依赖方向为调用者 → 被调用者。现有 CLI 不反向依赖新运行器。

```text
toolbox → contracts → cerebellum.protocol → core.frames
boundary → contracts + cerebellum.sandbox → agent.sandbox
未来 runner → boundary + contracts + gates → 已冻结的评测、回归与安全入口
未来 runner ⇄ 受限消息 ⇄ A–D / 小脑候选（宿主不导入候选源码）
未来 meta → 经审脱敏历史 → Level 2 候选 → gates
未来 blind_eval → 冻结制品 + 独立裁判 → 密封结果
```

## 9. Day 1–Day 5 物理验证路线

Day 是顺序验收阶段。仅 Day 2 有 §3.3 的简化单代记录，其他阶段及完整对照均为待实施方案。先在隔离仿真台执行，真机另过 §4.3。每阶段保存运行清单、代码与数据哈希、逐回合计费、单调时钟日志、全部失败和门控结论。禁止将开发对照混入正式盲测。

| 阶段 | 操作与对照 | 验收及产物 |
|---|---|---|
| Day 1 静态抓取 | 在独立静止工作台预注册布局与种子，校核非单位基座和手掌偏移，执行接近、闭合、抬升、稳定释放。保留失败窗口及初始技能快照 | 各标定往返满足既有公差，指定基准用例均物理抓起、正确释放、无安全越界。冻结静态回放集与 $\theta_0$。不能将 v1 的静态估计器当作静止目标试验 |
| Day 2 传送带 | 按 §5.4 运行四档和两项交叉对照，复核预测与等待。再在开发布局用固定 $U_0$ 记录诊断、补丁和花费 | v1 按 `_gate` 验收，v2 另须旧例全过、计费可重建，保留失败与拒绝样例。形成初代改进轨迹 |
| Day 3 识别时延与产生 $U_1$ | 在支持反向的已审实验台上保持相位，按计划分别施加 $2v$、$-v$，估计总滞后。第二轮单独对照闭合提前量和观测延迟，核对夹爪开度响应与未参与拟合的速度 | 只有延迟估计在预注册误差内且换速度改善，才接纳 `tau_grip`。用多任务历史把“按假设选择实验并排除混因”写成通用 A/B 候选，按 §7 过门才命名 $U_1$ |
| Day 4 组合泛化 | 移动杯子任务连续完成跟踪、接近、受控抓取和稳定放置。比较从零估计、共享身体模型、再加经验检索，保持预算相同。另做冻结零更新迁移 | 分开报告首次 SR、适应增益、误差、滑落与旧例遗忘。迁移收益超过预注册阈值且旧例无退化才接受。失败不得回看 Day 5 |
| Day 5 新物理域 | 隔离未见低摩擦滑移等域，执行下述两臂协议。摩擦真值、物体参数与评分种子由独立评测端保管 | 输出全部配对结果、$F_B$、$R(B)$、置信区间、诊断与遗忘表。未满足全部条件时报告不支持或证据不足，不宣称递归增益 |

### 9.1 Day 5 严格对照

1. **先登记，再解封适应区。** 独立保管方按任务家族分开发集 A、元回归验证集 V 和新域 C。C 再拆成互斥的适应布局 $C_a$ 与封存评分布局 $C_s$。C、V 和 Panda 正式盲测彼此隔离。封存样本量、种子、模型、温度、停止条件、预算向量 $B$、主效应阈值、统计方法及失步规则。盲测阶段禁止生成新提案。
2. **等起点。** 每个配对任务从相同 $\theta_0$、技能分支、身体/世界参数、空短期缓存及同一只读长期快照复制两个独立工作区。两臂仅切换已封存的 $U_0$ 或 $U_1$。复核源哈希、T0 基准、目标分布、传感器、可用工具和算力。采用相同随机种子并随机化先后次序。不同任务不带入上个任务的适应结果。
3. **先适应，再冻结。** 在 $C_a$ 的独立训练进程中允许每臂在同一 $B$ 内提出临时 Level 1 副本，禁改 $U$、$M$ 和共享库。诊断、失败、回放及推理均计费，保留每个预算截点的最终合规策略，未改进就用父版。只按预注册规则选终点。适应区不含任何 $C_s$ 数据，不能边评分边学习。
4. **留出评测写权限归零。** 关闭适应进程，封存两臂终点和共同起点。评分进程用 `blind_test_frozen=True` 分别在同一 $C_s$ 上对起点和终点一次性配对计分。每回合新实例，允许回合内状态，禁止 L1/L2/L3 落盘、反馈、读取裁判、回写样例和择优重试。原始评分与安全事件由独立宿主统一封存。只在整批完成后揭盲。
5. **判定。** 主指标 $R(B)$ 按任务家族聚类配对 bootstrap，报告 95% 区间和预注册阈值，另报预算曲线、首次达到目标所需回合与修改次数、SR、AT-Score、离线能力、安全、遗忘与元搜索摊销。未达到目标按预算耗尽记录并单列删失数。撤回新增诊断规则的消融也须事先封存。仅当 §3.4 和 §7 同时通过且撤回削弱收益时才支持该代递归改进。单一滑移案例不足以证明跨家族效果。下一代换全新域，不再用已揭盲 C 做确认性检验。
