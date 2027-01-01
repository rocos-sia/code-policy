# Franka-GPT (`code-policy`)

> **Environment-Grounded Recursive Self-Improvement for Robotic Manipulation**  
> 面向单臂 Franka Panda 的**实景驱动具身递归自进化操作框架** —— 融合 **Real2Sim（MuJoCo + RealSense D435）**、**C++17 亚毫秒逆解（`pin_ik`）**、**不可变安全内核（`ultra-lavira-code`）**、**受限 Code Policy 沙盒**、**双后端 GPT 大脑（OpenAI 兼容 API + 本地 `codex exec` CLI）** 与 **失败重放防退化技能库**。

> **最新研究进展（Official RUABench Isaac Sim 5.1.0, Real-Time 1×, 冻结开发者零干预）**：  
> 系统已连续跑通 **V14**（单任务自主习得 `K0→K1`）、**V14.1**（多任务无人值守继承与回滚 `K1→K4`，144 回合）与 **V15**（`U0` vs `U1` 293 回合配对 Meta-RSI 实验，`U0` 自主扩展至 **`K7` 共 12 项原子技能**且在 4 个未见任务上达到 `58.33%` 密封成功率与 `0` 旧技能退化，同时对开环 `U1` 的负增益完成了精确因果取证）。详见完整演进总账与 `K7` 技能台账：[docs/RSI_PROGRESS_AND_K7_LEDGER.md](docs/RSI_PROGRESS_AND_K7_LEDGER.md) · [V14 报告](docs/RSI_V14_AUTONOMOUS_ACQUISITION_REPORT.md) · [V14.1 报告](docs/RSI_V14_1_CONTINUOUS_ITERATION_REPORT.md) · [V15 报告](docs/RSI_V15_META_RSI_REPORT.md)。

---

## 目录

- [1. 项目背景与核心闭环](#1-项目背景与核心闭环)
- [2. 六层系统架构](#2-六层系统架构)
- [3. 核心特性与已实现模块（P0–P4 + Web Studio）](#3-核心特性与已实现模块p0p4--web-studio)
- [4. 工程目录结构](#4-工程目录结构)
- [5. 环境安装与快速部署](#5-环境安装与快速部署)
- [6. Visual Web Studio 可视化控制台指南](#6-visual-web-studio-可视化控制台指南)
- [7. RealSense D435 实景接入与手眼外参配置](#7-realsense-d435-实景接入与手眼外参配置)
- [8. CLI 命令行全流程手册](#8-cli-命令行全流程手册)
- [9. 统一坐标系、安全边界与技能编写规范](#9-统一坐标系安全边界与技能编写规范)
- [10. 自动化验收测试与实测指标](#10-自动化验收测试与实测指标)
- [11. 常见问题排查（FAQ）](#11-常见问题排查faq)
- [12. 上游只读依赖与致谢](#12-上游只读依赖与致谢)

---

## 1. 项目背景与核心闭环

传统机器人操作依赖人工编写或离线训练的固定策略，面对新物体、窄间隙障碍或未知摩擦/质量分布时容易失败且无法自我修复。**Franka-GPT** 旨在打通“感知实景 → 构建仿真 → 生成代码 → 仿真试错 → 真机执行 → 失败重放 → 自主进化 → 技能入库”的完整工程闭环：

```mermaid
flowchart TD
    A["自然语言任务 / 真实世界 Real"] --> B["RGB-D 感知 (RealSense D435 / .npz)"]
    B --> C["规范场景图 scene_graph.json (panda_link0)"]
    C --> D["Geometry-first Real2Sim (自动生成 MuJoCo XML)"]
    D --> E{"技能库检索 (SQLite + Manifest)"}
    E -->|已有匹配技能| F["AST 沙盒 + MuJoCo 扰动验证"]
    E -->|存在能力缺口| G["GPT 双后端多分支 Code Policy 生成"]
    G --> F
    F -->|失败诊断反馈| G
    F -->|通过安全与得分门控| H["双门控部署 (Shadow / Franka FCI)"]
    H -->|执行成功| I["防退化回归门控 -> 技能入库 / 分支演化"]
    H -->|真机失败| J["保存完整 Episode 轨迹"]
    J --> K["MuJoCo 时间戳指令流确定性重放"]
    K --> L{"差异归因 Discrepancy Gate"}
    L -->|仿真成功 / 真机失败: Model Error| M["物理参数扫描校准 (摩擦 / 质量)"]
    M --> G
    L -->|仿真亦失败: Policy Error| G
    I --> E
```

### 核心设计哲学

- **策略进程与宿主控制接口**：GPT 仅通过受限 `RobotAPI` 编写/修改高层操作技能（`Code Policy`），严禁触碰硬件驱动、急停、关节硬限位与安全屏障。
- **Sim / Real 同一套技能接口**：同一个 `execute(robot, scene, target_id, params) -> SkillOutcome` 技能函数不改一行代码即可在 `MuJoCoEnv` 与 `UltraLaViRAEnvAdapter`（Shadow / Franka FCI）中无缝运行。
- **先几何、后辨识，绝不编造物理属性**：视觉感知阶段对未知的 `mass` / `friction` 严格留空 `null`；只有真机出现滑脱/碰撞差异时，才由 P4 失败重放驱动 MuJoCo 参数校准。
- **只读复用，绝不重写底层**：`third_party/ultra-lavira-code`、`third_party/pin_ik`、`third_party/mujoco_menagerie` 全部保持只读原版，通过薄适配器层集成。

---

## 2. 六层系统架构

| 层次 | 模块 | 核心职责 | 实现路径 |
| :--- | :--- | :--- | :--- |
| **Layer 5 · GPT 自进化大脑** | 任务推理 / 代码生成 / 失败归因 / 多分支进化 | OpenAI API + 本地 `codex exec` 双后端，SkyDiscover 风格多分支评估与迭代修复 | `franka_rsi/agent/` |
| **Layer 4 · 技能库** | 原语技能 / 复合技能 / SQLite 谱系 / 回归门控 | 技能检索、版本谱系管理、防退化门控（`accept_update` / `branch_new_skill` / `reject`） | `skill_library/`、`franka_rsi/evolution/` |
| **Layer 3 · 仿真验证** | MuJoCo Real2Sim / 扰动评估 / 确定性重放 | 自动组装 MJCF、重力补偿、4 视角渲染、多指标打分与时间序列指令流重放 | `franka_rsi/real2sim/`、`franka_rsi/sim/` |
| **Layer 2 · 环境理解** | RealSense D435 / 点云感知 / 场景图 | USB 直连 RGB-D 对齐采集、手眼坐标变换、生成 `scene_graph.json` | `franka_rsi/adapters/realsense_camera.py`、`perception_adapter.py` |
| **Layer 1 · 机器人执行** | `pin_ik` 亚毫秒逆解 / 统一 `RobotEnv` | C++17 Pinocchio+NLopt `pybind11` 绑定、碰撞过滤、MuJoCo & Franka 统一执行接口 | `franka_rsi/adapters/pin_ik_solver.py`、`ultra_lavira_env.py` |
| **Layer 0 · 不可变安全内核** | 关节限位 / 桌面屏障 / 碰撞拦截 / E-STOP | 完整复用 `ultra-lavira-code` 的 `SafetyLayer`、CBF 桌面保护、硬件限位与急停 | `third_party/ultra-lavira-code/`（只读） |

---

## 3. 核心特性与已实现模块（P0–P4 + Web Studio）

### P0 · 底座复用、规范坐标系与亚毫秒 `pin_ik`
- 统一以 **`panda_link0`** 为全局基座坐标系，**`panda_hand_tcp`**（`+z` 接近方向、`+y` 夹爪张开轴，位于 `panda_hand` 前方 `0.1034 m`）为末端规范坐标系。
- 通过 [bindings.cpp](third_party/pin_ik_py/bindings.cpp) 将 C++17 `pin_ik`（Pinocchio 3.4 + NLopt）封装为 `pin_ik_py` 原生扩展，并在 [pin_ik_solver.py](franka_rsi/adapters/pin_ik_solver.py) 叠加分支跳变过滤、`SafetyLayer` 桌面间隙与 MuJoCo 接触过滤。

### P1 · Geometry-first 自动 Real2Sim
- [perception_adapter.py](franka_rsi/adapters/perception_adapter.py)：复用 `ultra_lavira.detector.perceive_scene` 进行桌面 RGB-D 点云分割，转换到 `panda_link0` 输出 `scene_graph.json`，未知物理属性保持 `null`。
- [object_builder.py](franka_rsi/real2sim/object_builder.py) & [scene_builder.py](franka_rsi/real2sim/scene_builder.py)：
  - 自动构建实心体（Box / Cylinder / 2.5D 挤出）与 **12 段参数化薄壁空心杯（Hollow Cylinder）**，精确保留杯沿供夹爪抓取；
  - 支持双层几何（避障外包络 + 精细接触模型）与可显式指定接触优先级 `priority="1"` 的摩擦参数；
  - 自动装配 MuJoCo Menagerie Franka Panda 模型与 4 路仿真摄像头（`cam_head_sim`、`cam_side_sim`、`cam_top_sim`、随动腕部 `cam_wrist_sim`）。

### P2 · 双后端 GPT Code Policy、AST 沙盒与多分支进化
- [llm_client.py](franka_rsi/agent/llm_client.py)：
  - **OpenAI 兼容 API（`openai`）**：自动加载项目根目录 `.env`，兼容 `gpt-6.3-astra` / `gpt-5*` / `o*` 系列的 `max_completion_tokens` 参数，同时支持官方与第三方 OpenAI 兼容网关。
  - **本地 `codex exec` CLI（`codex`）**：非交互式子进程调用本机已登录的 Codex CLI，支持指定模型、思考强度（`-c model_reasoning_effort=low|medium|high|xhigh`）与快速模式（`-c service_tier="fast"`）。
  - **Mock 离线演练（`mock`）**：零 API 消耗，内置靠墙障碍/低摩擦滑脱进化演示。
- [sandbox.py](franka_rsi/agent/sandbox.py)：策略在独立的 `spawn` 进程内执行。部署和 Web 的宿主仅解析最多 64 KiB 的 UTF-8 JSON 字节帧，逐项验证操作、参数、数组形状、有限值和范围。仿真评估结果同样使用 JSON。宿主看门狗在同步动作期间仍检查取消和超时。
  - Linux 工作进程在加载依赖和初始化仿真后清空环境变量，设置 CPU、地址空间和文件大小限制，再应用 seccomp 系统调用白名单。过滤器安装失败时拒绝执行。策略执行期间限制打开文件、创建网络连接和启动进程，已有文件描述符仍可读写。
  - AST 和受限内置函数仅是第一层检查。子进程与宿主共享操作系统和用户身份，未创建独立的容器或虚拟机。该实现没有对 Python 原生扩展、继承的资源或恶意策略提供完整隔离保证。
- [evolution_loop.py](franka_rsi/agent/evolution_loop.py)：`技能库检索 → 基准评估 → 失败诊断 → 多分支候选生成 → MuJoCo 扰动评分 → 历史回归 → 注册或待审核`。

### P3 · 双门控真机部署与标准化遥测
- [episode_manager.py](franka_rsi/evolution/episode_manager.py)：执行 `AST 安全校验 → MuJoCo 仿真扰动门控 → Shadow / Franka Real SafetyLayer 门控`，真机先校验显式 TCP、桌高、相机标定、控制参数与初始反馈。仅实时线程调用关节驱动，夹爪单独同步确认。停机撤销本次硬件会话，等待在途调用退出并记录中断、超时和停止失败。驱动调用若永久阻塞，停机等待也可能持续阻塞。Shadow 预演要求零安全拒绝、无急停和驱动故障。宿主检查目标处的接近、闭爪和抬升，或低位定向推动与撤离，或持物搬运、到位开爪与回撤。进入真机构造前还会核对 MuJoCo 标称试验的夹爪命令序列。异常时先锁停，再尝试保存部分 Episode，最后释放资源。常规记录包括（`scene_graph.json`、`cmd_stream.csv`、`joint_states.csv`、`tcp_pose.csv`、`gripper_state.csv`、`external_torque.csv`、`result.json`）。

### P4 · 失败重放、物理差异归因与防退化 RSI
- [replay.py](franka_rsi/sim/replay.py)：拒绝重复、倒序、非有限时间戳。真实记录使用累计时钟对齐物理步长，最后稳定阶段单独计时。Shadow 使用合成动作时长，禁止用于物理校准。速度模式保留发送的速度列，MuJoCo 按关节参考位置重放，不能据此推断控制器动力学或接触力完全一致。
- [discrepancy_gate.py](franka_rsi/evolution/discrepancy_gate.py)：物理归因前核对闭爪指令、夹爪事件和实测开度变化。证据缺失或矛盾的 Episode 禁止进化。仿真成功、真机滑脱时扫描摩擦系数、质量和夹持力，首个复现失败的参数组合仅作为候选假设，尚未验证重复稳定性。
- [regression_gate.py](franka_rsi/evolution/regression_gate.py)：CLI、Web 和直接调用引擎共用历史门控。抓取和推动默认使用独立的开放桌面方块基线，历史集为空时只登记为 `pending_review`。历史回归失败时用 `specialized_for` 限定新分支适用的场景，保留通用技能。版本分配、目录发布与索引写入通过 SQLite 写事务串行化，拒绝重写同名同版本及跨任务覆盖。抓取、推动和放置检索均检查任务类型与专用场景。

### Visual Web Studio · 实时多视角与实景交互控制台
- 零前端构建依赖（纯标准库 `ThreadingHTTPServer` + SSE + 单路拼接 MJPEG 流），打开浏览器即用。
- 支持 **RealSense D435 实景 RGB + 深度伪彩 与 MuJoCo 仿真四分屏同屏对照**、**仿真四视角同屏**、点击任意象限放大、**一键采集实景 → Real2Sim 重建 MuJoCo**、流式思考与代码卡片、技能库代码查看与 E-STOP 急停。

---

## 4. 工程目录结构

```text
code-policy/
├── config/
│   ├── franka_panda.urdf                 # 标准 Franka Panda + Hand URDF（供 pin_ik 与 FK 对齐）
│   └── T_base_cam.txt                    # （可选）用户标定好的 4x4 手眼外参矩阵（优先加载）
├── franka_rsi/
│   ├── core/
│   │   ├── types.py                      # SceneGraph / ObjectNode / RobotState / SkillOutcome
│   │   ├── frames.py                     # panda_link0 <-> ultra-lavira 世界系 & TCP 变换
│   │   └── robot_env.py                  # RobotEnv 抽象基类 & 受限 RobotAPI（暴露给 Code Policy）
│   ├── adapters/
│   │   ├── pin_ik_solver.py              # C++17 pin_ik + SafetyLayer/碰撞过滤适配层
│   │   ├── ultra_lavira_env.py           # ultra-lavira Shadow / Franka FCI 适配器
│   │   ├── perception_adapter.py         # RGB-D -> SceneGraph 感知适配器
│   │   └── realsense_camera.py           # USB 直连 RealSense D435/D435i 管理器与深度伪彩
│   ├── real2sim/
│   │   ├── object_builder.py             # 实心体 / 12 段薄壁空心杯 / 碰撞几何生成器
│   │   └── scene_builder.py              # 自动组装 MuJoCo world.xml 与 4 路仿真相机
│   ├── sim/
│   │   ├── mujoco_env.py                 # MuJoCoEnv（FCI 等效重力补偿、安全拦截、4 视角渲染）
│   │   ├── evaluator.py                  # 综合评价指标 J 与位置/朝向扰动评估
│   │   └── replay.py                     # 时间戳指令流确定性重放引擎
│   ├── agent/
│   │   ├── llm_client.py                 # OpenAI API / Codex CLI / Mock 三后端统一封装
│   │   ├── sandbox.py                    # AST 白名单校验 + 子进程安全沙盒
│   │   └── evolution_loop.py             # 检索 -> 多分支生成 -> 沙盒验证 -> 自动入库闭环
│   ├── evolution/
│   │   ├── version_manager.py            # SQLite 技能谱系库（SkillRegistry）
│   │   ├── episode_manager.py            # P3 双门控部署与标准化 Episode 遥测归档
│   │   ├── discrepancy_gate.py           # P4 失败归因（policy_error vs model_error）与参数校准
│   │   └── regression_gate.py            # 防退化回归门控（accept_update / branch / reject）
│   ├── web/
│   │   ├── controller.py                 # Web Studio 状态机、四分屏拼接、D435 采帧与 SSE 总线
│   │   ├── server.py                     # HTTP + SSE + MJPEG 服务端
│   │   └── static/index.html             # 可视化交互前端页面
│   └── main.py                           # 统一 CLI 入口（real2sim / evolve / deploy / replay-evolve / web）
├── skill_library/
│   └── primitives/                       # 初始种子技能原语（grasp_top / grasp_rim / push / place）
├── scripts/
│   ├── setup_third_party.sh              # 一键拉取固定版本第三方只读仓库
│   └── build_pin_ik.sh                   # 一键编译 C++17 pin_ik 与 pin_ik_py Python 扩展
├── third_party/
│   ├── SOURCES.md                        # 上游仓库地址与锁定 Commit SHA
│   └── pin_ik_py/                        # pybind11 绑定源码（CMakeLists.txt + bindings.cpp）
├── tests/                                # P0–P4 与 Web Studio 全套 pytest 自动化验收测试
├── .env.example                          # 环境变量模板（复制为 .env 使用）
├── pyproject.toml                        # 项目元数据与依赖声明
└── README.md
```

---

## 5. 环境安装与快速部署

### 5.1 系统前置依赖（Ubuntu 22.04）

`pin_ik` 依赖 C++17、`Pinocchio` 与 `NLopt`（推荐通过 robotpkg 安装在 `/opt/openrobots`）：

```bash
# 确保已安装 CMake / g++ / Eigen3 / NLopt / Pinocchio (例如 /opt/openrobots)
sudo apt-get update && sudo apt-get install -y build-essential cmake libnlopt-cxx-dev
```

### 5.2 创建 Python 环境（Python 3.10）

```bash
conda create -n franka-gpt python=3.10 -y
conda activate franka-gpt

pip install \
  "mujoco>=3.2" numpy scipy trimesh opencv-python-headless \
  pybind11 openai httpx pyrealsense2 pytest
```

> 策略执行依赖 Linux、可读的 `/proc/self/statm` 和 `libseccomp.so.2`（Ubuntu 软件包 `libseccomp2`）。

> **提示**：若宿主机 `~/.local/lib/python3.10/site-packages` 中装有冲突包（如 ROS/Dash 插件），运行命令时建议统一加前缀 `PYTHONNOUSERSITE=1`。

### 5.3 拉取只读第三方依赖并编译 `pin_ik_py`

```bash
# 1. 拉取锁定版本的 ultra-lavira-code、pin_ik 与 mujoco_menagerie (仅 Franka 稀疏检出)
bash scripts/setup_third_party.sh

# 2. 编译 C++17 pin_ik 并安装 pin_ik_py 扩展至 franka_rsi/_native/
bash scripts/build_pin_ik.sh
```

### 5.4 配置 LLM 后端凭证（二选一或同时启用）

**方式 A：OpenAI 兼容 API（推荐日常使用）**

```bash
cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY、OPENAI_MODEL（默认 gpt-6.3-astra）及可选代理 HTTPS_PROXY
```

**方式 B：本地 `codex exec` CLI**

确保本机终端已登录 `codex`（运行 `codex --version` 可用即可），在 Web 页面或 CLI 中选择 `codex` 后端时可额外调节**思考强度（`low`/`medium`/`high`/`xhigh`）**与**快速模式（`service_tier=fast`）**。

---

## 6. Visual Web Studio 可视化控制台指南

### 6.1 启动命令

```bash
cd code-policy
PYTHONNOUSERSITE=1 python -u -m franka_rsi.main web \
  --host 127.0.0.1 \
  --port 18765 \
  --preset tabletop_mixed
```

可选启动参数：
- `--preset`：`tabletop_mixed`（橙色方块 + 宽口空心杯）| `wall_blocked`（靠墙障碍自进化演示）| `slippery_heavy`（低摩擦重物滑脱演示）
- `--realsense-serial <SERIAL>`：指定多相机环境下的 D435 序列号（不填则自动优先连接第一个 D435/D435i）
- `--extrinsic <PATH>`：指定标定好的 4×4 `T_base_cam.txt` 或 `.npy` 路径
- `--table-z <FLOAT>`：桌面在 `panda_link0` 基座系中的 Z 高度（单位：米，默认 `0.0`）
- `--no-auto-realsense`：启动时不自动打开已插入的 USB RealSense 相机

启动后浏览器访问 **`http://127.0.0.1:18765/`**。服务仅接受本机回环地址，使用 HTTP Basic 认证，用户名为 `studio`，随机口令显示在启动终端，请妥善保护终端和日志。Web 仅可加载 `datasets/` 或采集目录下的 NPZ，以及 `config/` 中的 TXT、NPY 外参。切换或重建场景保留急停锁存，须单独点击“解除急停”。

### 6.2 界面功能布局

| 区域 | 功能说明 |
| :--- | :--- |
| **顶部控制栏** | 预设场景切换；后端选择（`OpenAI 兼容 API` / `本机 codex exec CLI` / `离线演练 Mock`）；模型选择（默认 `gpt-6.3-astra`）；选 `codex` 时动态展开**思考强度**与 **⚡ 快速模式**；重置场景与红色 **E-STOP 急停** |
| **左上 · 多视角视频窗** | 默认 **`实景+仿真四分屏`**（左上 D435 RGB、右上 D435 深度伪彩、左下 MuJoCo 头部、右下 MuJoCo 侧面）；可切换 **`仿真四视角`**（头部 / 侧面 / 顶视 / 腕部眼在手）或任意单视角；**直接点击四分屏中的任意画面即可放大，再点返回** |
| **相机工具条** | 实时显示 D435 连接状态与帧率；**`外参：模板/已标定`** 快捷设置；**`连接 D435 / 断开 D435`** 热插拔按钮；**`📷 采集实景 → Real2Sim 重建 MuJoCo`** 一键重建按钮 |
| **左下 · 遥测与技能库** | 实时显示 TCP 坐标、夹爪开度、安全拦截计数、技能库数量；点击任意技能卡片弹窗查看完整 Python 策略代码 |
| **右侧 · 思考流与自然语言指令台** | SSE 实时推送每一步思考阶段（`VA_PERCEPTION` / `REAL2SIM` / `LA_PARSE` / `SKILL_RETRIEVE` / `SIM_EVAL` / `LLM_EVOLVE` / `SKILL_REGISTER` / `EXEC_LIVE`），支持展开查看每条候选 Code Policy 源码；底部支持中文自然语言输入与快捷演示指令 |

### 6.3 Web HTTP / SSE / MJPEG 接口一览

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /` | Visual Web Studio HTML 页面 |
| `GET /api/status` | 获取系统状态、机械臂遥测、场景物体、技能数与 RealSense 状态 |
| `GET /api/skills` | 列出 SQLite 技能库中所有活跃技能与完整源码 |
| `GET /api/frame.jpg?cam=<name>` | 获取单帧 JPEG（`real2sim` / `multi` / `cam_real_rgb` / `cam_real_depth` / `cam_head_sim` / `cam_side_sim` / `cam_top_sim` / `cam_wrist_sim`） |
| `GET /api/stream.mjpg?cam=<name>` | 单路实时 MJPEG 视频流（四分屏在服务端同步拼接，避免浏览器连接阻塞） |
| `GET /api/events` | SSE 实时思考与自进化事件流 |
| `GET /api/realsense/devices` | 枚举当前本机 USB 已连接的 Intel RealSense 设备列表 |
| `POST /api/realsense/connect` | 打开 USB D435 RGB-D 对齐采集流（可选 `serial` / `width` / `height` / `fps`） |
| `POST /api/realsense/disconnect` | 安全释放 USB D435 视频流 |
| `POST /api/realsense/config` | 热更新手眼外参 `extrinsic_path` 与 `table_z_in_base` |
| `POST /api/real2sim/capture` | 采集当前对齐 D435 RGB-D 帧 → 归档 → 感知 → 重建 MuJoCo 场景 |
| `POST /api/command` | 下发自然语言指令（携带 `command`、`backend`、`model` 及可选 `reasoning_effort`、`fast_mode`） |
| `POST /api/scene` | 切换内置预设场景（`tabletop_mixed` / `wall_blocked` / `slippery_heavy`） |
| `POST /api/load_npz` | 从离线 `.npz` RGB-D 帧重建场景 |
| `POST /api/estop` | 锁存仿真急停并取消当前任务 |
| `POST /api/clear_estop` | 显式解除仿真急停，已取消任务不会恢复 |

---

## 7. RealSense D435 实景接入与手眼外参配置

1. **连接硬件**：将 Intel RealSense D435 / D435i 通过 USB 3.0 线直连本机（也兼容 USB 2.0，自动回退帧率/分辨率）。
2. **放置手眼外参矩阵**：
   - 将你已标定好的 4×4 齐次变换矩阵 $T_{\text{base\_cam}}$（OpenCV 相机光学系 $+X$ 右、$+Y$ 下、$+Z$ 前 → 机械臂基座系 `panda_link0`，单位：米）保存为 `config/T_base_cam.txt`（空格分隔 4 行 × 4 列，或 `.npy` 文件）。
   - 系统启动时会自动优先加载 `config/T_base_cam.txt`；若不存在则回退到模板外参 `third_party/ultra-lavira-code/config/T_base_cam.example.txt`，并在界面明确提示 **`外参：模板`**。
   - 也可以在 Web 页面直接点击 **`外参：模板`** 输入任意外参文件路径即时生效。
3. **一键 Real2Sim 重建**：
   - 点击 **`连接 D435`**，上方两格立刻显示实拍 RGB 与对齐深度伪彩。
   - 点击 **`📷 采集实景 → Real2Sim 重建 MuJoCo`**，系统自动将原始帧归档到 `datasets/real2sim_captures/real_d435_<时间戳>/`（包含 `rgb.png`、`depth_colormap.png`、`frame.npz`、`clouds/`、`mujoco/world.xml`），并在下方两个仿真视口中同步刷新重建后的 MuJoCo 桌面场景。

---

## 8. CLI 命令行全流程手册

### P1 · 从离线 `.npz` 自动 Real2Sim

```bash
PYTHONNOUSERSITE=1 python -m franka_rsi.main real2sim \
  --npz path/to/scene.npz \
  --out datasets/scenes/scene_0001 \
  --scene-id scene_0001
```

### P2 · 技能检索与多分支自进化

```bash
# 使用 OpenAI 兼容 API（自动读取 .env 中的 OPENAI_API_KEY）
PYTHONNOUSERSITE=1 python -m franka_rsi.main evolve \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --target cup_01 \
  --task "Pick up cup_01 cleanly without tipping it" \
  --backend openai \
  --model gpt-6.3-astra \
  --max-rounds 5 --branches 2

# 使用本地 codex exec CLI（支持思考强度与快速模式）
PYTHONNOUSERSITE=1 python -m franka_rsi.main evolve \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --target cup_01 \
  --task "Pick up cup_01 cleanly without tipping it" \
  --backend codex \
  --model gpt-6.3-astra \
  --reasoning-effort high \
  --fast
```

### P3 · 双门控部署（默认 Shadow 干跑）

真机预检要求场景 `robot.state_source` 为 `fci`，该标记本身不能证明数据来源。程序先以只读模式核对关节与夹爪反馈，拒绝错误状态，不自动恢复控制器。空载闭指使用 `force_n=1.0` 请求位置移动，力控抓取使用 `eps_outer=0.08` m，实际容差仍需现场确认。默认 Shadow 没有初始持物证据，放置预演会拒绝放行。

> 当前验收范围仅限离线测试。以下真机示例仅说明参数。完成独立复审、工作站标定与 HIL 验收前，禁止真机自主执行。Web 急停仅控制仿真，不能替代现场实体急停。

```bash
# Shadow 模式（不驱动真实电机，完整走完 SafetyLayer + 遥测归档）
PYTHONNOUSERSITE=1 python -m franka_rsi.main deploy \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --skill grasp_top \
  --target block_01 \
  --episode-out datasets/episodes/episode_0001

# 真机执行（必须通过 --cell 指定经标定验证的工作站配置，严禁使用示例模板；会先自动跑 Shadow 预演再上真机）
PYTHONNOUSERSITE=1 python -m franka_rsi.main deploy \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --skill grasp_top \
  --target block_01 \
  --cell config/franka_cell.json \
  --episode-out datasets/episodes/episode_0001 \
  --real
```

### P4 · 真机失败重放、物理参数校准与闭环自进化

```bash
PYTHONNOUSERSITE=1 python -m franka_rsi.main replay-evolve \
  --episode datasets/episodes/episode_0001 \
  --task "Recover from slip failure and lift target stably" \
  --backend openai \
  --model gpt-6.3-astra
```

### 实验 1 · MuJoCo 物理发现对照

```bash
PYTHONNOUSERSITE=1 /home/rocos/miniconda3/envs/franka-gpt/bin/python -m franka_rsi.main exp1-discovery \
  --groups A,B,C --backend mock --max-rounds 1 --output-dir logs/exp1-smoke
```

默认 `mock` 原样提交静态起点，使用真实仿真验证流程。正式实验使用 `--backend codex --model gpt-6.3-astra --reasoning-effort high --fast --max-rounds 5`，会调用本机 Codex 消耗模型额度。可以单独指定 `--groups A`。每次实验建议使用独立的 `--output-dir`，同名文件会被替换。

| 组 | 提案者可见的训练反馈 |
|---|---|
| A | 仅实时执行摘要与观测轨迹 |
| B | 离线、慢速、中速、实时四档摘要与观测轨迹 |
| C | B 组数据及现有诊断器的结构化结果 |

三组均从同一份静态代码出发。每次生成使用独立会话，只回传最近一次执行的训练数据和必要的验证错误类别。候选源码和工具输出仅供审计。主机对基线和通过静态检查的候选均执行两个训练布局的四档配对评测。慢速与中速额外记作诊断实验。每次提案消耗一次修改额度，拒绝和超时也计费。各组生成次数和推理时限上限一致，实际 token 数按 CLI 返回值分别统计。

所有组按训练表现冻结后，主机在四个同速新布局和三个变速新布局上分别做离线与实时评测。变速集经区分性校准，只对提案与选优过程留出。每轮结束写入 `A-001.json` 等审计文件，完整运行结束写入 `report.json` 和 `report.md`。先检查各轮的 `leakage_detected`、`backend_error`、`valid` 及各组的 `usage_complete`，再结合冻结源码和逐布局数据判断结果。运行期间修改 T0 清单内的文件会导致完整性校验失败。

### V3 · Panda 插孔与残差学习

```bash
PYTHONNOUSERSITE=1 /home/rocos/miniconda3/envs/franka-gpt/bin/python -m franka_rsi.main peg-in-hole-bench \
  --output-dir logs/peg-in-hole-bench
```

本实验只用 MuJoCo、现有 Panda 模型和 `PinIKSolver` 驱动仿真。两层 MLP、Adam 与成对扰动策略搜索使用 NumPy。无需相机、机器人或 LLM。12 个训练布局用于螺旋参数选择、示范和学习。所有策略冻结后，在另外 12 个布局上逐一独立运行，再单独运行教师辅助诊断。

- P0 跟踪估计孔位。P1 恒力搜索采用训练集选出的螺旋参数。P2 在触口后按真实偏心纠正，禁用教师后回退到 P0。
- P3 拟合教师与 P0 在同一状态的动作差。P4 聚合学生访问状态的教师标签。P5 从 P4 出发，仅凭仿真奖励调整输出层。探针只保留相对 XYZ，成功率差距超过 20 个百分点时提示缺失观测。
- `report.md` 汇总两套成功率与训练成本，`report.json` 保存布局、逐回合结果和工具配置。`improvement_history.json` 可以用 `ImprovementHistory.from_json` 读取。按父技能计算的独立成功率增益除以训练、盲测和辅助诊断的总交互步数，再乘以 1000，即每千步收益。
- 用 `ResidualMLP.load(path)` 加载输出目录中的 `.npz`。策略只接收估计孔坐标系中的学生观测。18 N 是减载触发值，瞬时峰值可能更高。仿真报告不能作为真机部署许可。

### 实验 3 与实验 4 · 自主选择学习工具和冻结改进器对照

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/rocos/miniconda3/envs/franka-gpt/bin/python -m franka_rsi.main exp34-meta-rsi \
  --backend mock --budget-steps 30000 --max-calls 3 --output-dir logs/exp34-meta-rsi/mock-baseline
```

默认运行实验 4。宿主从五类训练故障的历史生成候选改进器，在训练集通过回归门后，用三个留出任务比较同预算下的独立成功率增量。加入 `--experiment 3` 可单独运行自主决策。两种后端均使用真实 MuJoCo，`--backend codex` 会消耗模型额度。详见[复现步骤、预算与报告说明](docs/EXP34_META_RSI.md)。

### Vision V4 · 身体迁移、动态装配与两代力安全晋升

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/rocos/miniconda3/envs/franka-gpt/bin/python -m franka_rsi.main vision-rsi \
  --backend mock --budget-steps 30000 --max-calls 3 --safe-force-n 18 --output-dir logs/vision-rsi/mock-v4
```

使用 MuJoCo 3.3.6。两次晋升后，U0、U1、U2 在相同预算下进行冻结配对盲测。查看 `report.md`、`figures.json` 和逐回合 `report.json`。Codex 后端最多调用模型两次，会消耗额度。详见[复现方法、判据和局限](docs/VISION_RSI_V4.md)。

### L5 Iteration 1 · 冻结盲测与缺陷驱动课程

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/rocos/miniconda3/envs/franka-gpt/bin/python -B -m franka_rsi.main \
  l5-curriculum-check --output-dir logs/l5-curriculum/check
```

命令重新运行 MuJoCo 3.3.6，不发起 Codex 请求。U0 沿用 V4 的固定工具顺序。U1 和 U2 的程序来自
`logs/vision-rsi/live-codex-v4` 中已晋升的两个版本，随包保存源码和父子 SHA-256，运行前校验并送入原有沙箱。
每个策略在独立布局上获得相同的校准预算，校准与盲测共享身体偏差。改进器只见观测接口、工具、预算和验证统计，峰值按力限归一化。
最终评分时禁用教师。组合任务把抓起后的实测偏移和倾角传给插孔环境，两场景间的搬运轨迹未仿真。
安全判据使用抓取阶段各机器人外部接触点的最大合力与插孔阶段传感器峰值中的较大者。未执行插孔时该阶段的峰值为空。

设置 `RUABENCH_ROOT` 可切换本地目录。缺少检出目录时读取随包的 32 项原子和 10 项留出组合任务快照。
目录中的技能标签按论文词表本地标注。六项工作流可执行对应 MuJoCo 子技能，留出组合任务不参加训练。
Isaac Sim 和 USD 资产的可用性单独记录，报告不包含 RUABench 官方分数。

| 文件 | 判读方式 |
|---|---|
| `report.md` 和 `blind_audit.json` | 12 项冻结任务各跑 3 个配对布局，以任务为单位重采样 10000 次。若所有任务上的差值都相同，区间会退化，不能证明两策略等效。 |
| `capability_profile.json` | U2 在五维能力与三个领域上的实测统计。每格缺陷为 `1 - safe_sr × (1 - overload_rate)`，按各格回合数加权，未观测格留空。 |
| `generated_curriculum.json` | `tasks` 只含通过的训练任务。`screening` 保留全部候选及判据。v0 与特权教师每项各跑 5 次，安全成功率分别须低于 50% 和达到 80%，教师不得卡死。 |
| `failure_kb.json` | 按序追加失败、超限和筛选证据。盲测仅存冻结任务引用和结果，不进入训练指纹聚类。只有宿主可以读取完整档案。 |

同一输出目录会延续既有失败历史并生成下一波任务。要独立复现实验的第一波，可指定一个新的空目录。

---

## 9. 统一坐标系、安全边界与技能编写规范

### 9.1 规范坐标系约定

- **机械臂基座系**：`panda_link0`（$+X$ 向前指向工作台，$+Y$ 向左，$+Z$ 向上）。
- **末端工具系**：`panda_hand_tcp`（位于 `panda_hand` 前方 `0.1034 m`，而 `panda_hand = panda_link8 @ Rz(-45°)`；$+Z$ 沿手指朝前接近目标，$+Y$ 沿两指开合方向）。
- **与 `ultra-lavira` 的换算**：全部集中封装在 [frames.py](franka_rsi/core/frames.py)，上层策略无需关心 `vlink6` 或世界系偏置。

### 9.2 GPT 权限硬边界

| 允许 GPT 修改 / 生成 | 严禁 GPT 触碰（不可变内核） |
| :--- | :--- |
| 抓取位姿、接近方向、抓取偏航角与咬深 | Franka FCI 硬件驱动与底层通信 |
| 推/抓/抬/放等动作编排与前置条件 | 急停（E-STOP）与力矩/速度硬限位 |
| 轨迹速度缩放与夹持力请求（受限裁剪） | 关节限位与 `SafetyLayer` 桌面防撞屏障 |
| 新技能创建与失败分支演化 | 文件系统写入、子进程 Shell、网络访问 |

### 9.3 统一技能函数签名

所有技能均存放在 `skill_library/` 下并遵循统一接口（仅可使用受限 `RobotAPI`）：

```python
from franka_rsi.core.frames import top_down_tcp_pose
from franka_rsi.core.types import SkillOutcome

def execute(robot, scene, target_id: str, params: dict) -> SkillOutcome:
    # robot 仅暴露受限同步 RPC 接口：get_state(), get_tcp_pose(), get_joint_positions(),
    # get_gripper_width(), get_ext_wrench(), check_ik(), move_tcp(), move_joints(),
    # set_gripper(), stop()
    obj = next((o for o in scene.objects if o.id == target_id), None)
    if obj is None:
        return SkillOutcome(ok=False, fail_code="precondition_failed", message="Target missing")
    ...
    return SkillOutcome(ok=True, message="Lifted target stably")
```

内置初始原语技能：
- `grasp_top`：实心物体自顶向下抓取并抬升
- `grasp_rim`：宽口薄壁空心杯杯沿抓取并抬升
- `push`：闭指安全平面推动（用于移开障碍或将贴墙物体推入可抓空间）
- `place`：安全搬运至目标位姿并释放回撤

---

## 10. 自动化验收测试与实测指标

运行全量测试套件：

```bash
cd code-policy
PYTHONNOUSERSITE=1 pytest -v tests/
```

| 测试文件 | 覆盖阶段 | 核心验收项与实测结果 |
| :--- | :--- | :--- |
| [test_p0_frame_alignment.py](tests/test_p0_frame_alignment.py) | P0 坐标对齐 | 50 组随机关节角下 MuJoCo vs `pin_ik` 误差 `0.000000 mm / 0.000002 deg`；`ultra-lavira` vs `pin_ik` 误差 `0.000000 mm` |
| [test_p0_pin_ik_and_env.py](tests/test_p0_pin_ik_and_env.py) | P0 逆解与安全 | `pin_ik` 100/100 求解成功，平均耗时 `0.085 ms`；低于桌面目标被安全层 100% 拦截；MuJoCo / Shadow 接口一致性验证 |
| [test_p1_real2sim.py](tests/test_p1_real2sim.py) | P1 自动 Real2Sim | 合成 RGB-D → `scene_graph.json` → `world.xml`；2 s 重力静置漂移 `< 2 mm / < 1 deg`；实心块与 12 段薄壁空心杯均物理抓起抬升 |
| [test_p2_agent_and_evolution.py](tests/test_p2_agent_and_evolution.py) | P2 GPT 与进化 | AST 沙盒拦截恶意代码；双后端（OpenAI API / Codex CLI）参数与解析单测；靠墙障碍多分支自进化生成 `grasp_wall_parallel` 并入库复用 |
| [test_p3_p4_replay_and_rsi.py](tests/test_p3_p4_replay_and_rsi.py) | P3 & P4 离线闭环 | 双门控部署与连续遥测落盘；时间戳指令流重放；合成真机滑脱场景下的 `model_error` 参数扫描与闭环进化；防退化门控（`accept_update` / `branch_new_skill` / `reject`） |
| [test_web_ui.py](tests/test_web_ui.py) | Web Studio + 模拟 D435 | HTTP/单帧 JPEG/事件历史/API 全通路；`real2sim` / `multi` / 6 路单视角渲染；注入合成 D435 RGB-D 帧一键重建 2 个桌面物体；靠墙障碍在线自进化与 E-STOP |
| [test_audit_regressions.py](tests/test_audit_regressions.py) | 安全与闭环回归 | 覆盖无反馈运动拦截、丢弃指令不入账、E-STOP 锁存与插值中止、真机模板配置拦截、夹持力契约、非零桌高一致、D435 断线旧帧拦截、方块/圆柱分类、空夹爪物理限位、推动/空放多任务评估、Shadow 不参与真机校准、空重放判无效、未解决误差禁发布、回归门控强接入、场景切换取消旧任务与注册表重启版本稳定 |

> **验收边界**　本轮通过的 158 项测试（原有 94 项，新增 64 项）均为离线软件回归。硬件控制接口、异步停机确认、夹爪实际抓取容差、任务级 Shadow 完整性和真实遥测归因仍须独立验收。真机部署前必须完成 HIL-01～HIL-10 并取得现场批准。禁止未经批准的自主真机部署。
>
> HIL-01～05 覆盖实体急停与安全回路、FCI 通信与实时性、唯一控制权及停机后零新增命令、TCP 与工作站坐标、D435 标定。HIL-06～10 覆盖初始反馈、夹爪契约、异常停机、遥测与控制器日志核对、分级现场验证。

> **验证范围说明**：测试使用临时技能库、合成 RGB-D、上游控制循环与隔离传输桩。禁止 TCP 的环境通过内存字节流测试 HTTP 处理器，不覆盖实际监听和网络传输。校准用例使用人工构造时间轴和反馈的测试夹具。测试通过不能证明 FCI 实时性、急停响应、传感器精度、真实抓取或力控性能。真实 Franka 与 D435 仍需现场 HIL 验收。

---

## 11. 常见问题排查（FAQ）

1. **`pytest` 启动报 `ModuleNotFoundError: No module named 'narwhals'` 或用户目录包冲突**  
   宿主机 `~/.local/lib/python3.10/site-packages` 中残留的插件干扰了 conda 环境。统一在命令前加 `PYTHONNOUSERSITE=1` 即可解决。
2. **启动 Web Studio 报 `Address already in use`**  
   默认端口可能被占用，通过 `--port 18765` 指定空闲端口即可。
3. **点击“连接 D435”提示未检测到设备**  
   请确认：① D435 已插入本机 USB 3.0 接口（可运行 `lsusb | grep -i intel` 确认）；② 当前用户有 USB 设备读写权限（`udev` rules / `video` 组）；③ 没有其他进程（如 `realsense-viewer` 或 ROS2 `realsense2_camera` 节点）正在独占该相机。
4. **MuJoCo 无头服务器渲染失败**  
   系统已默认设置 `MUJOCO_GL=egl`；若机器无 EGL 环境，可改为 `MUJOCO_GL=osmesa`。
5. **调用 `gpt-6.3-astra` / `gpt-5*` 报 `max_tokens` 不支持**  
   [llm_client.py](franka_rsi/agent/llm_client.py) 已内置自动识别逻辑，对 `gpt-5*` / `gpt-6*` / `o1*` / `o3*` / `o4*` 模型自动使用 `max_completion_tokens`。

---

## 12. 上游只读依赖与致谢

本项目在遵守各上游仓库开源协议的前提下，以只读方式复用并集成以下优秀项目（锁定版本详见 [third_party/SOURCES.md](third_party/SOURCES.md)）：

- **[ultra-lavira-code](https://github.com/Darkness-hy/ultra-lavira-code)**：LA→VA→RA 分层架构、`SafetyLayer` 不可变安全内核、Franka FCI 控制驱动与 RGB-D 几何感知。
- **[pin_ik](https://github.com/thinkexist1989/pin_ik)**：基于 Pinocchio 与 NLopt 的 C++17 实时机械臂逆运动学引擎。
- **[MuJoCo](https://github.com/google-deepmind/mujoco)** & **[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)**：物理仿真引擎与标准 Franka Emika Panda MJCF 模型。
- **[Intel RealSense SDK (`pyrealsense2`)](https://github.com/IntelRealSense/librealsense)**：D435 / D435i USB 实时 RGB-D 采集与深度对齐。

### L5 Iteration 2 · 内部三波进化与一次性外部盲测

```bash
PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/rocos/miniconda3/envs/franka-gpt/bin/python -B -m franka_rsi.main \
  l5-evolve --backend mock --output-dir logs/l5-open-ended/mock-u5
```

从冻结 U2 出发，每波在累积内部任务和独立保留任务上晋升或沿用原策略。封存全部代际后，再运行 12 × 3 配对评估。详见[协议、实跑参数与失败归档](docs/L5_OPEN_ENDED.md)。
