# Franka-GPT (`code-policy`)

> **Environment-Grounded Recursive Self-Improvement for Robotic Manipulation**  
> 基于 Real2Sim（MuJoCo）、RealSense D435、C++17 `pin_ik`（Pinocchio+NLopt）、不可变安全内核（`ultra-lavira-code`）与双后端 GPT（OpenAI API / 本地 `codex exec` CLI）的单臂 Franka 具身递归自进化系统。

## 架构概览（P0–P4 全闭环 + Web Studio）

- **P0 底座与对齐**：`third_party/` 保留只读底座（`ultra-lavira-code`、`pin_ik`、`mujoco_menagerie/franka_emika_panda`）；`pin_ik_py`（`pybind11`）+ `SafetyLayer`/MuJoCo 碰撞过滤提供亚毫秒逆解；统一 `panda_link0` 规范坐标系与 `RobotEnv`（`MuJoCoEnv` / `UltraLaViRAEnvAdapter`）。
- **P1 自动 Real2Sim**：`franka_rsi/adapters/realsense_camera.py` 支持 USB 直连 Intel RealSense D435 / D435i（`pyrealsense2`）；`perception_adapter.py` 将 RGB-D 转为 `scene_graph.json`；`franka_rsi/real2sim/` 自动生成 2.5D 实心体、参数化薄壁空心杯 MJCF、双层碰撞几何与完整 `world.xml`。
- **P2 GPT Code Policy 与多分支进化**：`franka_rsi/agent/llm_client.py` 原生支持 **OpenAI 兼容 API（`--backend openai`，默认 `gpt-6.3-astra`）** 与 **本机 `codex exec` CLI（`--backend codex`，支持 `--reasoning-effort` 与 `--fast`）**；AST 白名单 + 子进程隔离沙盒 `sandbox.py`；SQLite 谱系技能库；SkyDiscover 风格多分支评估进化循环 `evolution_loop.py`。
- **P3 双门控部署与遥测**：`episode_manager.py` 执行 `AST → MuJoCo 扰动门控 → Shadow/Real SafetyLayer 门控`，并落盘标准化 `episodes/`（含 `cmd_stream.csv`、关节/末端/夹爪/外力矩轨迹）。
- **P4 失败重放与防退化 RSI**：`sim/replay.py` 按时间戳重放控制指令流；`discrepancy_gate.py` 判别 `policy_error` / `model_error` 并执行 MuJoCo 物理参数扫描校准；`regression_gate.py` 执行防退化门控（`accept_update` / `branch_new_skill` / `reject`）。
- **Franka-GPT Visual Web Studio**：内置实时可视化控制台（`franka_rsi/web/`），支持 **D435 实景 RGB + 深度伪彩 与 MuJoCo 仿真四分屏同屏对照**、**仿真四视角（头/侧/顶/腕）**、**一键采集实景 → Real2Sim 重建 MuJoCo**、实时 SSE 思考与进化流、自然语言交互与 E-STOP 急停。

## 快速开始

### 1. 拉取第三方只读依赖并构建 `pin_ik_py`

```bash
conda activate franka-gpt
bash scripts/setup_third_party.sh
bash scripts/build_pin_ik.sh
cp .env.example .env   # 填入 OPENAI_API_KEY 等配置
```

### 2. 启动可视化控制台（含 RealSense D435 Real2Sim 四分屏）

```bash
PYTHONNOUSERSITE=1 python -m franka_rsi.main web \
  --host 0.0.0.0 --port 18765 --preset tabletop_mixed \
  --extrinsic config/T_base_cam.txt
```

浏览器打开 `http://127.0.0.1:18765/` 即可实时查看四分屏画面、连接 USB D435、一键实景重建并下发自然语言指令。

### 3. 运行全量自动化验收测试（P0–P4 + Web Studio）

```bash
PYTHONNOUSERSITE=1 pytest -v tests/
```

### 4. CLI 使用示例（支持 OpenAI API 与本地 Codex CLI 双后端）

```bash
# P1: 从离线 RGB-D .npz 自动构建 MuJoCo 场景
PYTHONNOUSERSITE=1 python -m franka_rsi.main real2sim \
  --npz path/to/scene.npz --out datasets/scenes/scene_0001

# P2: 使用 OpenAI 兼容 API 检索或进化技能
PYTHONNOUSERSITE=1 python -m franka_rsi.main evolve \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --target cup_01 --task "Pick up cup_01" --backend openai --model gpt-6.3-astra

# P2: 切换为本机 codex exec CLI 后端（支持思考强度与快速模式）
PYTHONNOUSERSITE=1 python -m franka_rsi.main evolve \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --target cup_01 --task "Pick up cup_01" --backend codex \
  --model gpt-6.3-astra --reasoning-effort high --fast

# P3: 双门控部署（默认 shadow 干跑，加 --real 上真机）
PYTHONNOUSERSITE=1 python -m franka_rsi.main deploy \
  --scene-graph datasets/scenes/scene_0001/scene_graph.json \
  --skill grasp_top --target block_01 --episode-out datasets/episodes/episode_0001

# P4: 真机失败重放、物理差异校准与闭环自进化
PYTHONNOUSERSITE=1 python -m franka_rsi.main replay-evolve \
  --episode datasets/episodes/episode_0001 --backend openai
```
