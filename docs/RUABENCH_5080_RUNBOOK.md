# Franka RSI V10 在 RTX 5080 上运行 RUABench

**部署状态**　本文是待在目标机执行的操作手册。本机没有连接目标机，没有下载 USD，也没有运行 Isaac Sim。官方分数只从官方原生结果产生。请勿提交 `logs/rsi-v10/local` 下的等价测试成绩。

## 准备目录

脚本按 Ubuntu 22.04、RTX 5080 16 GB、Driver 595.112、单 GPU 0 设计。预装 Git、Bash、curl、flock、unzip 以及可用的 NVIDIA 驱动和无头 Vulkan/RTX 环境。确认能访问两个 Git 仓库、PyPI、NVIDIA、GitHub 和 Hugging Face。安装脚本会在虚拟环境激活文件中设置 Isaac EULA 接受变量，执行前请自行确认有权接受许可。官方安装器会自动准备 uv、Python 3.11、PyTorch 2.7.0+cu128、Isaac Sim 5.1.0 和 Isaac Lab v2.3.2。

V10 没有提交，单独克隆 origin/main 无法取得这些新增文件。把本机 [v10-overlay.zip](../logs/rsi-v10/local/v10-overlay.zip) 放到目标机，解压到独立工作目录。也可以直接在已包含 V10 新文件的工作树根目录运行后面的三条命令。

```bash
mkdir -p ~/v10-launch
unzip v10-overlay.zip -d ~/v10-launch
cd ~/v10-launch
export V10_HOME="$HOME/rua5080"
export RUABENCH_SUITE="$V10_HOME/layouts"
```

若已有资产，执行 `export RUABENCH_USD_ASSETS=/绝对路径/asset`。该目录必须直接含有 `ASSET_VERSION.json`。否则默认下载到 `$V10_HOME/assets`。布局需另行提供官方冻结的本地快照，包含 `version.json`、`embodiments/panda_gripper/manifest.json` 和清单引用的文件。官方克隆及 `scripts/download_assets.sh` 只提供代码与 USD 下载机制，当前 eval 明确拒绝 `--layout-repo` 和 `--layout-revision`。在获得快照前可做前两阶段。不得用本地随机布局替代。

## 三条命令

```bash
bash scripts/ruabench_5080/01_setup_5080.sh
bash scripts/ruabench_5080/02_run_pilot_5080.sh
bash scripts/ruabench_5080/03_run_panda42_5080.sh
```

1. 第一步在 `$V10_HOME` 下克隆两个仓库，分别检出 RUABench `6a2f0845b0ec2532c1851e2f3bf6b33c5f51b0eb` 和 Franka-GPT `d70c640b09974dbfbd29a284cfc8d660168b43e6`。将启动目录中的 V10 代码叠加到部署副本。已有工作树必须匹配固定版本。执行官方 `bash scripts/install.sh isaac` 和 `bash scripts/download_assets.sh --dir "$RUABENCH_USD_ASSETS"`，可在 01 命令末尾加 `--use-mirror`。检查 Torch CUDA、实际 127.0.0.1 临时端口通信、C-TR-01 配置及 5 步无头运行。GPU 负责 RTX 渲染，官方 `configs/simulation.yaml` 默认 CPU 物理，保留任务和布局定义。
2. 第二步使用 7 个官方任务的原生配置，各以 seed 42 跑四档共 28 次。C-TR-01、W-U12 覆盖目标选择，W-U07、BALL-REFLECT-01 覆盖运动预测，W-U17 覆盖精密执行，D-LEAK-02 覆盖反应控制，TRACK-PACK-01 覆盖长时程。每回合都读取原生指标，出现基础设施异常、缺失时序、错误时钟或不合规进度积分立即停止。每次 pilot 使用独立输出目录，不能混入正式成绩。
3. 第三步先调用官方清单和布局身份校验函数，要求 42 个 Panda 配置各含 home、laboratory、warehouse 三个场景，每场景 layout_index 0–4。再逐档串行运行 630 × 4 回合。重新执行相同命令即可续跑，官方 runner 检查 `completed.json`、任务日志、布局和方法身份。更换代码、资产或快照时另设 `V10_HOME` 或归档旧输出。禁止删除失败记录后只重试低分任务。

## 观察与复核

`$V10_HOME/results` 下保留 GPU 时间序列、`server.log`、冒烟、协议自检、pilot 和 panda42 目录。正式结果以 `panda42/panda_gripper/{offline,low,medium,realtime}/summary.json` 及逐例证据为准。附加的 `rsi_report.json`、`rsi_report.md` 和 `submission.zip` 用于审阅，保留原生 JSON、JSONL、表格与披露。没有自动上传，未核验网站当期的表单要求。请保留完整运行目录用于复审。

```bash
cd "$V10_HOME/RUABench"
source .venv-isaac/bin/activate
export RUABENCH_ROOT="$PWD" PYTHONPATH="$PWD:$V10_HOME/code-policy"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m franka_rsi.rsi.v10_ruabench.leaderboard_report suite "$V10_HOME/results/panda42"
```

手动诊断时可在上述环境启动 `python -m franka_rsi.rsi.v10_ruabench serve --brain deterministic --port 8780`。另一个同环境终端可执行以下命令。使用阶段脚本前先关闭手动服务。

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8780/metadata
curl --noproxy '*' -fsS -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8780/reset
python -m ruabench eval --spec franka_rsi.rsi.v10_ruabench.spec --task C-TR-01 --difficulty low --seed 42 --output runs/v10-preview --dry-run
```

独立的 `PolicySpec` 使用 `kind=vla`、`name=franka_rsi_v10`。协议为 `ruabench.policy.v1`，单步执行，20 Hz，数字为绝对关节弧度与米。执行脚本固定使用离线确定性线程。可选 `--brain openai_api` 读取 `OPENAI_MODEL` 和 `OPENAI_API_KEY`，`--brain codex_cli` 需要已登录的 Codex CLI。两条可选路径会将任务提示交由外部服务处理，本机没有调用。不同后端须单独记录方法身份、用量与实验目录。

## 时序与排障

- 16 GB 显存只开一个 Isaac 进程、一个环境和一个 CPU 服务。使用 `nvidia-smi` 查看其他占用，关闭并行渲染或本地大模型。脚本的 flock 只协调同一 V10_HOME 下的启动器。检查磁盘余量和 GPU 日志，不以牺牲传感器、时钟或布局一致性换取覆盖率。
- 官方在线档的目标 RTF 分别为 0.125、0.25、1。离线档暂停等待推理，difficulty 中 time_scale 为空，内部倍率 1。时序门禁沿用 `runner/rollout.py` 的 `RealtimeGuard`，默认时钟警戒 0.25 s、宽限 0.25 s，图像预算取 `SimulationClock.image_age_budget_s`。短暂恢复允许保留，硬上限或持续超时不得计分。检查 `result.json` 的 `realtime_timing`、`max_lag_s`、`image_age_s`、`max_pending_image_age_s` 和 `infrastructure_reason`。不另设任意 RTF 淘汰阈值。
- 无 nvcc 时可继续走官方 Isaac 预编译包与本套件关节动作通道，不需要先装 cuRobo。可选 C++ 扩展编译失败时官方允许 Python 回退，须再次验证时序。需要独立 cuRobo 时再运行 `bash scripts/install.sh planner`，该目标另装 `cuda-toolkit[nvcc]==12.9.*`。脚本未测试 RPent 或 cuRobo 真正启动。
- 429 时在同一目录去掉镜像参数重试。USD 缺失或版本不符时核对资产根目录和冻结版的配对信息。无法解析包时核实虚拟环境及两个 PYTHONPATH 路径。端口冲突先查看日志和旧进程。无桌面环境也要验证 NVIDIA Vulkan ICD、RTX 渲染和两个相机。网络、文件系统或 EULA 条件未满足时优先解决安装错误。
- 官方 HTTP 只有 RGB、关节、夹爪和时间等字段，视觉基线用标准外参、平面和 PD 跟踪误差估算。默认机位或目标高度改变时会有偏差。视觉服务未证明能解出 42 种任务，不得将估计力用作实机联锁。

离线检查命令矩阵时，在已配置 RUABENCH_ROOT、PYTHONPATH 的部署环境中执行 `python "$V10_HOME/code-policy/scripts/ruabench_5080/verify_matrix.py"`。检查器临时生成只有身份和时钟字段的合成清单，用官方 dry-run 核验命令数与输出路径，退出时删除临时目录。它不能用于打分或替代正式预检。
