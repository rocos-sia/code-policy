# Franka RSI V6 至 V7.1 本地里程碑

父提交 `dbb43b5f08d5bf7034e1adcf9653033d1264ee86`，归档标签 `archive/v6-v7.1`。父提交跟踪 115 个文件。原始 T0 清单含 470 项，含忽略的依赖。进场时相对父提交无差异，470 项和 V7.1 进场快照 13,429 项全部逐文件匹配。标签保存源码、测试、报告、分支及知识记录。以下大体积证据依赖本地忽略目录，单独克隆 Git 无法恢复它们。

## 主要证据

| 运行及报告 | 实测 | 边界与负结果 |
|---|---|---|
| [v6-20261227-201002](RSI_V6_PHASE1.md) | 长弧拨杆开发发布 30/30，冷启动 10/10，屏蔽 0/10 | 短弧已有直推可解，线性 BC 0/2。只发布一项，未晋升改进器 |
| [v6-20261227-204735](RSI_V6_PHASE2.md) | 拨杆、滑块各发布 30/30，冷启动各 10/10，屏蔽各 0/10。共享偏差标定节省 9,058 步，耦合解锁 4/4 | 无偏差设备无增益，直接迁用会超限。P₁ 相对 P₀ 配对差为 0 [0, 0]，未完成正式独立确认 |
| [v7-20261227-231709](RSI_V7_LAW_DISCOVERY_AND_META_RSI.md) | 主动辨识 54/64，被动 53/64，固定 41/64。迁移滑块 20/20。两次晋升 | Day 5 同知识 P₀/P₁/P₂ 分别 23/48、22/48、24/48，固定 30/48。全账 3,808 回合中超力 561、倾角 34、超时 698、越界 1 |
| [v71-20261227-2353](RSI_V7_1_REPORT.md) | 72 配置，三链平均相对 U₀ 全过程 +15.74 pp [7.41, 24.07]，首试超力 13/72 降至平均 1/72 | 卡扣 +16.67 pp [−1.85, 37.04]，相对手写合计 +0.46 pp [−5.56, 6.94]。试探超时也判失败时 −29.63 pp。链 3 有 71/72 超时，链 1、3 无有效自由行程样本，适配和验证平均多耗 418.65 步 |

各版分母、目标和成本定义不同。V7 按终评布局，V7.1 按整个配置计分并允许安全试探超时。区间均沿用原报告。仅为本地仿真与开发证据，不推断真机安全性。四份运行目录内的独立脚本已重跑，解析所得 JSON 均与各自 independent.json 相同。

## 本机证据指纹

ZIP 按原始字节计算，目录对按路径排序的相对文件名和逐文件 SHA256 清单再求 SHA256。目录字节数为逻辑长度和。父目录包括子目录和包，不能累加。V7 未发现独立 ZIP，保留两次早期运行以便追溯。三份 ZIP 均通过解压校验。V6 第一阶段包内 332 项清单通过，307 份日志与工作区一致，11 份 V6 源码在第二阶段已演进，历史内容以包为准。第二阶段及 V7.1 包成员与本地原件逐项一致。

| 路径 | 文件或成员数 | 字节 | SHA256 |
|---|---:|---:|---|
| `logs/rsi-v6/v6-20261227-201002-phase1.zip` | 333 | 13,347,461 | `9e791ed5ec8720113d51729ac0e1890606398abe4c1a09567e7350e2f992c6a9` |
| `logs/rsi-v6/v6-20261227-204735-phase2.zip` | 2087 | 108,786,021 | `1192d8d96c882f84157bf1fdb22c854dbe83edde14e2f5d5c9f73859c6d2d2d8` |
| `logs/rsi-v7-1/v71-20261227-2353/portable.zip` | 7086 | 266,067,528 | `f3a88ad2aed664d9b7da452307965d75eff41b09a7d062dc10ae7be2282f919b` |
| `logs/rsi-v6/` | 2683 | 512,608,852 | `5315c13a174bd54bc5935b7d1c3e65bf70a3a469a9befe7f4eb0991659a738fc` |
| `logs/rsi-v6/v6-20261227-201002/` | 307 | 39,777,425 | `bceca75032cb6d47e6c6d7bae5a3486b8a2f5b9a4c7762e4375e35af3965cbed` |
| `logs/rsi-v6/v6-20261227-204735/` | 1881 | 293,796,627 | `5e726571532597672ecbaaa5641e00d8d66ce9e96e543587c5d5b08f0a4aa3b6` |
| `logs/rsi-v7/` | 10125 | 365,727,279 | `25720707218542fb290a8aa0e871424e2a3ac7f6695c87ef8da2169c83ff9aed` |
| `logs/rsi-v7/v7-20261227-231325/` | 2096 | 70,769,464 | `49fa5fc980b52d143ffb1b9d96aa1a2e745d07a2d98c21120a574d9a48dbaa44` |
| `logs/rsi-v7/v7-20261227-231352/` | 3852 | 141,653,319 | `c4d177fc63619f95f9dec195d1ebe6fafca867aee2d47f4ff9d6713732585d08` |
| `logs/rsi-v7/v7-20261227-231709/` | 3866 | 142,936,467 | `aaabce5dbbee86d5db7ae436380dccc791cb0c1d8cf8e5a6d20d0adbe4186e1f` |
| `logs/rsi-v7-1/` | 7051 | 564,784,816 | `2224d97832716fd6a044acb04a378fc07e60cb5f2b01343bfa6405a9489b1a1d` |
| `logs/rsi-v7-1/v71-20261227-2353/` | 7050 | 564,784,634 | `77141010994d53f3a739963a97df0a1c1d9600046ba8fd2b978947dc71502fcb` |
## 只读复核

在项目根目录、franka-gpt 环境执行。脚本不需开启封存评测。

```bash
git show --stat archive/v6-v7.1
git diff --exit-code archive/v6-v7.1
(cd logs/rsi-v7/v7-20261227-231709 && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c logs/rsi-v7-1/v71-20261227-2353/SHA256SUMS
sha256sum logs/rsi-v6/*.zip logs/rsi-v7-1/v71*/portable.zip
python -I - <<'PY'
from pathlib import Path
import hashlib, json, subprocess, sys, zipfile
def sha(data):
    return hashlib.sha256(data).hexdigest()
v71 = Path('logs/rsi-v7-1/v71-20261227-2353')
for data in [json.load(open('logs/rsi-v7/t0.json')), json.loads((v71/'baseline_snapshot.json').read_bytes())['files']]:
    assert all(sha(Path(k).read_bytes()) == v for k,v in data.items())
for x in sorted(Path('logs').glob('rsi-v*/**/*.zip')):
    with zipfile.ZipFile(x) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name.endswith('SHA256SUMS'):
                for line in z.read(name).decode().splitlines():
                    assert sha(z.read(line[66:])) == line[:64]
for x in sorted([*Path('logs').glob('rsi-v[67]'), v71.parent, *[p for p in Path('logs').glob('rsi-v[67]*/v*') if p.is_dir() and p.parent.name in ('rsi-v6','rsi-v7','rsi-v7-1')]]):
    fs=sorted(f for f in x.rglob('*') if f.is_file())
    print(x,len(fs),sum(f.stat().st_size for f in fs),sha(''.join(f'{sha(f.read_bytes())}  {f.relative_to(x)}\n' for f in fs).encode()))
    if (x/'independent.json').is_file():
        assert json.loads(subprocess.check_output([sys.executable,'-I',x/'recount.py'])) == json.loads((x/'independent.json').read_bytes())
PY
```
