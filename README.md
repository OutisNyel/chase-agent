# chase-agent

腾讯开悟「峡谷追猎（Gorge Chase）」智能体算法与配置仓库。

本仓库在主工程 `Root-Chase` 中通过 `code/` 目录联接（junction）挂载，负责存放可独立版本化与交付的 **Agent 算法实现** 和 **TOML 路由/运行配置**；训练调度、容器编排、Windows 原生仿真与回放工具位于 `Root-Chase`，腾讯底层训练后端（`kaiwudrl`、`common_python`、`tools`）位于同级私有目录中。

---

## 目录结构

```text
chase-agent/
├── agent_ppo_mamba/        # CNN + MLP + Mamba 隐状态 PPO（9647 维观测，16 动作）
├── agent_ppo/              # 【只读 Baseline】标准简化 MLP PPO（Docker 脚本默认入口，禁止直接修改）
├── agent_ppo_v0/           # 原始基线：40 维特征 + 8 方向移动 MLP PPO
├── agent_ppo_v0_exp01/     # 基于 agent_ppo_v0 的实验变体（算法/特征/workflow 调优）
├── agent_ppo_agy/          # 可消融实验方案：支持环境变量开关（rich obs / shaped reward / flash 等）
├── conf/                   # 算法路由与运行配置
│   ├── algo_conf_gorge_chase.toml
│   ├── configure_app.toml
│   └── app_conf_gorge_chase*.toml
├── archive/                # 历史归档（ppo_v0_8action、旧配置备份）
└── train_test.py           # 本地/容器训练冒烟测试入口
```

每个 `agent_ppo*` 包内部遵循统一的分层结构：

| 子模块 | 职责 |
|---|---|
| `conf/` | 观测维度、动作空间、PPO 超参数及监控指标定义（`conf.py`、`train_env_conf.toml`） |
| `feature/` | 状态特征提取、空间/标量编码与奖励塑形（`definition.py`、`preprocessor.py`） |
| `model/` | PyTorch 网络结构（`model.py`） |
| `algorithm/` | PPO 损失计算、梯度更新与模型保存/加载（`algorithm.py`） |
| `workflow/` | 环境交互循环、轨迹收集与指标上报（`train_workflow.py`） |
| `agent.py` | 对接 Kaiwu 框架 `aisrv` / `learner` 的统一 `Agent` 封装 |

---

## 算法方案一览

算法注册与路由在 [conf/algo_conf_gorge_chase.toml](conf/algo_conf_gorge_chase.toml) 中维护：

| 算法名 (`[section]`) | 包目录 | 网络结构 | 观测维度 | 动作空间 | 关键超参数 / 说明 |
|---|---|---|---|---|---|
| `ppo` | `agent_ppo_mamba/` | 局部 CNN + 全局 CNN + 标量 MLP + Mamba | `9647`（`7×21×21` + `6×32×32` + `288` + `128`） | `16`（8 移动 + 8 闪现） | 带每局重置的隐状态与怪物辅助损失 |
| `ppo_backup` | `agent_ppo/` | 共享骨干 MLP（Actor / Critic） | `40` | `8`（移动） | **只读 Baseline**，默认 Docker 脚本入口（禁改） |
| `ppo_v0` | `agent_ppo_v0/` | MLP PPO | `40`（`[4, 5, 5, 16, 8, 2]`） | `8`（移动） | `GAMMA=0.99`, `LAMDA=0.95`, `LR=3e-4`, `CLIP=0.2` |
| `ppo_agy` | `agent_ppo_agy/` | MLP PPO（带多组消融开关） | 默认 `90`（可切回 `40`/`48`） | `16` 或 `8` | `LR=5e-4`（稳定模式）, `GRAD_CLIP=0.5`，支持按环境变量做消融 |
| — | `agent_ppo_v0_exp01/` | 基于 `agent_ppo_v0` 的实验改版 | — | — | 用于对照修改 `algorithm.py`、`preprocessor.py`、`train_workflow.py` |

### `ppo_agy` 环境变量消融开关

`agent_ppo_agy/conf/conf.py` 支持通过环境变量控制各模块开关（默认全部开启）：

- `AGY_USE_RICH_OBS`：是否启用扩展空间/射线/进度特征（关闭时退回 `40`/`48` 维基线特征）
- `AGY_USE_SHAPED_REWARD`：是否启用奖励塑形
- `AGY_USE_PPO_STABILITY`：是否启用稳定性增强超参（如学习率与梯度裁剪设置）
- `AGY_USE_FLASH`：是否启用 8 方向闪现动作（开启 `16` 动作，关闭 `8` 动作）
- `AGY_USE_V4` ~ `AGY_USE_V7`：各迭代阶段修复与特征开关（如 `V6` 控制额外 8 维特征）

---

## 如何运行

本仓库需配合 `Root-Chase` 与本地/容器环境运行（在 `Root-Chase` 根目录下执行）：

```powershell
# 使用 Windows 原生环境（ChaseGameCore）启动训练
.\ops\start_native_train.ps1 -Algorithm ppo_agy

# 可选算法：ppo | ppo_backup | ppo_v0 | ppo_agy
.\ops\start_native_train.ps1 -Algorithm ppo_v0 -Device cpu
```

如需运行框架侧冒烟测试，可在容器或配置好 `kaiwudrl` / `common_python` 路径的环境中执行：

```bash
python train_test.py
```

---

## 仓库边界与约定

1. **禁止直接修改 `agent_ppo/`（Baseline 保护）**：`agent_ppo/` 为只读标准基线。**任何后续 PPO 修改，必须先从 `agent_ppo/` 复制出一个新子文件夹（如 `agent_ppo_<exp>/`），严禁直接在 `agent_ppo/` 内改动代码或配置。**
2. **私有后端目录禁改**：运行时联接进 `code/` 的 `common_python/`、`kaiwudrl/`、`tools/` 属于腾讯私有核心框架，**不得修改也不得提交到本仓库**（已在 `.gitignore` 中排除）。
3. **新增算法步骤**：
   - 先复制 `agent_ppo/` 为 `agent_ppo_<name>/`（保持 `agent.py`、`conf/`、`feature/`、`model/`、`algorithm/`、`workflow/` 结构，并更新包内导入路径）；
   - 在 `conf/algo_conf_gorge_chase.toml` 中注册 `[<name>]` 路由，并按需添加对应的 `conf/app_conf_gorge_chase_<name>.toml`；
   - 如需通过 `Root-Chase` 原生脚本启动，同步在 `Root-Chase` 的 `native_train.py` 与 `start_native_train.ps1` 中补充算法名。
4. **权重与日志不入库**：训练产生的 `ckpt/`、`.pkl`、`.pt`、`.onnx` 与日志文件应保留在运行目录中，避免提交大体积二进制产物。
