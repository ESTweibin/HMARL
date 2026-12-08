# PPAAS_comparator_1.py

基于 **SAC（Soft Actor-Critic）风格的目标条件强化学习（Goal-Conditioned RL）** 的自动化模拟电路设计优化脚本，用于在 **全 PVT（工艺 / 电压 / 温度）角点** 下自动寻优一个 **比较器（Comparator）** 电路的尺寸参数，使输入噪声、失调电压与功耗三项指标同时满足约束，并最大化综合品质因数 FOM。

本脚本属于 **PPAAS 方法族的简化版本**：保留了 Skip-on-Fail 与 fail-fast 机制，但**未启用 PDGS（Pareto-Driven Goal Sampling）与 CHER（Curriculum from Hindsight Experience Replay）**，目标采样仅使用固定的紧约束 `cons_tight`。

## 目录

- [功能概述](#功能概述)
- [依赖与环境](#依赖与环境)
- [优化问题定义](#优化问题定义)
- [算法流程](#算法流程)
- [代码结构](#代码结构)
- [运行方法](#运行方法)
- [输出与结果文件](#输出与结果文件)
- [关键超参一览](#关键超参一览)
- [注意事项](#注意事项)

## 功能概述

脚本对 10 个随机种子（seed 0~9）逐个执行目标条件 RL 优化：

1. 每步使用**固定目标** `cons_tight`（Input_Noise ≤ 25 μV、Offset ≤ 650 μV、Power ≤ 40 μW）；
2. 智能体在**最差 PVT 角点**上评估当前设计，若某角点失败则提前中止（fail-fast），并对严重超功耗角点做短期跳过；
3. 训练时同时更新双 Q 网络与策略网络（SAC 风格，带熵正则）；
4. 每 `VERIFY_EVERY` 步（默认 50）若当前最优奖励 ≥ 0.2，触发 **45 角点全 PVT 验证**；全部通过则提前终止该种子。

每个种子的训练日志、全 PVT 通过记录、FOM 最优记录分别写入 CSV；运行结束后自动生成汇总 CSV 与 checkpoint。

## 依赖与环境

| 组件 | 说明 |
| --- | --- |
| Python | 3.x，需要 `numpy` |
| PyTorch | 策略网络、Q 网络训练（`torch`） |
| 真实仿真器 | 同目录下的 `pvtf_comparator.py`（导入其中 `pvtf_comparator_circuit_compat` 函数） |

> **仿真器依赖 Cadence Spectre**：`pvtf_comparator.py` 通过 `shlib.Run` 调用 `spectre` 执行 Tran + PSS 两次分析，并依赖比较器网表与工艺模型。完整运行需要 Cadence Virtuoso / Spectre 环境，或自行替换为等效仿真接口。

## 优化问题定义

### 设计变量（26 维）

```
xvar = [VDD, (w0,l0,nf0), (w1,l1,nf1), ..., (w7,l7,nf7), c0]
```

| 变量 | 含义 | 范围 |
| --- | --- | --- |
| VDD | 电源电压（固定占位） | 3.3 V（±1e-12） |
| w_i / l_i（8 个管子） | 晶体管沟道宽 / 长 | W ∈ [0.2 μm, 3 μm]，L ∈ [60 nm, 200 nm] |
| nf_i（8 个管子） | 指状数目（离散变量） | [1, 20]，取整 |
| c0 | 输出电容 | [5 fF, 500 fF] |

> 注：VDD 为固定占位符，实际仿真时 VDD 由 PVT 角点 `c_str` 在仿真器内部决定；送入仿真器的是 26 维 `xvar`（不拼接 VDD）。

### 性能指标（仿真器输出，3 个，全部 MINIMIZE）

`y = [Input_Noise, Offset, Power]`

| 指标 | 含义 | 单位 | 优化方向 |
| --- | --- | --- | --- |
| Input_Noise | 等效输入噪声 | μV | 越小越好 |
| Offset | 失调电压 | μV | 越小越好 |
| Power | 功耗 | μW | 越小越好 |

### 约束（方向 1 = ≤ target）

| 指标 | 目标值 | 方向 |
| --- | --- | --- |
| Input_Noise | 25 μV | 1 |
| Offset | 650 μV | 1 |
| Power | 40 μW | 1 |

### PVT 角点（45 个）

```
5 工艺角（tt / ss / ff / sf / fs） × 3 电压（3.20 / 3.30 / 3.40 V） × 3 温度（-40 / 27 / 125 °C）
```

角点用 3 位字符串编码，例如 `011` = tt + 3.30 V + 27 °C（典型角点）。

### 品质因数 FOM

```
FOM = 0.40·φ_Offset + 0.30·φ_Power + 0.30·φ_Input_Noise
```

其中：

```
φ_Offset   = exp( -max(0, Offset - 650) / 650 )
φ_Power    = exp( -max(0, Power - 40) / 40 )
φ_Noise    = exp( -max(0, Input_Noise - 200) / 200 )
```

> 注意：FOM 中噪声参考值 200 μV 远宽于约束 25 μV，因此 FOM 主要由 Offset 与 Power 拉开差距。

## 算法流程

### 核心机制

1. **固定目标训练**：
   - 每步使用 `cons_tight` 作为目标，无 PDGS 动态采样；
   - 目标向量 `g` 与状态 `s` 拼接后送入策略网络。

2. **Skip-on-Fail**：
   - 按历史最差奖励从低到高排序 45 个角点，逐一仿真；
   - 若某角点功耗 > 目标功耗 × `SKIP_FAIL_POWER_MARGIN = 1.25` 且失败，则标记该角点为“短期可跳过”，TTL = `SKIP_FAIL_TTL_STEPS = 12` 个训练步；
   - TTL 递减到 0 后恢复该角点评估，避免长期角点塌缩。

3. **SAC 训练**：
   - 策略网络（Policy）：MLP + 高斯分布 + Sigmoid 映射到 [0,1]，带熵正则（α = 0.2）；
   - 双 Q 网络（Q1/Q2）：MLP，目标网络通过软更新（TAU = 0.005）；
   - 奖励：0.2（可行）或负惩罚（各违反约束归一化裕量之和）；
   - 终止标志 d：1.0（可行）或 0.0（不可行）。

4. **全 PVT 验证**：
   - 每 50 步若 `best_r ≥ 0.2`，对当前最佳设计在 45 个角点逐一验证；
   - 任一角点失败即返回 False；全部通过则写入 `*_fullpvt_pass.csv` 并提前结束该种子。

### 主流程（每个 seed）

```
初始化（u = 0.5 向量）──► 循环 MAX_STEPS=3500
   │
   ├── 使用固定目标 cons_tight
   ├── 策略网络生成动作 → 新设计 u_new
   ├── 多角点评估（Skip-on-Fail + fail-fast）
   ├── 记录日志与更新 best_r/best_u
   ├── SAC 更新（warmup 300 步后开始）
   └── 定期验证（50 步）与 checkpoint（100 步）
```

## 代码结构

| 段落 | 内容 |
| --- | --- |
| `0) USER CONFIG` | 全局超参：晶体管数、约束、PVT 角点、RL 超参（MAX_STEPS/BATCH_SIZE/REPLAY_CAP 等） |
| `1) bounds` | 26 维变量边界（VDD 固定 + 8×3 管子参数 + c0），离散变量裁剪 |
| `2) simulator wrapper` | 仿真器导入与封装 `sim_metrics()`（返回 [Input_Noise, Offset, Power]） |
| `3) reward/feasible/FOM` | 奖励计算、可行性判断、FOM 计算（复用 GLOVA_comparator 逻辑） |
| `4) logging` | CSV 日志（训练日志、全 PVT 通过记录、FOM 最优记录）、汇总 CSV |
| `5) RL` | ReplayBuffer、MLP、Policy、QNet、Agent（核心智能体类） |

## 运行方法

```bash
python PPAAS_comparator_1.py
```

脚本会自动：

- 创建保存目录 `SAVE_DIRECTORY = /home/wjfan/Yingbang_test/mymodel/comparator/PPAAS_results_5.27`（无权限时需手动修改路径）；
- 对 seed 0~9 逐个执行 PPAAS 优化；
- 每个种子结束后生成 `PPAAS_comparator_seed_{seed}.csv`（训练日志）、`PPAAS_comparator_seed_{seed}_fullpvt_pass.csv`（全 PVT 通过记录）、`PPAAS_comparator_best_FOM_seed_{seed}.csv`（FOM 最优记录）、`PPAAS_comparator_ckpt_seed_{seed}.pkl`（checkpoint）；
- 全部结束后生成 `PPAAS_comparator_summary_10seeds.csv`（汇总）与 `PPAAS_comparator_best_FOM_all_seeds.csv`（FOM 汇总）。

## 输出与结果文件

| 文件 | 内容 |
| --- | --- |
| `PPAAS_comparator_seed_{seed}.csv` | 训练日志：step、stage、corner、Input_Noise/Offset/Power、reward、feasible、sim_count、runtime |
| `PPAAS_comparator_seed_{seed}_fullpvt_pass.csv` | 全 PVT 通过记录：verify_step、corner、三项指标、reward、feasible、sim_count、runtime |
| `PPAAS_comparator_best_FOM_seed_{seed}.csv` | FOM 最优记录：seed、stage、step、corner、三项指标、FOM、best_FOM、sim_count、runtime |
| `PPAAS_comparator_summary_10seeds.csv` | 10 个种子汇总：seed、runtime_sec、sim_count、best_train_reward、best_FOM、has_train_feasible、fullpvt_pass、各 CSV 路径、ckpt 路径 |
| `PPAAS_comparator_ckpt_seed_{seed}.pkl` | Checkpoint：step、best_u、best_r、sim_count、done |

## 关键超参一览

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `NUM_TRANSISTORS` | 8 | 晶体管数量 |
| `TOTAL_VAR_DIM` | 26 | 搜索变量维度（VDD + 8×3 + c0） |
| `SEED_LIST` | 0~9 | 批量运行的种子列表 |
| `MAX_STEPS` | 3500 | 每个种子最大训练步数 |
| `BATCH_SIZE` | 128 | Replay Buffer 采样 batch 大小 |
| `REPLAY_CAP` | 200,000 | Replay Buffer 容量 |
| `GAMMA` | 0.99 | 奖励折扣因子 |
| `TAU` | 0.005 | 目标网络软更新系数 |
| `LR` | 2e-4 | 学习率（Policy 与 Q 网络） |
| `WARMUP_STEPS` | 300 | 预热步数（不更新网络） |
| `VERIFY_EVERY` | 50 | 全 PVT 验证间隔 |
| `LOG_EVERY` | 10 | 日志打印间隔 |
| `DELTA_SCALE` | 0.08 | 动作扰动尺度 |
| `SKIP_FAIL_POWER_MARGIN` | 1.25 | 功耗超标阈值倍数 |
| `SKIP_FAIL_TTL_STEPS` | 12 | Skip 缓存 TTL（训练步） |
| `DEVICE` | cuda（如可用） | 计算设备 |

## 注意事项

1. **仿真器路径**：脚本会尝试从同目录导入 `pvtf_comparator.py` 并使用 `pvtf_comparator_circuit_compat` 函数；若导入失败，需确保该文件存在且函数可用。
2. **保存目录**：默认路径为 Linux 绝对路径 `/home/wjfan/...`；Windows 或其它环境需修改 `SAVE_DIRECTORY` 为本地合法路径。
3. **简化版本**：本脚本**未启用 PDGS 与 CHER**，目标固定为 `cons_tight`；若需要更强的多目标探索能力，可参考 `PPAAS_bandgap_1.py` 或 `PPAAS_foldedcascode.py` 的实现。
4. **FOM 与约束解耦**：FOM 中噪声参考值 200 μV 远宽于约束 25 μV，FOM 主要由 Offset 与 Power 决定；若希望 FOM 更贴合约束，需自行调整 `_exp_penalty` 中的 scale 参数。
5. **目标方向**：约束字典中的 `direction` 均为 1（≤ target），因为三项指标均为“越小越好”。
6. **初始点**：智能体从 `u = 0.5`（即所有变量取中位数）开始，而非参考设计；若已知合理初始点，可修改 `Agent.__init__` 中的 `self.u` 初始化逻辑。