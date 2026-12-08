# PPAAS_gainboosting_1.py

基于 **SAC（Soft Actor-Critic）风格的目标条件强化学习（Goal-Conditioned RL）** 的自动化模拟电路设计优化脚本，用于在 **全 PVT（工艺 / 电压 / 温度）角点** 下自动寻优一个 **增益提升运放（Gain-Boosting OpAmp）** 电路的尺寸参数，使增益、单位增益带宽、相位裕度与功耗同时满足约束，并最大化综合品质因数 FOM。

本脚本属于 **PPAAS 方法族的完整版本**，集成了：
- **PDGS（Pareto-Driven Goal Sampling）**：成功率驱动的动态课程目标采样；
- **CHER（Curriculum from Hindsight Experience Replay）**：从历史 achieved-goal 中构造额外训练信号；
- **Skip-on-Fail**：对严重超功耗的角点做短期跳过（TTL 机制）。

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

1. 每步从**动态目标池**中采样一个目标（goal），将目标向量 `g` 与状态 `s` 拼接后送入策略网络；
2. 智能体在**最差 PVT 角点**上评估当前设计，若某角点失败则提前中止（fail-fast），并对严重超功耗角点做短期跳过；
3. 训练时同时更新双 Q 网络与策略网络（SAC 风格，带熵正则），并通过 CHER 机制添加 hindsight goals；
4. 每 `VERIFY_EVERY` 步（默认 50）若当前最优奖励 ≥ 0.2，触发 **45 角点全 PVT 验证**；全部通过则提前终止该种子。

每个种子的训练日志、全 PVT 通过记录、FOM 最优记录分别写入 CSV；运行结束后自动生成汇总 CSV 与 checkpoint。

## 依赖与环境

| 组件 | 说明 |
| --- | --- |
| Python | 3.x，需要 `numpy` |
| PyTorch | 策略网络、Q 网络训练（`torch`） |
| 真实仿真器 | 同目录下的 `pvtf_gainboosting_opamp.py`（导入其中 `pvtf_gainboosting_circuit` 函数） |

> **仿真器依赖 Cadence Spectre**：`pvtf_gainboosting_opamp.py` 通过 `spectre` 执行仿真，并依赖增益提升运放网表与工艺模型。完整运行需要 Cadence Virtuoso / Spectre 环境，或自行替换为等效仿真接口。

## 优化问题定义

### 设计变量（47 维）

```
xvar = [VDD, C_load1, C_load2, C_comp1, C_comp2, (w0,l0,nf0), ..., (w13,l13,nf13)]
```

| 变量 | 含义 | 范围 |
| --- | --- | --- |
| VDD | 电源电压（固定占位） | 3.3 V（±1e-12） |
| C_load1 / C_load2 | 负载电容 | [15 μF, 180 μF]（按脚本原始边界） |
| C_comp1 / C_comp2 | 补偿电容 | [15 μF, 180 μF]（按脚本原始边界） |
| w_i / l_i（14 个管子） | 晶体管沟道宽 / 长 | 每组边界不同，W 约 [2.5 μm, 42 μm]，L ∈ [1.6 μm, 2.6 μm] |
| nf_i（14 个管子） | 指状数目（离散变量） | 按器件组别不同，范围约 [1, 18]（并裁剪到 [1, 60]） |

> 注：电容变量名称在代码注释中保留为 `C_load / C_comp`，但实际边界数值为 `15e-6 ~ 180e-6`，与生成脚本保持一致。

送入仿真器时拼接 VDD：`x_full = [VDD, C_load1, C_load2, C_comp1, C_comp2, (w,l,nf)×14]`，共 47 维。

### 性能指标（仿真器输出，4 个）

`y = [Gain, GBW, PM, Power]`

| 指标 | 含义 | 单位 | 优化方向 |
| --- | --- | --- | --- |
| Gain | 开环直流增益 | dB | 越大越好（≥ 80） |
| GBW | 单位增益带宽 | MHz | 越大越好（≥ 5） |
| PM | 相位裕度 | deg | 越大越好（≥ 60） |
| Power | 功耗 | μW | 越小越好（≤ 2500） |

### 约束（方向 0 = ≥ target，1 = ≤ target）

| 指标 | 目标值 | 方向 |
| --- | --- | --- |
| Gain | 80 dB | 0 |
| GBW | 5 MHz | 0 |
| PM | 60 deg | 0 |
| Power | 2500 μW | 1 |

### PVT 角点（45 个）

```
5 工艺角（tt / ss / ff / sf / fs） × 3 电压（3.20 / 3.30 / 3.40 V） × 3 温度（-40 / 27 / 125 °C）
```

角点用 3 位字符串编码，例如 `011` = tt + 3.30 V + 27 °C（典型角点）。

### 品质因数 FOM

```
FOM = 0.30·φ_Gain + 0.25·φ_GBW + 0.20·φ_PM + 0.25·φ_Power
```

其中：

```
φ_Gain   = clip( min(Gain, 120) / 80,  0, 1 )
φ_GBW    = clip( GBW / 5,              0, 1 )
φ_PM     = clip( PM / 60,              0, 1 )
φ_Power  = exp( -max(0, Power - 2500) / 1600 )
```

## 算法流程

### 核心机制

1. **目标采样（PDGS）**：
   - 成功率驱动：成功率低时更多随机探索，成功率高时更多从 Pareto 前沿采样；
   - 随机目标：在约束附近做可控扰动（Gain、GBW、PM、Power 均在 tight 附近采样）；
   - Pareto 目标：从历史 `goal_pool` 中提取 Pareto 前沿点，再略微加难。

2. **CHER（Hindsight Experience Replay）**：
   - 从最近 50 个 achieved-goal 中随机采样 `CHER_K = 4` 个，构造新的 hindsight goal；
   - 为每个 hindsight goal 计算对应的奖励与终止标志，额外添加到 replay buffer 中，丰富训练信号。

3. **Skip-on-Fail**：
   - 按历史最差奖励从低到高排序 45 个角点，逐一仿真；
   - 若某角点功耗 > 目标功耗 × `SKIP_FAIL_POWER_MARGIN = 1.25` 且失败，则标记该角点为“短期可跳过”，TTL = 12 个训练步；
   - TTL 递减到 0 后恢复该角点评估，避免长期角点塌缩。

4. **SAC 训练**：
   - 策略网络（Policy）：MLP + 高斯分布 + Sigmoid 映射到 [0,1]，带熵正则（α = 0.2）；
   - 双 Q 网络（Q1/Q2）：MLP，目标网络通过软更新（TAU = 0.005）；
   - 奖励：0.2（可行）或负惩罚（各违反约束归一化裕量之和）；
   - 终止标志 d：1.0（可行）或 0.0（不可行）。

5. **全 PVT 验证**：
   - 每 50 步若 `best_r ≥ 0.2`，对当前最佳设计在 45 个角点逐一验证；
   - 任一角点失败即返回 False；全部通过则写入 `*_fullpvt_pass.csv` 并提前结束该种子。

### 主流程（每个 seed）

```
初始化（u = 0.5 向量）──► 循环 MAX_STEPS=8000
   │
   ├── 采样目标（PDGS：随机或 Pareto）
   ├── 策略网络生成动作 → 新设计 u_new
   ├── 多角点评估（Skip-on-Fail + fail-fast）
   ├── 记录日志与更新 best_r/best_u
   ├── CHER：添加 hindsight goals 到 replay buffer
   ├── SAC 更新（warmup 300 步后开始）
   └── 定期验证（50 步）与 checkpoint（100 步）
```

## 代码结构

| 段落 | 内容 |
| --- | --- |
| `0) USER CONFIG` | 全局超参：晶体管数、约束、PVT 角点、RL 超参（MAX_STEPS/BATCH_SIZE/REPLAY_CAP 等）、PDGS/CHER/Skip 参数 |
| `1) bounds` | 47 维变量边界（VDD + 2 电容 + 14×3 管子参数），离散变量裁剪 |
| `2) PVT + simulator` | PVT 解码、x_full 拼接、仿真器导入与封装 `sim_metrics()` |
| `3) reward & goal utilities` | 奖励计算、可行性判断、FOM 计算、Pareto 前沿提取、目标采样（随机 / Pareto） |
| `4) logging` | CSV 日志（训练日志、全 PVT 通过记录、FOM 最优记录）、汇总 CSV |
| `5) SAC-like goal-conditioned RL` | ReplayBuffer、MLP、Policy、QNet、PPAASAgent（核心智能体类） |

## 运行方法

```bash
python PPAAS_gainboosting_1.py
```

脚本会自动：

- 创建保存目录 `SAVE_DIRECTORY = /home/wjfan/Yingbang_test/mymodel/gainboosting/PPAAS_results_8.14`（无权限时需手动修改路径）；
- 对 seed 0~9 逐个执行 PPAAS 优化；
- 每个种子结束后生成 `PPAAS_gainboosting_seed_{seed}.csv`（训练日志）、`PPAAS_gainboosting_seed_{seed}_fullpvt_pass.csv`（全 PVT 通过记录）、`PPAAS_gainboosting_best_FOM_seed_{seed}.csv`（FOM 最优记录）、`PPAAS_gainboosting_ckpt_seed_{seed}.pkl`（checkpoint）；
- 全部结束后生成 `PPAAS_gainboosting_summary_10seeds.csv`（汇总）与 `PPAAS_gainboosting_best_FOM_all_seeds.csv`（FOM 汇总）。

## 输出与结果文件

| 文件 | 内容 |
| --- | --- |
| `PPAAS_gainboosting_seed_{seed}.csv` | 训练日志：step、stage、goal_*、corner、Gain/GBW/PM/Power、reward、feasible、sim_count、runtime |
| `PPAAS_gainboosting_seed_{seed}_fullpvt_pass.csv` | 全 PVT 通过记录：verify_step、goal_*、corner、四项指标、reward、feasible、sim_count、runtime |
| `PPAAS_gainboosting_best_FOM_seed_{seed}.csv` | FOM 最优记录：seed、stage、step、corner、四项指标、FOM、best_FOM、best_power、sim_count、runtime |
| `PPAAS_gainboosting_summary_10seeds.csv` | 10 个种子汇总：seed、runtime_sec、sim_count、best_train_reward、best_FOM、best_power、has_train_feasible、fullpvt_pass、各 CSV 路径、ckpt 路径 |
| `PPAAS_gainboosting_ckpt_seed_{seed}.pkl` | Checkpoint：step、best_u、best_r、sim_count、done |

## 关键超参一览

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `NUM_TRANSISTORS` | 14 | 晶体管数量 |
| `TOTAL_VAR_DIM` | 47 | 搜索变量维度（VDD + 2 电容 + 14×3） |
| `SEED_LIST` | 0~9 | 批量运行的种子列表 |
| `MAX_STEPS` | 8000 | 每个种子最大训练步数 |
| `BATCH_SIZE` | 128 | Replay Buffer 采样 batch 大小 |
| `REPLAY_CAP` | 200,000 | Replay Buffer 容量 |
| `GAMMA` | 0.99 | 奖励折扣因子 |
| `TAU` | 0.005 | 目标网络软更新系数 |
| `LR` | 2e-4 | 学习率（Policy 与 Q 网络） |
| `WARMUP_STEPS` | 300 | 预热步数（不更新网络） |
| `VERIFY_EVERY` | 50 | 全 PVT 验证间隔 |
| `LOG_EVERY` | 10 | 日志打印间隔 |
| `DELTA_SCALE` | 0.08 | 动作扰动尺度 |
| `GOAL_POOL_MAX` | 8000 | 目标池最大长度 |
| `PARETO_SAMPLE_RATIO` | 0.6 | Pareto 采样比例（动态调节范围 0.20~0.90） |
| `CHER_K` | 4 | 每步 CHER 额外添加的 hindsight goal 数量 |
| `SKIP_FAIL_POWER_MARGIN` | 1.25 | 功耗超标阈值倍数 |
| `DEVICE` | cuda（如可用） | 计算设备 |

## 注意事项

1. **仿真器路径**：脚本会尝试从同目录导入 `pvtf_gainboosting_opamp.py` 并使用 `pvtf_gainboosting_circuit` 函数；若导入失败，需确保该文件存在且函数可用。
2. **保存目录**：默认路径为 Linux 绝对路径 `/home/wjfan/...`；Windows 或其它环境需修改 `SAVE_DIRECTORY` 为本地合法路径。
3. **目标方向**：约束字典中的 `direction`：0 = 指标 ≥ target（Gain/GBW/PM），1 = 指标 ≤ target（Power）。
4. **PDGS 成功率驱动**：成功率通过滑动窗口（100 步）计算，成功率低时更倾向随机探索，成功率高时更倾向利用 Pareto 前沿知识。
5. **CHER 有效性过滤**：构造 hindsight goal 时会过滤掉 GBW ≤ 0.01 或 PM ≤ 1.0 的无效点，避免污染训练信号。
6. **FOM 与约束解耦**：FOM 用于横向比较解的“综合品质”，可行性由约束单独判断；FOM 中的参考值与约束值并不完全一致。
7. **电容变量命名**：代码中变量名为 C_load/C_comp，但边界值是按原始生成脚本的数值写法保留的，请在修改参数时保持与仿真网表一致。