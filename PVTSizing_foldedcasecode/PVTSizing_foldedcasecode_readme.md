# PVTSizing_foldedcascode —— 折叠共源共栅（Folded-Cascode）运放 PVT 尺寸优化

`PVTSizing_foldedcasecode.py` 是一个用于 **折叠共源共栅（Folded-Cascode）运算放大器** 的 **PVT（Process / Voltage / Temperature）鲁棒性尺寸自动优化** 脚本。它采用「**TuRBO 贝叶斯初始化采样 + RL（Actor-Critic + PCGrad）多角优化**」两阶段流程，在多个 PVT corner 下同时优化 **增益（Gain）、增益带宽积（GBW）、相位裕度（PM）、功耗（Power）** 四个指标。

> 与 Bandgap 脚本一样，本脚本的 **VDD 不参与 RL 优化**（固定 3.30V，或由 corner 电压位决定），RL 的 action 只包含电路尺寸参数。相比 Bandgap，本脚本的 corner 还额外包含了**温度维度**（-40 / 27°C），共 **30 个 corner**。

---

## 1. 整体结构

| 模块 | 类/函数 | 作用 |
|------|---------|------|
| 仿真接口 | `pvtf_foldedcascode_circuit` | 外部导入的 Folded-Cascode 仿真器，返回 4 个指标 |
| FoM 定义 | `calc_FoM` / `cons_loose` / `cons_tight` | 把多指标约束转化为标量 FoM |
| GP 代理模型 | `Gaussian_Process` / `MultiGaussianProcess` / `train_gp` | 4 输出高斯过程（Matérn 2.5 + ARD） |
| Pareto 搜索 | `MyProblem` / `CreatePF` | 在 GP 上跑 NSGA-II 生成候选点 |
| TuRBO | `Turbo1_new` | 可信域贝叶斯优化（VDD 固定 3.30V） |
| LHS 采样 | `LatinHypercubeSampler` | 混合连续-离散拉丁超立方采样 |
| RL 网络 | `Actor` / `Critic` | 演员-评论家网络 |
| RL 智能体 | `Agent` | PCGrad 多任务梯度投影、corner 剪枝、K-means 聚类 |
| 缓冲 | `Opt_Buffer` / `Replay_Buffer` / `Plot_Buffer` | 经验回放与历史记录 |
| 主流程 | `main` | TuRBO → RL 全流程，多 seed 运行 |

**两阶段流程：**

```
TuRBO（VDD 固定 3.30V，聚焦功耗）──► 初始设计点 ──► RL（多 corner，VDD 由 corner 决定）──► 全 PVT 验证 ──► 最优设计
```

---

## 2. 设计变量与参数空间

电路有 **17 个晶体管**（每个 `(W, L, NF)` 三参数）+ **3 个连续额外参数 C1/R1/R2**。

### 变量布局（共 54 维，不含 VDD）

| 区间 | 变量 | 说明 |
|------|------|------|
| `[0:3]` | `C1, R1, R2` | 连续额外参数（`CONT_EXTRA = 3`） |
| `[3:54]` | 17 组 `(W, L, NF)` | W、L 连续，NF（finger）离散 |

> 布局：`[C1, R1, R2, w1,l1,f1, w2,l2,f2, ..., w17,l17,f17]`
> 离散变量：finger，索引 `5 + 3*i`（`i=0..16`，即 5, 8, 11, ..., 53）

维度推导：

```python
PARAM_CONT_DIM = CONT_EXTRA + NUM_TRANSISTORS * CONT_PER_TRANS  # 3 + 17*2 = 37
PARAM_DISC_DIM = NUM_TRANSISTORS * DISC_PER_TRANS               # 17
TOTAL_VAR_DIM  = PARAM_CONT_DIM + PARAM_DISC_DIM                # 37 + 17 = 54
```

### VDD 处理

- **TuRBO 阶段**：VDD 固定 `FIXED_VDD = 3.30` V。
- **RL 阶段**：action **不含 VDD_CODE**，仿真时 VDD 由 corner 电压位经 `v_map` 决定并 `np.hstack([vdd, design])` 拼接。

```python
v_map = {0: 3.20, 1: 3.30, 2: 3.40}
```

---

## 3. 仿真接口

```python
sys.path.append("/home/wjfan/PVT_demo/simulator")
sys.path.append("/home/wjfan/PVT_demo/bound_generate")
from pvtf_foldedcascode_yueshu_2 import pvtf_foldedcascode_circuit
```

**调用约定：**

```python
perf = pvtf_foldedcascode_circuit(corner_str, full_x)
# perf = [Gain(dB), GBW(MHz), PM(deg), Power(uW)]
```

返回顺序必须是 **`[Gain, GBW, PM, Power]`**，对应 `perf_names = ['Gain', 'GBW', 'PM', 'Power']`。

---

## 4. 性能指标与 FoM

### 4.1 约束

| 指标 | 方向 | 宽松（loose） | 严格（tight） |
|------|------|--------------|--------------|
| Gain | ↑ 越大越好 | ≥ 40 dB | ≥ 40 dB |
| GBW | ↑ 越大越好 | ≥ 5 MHz | ≥ 5.5 MHz |
| PM | ↑ 越大越好 | ≥ 55°（且 ≤ 120°） | ≥ 55°（且 ≤ 120°） |
| Power | ↓ 越小越好 | ≤ 5000 µW | ≤ 2500 µW |

`PM_MAX = 120.0` 作为 PM 的额外上限。

### 4.2 FoM 计算（`calc_FoM`）

对每个指标计算归一化约束违反量 `r`（满足为 0，违反为负），并对 PM 超上限额外惩罚：

- **满足所有约束**（`r >= 0`）→ `FoM = 0.2`
- **有违反**（`r < 0`）→ `FoM = r`

RL 训练用 **tight** 约束，收尾验证用 **loose** 约束。

> 注：脚本顶部还有一个 `specs` 字典（Gain/GBW/PM/Power 的 min/bound/weight），它被传入 `Turbo1_new` / `MyProblem` 但**实际 FoM 计算不引用**，属于遗留定义。

---

## 5. PVT corner 与状态向量

corner 用 3 位字符串 `"ijk"` 表示：

- 第 1 位 `i` = **Process**（0~4，共 5 种工艺角）
- 第 2 位 `j` = **VDD**（0/1/2，对应 3.20/3.30/3.40 V）
- 第 3 位 `k` = **Temp**（0/1，对应 -40/27 °C）

`generate_PVT_conbination()` 生成 **30 个 corner**（5 process × 3 voltage × 2 temp）。

### 状态向量（`get_state`，7 维）

```
[ process 的 5 维 onehot, v_norm, t_norm ]
```

- `v_norm = (v - 3.20) / (3.40 - 3.20)`
- `t_norm = (t - (-40)) / (27 - (-40))`（**温度项为真实归一化值**，非占位）

---

## 6. 算法流程详解

### 6.1 第一阶段：TuRBO（VDD 固定 3.30V，聚焦功耗）

1. **LHS 混合采样** 生成 `n_init` 个初始点（finger 取整到 `[1, 30]`）。
2. 训练 **4 输出 GP**，输出标准化到单位方差。
3. 可信域中心取 **功耗最小点**，用 ARD 长度尺度权重缩放可信域。
4. 在 GP 上跑 **NSGA-II**：4 目标 `[-Gain, -GBW, -PM, Power]`（最大化 Gain/GBW/PM、最小化 Power），3 个 dummy 约束（`out["G"]` 置零）。
5. 仿真候选点 → 更新 GP → 按功耗改进情况**扩张/收缩**可信域。
6. 达到 `max_evals` 结束，保存 `turbo_seed_X_X_fX.pkl`。

### 6.2 第二阶段：RL（Actor-Critic + PCGrad）

1. **Warm-start**：取 TuRBO 结果中典型角 FoM 最高的 20 个设计，在全部 30 个 corner 上仿真（VDD 由 corner 电压位决定），填充经验回放。
2. **每轮迭代**：
   - **K-means 聚类**：把 corner 压缩到 `B = 5` 个代表角。
   - **Actor 提议** 生成 action，离散 finger 取整。
   - **Critic 辅助剪枝**：预测每个 action 能改进的代表角数量 `up_nums`，结合 `pruning()` 阈值 `beta` 选出要仿真的 action。
   - **并行仿真**：`ProcessPoolExecutor` 对代表角并行仿真。
   - **更新 P / PA**：统计真实改进率与预测一致率。
   - **PCGrad 更新**：Critic/Actor 交替更新（自适应 M/N 切换 + 早停），PCGrad 投影消除任务间冲突梯度。
   - **全 PVT 验证**：当所有代表角满足 loose 约束时，对全部 30 角做完整验证；满足 Gain/GBW/PM 约束（含 PM ≤ 120）且功耗更低则记录到 CSV。
3. 最多 `max_rl_iters = 1500` 轮，或提前满足终止条件。

---

## 7. 输出文件

| 路径 | 内容 |
|------|------|
| `SAVE_DIRECTORY_FOM`（`/home/wjfan/PVT_demo/Baseline/PVTSizing_foldedcascode_Fom`） | 每 seed 的 FoM 记录 `seed_X_fom.csv` |
| `output_dir`（默认 `/home/wjfan/PVT_demo/Baseline/PVTSizing_foldedcascode_results`） | TuRBO `.pkl`、RL `seed_X_results.csv` |

### 文件说明

- **`seed_X_fom.csv`**：列 `simulation_count, fom, best_fom`（每 10 条 flush，退出时 `atexit` 兜底）。
- **`turbo_seed_X_X_fX.pkl`**：TuRBO 的 `(X, fX)`，`X` 形状 `(N, 54)`、`fX` 形状 `(N, 4)`。已存在则跳过 TuRBO。
- **`seed_X_results.csv`**：RL 阶段最优设计，列 `best_y_row, runtime, simulation_count`。

---

## 8. 依赖环境

- Python 3.7+
- `numpy`、`pandas`、`scipy`
- `torch`、`gpytorch`、`botorch`
- `pymoo`（NSGA-II）
- `gym`、`tensorboardX`（已导入，主流程未实际使用）
- 外部模块：`generate_foldedcascode`（bounds 生成）、`pvtf_foldedcascode_yueshu_2`（仿真器）

---

## 9. 如何使用

### 9.1 直接运行

```bash
python PVTSizing_foldedcasecode.py
```

`__main__` 中调用 `main()`（默认 `num_seeds=10`）。注意主循环是 `for seed in range(2, num_seeds)`，**实际只跑 seed 2~9**（seed 0、1 被跳过）。

### 9.2 自定义参数运行

```python
from PVTSizing_foldedcasecode import main

main(
    num_seeds=10,   # 种子数（实际跑 seed 2..num_seeds-1）
    n_init=20,      # TuRBO 每次重启初始采样点
    max_evals=100,  # TuRBO 最大仿真次数
    output_dir="/your/output/dir",
)
```

### 9.3 运行前必改的配置（Linux 硬编码路径需移植）

1. **仿真器/bounds 路径**：`sys.path.append("/home/wjfan/PVT_demo/simulator")`、`"/home/wjfan/PVT_demo/bound_generate"`
2. **FoM 保存目录**：`SAVE_DIRECTORY_FOM`
3. **主输出目录**：`main(...)` 的 `output_dir` 默认值
4. **约束目标**：`cons_loose`、`cons_tight`、`PM_MAX`
5. **VDD 映射**：`v_map`（3.20/3.30/3.40）
6. **晶体管数量 / finger 范围**：`NUM_TRANSISTORS`、`FINGER_RANGE`

---

## 10. 关键超参数

| 参数 | 值 | 说明 |
|------|----|----|
| `n_init` | 20 | TuRBO 初始采样点 |
| `max_evals` | 100 | TuRBO 最大仿真次数 |
| `n_training_steps` | 50 | GP 训练步数 |
| `batch_size` | 1 | TuRBO 每轮候选点数 |
| `max_rl_iters` | 1500 | RL 最大迭代轮数 |
| `B` | 5 | K-means 聚类后的代表角数量 |
| `training_iters_per_epi` | 3 | 每轮 RL 更新次数 |
| `updating_batchsize` | 16 | 回放采样批大小 |
| `capacity` | 10000 | 每 corner 回放缓冲大小 |
| Actor 隐层 | 500-600-600-200 | 输出 sigmoid-0.5 归一化到 [-0.5, 0.5] |
| Critic 隐层 | 500-600-600-200 | 输入 action，输出 30 维（每 corner 一个 FoM 预测） |

---

## 11. 注意事项

- **仿真器返回顺序固定**：`[Gain, GBW, PM, Power]`，改动会导致 FoM 计算错误。
- **VDD 不参与 RL**：与 GainBoosting/Comparator 不同，本脚本 RL action 不含 VDD_CODE，VDD 由 corner 电压位决定（3.20/3.30/3.40）。
- **30 个 corner**：包含温度维度（-40/27°C），比 Bandgap（15 角，固定 27°C）多一倍。
- **seed 范围**：主循环 `range(2, num_seeds)` 跳过 seed 0、1，运行前确认符合预期。
- **并行仿真**：`simulate_corner_task` 在子进程调用，仿真器需进程安全（可 pickle）。
- **断点续跑**：TuRBO `.pkl` 与 RL 结果 CSV 存在时跳过/续接。
- **GPU**：`device` 自动选择 cuda/cpu；GP 在样本数 < 1024 时强制 CPU 训练。
