# PVTSizing_vco —— VCO（压控振荡器）电路 PVT 尺寸自动优化

`PVTSizing_vco.py` 是一个用于 **压控振荡器（VCO）电路** 的 **PVT（Process / Voltage / Temperature）鲁棒性尺寸自动优化** 脚本。它采用「**TuRBO 贝叶斯初始化采样 + RL（Actor-Critic + PCGrad）多角优化**」两阶段流程，在多个 PVT corner 下同时优化 **相位噪声（PhaseNoise）、输出摆幅（OutputSwing）、功耗（Power）** 三个指标。

> 本脚本与其它同框架脚本相比有几处显著差异：① VCO 仿真器通过**内存加载 + 网表路径重定向**方式调用，运行前需先通过**预检（preflight）**；② 引入 **PaperScore 加权得分** 与 **约束优先奖励** 两套 FoM；③ 针对 VDD=2.0V 高功耗 corner 做了**功耗感知的 corner 注入**；④ 更灵活的全 PVT 触发策略。

---

## 1. 整体结构

| 模块 | 类/函数 | 作用 |
|------|---------|------|
| 网表/仿真器加载 | `_prepare_runtime_netlist` / `_load_vco_simulator_in_memory` | 复制网表、替换模型 include、内存 exec 仿真器源码 |
| 预检 | `preflight_vco_simulator` | 优化前跑一次已知标称设计，失败即中止 |
| 仿真接口 | `pvtf_vco_circuit` | 外部导入的 VCO 仿真器，返回 3 个指标 |
| 得分/FoM | `compute_paper_score_*` / `calc_constraint_FoM` / `calc_FoM` | PaperScore 与约束优先奖励 |
| GP 代理模型 | `Gaussian_Process` / `MultiGaussianProcess` / `train_gp` | 3 输出高斯过程（Matérn 2.5 + ARD） |
| Pareto 搜索 | `MyProblem` / `CreatePF` | 在 GP 上跑 NSGA-II 生成候选点 |
| TuRBO | `Turbo1_new` | 可信域贝叶斯优化 |
| RL 网络 | `Actor` / `Critic` | 演员-评论家网络 |
| RL 智能体 | `Agent` | PCGrad 多任务梯度投影、corner 剪枝 |
| corner 管理 | `generate_PVT_conbination_vco` / `K_means_cluster` / `inject_power_focus_corners` | 30 角生成、聚类、高功耗角注入 |
| 主流程 | `main` | TuRBO → RL 全流程 |

**两阶段流程：**

```
预检仿真器 ──► TuRBO（典型角，聚焦 FoM）──► 初始设计点 ──► RL（多 corner + 高功耗角注入）──► 全 PVT 验证 ──► 最优设计
```

---

## 2. 设计变量与参数空间

VCO 有 **13 个晶体管**，每个由 `(W, L, NF)` 三参数描述，**无额外连续参数、无 VDD 变量**。

| 变量 | 说明 |
|------|------|
| `VAR_DIM = 39` | 13 组 `(W, L, NF)` |
| 布局 | `[w1,l1,f1, w2,l2,f2, ..., w13,l13,f13]` |
| 离散变量 | finger（NF），索引 `3*i + 2`（`i=0..12`），取整到 `FINGER_RANGE = [1, 30]` |

### VDD / 温度

VDD 和温度**都不在 action 里**，而是由 corner 字符串的第 2、3 位决定（在 `pvtf_vco_circuit` 内部解析）：

```python
VDD_VALUES  = {0: 1.6, 1: 1.8, 2: 2.0}   # corner 第2位
TEMP_VALUES = {0: -40, 1: 27}            # corner 第3位
```

---

## 3. 仿真接口（特殊：内存加载）

```python
SIMULATOR_DIR = "/home/wjfan/PVT_demo/simulator"
from pvtf_vco import pvtf_vco_circuit   # 通过 _load_vco_simulator_in_memory 加载
```

**加载机制**（与其它脚本不同）：
1. `_prepare_runtime_netlist()` 复制原始网表 `vco.scs`，把其中的 `toplevel.scs` include 替换为 `VCO_ABS_MODEL`（可用环境变量覆盖），写入运行期副本。
2. `_load_vco_simulator_in_memory()` 读入 `pvtf_vco.py` 源码，用正则**在内存中重定向** `NETLIST_ORIG` / `PROCESS_DIR` / `ABS_MODEL` 三个路径常量，再 `exec` 到临时模块——**不改动磁盘上的原文件**。
3. 导出 `pvtf_vco_circuit`。

**调用约定：**

```python
perf = pvtf_vco_circuit(corner_str, wlf_values)
# perf = [PhaseNoise(dBc/Hz), OutputSwing(Vpp), Power(mW)]
```

返回顺序必须是 **`[PhaseNoise, OutputSwing, Power]`**，对应 `perf_names = ["PhaseNoise", "OutputSwing", "Power"]`。

**无效结果判定**：`is_invalid_perf` 把 `None`、非有限值、`[0,0,0]`、`[0,0,1e6]` 都判为无效（对应 Spectre 执行失败 / 提取失败）。

---

## 4. 指标约束与三套 FoM

三个指标中：**PhaseNoise 越负越好，OutputSwing 越大越好，Power 越小越好**。

### 4.1 约束

| 指标 | 方向 | 宽松（loose） | 严格（tight） |
|------|------|--------------|--------------|
| PhaseNoise | ≤（越负越好） | ≤ -90 dBc/Hz | ≤ -92 dBc/Hz |
| OutputSwing | ≥ | ≥ 2.5 Vpp | ≥ 2.7 Vpp |
| Power | ≤ | ≤ 3 mW | ≤ 2.7 mW |

### 4.2 三套 FoM（用途不同，勿混淆）

1. **`compute_paper_score_single`**（PaperScore，0~1 越大越好，**用于记录**）
   加权指数惩罚项：`0.25·s_pn + 0.15·s_sw + 0.60·s_pw`（功耗权重最大）。无效结果得 0。

2. **`calc_constraint_FoM`**（约束违反 FoM，**用于结果报告**）
   归一化违反量 `r`，`r>=0 → 0.2`，否则 `r`。

3. **`calc_FoM`**（约束优先奖励，**用于 RL 训练**）
   - 无效结果 → `-1.0`
   - 违反约束（`r < 0`）→ `r`，且对**功耗超限**追加额外惩罚 `POWER_EXTRA_PENALTY = 0.8`
   - 满足约束 → `0.15 + 0.05 * paper_score`（正区间用 PaperScore 区分可行点）

---

## 5. PVT corner 与状态向量

corner 用 3 位字符串 `"ijk"` 表示：

- 第 1 位 `i` = **Process**（0~4，tt/ss/ff/sf/fs）
- 第 2 位 `j` = **VDD**（0/1/2 → 1.6/1.8/2.0 V）
- 第 3 位 `k` = **Temp**（0/1 → -40/27 °C）

`generate_PVT_conbination_vco()` 生成 **30 个 corner**（5 × 3 × 2）。

### 状态向量（`get_state`，7 维）

```
[ process 的 5 维 onehot, v_norm, t_norm ]
```

`v_norm`、`t_norm` 均为真实归一化值。

---

## 6. 算法流程详解

### 6.1 预检（preflight）

优化开始前，用一组**标称参考设计**（`REFERENCE_DESIGN`）在典型角 `"011"` 跑一次仿真；若返回 `[0,0,0]` 立即抛异常并提示检查 `vco_sim_runtime/runs` 下的 Spectre 日志、`VCO_ABS_MODEL` 与网表路径。目的是避免把成千上万次无效仿真误当成"优化平台期"。

### 6.2 第一阶段：TuRBO（典型角，聚焦 FoM）

1. **LHS 采样** 生成 `n_init` 个初始点（finger 取整）。
2. 训练 **3 输出 GP**，输出标准化。
3. 可信域中心取 **当前 FoM 最高点**（平局时按更低功耗、更低相位噪声、更高摆幅排序）。
4. ARD 长度尺度**对所有 GP 输出取平均**后缩放可信域。
5. 在 GP 上跑 **NSGA-II**：3 目标 `[Power, PhaseNoise, -OutputSwing]`（Power 放首位），无约束。
6. 仿真候选点 → 更新 GP → 按 FoM 改进情况**扩张/收缩**可信域（`_adjust_length` 基于 `_score`，即 `calc_FoM(tight=False)`）。
7. 若初始样本全部无效则抛异常终止。

### 6.3 第二阶段：RL（Actor-Critic + PCGrad + 高功耗角注入）

1. **Warm-start**：取 TuRBO 结果中奖励最高的前 `warm_start_top_k=20` 个设计，在全部 30 角上仿真。
2. **每轮迭代**：
   - **K-means 聚类** + **`inject_power_focus_corners`**：强制把 VDD=2.0V 的高功耗 corner 轮转注入每个代表角集合（`mandatory_slots=3`），防止 RL 忽略高功耗 PVT。
   - **Actor 提议** 生成 action，finger 取整。
   - **Critic 辅助剪枝**：预测改进数量，结合 `pruning()` 阈值 `beta_used` 选候选。
   - **并行仿真** 代表角。
   - **更新 P / PA**。
   - **PCGrad 更新**（Critic×3、Actor×1）。
   - **全 PVT 触发**（多策略）：代表角全满足 tight / 全满足 loose / reduced 最差 PaperScore 足够好且功耗不超 / 周期性检查；上限 `MAX_FULL_PVT_CHECKS = 30`。
3. 全 PVT 通过且 PaperScore 更优（或功耗更低）则记录最优设计到 CSV 与 `.pkl`。

---

## 7. 输出文件

| 路径 | 内容 |
|------|------|
| `output_dir`（默认 `/home/wjfan/PVT_demo/Baseline/PVTSizing_results_vco`） | TuRBO `.pkl`、结果/汇总/best `.pkl` |
| `fom_output_dir`（默认 `/home/wjfan/PVT_demo/Baseline/PVTSizing_vco_Fom`） | 每 seed 的 FoM 记录与候选汇总 |

### 文件说明

- **`turbo_seed_X_vco_X_fX.pkl`**：TuRBO 的 `(X, fX)`，`X` 形状 `(N, 39)`、`fX` 形状 `(N, 3)`。已存在且含有效样本则直接加载（缓存点不计入新仿真数）。
- **`seed_X_vco_results.csv`**：Comparator 风格，仅记录**被接受的最优全 PVT 候选**，列含 `PhaseNoise/OutputSwing/Power/FoM_Loose/Action_Raw` 等。
- **`seed_X_best_vco.pkl`**：最优设计的完整数据（设计向量、全角性能、PaperScore、运行时间等）。
- **`seed_X_vco_fom_record.csv`**：**每次仿真一行**，含 PaperScore 分量 `s_pn/s_sw/s_pw`、`FoM(PaperScore)`、`Constraint_FoM_Loose`、`Constraint_Satisfied`、`Valid_Simulation` 等；`Stage` 取 `TURBO/WARM_START/RL_REDUCED/FULL_PVT`。
- **`seed_X_vco_candidate_summary.csv`**：**设计级**进度（Min/Mean PaperScore、Loose/Tight 满足数、高 VDD 最差功耗等）。
- **`summary_all_seeds.csv`**：所有 seed 汇总（Best_Min_PaperScore、Worst_PhaseNoise/Power、Total_Simulations 等）。

---

## 8. 依赖环境

- Python 3.7+
- `numpy`、`pandas`
- `torch`、`gpytorch`
- `pymoo`（NSGA-II）
- 外部模块：`generate_vco`（bounds 生成）、`pvtf_vco`（仿真器，内存加载）
- **外部文件**：VCO 网表 `vco.scs`、模型文件 `toplevel.scs`（路径可用环境变量 `VCO_ABS_MODEL` 覆盖）

---

## 9. 如何使用

### 9.1 直接运行

```bash
export VCO_ABS_MODEL=/actual/path/to/toplevel.scs   # 可选，覆盖模型路径
python PVTSizing_vco.py
```

`__main__` 中调用 `main(num_seeds=1)`。注意主循环是 `for seed in range(7, 8)`，**实际只跑 seed 7**。

### 9.2 自定义参数运行

```python
from PVTSizing_vco import main

main(
    num_seeds=1,          # 实际跑 seed 7（range(7,8) 固定）
    n_init=20,            # TuRBO 初始采样点
    max_evals=100,        # TuRBO 最大仿真次数
    max_rl_iters=1500,    # RL 最大迭代轮数
    output_dir="/your/output/dir",
    fom_output_dir="/your/fom/dir",
    warm_start_top_k=20,  # warm-start 设计数
    reduced_corner_num=5, # 代表角数量
    max_workers=1,        # 并行 worker 数
)
```

### 9.3 运行前必改的配置

1. **仿真器/网表/模型路径**：`SIMULATOR_DIR`、`VCO_NETLIST_PATH`、`VCO_PROCESS_DIR`、`VCO_ABS_MODEL`（建议用环境变量 `VCO_ABS_MODEL` 覆盖）
2. **bounds 路径**：`BOUND_DIR`
3. **输出目录**：`main(...)` 的 `output_dir` / `fom_output_dir`
4. **约束/权重目标**：`cons_loose` / `cons_tight`、`PAPER_SCORE_WEIGHTS/TARGETS/SCALES`、`POWER_EXTRA_PENALTY`

---

## 10. 关键超参数

| 参数 | 值 | 说明 |
|------|----|----|
| `n_init` | 20 | TuRBO 初始采样点 |
| `max_evals` | 100 | TuRBO 最大仿真次数 |
| `n_training_steps` | 50 | GP 训练步数 |
| `max_rl_iters` | 1500 | RL 最大迭代轮数 |
| `reduced_corner_num` (B) | 5 | K-means 聚类代表角数量 |
| `mandatory_slots` | 3 | 每轮强制注入的高 VDD corner 数 |
| `MAX_FULL_PVT_CHECKS` | 30 | 全 PVT 验证次数上限 |
| `training_iters_per_epi` | 3 | 每轮 RL 更新次数 |
| `updating_batchsize` | 16 | 回放采样批大小 |
| `capacity` | 10000 | 每 corner 回放缓冲大小 |
| Actor/Critic 隐层 | 500-600-600-200 | Actor 输出 sigmoid-0.5 归一化到 [-0.5, 0.5] |

---

## 11. 注意事项

- **仿真器返回顺序固定**：`[PhaseNoise, OutputSwing, Power]`，改动会导致 FoM 计算错误。
- **PhaseNoise 方向**：越负越好，约束用 `≤`（如 `≤ -90 dBc/Hz`），注意符号方向。
- **三套 FoM 勿混淆**：记录用 PaperScore（0~1）、结果报告用 `calc_constraint_FoM`（0.2/负值）、RL 训练用 `calc_FoM`（-1.0/负值/0.15+0.05·PS）。
- **无效仿真防护**：`is_invalid_perf` 拦截 `[0,0,0]`/`[0,0,1e6]`；预检失败会直接抛异常。
- **VDD=2.0V 高功耗**：脚本针对该 corner 做了功耗感知注入与额外惩罚，是全 PVT 失败的主要来源。
- **seed 范围**：主循环 `range(7, 8)` 只跑 seed 7，运行前确认是否符合预期。
- **并行仿真**：`simulate_corner_task_vco` 在子进程调用，VCO 仿真器需进程安全；默认 `max_workers=1`。
- **GPU**：`device` 自动选择 cuda/cpu；GP 在样本数 < 1024 时强制 CPU 训练。
