import random
import time
import importlib
import numpy as np
from scipy.stats import qmc

from A2C_Network_comparator import FOMCalculator, SPECS, is_failed_result
from generate_comparator import generate_initial_bounds_comparator
from progress_recorder import record_progress
from simulation_tracker import get_tracker, run_spectre_simulation

try:
    mutual_info_regression = importlib.import_module(
        "sklearn.feature_selection"
    ).mutual_info_regression
except Exception:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None


class InitialSampling_DataSet:
    def __init__(self, num_samples, bounds, seed, start_time):
        self.num_samples = num_samples
        self.bounds = np.array(bounds)
        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]
        self.adjusted_bounds = [b.copy() for b in bounds]
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

        self.dbx = []   # 存储所有设计参数
        self.dby = []   # 存储所有仿真结果
        self.dbfom = []     # 存储所有FOM值
        self.best_fom = -np.inf
        self.start_time = start_time
        self.simulation_times = 0
        self.initial_finish = False
        self.pvt_pool = [
            "001", "101", "201", "301", "401",
            "011", "111", "211", "311", "411",
            "021", "121", "221", "321", "421",
        ]  # 15个典型角点（固定温度中点，覆盖5个工艺x3个VDD）
        self.pvt_pointer = 0
        self.fom_calculator = FOMCalculator()

        # Parameter layout detection
        self.variable_start = 1 if len(self.bounds) > 0 and abs(self.bounds[0][0] - self.bounds[0][1]) < 1e-9 else 0
        self.transistor_start = self.variable_start
        self.num_transistors = 8    # 晶体管组数
        self.transistor_param_dims = self.num_transistors * 3  # [W, L, NF] * 8 = 24

        # 互信息相关配置 - 区分高/低影响特征（Top-10 vs 其余）
        self.high_impact_dims = []  # 高影响维度（top10）
        self.low_impact_dims = []   # 低影响维度（其余全部）
        self.mi_analysis_trigger = 30   # (可调50)每30次仿真进行一次互信息分析
        self.mi_counter = 0     # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本
        self.mi_score_target = []
        # 增强后期权重
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0   # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数

        # 样本搜索池
        self.seed_candidate_x = []  # 宽松种子候选（非正式质量样本）
        self.high_search_budget = 100  # 高影响局部开发仿真调用上限
        self.low_search_budget = 100   # 低影响多样性探索仿真调用上限

        # 正式质量样本计数（仅在 record_sample 入库时递增，避免循环内反复扫描）
        self.quality_sample_count = 0
        self.quality_early_stop_count = 200
        self.termination_reason = None

        # 分批纯 LHS：每批生成最多 30 个纯 LHS 候选，按顺序取用；批次耗尽后生成下一批
        self.lhc_batch_size = max(10, min(30, self.mi_analysis_trigger))
        self.lhc_regen_count = 0
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None     # 存储生成的超立方样本
        self.lhc_idx = 0    # 当前使用的超立方样本索引

    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        return len(self.bounds) - self.variable_start

    def _sync_simulation_times(self):
        """用 tracker 的初始采样相关阶段刷新本地计数（含失败/重试）。"""
        self.simulation_times = get_tracker().initial_sampling_count()

    def _simulate(self, pvt, x, phase):
        """唯一仿真入口：经 SimulationTracker 包装；进度 CSV 由父进程写一行。"""
        y = run_spectre_simulation(pvt, x, phase=phase)
        self._sync_simulation_times()
        print(f"====== 当前初始采样阶段仿真累计：{self.simulation_times} ======")
        record_progress(str(phase), [(pvt, y)])
        return y

    def sample_pvt(self):
        """从15个典型角点中轮转取样（非随机）。"""
        pvt = self.pvt_pool[self.pvt_pointer]
        self.pvt_pointer = (self.pvt_pointer + 1) % len(self.pvt_pool)
        return pvt

    def is_finger_dim(self, dim):
        """判断给定维度是否为离散变量维度（即手指数维度）"""
        if dim < self.transistor_start:
            return False
        if dim >= self.transistor_start + self.transistor_param_dims:
            return False
        return (dim - self.transistor_start) % 3 == 2

    def is_high_quality(self, y):
        """正式质量样本：Offset<=650、Power<=50、InputNoise<=30 且三者为正。

        仅表示正式达标，不等同于 seed_candidate，也不作为普通有效样本入库门槛。
        """
        vals = np.array(y, dtype=float).flatten()
        if vals.shape[0] < 3:
            return False
        offset, power, noise = vals[:3]
        if not np.all(np.isfinite([offset, power, noise])):
            return False
        if offset <= 0 or power <= 0 or noise <= 0:
            return False

        return (
            offset <= float(SPECS["Offset"]["bound"])
            and power <= float(SPECS["Power"]["bound"])
            and noise <= float(SPECS["InputNoise"]["bound"])
        )

    def quality_score(self, y):
        # 计算FOM值（统一走 FOMCalculator / compute_fom_components）
        return self.fom_calculator.get_fom(y)

    def is_valid_sample(self, y):
        """有效样本：仿真成功，可计算 FoM 并保存。"""
        return not is_failed_result(y)

    def is_seed_candidate(self, y):
        """宽松种子门槛：适合作为继续探索的种子，非正式质量样本。"""
        if not self.is_valid_sample(y):
            return False

        vals = np.array(y, dtype=float).flatten()
        if vals.shape[0] < 3:
            return False
        offset, power, noise = vals[:3]

        return (
            0.0 < offset <= 1.5 * float(SPECS["Offset"]["bound"])
            and 0.0 < power <= 1.5 * float(SPECS["Power"]["bound"])
            and 0.0 < noise <= 1.5 * float(SPECS["InputNoise"]["bound"])
        )

    def register_seed_candidate(self, x, y):
        """通过宽松门槛则登记为 seed_candidate（简单去重）。"""
        if not self.is_seed_candidate(y):
            return

        x_copy = np.asarray(x, dtype=float).copy()
        if not any(
            np.allclose(x_copy, old, rtol=1e-6, atol=1e-12)
            for old in self.seed_candidate_x
        ):
            self.seed_candidate_x.append(x_copy)
            print("样本已登记为 seed_candidate")

    def record_sample(self, x, y, fom):
        """保存一条有效样本到 dbx/dby/dbfom；正式达标时递增 quality_sample_count。"""
        self.dbx.append(np.asarray(x, dtype=float).copy())
        self.dby.append(np.asarray(y, dtype=float).copy())
        self.dbfom.append(float(fom))
        if self.is_high_quality(y):
            self.quality_sample_count += 1

    def calculate_mutual_info(self):
        """计算当前批次的互信息并加权保存，区分高/低影响维度（Top-10 vs 其余）"""
        if len(self.mi_x) < 2 or mutual_info_regression is None:
            return

        X = np.array(self.mi_x, dtype=float)
        y = np.array(self.mi_score_target, dtype=float)

        # 仿真失败会产生 NaN/Inf 分数；MI 仅在有效样本上计算，避免中断流程。
        valid_mask = np.isfinite(y)
        if X.ndim == 2 and len(valid_mask) == X.shape[0]:
            X = X[valid_mask]
            y = y[valid_mask]
        if len(y) < 2:
            print("互信息分析跳过：有效样本不足（过滤 NaN/Inf 后 < 2）")
            return

        mi_scores = mutual_info_regression(X, y, random_state=self.seed)

        current_weight = self.mi_weights[self.current_mi_index]
        weighted_scores = mi_scores * current_weight
        self.mi_score_history.append(weighted_scores)

        print(f"\n====== 第{self.current_mi_index + 1}次互信息分析（权重：{current_weight}）======")
        # 按 MI 降序：前 10 为高影响，其余全部为低影响（含末尾连续变量 c0；固定 VDD 不在此列）
        top_n = min(10, len(weighted_scores))
        sorted_indices_local = np.argsort(weighted_scores)[::-1]
        current_high_local = sorted_indices_local[:top_n]
        current_low_local = sorted_indices_local[top_n:]

        # map local dim -> global dim（+ self.variable_start）
        self.high_impact_dims = current_high_local + self.variable_start
        self.low_impact_dims = current_low_local + self.variable_start

        print(f"本次高影响维度（{len(self.high_impact_dims)}个）：{self.high_impact_dims}")
        print(f"本次低影响维度（{len(self.low_impact_dims)}个）：{self.low_impact_dims}")

        self.adjust_bounds(self.high_impact_dims, mi_scores)
        self.current_mi_index += 1

    def adjust_bounds(self, high_dims, current_scores_local):
        """动态调整高影响特征的参数边界"""
        print("\n====== 开始动态调整高影响特征的参数边界 ======")

        max_score = np.max(current_scores_local) if np.max(current_scores_local) != 0 else 1e-6
        norm_scores = current_scores_local / max_score

        base_width_weight = 0.3
        base_length_weight = 0.3
        base_finger_weight = 0.3
        base_cont_weight = 0.25
        min_adjust_ratio = 0.05
        max_cumulative_ratio = 0.6

        for dim in high_dims:
            if dim < self.variable_start:
                continue

            in_transistor_block = (
                self.transistor_start <= dim < self.transistor_start + self.transistor_param_dims
            )
            if in_transistor_block:
                # 0: Width, 1: Length, 2: Finger
                param_type = (dim - self.transistor_start) % 3
            else:
                param_type = None

            # local index for MI score
            local_dim = dim - self.variable_start
            if local_dim >= len(norm_scores):
                continue

            orig_low, orig_high = self.bounds[dim]
            curr_low, curr_high = self.adjusted_bounds[dim]
            orig_range = orig_high - orig_low
            if orig_range == 0:
                continue

            cumulative_ratio = (curr_low - orig_low) / (orig_range + 1e-12)
            if cumulative_ratio >= max_cumulative_ratio:
                print(f"特征{dim}已达最大调整幅度（{cumulative_ratio:.2%}），本次不调整")
                continue

            dim_score = norm_scores[local_dim] if local_dim < len(norm_scores) else 0.5
            adjust_weight = max(dim_score, min_adjust_ratio)

            if self.is_finger_dim(dim):
                adjust_ratio = base_finger_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [int(round(new_low)), int(round(curr_high))]
                print(
                    f"特征{dim}（finger）- 调整幅度：{adjust_ratio:.2%}，"
                    f"新边界：[{int(round(new_low))}, {int(round(curr_high))}]"
                )
            elif in_transistor_block and param_type == 1:
                adjust_ratio = base_length_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(
                    f"特征{dim}（length）- 调整幅度：{adjust_ratio:.2%}，"
                    f"新边界：[{new_low:.10f}, {curr_high:.10f}]"
                )
            elif in_transistor_block and param_type == 0:
                adjust_ratio = base_width_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(
                    f"特征{dim}（width）- 调整幅度：{adjust_ratio:.2%}，"
                    f"新边界：[{new_low:.10f}, {curr_high:.10f}]"
                )
            else:
                adjust_ratio = base_cont_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(
                    f"特征{dim}（cont）- 调整幅度：{adjust_ratio:.2%}，"
                    f"新边界：[{new_low:.10f}, {curr_high:.10f}]"
                )

        print("=========================================\n")

    def calculate_final_top_features(self):
        """计算最终高/低影响维度（Top-10 vs 其余）"""
        if len(self.mi_score_history) == 0:
            print("警告：互信息历史为空，无法计算高/低影响维度")
            return

        if len(self.mi_score_history) < len(self.mi_weights):
            print(f"提示：仅完成{len(self.mi_score_history)}次互信息分析，按当前可用结果计算影响维度")

        avg_scores = np.mean(self.mi_score_history, axis=0)
        sorted_local = np.argsort(avg_scores)[::-1]

        top_n = min(10, len(sorted_local))
        self.high_impact_dims = sorted_local[:top_n] + self.variable_start
        self.low_impact_dims = sorted_local[top_n:] + self.variable_start

        print("\n====== 最终互信息分析结果（加权平均）======")
        print(f"{len(self.mi_weights)}次分析的权重分别为：{self.mi_weights}")
        print(f"对FOM影响最大的{len(self.high_impact_dims)}个维度：{self.high_impact_dims}")
        print(f"对FOM影响较小的{len(self.low_impact_dims)}个维度：{self.low_impact_dims}")
        print(f"最佳FOM值：{self.best_fom:.4f}")
        print("==========================================")

    def clip(self, x):
        if isinstance(x, list):
            x = np.array(x, dtype=float)
        x = np.clip(x, self.lb, self.ub)

        # keep fixed VDD
        if self.variable_start == 1:
            x[0] = self.lb[0]

        # round all finger dims
        for dim in range(self.variable_start, len(x)):
            if self.is_finger_dim(dim):
                x[dim] = int(round(x[dim]))

        return x

    def generate_lhc_samples(self, num_samples):
        """按原始参数范围生成纯 LHS 样本，区分连续参数和整数 finger。"""
        samples = []
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = [3.30] if self.variable_start == 1 else []  # VDD固定
            param_idx = 0

            for dim in range(self.variable_start, len(self.bounds)):
                low, high = self.bounds[dim]
                u = lhc[i, param_idx]
                if self.is_finger_dim(dim):
                    # finger：原始范围内映射、四舍五入并裁剪为整数
                    val = int(round(low + u * (high - low)))
                    val = int(np.clip(val, low, high))
                else:
                    # 连续维度（W、L、c0）：low + u * (high - low)
                    val = float(low + u * (high - low))
                    val = float(np.clip(val, low, high))
                x.append(val)
                param_idx += 1

            samples.append(self.clip(np.array(x, dtype=float)))

        return samples

    def generate_one_sample(self):
        """分批纯LHS：批次耗尽时生成新批次，顺序返回下一个样本。"""
        if (
            self.lhc_samples is None
            or self.lhc_idx >= len(self.lhc_samples)
        ):
            self.lhc_samples = self.generate_lhc_samples(
                self.lhc_batch_size
            )
            self.lhc_idx = 0
            self.lhc_regen_count += 1
            print(
                f"[LHS] 新批次 size={self.lhc_batch_size} | "
                f"regen={self.lhc_regen_count}"
            )

        sample = self.lhc_samples[self.lhc_idx]
        self.lhc_idx += 1
        return sample

    def inject_prior_high_quality_samples(self):
        print("注入先验样本")
        raw_sample = [
            # 1. Input Pair (增大 gm 压噪声)
            3.0e-6, 60e-9, 12,    
            # 2. Tail (适度减小限制峰值电流)
            0.5e-6, 60e-9, 2,     
            # 3. N-Latch (瘦身寄生)
            0.5e-6, 60e-9, 2,     
            # 4. P-Latch 
            0.5e-6, 60e-9, 2,     
            # 5. Reset PMOS (瘦身寄生)
            0.5e-6, 60e-9, 1,     
            # 6. Load Switch
            0.5e-6, 60e-9, 1,     
            # 7. Output NMOS
            0.5e-6, 60e-9, 1,     
            # 8. Output PMOS
            0.5e-6, 60e-9, 1,     
            # 9. c0 锁死小电容
            60e-15                
        ]
        if self.variable_start == 1:
            raw_sample = [3.3] + raw_sample
        x = self.clip(np.array(raw_sample, dtype=float))
        pvt = self.sample_pvt()
        print("====== 开始仿真（人工先验）======")
        y = self._simulate(pvt, x.tolist(), phase="prior")
        if not self.is_valid_sample(y):
            print(f"先验样本仿真失败 | PVT={pvt} | 返回结果={y}")
            return
        fom = self.fom_calculator.get_fom(y)

        print(
            f"先验样本指标 | PVT={pvt} | "
            f"Offset={y[0]:.6f}, Power={y[1]:.6f}, InputNoise={y[2]:.6f}, FOM={fom:.6f}"
        )

        self.record_sample(x, y, fom)
        self.register_seed_candidate(x, y)
        self.append_best_y_and_fom(fom)

        print("注入完成")

    def append_best_y_and_fom(self, fom):
        """仅在 FoM 更高时更新 self.best_fom（日志读取）。"""
        if fom > self.best_fom:
            self.best_fom = fom

    def check_finish(self):
        """检查正式质量样本计数是否达到提前结束阈值。"""
        if self.quality_sample_count >= self.quality_early_stop_count:
            self.initial_finish = True
            self.termination_reason = "reached_quality_count"
            print(
                f"已找到{self.quality_sample_count}个正式质量样本"
                f"（阈值{self.quality_early_stop_count}），提前结束采样"
            )

    def get_top_fom_indices_and_dbx(self, top_n=10):
        """按 self.dbfom 降序取 Top-N 对应的 self.dbx。"""
        if len(self.dbfom) == 0:
            return []
        top_indices = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i] for i in top_indices]


    def _dedup_base_samples(self, samples):
        """简单去重基样本列表。"""
        unique = []
        for x in samples:
            x_arr = np.asarray(x, dtype=float)
            if not any(
                np.allclose(x_arr, old, rtol=1e-6, atol=1e-12)
                for old in unique
            ):
                unique.append(x_arr.copy())
        return unique

    def local_search_around_best(self):
        """高影响局部开发：最多 high_search_budget 次仿真调用。

        以高影响 Top-10 FoM 样本轮流为基样本；每次仅扰动约 10% 高影响维度；
        连续变量约 ±0.1% 相对扰动，finger ±1。失败调用也消耗预算。
        """
        if self.initial_finish:
            print("已提前结束，跳过高影响局部开发")
            return

        base_samples = self.get_top_fom_indices_and_dbx(top_n=10)
        if len(base_samples) == 0:
            print("无基础样本用于高影响局部开发")
            return

        if len(self.high_impact_dims) == 0:
            print("高影响维度为空，跳过高影响局部开发")
            return

        budget = self.high_search_budget
        print(
            f"\n====== 开始高影响局部开发"
            f"（预算{budget}次，约10%高影响维度，小步扰动）======"
        )

        ratio_val = 0.001  # ±0.1% 相对扰动
        finger_step = 1
        local_trials = 0
        base_idx = 0

        while local_trials < budget and not self.initial_finish:
            base_x = np.asarray(base_samples[base_idx % len(base_samples)], dtype=float)
            base_idx += 1
            local_trials += 1
            print(f"高影响搜索尝试 {local_trials}/{budget}（基样本#{(base_idx - 1) % len(base_samples) + 1}）：")

            new_x = base_x.copy()
            num_perturb = max(1, round(len(self.high_impact_dims) * 0.1))
            num_perturb = min(num_perturb, len(self.high_impact_dims))
            perturb_dims = np.random.choice(
                self.high_impact_dims, size=num_perturb, replace=False
            )
            print(f"本次扰动的高影响维度（{num_perturb}个）：{perturb_dims}")

            for dim in perturb_dims:
                if dim < self.variable_start:
                    continue
                val = new_x[dim]
                if self.is_finger_dim(dim):
                    delta = random.choice([-finger_step, finger_step])
                    new_x[dim] = val + delta
                else:
                    delta = random.uniform(-ratio_val, ratio_val) * max(abs(base_x[dim]), 1e-15)
                    new_x[dim] = val + delta
                new_x[dim] = np.clip(
                    new_x[dim],
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1],
                )

            new_x = self.clip(new_x)
            print("====== 开始仿真（高影响局部）======")

            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x.tolist(), phase="local_search")
            if not self.is_valid_sample(y):
                print(f"高影响局部仿真失败 | PVT={pvt}，消耗预算")
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)

            old_best_fom = self.best_fom
            self.append_best_y_and_fom(fom)
            if self.best_fom > old_best_fom:
                print(f"更新最佳FOM：{self.best_fom:.4f}")

            self.check_finish()

        print("高影响局部开发完成")

    def low_impact_exploration(self):
        """低影响多样性探索：最多 low_search_budget 次仿真调用。

        基样本 = 高影响 Top-10 FoM ∪ seed_candidate_x[:10]（去重后轮流）；
        每次从其余低影响维度随机选 min(4, max(1, round(0.15*n))) 个；
        连续变量均匀 ±10% 相对扰动，finger 随机 ±1 或 ±2。
        失败调用也消耗预算。
        """
        if self.initial_finish:
            print("已提前结束，跳过低影响多样性探索")
            return

        top_fom = self.get_top_fom_indices_and_dbx(top_n=10)
        seed_bases = list(self.seed_candidate_x[:10])
        base_samples = self._dedup_base_samples(list(top_fom) + seed_bases)
        if len(base_samples) == 0:
            print("无基础样本用于低影响多样性探索")
            return

        valid_low_dims = [
            dim for dim in self.low_impact_dims if dim >= self.variable_start
        ]
        if not valid_low_dims:
            print("无有效低影响维度，跳过低影响多样性探索")
            return

        budget = self.low_search_budget
        n_dims = len(valid_low_dims)
        num_perturb = min(4, max(1, round(0.15 * n_dims)))
        num_perturb = min(num_perturb, n_dims)

        print(
            f"\n====== 开始低影响多样性探索"
            f"（预算{budget}次，基样本{len(base_samples)}个，"
            f"每次扰动{num_perturb}/{n_dims}个低影响维度，±10%）======"
        )

        trials = 0
        base_idx = 0
        while trials < budget and not self.initial_finish:
            base_x = np.asarray(base_samples[base_idx % len(base_samples)], dtype=float)
            base_idx += 1
            trials += 1
            print(
                f"低影响探索尝试 {trials}/{budget}"
                f"（基样本#{(base_idx - 1) % len(base_samples) + 1}）："
            )

            new_x = base_x.copy()
            perturb_dims = np.random.choice(
                valid_low_dims, size=num_perturb, replace=False
            )
            print(f"本次扰动的低影响维度（{num_perturb}个）：{perturb_dims}")

            for dim in perturb_dims:
                if self.is_finger_dim(dim):
                    delta = random.choice([-2, -1, 1, 2])
                    new_x[dim] = new_x[dim] + delta
                else:
                    # 均匀 ±10% 相对扰动（W、L、末尾 c0 等）
                    ratio = random.uniform(-0.10, 0.10)
                    new_x[dim] = new_x[dim] * (1.0 + ratio)
                new_x[dim] = np.clip(
                    new_x[dim],
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1],
                )

            new_x = self.clip(new_x)
            print("====== 开始仿真（低影响探索）======")

            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x.tolist(), phase="noise")
            if not self.is_valid_sample(y):
                print(f"低影响探索仿真失败 | PVT={pvt}，消耗预算")
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)

            old_best_fom = self.best_fom
            self.append_best_y_and_fom(fom)
            if self.best_fom > old_best_fom:
                print(f"更新最佳FOM：{self.best_fom:.4f}")

            if self.is_high_quality(y):
                print(
                    f"低影响探索找到正式质量样本，"
                    f"offset={y[0]:.4f}, power={y[1]:.4f}, noise={y[2]:.4f}"
                )

            self.check_finish()

        print("低影响多样性探索完成")

    def print_all_high_quality_samples(self):
        """打印所有正式质量样本的详细信息"""
        print("\n\n====== 所有正式质量样本汇总 ======")
        high_quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if self.is_high_quality(y):
                high_quality_samples.append((i + 1, x, y, fom))

        if not high_quality_samples:
            print("未找到正式质量样本")
            return

        print(f"共找到{len(high_quality_samples)}个正式质量样本：")
        for idx, x, y, fom in high_quality_samples:
            offset, power, noise = y[0], y[1], y[2]
            print(f"\n样本ID: {idx}")
            print(f"性能指标: offset={offset:.4f}, power={power:.4f}, noise={noise:.4f}")
            print(f"FOM值: {fom:.4f}")
            if self.variable_start == 1:
                print(f"VDD: {x[0]}V")

            print("关键晶体管参数（高影响维度）:")
            for dim in self.high_impact_dims:
                if dim < self.transistor_start or dim >= self.transistor_start + self.transistor_param_dims:
                    continue

                param_type = (dim - self.transistor_start) % 3
                transistor_idx = (dim - self.transistor_start) // 3
                param_name = ["宽度", "长度", "指数量"][param_type]
                print(f"  晶体管{transistor_idx} {param_name}: {x[dim]}")

        print("\n======================================")


    def generate_initial_samples(self):
        print(
            f"开始生成 comparator 初始数据，主LHS需{self.num_samples}条有效样本，"
            f"最多{len(self.mi_weights)}次互信息分析；"
            f"随后高影响≤{self.high_search_budget}、低影响≤{self.low_search_budget}"
        )
        self.inject_prior_high_quality_samples()
        # 主 LHS 有效样本计数（不含人工先验、高低维搜索）
        simulation_times = 0

        while simulation_times < self.num_samples and not self.initial_finish:
            x = self.generate_one_sample()
            print("\n====== 开始仿真（主LHS）======")

            pvt = self.sample_pvt()
            y = self._simulate(pvt, x.tolist(), phase="initial_lhs")
            if not self.is_valid_sample(y):
                print(
                    f"主LHS有效样本进度{simulation_times}/{self.num_samples} | "
                    f"仿真失败 | PVT={pvt} | 返回结果={y}"
                )
                continue

            score = self.quality_score(y)
            fom = self.fom_calculator.get_fom(y)
            print(
                f"主LHS有效样本{simulation_times + 1}/{self.num_samples} | PVT={pvt} | "
                f"FOM={fom:.4f} | offset={y[0]:.6f}, power={y[1]:.6f}, noise={y[2]:.6f}"
            )

            self.record_sample(x, y, fom)
            self.register_seed_candidate(x, y)
            self.append_best_y_and_fom(fom)

            if self.is_high_quality(y):
                print(
                    f"主LHS有效样本{simulation_times + 1}被判定为正式质量样本 | "
                    f"offset={y[0]:.6f}, power={y[1]:.6f}, noise={y[2]:.6f}"
                )

            self.check_finish()

            # MI：权重轮次用完后停止新分析，但继续 LHS
            if self.current_mi_index < len(self.mi_weights):
                if np.isfinite(score):
                    self.mi_x.append(x[self.variable_start:].copy())
                    self.mi_score_target.append(score)
                    self.mi_counter += 1
                else:
                    print(f"样本{self.simulation_times}分数无效（NaN/Inf），跳过互信息统计")

                if self.mi_counter >= self.mi_analysis_trigger:
                    self.calculate_mutual_info()
                    self.mi_counter = 0
                    self.mi_x = []
                    self.mi_score_target = []
            elif self.mi_counter > 0 or len(self.mi_x) > 0:
                # 权重已用尽：清空残留 MI 缓冲，避免误触发
                self.mi_counter = 0
                self.mi_x = []
                self.mi_score_target = []

            simulation_times += 1
            print(
                f"当前主LHS有效样本：{simulation_times}/{self.num_samples}，"
                f"互信息轮次：{self.current_mi_index}/{len(self.mi_weights)}，"
                f"互信息触发计数：{self.mi_counter}"
            )

            if self.initial_finish:
                print("正式质量样本已达200，提前结束主LHS阶段")
                break

        if not self.initial_finish and simulation_times >= self.num_samples:
            self.termination_reason = "reached_sample_budget"

        # 初始采样后：汇总 MI，再按需进入高低维阶段
        self.calculate_final_top_features()

        if not self.initial_finish:
            self.local_search_around_best()
        else:
            print("已因正式质量样本达标提前结束，跳过高影响局部开发")

        if not self.initial_finish:
            self.low_impact_exploration()
        else:
            print("已因正式质量样本达标提前结束，跳过低影响多样性探索")

        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳FOM：{self.best_fom:.4f}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"termination_reason={self.termination_reason}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )
        self.print_all_high_quality_samples()

        high_quality_samples = []
        for x, y in zip(self.dbx, self.dby):
            if self.is_high_quality(y):
                high_quality_samples.append(x.tolist())

        if len(high_quality_samples) >= 50:
            return high_quality_samples

        top_n = min(200, len(self.dbx))
        idx = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i].tolist() for i in idx]


if __name__ == "__main__":
    bounds = generate_initial_bounds_comparator()
    sampler = InitialSampling_DataSet(300, bounds, seed=0, start_time=time.time())
    samples = sampler.generate_initial_samples()
    print(f"returned samples: {len(samples)}")
