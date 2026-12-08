import numpy as np
import random
import sys
import time
from scipy.stats import qmc  # 用于超立方采样
from A2C_Network_gainboosting import (
    FOMCalculator,
    SPECS,
    is_failed_result,
    is_formally_feasible,
)
from generate_gainboosting import generate_initial_bounds_gainboosting
from simulation_tracker import get_tracker, run_spectre_simulation
from progress_recorder import record_progress

try:
    from sklearn.feature_selection import mutual_info_regression
except ImportError:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None

# 正式算法路径一律经 SimulationTracker；勿直接调用 pvtf_gainboosting_circuit。
simulate_function = lambda pvt, x: run_spectre_simulation(pvt, x, phase="unknown")
calculate_FOM = lambda y: FOMCalculator().get_fom(y)

wlf_raw = [
        3.3,
        # [1-2] C_load (wc1, lc1)
        40e-6, 100e-6,
        # [3-4] C_comp_OP2 (wc2, lc2)
        40e-6, 45e-6,
        # [5-6] C_comp_OP1 (wc3, lc3)
        40e-6, 45e-6,
        # w1..w27 默认值 (与最新网表 / generate_gainboosting 一致)
        8.095e-6, 2.2e-6, 10,   # w1
        6.6e-6, 2.2e-6, 8,      # w2
        26.4e-6, 2.2e-6, 4,     # w3
        6.6e-6, 2.2e-6, 4,      # w4
        5e-6, 2.2e-6, 10,       # w5
        12.5e-6, 2.2e-6, 4,     # w6
        7.5e-6, 2.2e-6, 4,      # w7
        10.15e-6, 2.2e-6, 2,    # w8
        10.15e-6, 2.2e-6, 1,    # w9
        5.1e-6, 2.2e-6, 4,      # w10
        10.15e-6, 2.2e-6, 4,    # w11
        10.15e-6, 2.2e-6, 3,    # w12
        30.4e-6, 2.2e-6, 1,     # w13
        10.92e-6, 2.2e-6, 1,    # w14
        6.6e-6, 2.2e-6, 8,      # w15
        5.1e-6, 2.2e-6, 4,      # w16
        10.15e-6, 2.2e-6, 1,    # w17
        6.6e-6, 2.2e-6, 4,      # w18
        6.6e-6, 2.2e-6, 4,      # w19
        6.6e-6, 2.2e-6, 4,      # w20
        10.15e-6, 2.2e-6, 1,    # w21
        10.15e-6, 2.2e-6, 1,    # w22
        8.095e-6, 2.2e-6, 10,   # w23
        6.6e-6, 2.2e-6, 8,      # w24
        6.6e-6, 2.2e-6, 4,      # w25
        10.15e-6, 2.2e-6, 2,    # w26
        10.15e-6, 2.2e-6, 1,    # w27
]

# InitialSampling_DataSet.simulation_times：
#   与 SimulationTracker 初始采样阶段（prior/initial_lhs/local_search/noise）同步；
#   每次单角点评估尝试（含失败）计 1；主 LHS 的 300 为有效结果数（失败不占 300）。
#   勿再手工 simulation_times += 1；由 Coordinator 经 initial_sampling_simulation_count 持久化。
class InitialSampling_DataSet:
    def __init__(self, num_samples, bounds, seed, start_time):
        """
        start_time: seed 全流程起点（pipeline_start_time），用于打印流程累计耗时。
        """
        self.num_samples = num_samples  # 总采样数量
        self.bounds = np.array(bounds)  # 原始参数边界
        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]
        self.adjusted_bounds = [b.copy() for b in bounds]  # 动态调整的边界
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

        self.dbx = []  # 存储所有设计参数
        self.dby = []  # 存储所有仿真结果
        self.dbfom = []  # 存储所有FOM值
        self.best_fom_list = []
        self.best_fom = -np.inf
        self.constraint_time = 0
        self.initial_finish = False
        self.pvt_fixed = '011'  # 高/低影响搜索固定代表角点
        # 五个代表性角点：主 LHS / 先验经 sample_pvt() 轮转，每候选只仿真一个
        self.pvt_screen_list = ['011', '001', '021', '111', '211']
        self.pvt_pointer = 0
        self.best_y = np.array([10, 10, 10, 10])  # 初始极端值
        self.all_best_y_save = []
        self.all_best_fom_save = []
        # 正式约束唯一来源 SPECS：Gain>=80, GBW>=5, 60<=PM<=120, Power<=2500
        self.constraint = {
            "gain_min": float(SPECS['Gain']['bound']),
            "gbw_min": float(SPECS['GBW']['bound']),
            "pm_min": float(SPECS['PM']['min']),
            "pm_max": float(SPECS['PM']['max']),
            "power_max": float(SPECS['Power']['bound']),
        }
        self.best_target_performance = 10
        self.times = []
        self.start_time = start_time
        self.num_transistors = 27  # 晶体管组数 (w1..w27)
        self.cap_param_dim = 6     # C_load(2)+C_comp_OP2(2)+C_comp_OP1(2)
        self.trans_start = 1 + self.cap_param_dim  # 全向量中晶体管起始下标(含VDD后)
        self.simulation_times = 0  # 与 tracker 初始采样阶段同步（含失败）
        self.fom_calculator = FOMCalculator()

        # 单阶段预算：主 LHS 有效样本 + 高/低影响搜索单角点调用上限
        self.main_lhs_budget = int(num_samples)  # 正常上限 300（有效样本；失败不占）
        self.high_search_budget = 100  # 高影响局部开发：最多 100 次单角点调用
        self.low_search_budget = 100   # 低影响多样性探索：最多 100 次单角点调用

        # 互信息相关配置 - 区分高/低影响特征（一份历史贯穿单阶段 300 有效 LHS，中途不重置）
        # MI 特征列 0..86 对应完整设计向量维 1..87（完整向量 88 维，排除固定 VDD=0）
        self.mi_feature_dim = self.cap_param_dim + 3 * self.num_transistors  # 87
        self.high_impact_dims = []  # 高影响维度（top10，完整向量索引）
        self.low_impact_dims = []   # 低影响维度（其余 77，完整向量索引）
        self.mi_analysis_trigger = 30  # 每30个有效样本触发一次分析
        self.mi_counter = 0  # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本（不含 VDD，87 维）
        self.mi_score_target = []  # MI 目标为本次单角点 FoM
        # 增强后期权重（最多 10 次分析）
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0  # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数（全程累积）
        self.bounds_adjust_history = []  # 边界调整历史记录

        # gain / 种子相关
        self.near_target_x = []  # 接近gain>0的样本
        self.elite_x = []  # 精英样本池
        self.near_target_threshold = -5
        self.elite_threshold = -1
        self.best_gain = -np.inf
        self.best_gain_x = None

        # 活动候选池：仅 seed_candidate（宽松种子，非正式质量样本）
        self.seed_candidate_x = []
        self.quality_sample_count = 0
        self.quality_early_stop_count = 200
        self.termination_reason = None

        # 宽松探索种子门槛；正式可行请用 is_formally_feasible()/SPECS。
        self.seed_constraints = {
            "gain_min": 30.0,
            "gbw_min": 2.5,
            "pm_min": 25.0,
            "pm_max": 150.0,
            "power_max": 7500.0,
        }

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None  # 存储生成的超立方样本
        self.lhc_idx = 0  # 当前使用的超立方样本索引

    def quality_score(self, y):
        return self.fom_calculator.get_fom(y)

    def sample_pvt(self):
        """从五个代表性角点中轮流取样（非随机）。"""
        pvt = self.pvt_screen_list[self.pvt_pointer]
        self.pvt_pointer = (self.pvt_pointer + 1) % len(self.pvt_screen_list)
        return pvt

    def _sync_simulation_times(self):
        """用 tracker 的初始采样相关阶段刷新本地计数（含失败）。"""
        self.simulation_times = get_tracker().initial_sampling_count()

    def _simulate(self, pvt, x, phase):
        """唯一仿真入口：经 SimulationTracker 包装；进度 CSV 由父进程写一行。"""
        y = run_spectre_simulation(pvt, x, phase=phase)
        self._sync_simulation_times()
        print(f"====== 当前初始采样阶段仿真累计：{self.simulation_times} ======")
        record_progress(str(phase), [(pvt, y)])
        return y

    def simulate_single_corner(self, pvt, x, phase="unknown"):
        """兼容旧调用；正式路径请传明确 phase。"""
        return self._simulate(pvt, x, phase=phase)

    def is_valid_sample(self, y):
        """valid_sample：可解析且非仿真失败即可入库，不要求满足 SPECS。"""
        return not is_failed_result(y)

    def is_seed_candidate(self, y):
        """宽松探索种子门槛；不能替代 is_formally_feasible()/SPECS。"""
        if not self.is_valid_sample(y):
            return False
        gain, gbw, pm, power = [float(v) for v in y[:4]]
        c = self.seed_constraints
        return (
            gain >= c["gain_min"]
            and gbw >= c["gbw_min"]
            and c["pm_min"] <= pm <= c["pm_max"]
            and 0.0 < power <= c["power_max"]
        )

    def register_seed_candidate(self, x, y):
        """通过宽松门槛则登记为 seed_candidate（简单去重；不增加质量计数）。"""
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
        """保存有效样本副本；更新 best_fom/best_y；正式可行则质量计数 +1。"""
        self.dbx.append(np.asarray(x, dtype=float).copy())
        self.dby.append(np.asarray(y, dtype=float).copy())
        fom_val = float(fom)
        self.dbfom.append(fom_val)

        if fom_val > self.best_fom:
            self.best_fom = fom_val
            self.best_y = np.asarray(y, dtype=float).copy()
            self.best_fom_list.append(fom_val)
            self.all_best_y_save.append(self.best_y.copy())
            self.all_best_fom_save.append(fom_val)

        if is_formally_feasible(y):
            self.quality_sample_count += 1

    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        # VDD固定，电容参数(6) + 晶体管参数(27*3)
        return self.cap_param_dim + 3 * self.num_transistors

    def _mi_feature_to_full_dim(self, mi_indices):
        """MI 特征列 0..86 → 完整设计向量维 1..87（排除固定 VDD=0）。"""
        return (np.asarray(mi_indices, dtype=int) + 1).tolist()

    def calculate_mutual_info(self):
        """计算当前批次互信息并加权保存；Top10 高影响 + 其余低影响；MI 目标为本次单角点 FoM。

        mi_x 为 87 维（完整向量 [1:]）；分组结果保存完整设计向量索引。
        MI 历史追加到 mi_score_history，中途不重置。
        """
        if len(self.mi_x) < 2 or mutual_info_regression is None:
            return

        X = np.array(self.mi_x, dtype=float)
        target = np.array(self.mi_score_target, dtype=float)

        if X.ndim != 2 or X.shape[1] != self.mi_feature_dim:
            print(
                f"警告：MI 特征维数异常（期望 {self.mi_feature_dim}，"
                f"实际 {None if X.ndim != 2 else X.shape[1]}），跳过本次分析"
            )
            return

        mi_scores = mutual_info_regression(
            X,
            target,
            random_state=self.seed,
        )

        current_weight = self.mi_weights[self.current_mi_index]
        weighted_scores = mi_scores * current_weight
        self.mi_score_history.append(weighted_scores)

        print(f"\n====== 第{self.current_mi_index + 1}次互信息分析（权重：{current_weight}）======")
        print(
            f"映射：MI 特征列 0..{self.mi_feature_dim - 1} ↔ "
            f"完整向量维 1..{self.mi_feature_dim}（VDD=0 不参与）"
        )
        top_n = 10  # 高影响维度数量

        # 按 MI 分数降序；结果转为完整设计向量索引（不含 VDD）
        sorted_mi = np.argsort(weighted_scores)[::-1]
        sorted_full = self._mi_feature_to_full_dim(sorted_mi)

        current_high = sorted_full[:top_n]
        current_low = sorted_full[top_n:]  # 其余全部 77 维

        print(f"本次高影响维度（top{top_n}，完整索引）：{current_high}")
        print(f"本次低影响维度（其余{len(current_low)}个，完整索引）：{current_low}")

        self.adjust_bounds(current_high, mi_scores)
        self.high_impact_dims = current_high
        self.low_impact_dims = current_low

        self.current_mi_index += 1


    def adjust_bounds(self, high_dims, current_scores):
        """动态调整高影响特征的参数边界。

        high_dims 为完整设计向量索引；对应 MI 分数用 current_scores[dim - 1]。
        电容参数（dim 1..cap_param_dim）若入选高影响，按连续参数调整下界；
        仅跳过固定 VDD（dim==0）。
        """
        print("\n====== 开始动态调整高影响特征的参数边界 ======")

        max_score = np.max(current_scores) if np.max(current_scores) != 0 else 1e-6
        norm_scores = current_scores / max_score

        base_width_weight = 0.3
        base_length_weight = 0.3
        base_finger_weight = 0.3
        base_cap_weight = 0.3
        min_adjust_ratio = 0.05
        max_cumulative_ratio = 0.6

        for dim in high_dims:
            dim = int(dim)
            if dim == 0:
                continue

            orig_low, orig_high = self.bounds[dim]
            curr_low, curr_high = self.adjusted_bounds[dim]
            orig_range = orig_high - orig_low
            if orig_range == 0:
                continue

            cumulative_ratio = (curr_low - orig_low) / orig_range
            if cumulative_ratio >= max_cumulative_ratio:
                print(f"特征{dim}已达最大调整幅度（{cumulative_ratio:.2%}），本次不调整")
                continue

            # 完整维 dim 对应 MI 特征列 dim-1（避免与 87 维 MI 向量错位）
            mi_col = dim - 1
            dim_score = norm_scores[mi_col] if 0 <= mi_col < len(norm_scores) else 0.5
            adjust_weight = max(dim_score, min_adjust_ratio)

            if 1 <= dim < self.trans_start:
                # 电容参数：连续变量，不因 dim < trans_start 跳过
                adjust_ratio = base_cap_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(
                    f"特征{dim}（cap）- 调整幅度：{adjust_ratio:.2%}，"
                    f"新边界：[{new_low:.5e}, {curr_high:.5e}]"
                )
                continue

            # 晶体管：0 Width, 1 Length, 2 Finger
            param_type = (dim - self.trans_start) % 3

            if param_type == 0:  # width
                adjust_ratio = base_width_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(f"特征{dim}（width）- 调整幅度：{adjust_ratio:.2%}，新边界：[{new_low:.5f}, {curr_high:.5f}]")

            elif param_type == 1:  # length
                adjust_ratio = base_length_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(f"特征{dim}（length）- 调整幅度：{adjust_ratio:.2%}，新边界：[{new_low:.5f}, {curr_high:.5f}]")

            elif param_type == 2:  # finger
                adjust_ratio = base_finger_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [int(new_low), int(curr_high)]
                print(f"特征{dim}（finger）- 调整幅度：{adjust_ratio:.2%}，新边界：[{int(new_low)}, {int(curr_high)}]")

        self.bounds_adjust_history.append({
            "mi_index": self.current_mi_index,
            "high_dims": list(high_dims),
            "adjusted_bounds": [b.copy() for b in self.adjusted_bounds]
        })
        print("=========================================\n")


    def calculate_final_top_features(self):
        """基于已有 MI 历史加权平均，最终分组为 Top10 高影响 + 其余 77 低影响。

        即使实际分析次数不足 10，也用已有历史完成最终分组并清楚记录次数。
        VDD（完整向量索引 0）不进入任何组。
        """
        if len(self.mi_score_history) == 0:
            print("警告：互信息历史为空，无法计算高/低影响维度")
            self.high_impact_dims = []
            self.low_impact_dims = []
            return

        n_done = len(self.mi_score_history)
        n_expected = len(self.mi_weights)
        if n_done < n_expected:
            print(
                f"提示：仅完成{n_done}次互信息分析，预期{n_expected}次；"
                f"仍基于已有历史汇总分组（不保留旧三组结果）"
            )

        avg_scores = np.mean(self.mi_score_history, axis=0)
        top_n = 10  # 高影响维度数量

        sorted_mi = np.argsort(avg_scores)[::-1]
        sorted_full = self._mi_feature_to_full_dim(sorted_mi)

        self.high_impact_dims = sorted_full[:top_n]
        self.low_impact_dims = sorted_full[top_n:]

        print("\n====== 最终互信息分析结果（加权平均）======")
        print(f"已完成{n_done}次分析（权重计划：{self.mi_weights}）")
        print(
            f"映射：MI 特征列 0..{self.mi_feature_dim - 1} ↔ "
            f"完整向量维 1..{self.mi_feature_dim}（VDD=0 不参与）"
        )
        print(
            f"根据 FoM 的互信息得分，对 FoM 影响最大的{top_n}个维度"
            f"（完整索引）：{self.high_impact_dims}"
        )
        print(
            f"根据 FoM 的互信息得分，对 FoM 影响较小的"
            f"{len(self.low_impact_dims)}个维度（完整索引）：{self.low_impact_dims}"
        )
        print(f"最佳gain值：{self.best_gain:.4f}")
        print("==========================================")


    def generate_lhc_samples(self, num_samples):
        """纯 LHS：按原始 bounds 将超立方样本映射为设计参数。"""
        samples = []
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = [3.30]  # VDD固定
            param_idx = 0

            # 6 个电容参数：连续变量，直接 low + u * (high - low)
            for dim in range(1, 1 + self.cap_param_dim):
                low, high = self.bounds[dim]
                x.append(low + lhc[i, param_idx] * (high - low))
                param_idx += 1

            # 晶体管参数：W/L 连续映射；finger 映射后四舍五入并裁剪为整数
            trans_end = self.trans_start + 3 * self.num_transistors
            for dim in range(self.trans_start, trans_end):
                low, high = self.bounds[dim]
                if (dim - self.trans_start) % 3 == 2:  # finger
                    val = low + round(lhc[i, param_idx] * (high - low))
                    x.append(int(np.clip(val, low, high)))
                else:  # width / length
                    x.append(low + lhc[i, param_idx] * (high - low))
                param_idx += 1

            samples.append(x)

        return samples


    def generate_one_sample(self):
        """从纯 LHS 样本池顺序取一条；池耗尽后再生成下一批。"""
        if self.lhc_samples is None or self.lhc_idx >= len(self.lhc_samples):
            batch_size = max(10, min(30, self.mi_analysis_trigger))
            self.lhc_samples = self.generate_lhc_samples(batch_size)
            self.lhc_idx = 0

        sample = self.lhc_samples[self.lhc_idx]
        self.lhc_idx += 1
        return sample

    def clip(self, x):
        # 确保 x 是一个 numpy 数组
        if isinstance(x, list):
            x = np.array(x)
        
        # 使用 np.clip 进行限制
        return np.clip(x, self.lb[1:], self.ub[1:])

    def inject_prior_high_quality_samples(self):
        """注入人工先验：一次单角点仿真后入库。

        计数仅经 SimulationTracker（phase=prior），勿再手工 +=1；
        不占主 LHS 300 有效样本预算；不加入 mi_x/mi_score_target。
        入库与最佳 FoM / 正式质量计数统一走 record_sample。
        """
        print("注入先验样本")
        raw_sample = np.asarray(wlf_raw, dtype=float).copy()
        expected_dim = 1 + self.cap_param_dim + 3 * self.num_transistors  # 88
        if raw_sample.shape[0] != expected_dim:
            raise ValueError(
                f"wlf_raw 维度={raw_sample.shape[0]}，期望完整设计向量维度={expected_dim}"
            )

        pvt = self.sample_pvt()
        print(
            f"====== 开始先验样本仿真（phase=prior | PVT={pvt}）======"
        )
        y_inject = self._simulate(pvt, raw_sample, phase="prior")

        if not self.is_valid_sample(y_inject):
            print(
                f"先验样本仿真无效 | PVT={pvt} | 结果={y_inject}，"
                f"已计入仿真次数、跳过入库"
            )
            return

        fom = self.fom_calculator.get_fom(y_inject)
        self.record_sample(raw_sample, y_inject, fom)
        self.register_seed_candidate(raw_sample, y_inject)
        self.check_finish()

        gain = float(y_inject[0])
        if gain > self.best_gain:
            self.best_gain = gain
            self.best_gain_x = raw_sample.copy()

        print(
            f"人工先验已加入样本库 | PVT={pvt} | FoM={fom:.6f} | "
            f"Gain={gain:.4f}, GBW={float(y_inject[1]):.4f}, "
            f"PM={float(y_inject[2]):.4f}, Power={float(y_inject[3]):.4f}"
        )

    def generate_initial_samples(self):
        print(
            f"开始单阶段初始采样：主LHS有效单角点样本预算={self.main_lhs_budget}，"
            f"高影响局部开发预算={self.high_search_budget}次单角点调用，"
            f"低影响多样性探索预算={self.low_search_budget}次单角点调用；"
            f"计划最多{len(self.mi_weights)}次互信息分析（历史贯穿全程不重置）"
        )
        self.inject_prior_high_quality_samples()

        simulation_times = 0  # 主 LHS 有效单角点样本计数（失败不占）
        while simulation_times < self.main_lhs_budget:
            if self.initial_finish:
                print(
                    f"initial_finish=True（reason={self.termination_reason}），"
                    f"停止主LHS；已采有效样本={simulation_times}"
                )
                break

            x = self.generate_one_sample()
            pvt = self.sample_pvt()
            print(
                f"\n====== 开始 LHS 仿真（phase=initial_lhs | PVT={pvt}）======"
            )
            y = self._simulate(pvt, x, phase="initial_lhs")
            if not self.is_valid_sample(y):
                print(
                    f"样本{simulation_times + 1} | PVT={pvt} | 单角点无效/失败，"
                    f"不占主LHS有效预算、不入库、不进MI（已计入仿真次数）"
                )
                continue

            gain = float(y[0])
            print(
                f"主LHS有效样本{simulation_times + 1} | PVT={pvt} | "
                f"Gain={gain:.4f}, GBW={float(y[1]):.4f}, "
                f"PM={float(y[2]):.4f}, Power={float(y[3]):.4f}"
            )

            if gain > self.best_gain:
                self.best_gain = gain
                self.best_gain_x = np.asarray(x, dtype=float).copy()
                print(f"更新最佳gain：{self.best_gain:.4f}")

            if gain > self.near_target_threshold:
                self.near_target_x.append(np.asarray(x, dtype=float).copy())
            if gain > self.elite_threshold:
                self.elite_x.append(np.asarray(x, dtype=float).copy())

            # FoM 与 MI 使用同一次单角点返回的 y
            fom = self.quality_score(y)
            self.record_sample(x, y, fom)
            self.register_seed_candidate(x, y)

            # 仅主 LHS 进入每 30 条一次的 MI 批次；排除固定 VDD，特征列 0..86 ↔ 完整维 1..87
            self.mi_x.append(np.asarray(x, dtype=float)[1:].copy())
            self.mi_score_target.append(fom)

            simulation_times += 1
            self.mi_counter += 1
            print(
                f"当前主LHS有效样本计数：{simulation_times}/{self.main_lhs_budget}，"
                f"互信息触发计数：{self.mi_counter}，"
                f"正式质量计数：{self.quality_sample_count}，"
                f"单角点调用累计：{self.simulation_times}"
            )

            if self.mi_counter >= self.mi_analysis_trigger:
                if self.current_mi_index < len(self.mi_weights):
                    self.calculate_mutual_info()
                else:
                    print(
                        "[MI] 权重列表已耗尽，跳过后续互信息分析，"
                        "继续采样直至主LHS有效样本预算"
                    )
                self.mi_counter = 0
                self.mi_x = []
                self.mi_score_target = []

            self.check_finish()

        if self.termination_reason is None:
            if simulation_times >= self.main_lhs_budget:
                self.termination_reason = "reached_sample_budget"
            else:
                self.termination_reason = "stopped_before_budget"

        # 主LHS → 最终MI高低分组 → 高影响局部开发 → 低影响多样性探索
        self.calculate_final_top_features()
        if not self.initial_finish:
            print(
                f"\n====== 阶段切换：高影响局部开发"
                f"（预算={self.high_search_budget}次单角点调用）======"
            )
            self.local_search_around_best()
        else:
            print(
                f"已达提前终止条件，跳过高影响局部开发"
                f"（reason={self.termination_reason}）"
            )

        if not self.initial_finish:
            print(
                f"\n====== 阶段切换：低影响多样性探索"
                f"（预算={self.low_search_budget}次单角点调用）======"
            )
            self.low_impact_exploration()
        else:
            print(
                f"已达提前终止条件，跳过低影响多样性探索"
                f"（reason={self.termination_reason}）"
            )

        self.initial_finish = True
        elapsed = time.time() - self.start_time
        print(
            f"单阶段采样完成，总样本数：{len(self.dbx)}，最佳gain：{self.best_gain:.4f}，"
            f"主LHS有效样本：{simulation_times}/{self.main_lhs_budget}，"
            f"正式质量计数：{self.quality_sample_count}，"
            f"初始采样单角点调用次数：{self.simulation_times}，"
            f"termination_reason={self.termination_reason}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )
        self.print_all_high_quality_samples()

        # 参照 Bandgap1：正式质量样本 ≥50 则返回这些；否则返回 FoM 最高至多 200 条
        quality_samples = [
            x for x, y in zip(self.dbx, self.dby) if is_formally_feasible(y)
        ]
        if len(quality_samples) >= 50:
            return quality_samples

        top_n = min(200, len(self.dbx))
        idx = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i] for i in idx]


    def local_search_around_best(self):
        """高影响维度局部开发：最多 high_search_budget 次单角点调用（失败也消耗）。

        固定代表角点 pvt_fixed='011'；Top-10 FoM 轮流作基样本；
        每次扰动约 10% 高影响维度。连续参数（含电容）均匀 ±0.1% 相对扰动，
        finger ±1；仅跳过固定 VDD。
        """
        if self.initial_finish:
            print("initial_finish=True，跳过高影响维度局部开发")
            return

        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0 or len(self.high_impact_dims) == 0:
            print("无基础样本或高影响维度，跳过高影响维度局部开发")
            return

        print(
            f"\n====== 开始高影响维度局部开发"
            f"（预算={self.high_search_budget}次单角点调用，PVT={self.pvt_fixed}，"
            f"扰动约10%高影响维度）======"
        )

        step_val = 1
        ratio_val = 0.001  # ±0.1% 均匀相对扰动
        perturb_params = {
            "finger": step_val,
            "length": ratio_val,
            "width": ratio_val,
        }

        for search_idx in range(self.high_search_budget):
            if self.initial_finish:
                print("initial_finish=True，停止高影响维度局部开发")
                break

            base_x = np.asarray(
                base_samples[search_idx % len(base_samples)],
                dtype=float,
            )
            new_x = base_x.copy()

            num_perturb = max(1, round(len(self.high_impact_dims) * 0.1))
            perturb_dims = np.random.choice(
                self.high_impact_dims,
                size=num_perturb,
                replace=False,
            )
            print(
                f"高影响局部开发 {search_idx + 1}/{self.high_search_budget}，"
                f"扰动维度（{num_perturb}个）：{perturb_dims}"
            )

            # 仅跳过固定 VDD；6 个电容参数若被选中也按连续参数扰动
            for dim in perturb_dims:
                dim = int(dim)
                if dim == 0:
                    continue

                val = new_x[dim]
                if dim >= self.trans_start and (dim - self.trans_start) % 3 == 2:
                    # finger：±1
                    step = perturb_params["finger"]
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # 电容或 W/L：均匀 ±0.1% 相对扰动
                    if dim >= self.trans_start and (dim - self.trans_start) % 3 == 0:
                        ratio = perturb_params["width"]
                    elif dim >= self.trans_start and (dim - self.trans_start) % 3 == 1:
                        ratio = perturb_params["length"]
                    else:
                        ratio = ratio_val
                    delta = random.uniform(-ratio, ratio) * base_x[dim]
                    new_x[dim] = np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            pvt = self.pvt_fixed
            print(
                f"====== 开始局部搜索仿真（phase=local_search | PVT={pvt}）======"
            )
            y = self._simulate(pvt, new_x, phase="local_search")
            if not self.is_valid_sample(y):
                print(
                    f"高影响局部开发仿真失败 | PVT={pvt}，消耗预算并跳过入库"
                )
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)

            gain = float(y[0])
            if gain > self.best_gain:
                self.best_gain = gain
                self.best_gain_x = new_x.copy()

            if is_formally_feasible(y):
                print(
                    f"找到正式质量样本（quality_sample_count={self.quality_sample_count}）"
                )

            self.check_finish()

        print("高影响维度局部开发完成")


    def low_impact_exploration(self):
        """低影响维度多样性探索：最多 low_search_budget 次单角点调用（失败也消耗）。

        固定代表角点 pvt_fixed='011'；
        基样本 = Top-10 FoM + seed_candidate_x[:10]，去重后轮流使用。
        每次扰动 min(4, max(1, round(0.15 * 低影响维数))) 个维度；
        电容/W/L 均匀 ±10% 相对扰动，finger 随机 ±1 或 ±2。
        """
        if self.initial_finish:
            print("initial_finish=True，跳过低影响维度多样性探索")
            return

        top_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        candidate_samples = list(self.seed_candidate_x[:10])

        base_samples = []
        for sample in list(top_samples) + candidate_samples:
            sample_arr = np.asarray(sample, dtype=float)
            if not any(
                np.allclose(sample_arr, old, rtol=1e-6, atol=1e-12)
                for old in base_samples
            ):
                base_samples.append(sample_arr.copy())

        valid_low_dims = [
            int(dim) for dim in self.low_impact_dims if int(dim) != 0
        ]

        if len(base_samples) == 0 or len(valid_low_dims) == 0:
            print("无基础样本或低影响维度，跳过低影响维度多样性探索")
            return

        print(
            f"\n====== 开始低影响维度多样性探索"
            f"（预算={self.low_search_budget}次单角点调用，PVT={self.pvt_fixed}，"
            f"基础样本={len(base_samples)}）======"
        )

        for search_idx in range(self.low_search_budget):
            if self.initial_finish:
                print("initial_finish=True，停止低影响维度多样性探索")
                break

            base_x = base_samples[search_idx % len(base_samples)]
            new_x = base_x.copy()

            num_perturb = min(
                4,
                max(1, round(0.15 * len(valid_low_dims))),
            )
            perturb_dims = np.random.choice(
                valid_low_dims,
                size=num_perturb,
                replace=False,
            )
            print(
                f"低影响多样性探索 {search_idx + 1}/{self.low_search_budget}，"
                f"扰动维度（{num_perturb}个）：{perturb_dims}"
            )

            for dim in perturb_dims:
                dim = int(dim)
                val = new_x[dim]
                if dim >= self.trans_start and (dim - self.trans_start) % 3 == 2:
                    # finger：随机 ±1 或 ±2，保持整数
                    step = random.choice([1, 2])
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # 电容、W、L：均匀 ±10% 相对扰动
                    ratio = random.uniform(-0.1, 0.1)
                    new_x[dim] = np.clip(
                        val * (1.0 + ratio),
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            pvt = self.pvt_fixed
            print(
                f"====== 开始低影响多样性探索仿真（phase=noise | PVT={pvt}）======"
            )
            y = self._simulate(pvt, new_x, phase="noise")
            if not self.is_valid_sample(y):
                print(
                    f"低影响多样性探索仿真失败 | PVT={pvt}，消耗预算并跳过入库"
                )
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)

            gain = float(y[0])
            if gain > self.best_gain:
                self.best_gain = gain
                self.best_gain_x = new_x.copy()

            if is_formally_feasible(y):
                print(
                    f"低影响探索找到正式质量样本"
                    f"（quality_sample_count={self.quality_sample_count}），"
                    f"gain={gain:.4f}"
                )

            self.check_finish()

        print("低影响维度多样性探索完成")


    # === 辅助函数 ===
    def check_finish(self):
        """正式质量样本达到 early_stop 阈值则提前结束（直接读计数器）。"""
        if self.quality_sample_count >= self.quality_early_stop_count:
            self.initial_finish = True
            self.termination_reason = "reached_quality_count"
            print(
                f"已找到{self.quality_sample_count}个正式质量样本"
                f"（SPECS + Power>0），提前结束采样"
            )

    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10):
        """获取FOM最高的top_n个样本"""
        if len(fom_list) == 0:
            return []
        # 按FOM降序排序
        sorted_indices = np.argsort(fom_list)[::-1]
        top_indices = sorted_indices[:top_n]
        return [x_list[i] for i in top_indices]


    def print_all_high_quality_samples(self):
        """打印所有正式质量样本的详细信息"""
        print("\n\n====== 所有正式质量样本汇总 ======")
        high_quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if is_formally_feasible(y):
                high_quality_samples.append((i + 1, x, y, fom))

        if not high_quality_samples:
            print("未找到正式质量样本")
            return

        print(f"共找到{len(high_quality_samples)}个正式质量样本：")
        for idx, x, y, fom in high_quality_samples:
            print(f"\n样本ID: {idx}")
            print(f"性能指标: gain={y[0]:.4f}, 其他性能={y[1:]}")
            print(f"FOM值: {fom:.4f}")
            print(f"VDD: {x[0]}V")
            print(f"C_load_W: {x[1]:.4e}, C_load_L: {x[2]:.4e}")
            print(f"C_comp_OP2_W: {x[3]:.4e}, C_comp_OP2_L: {x[4]:.4e}")
            print(f"C_comp_OP1_W: {x[5]:.4e}, C_comp_OP1_L: {x[6]:.4e}")
            print("高影响维度参数:")
            for dim in self.high_impact_dims:
                dim = int(dim)
                if dim == 0:
                    continue
                if 1 <= dim < self.trans_start:
                    cap_names = [
                        "C_load_W", "C_load_L",
                        "C_comp_OP2_W", "C_comp_OP2_L",
                        "C_comp_OP1_W", "C_comp_OP1_L",
                    ]
                    print(f"  {cap_names[dim - 1]}: {x[dim]:.4e}")
                else:
                    param_type = (dim - self.trans_start) % 3
                    transistor_idx = (dim - self.trans_start) // 3
                    param_name = ["宽度", "长度", "指数量"][param_type]
                    print(f"  晶体管{transistor_idx + 1} {param_name}: {x[dim]}")
        print("\n======================================")


if __name__ == "__main__":
    bounds = generate_initial_bounds_gainboosting()
    # 单阶段：主LHS 300 有效样本 + 高影响100 + 低影响100
    Sampler = InitialSampling_DataSet(300, bounds, 10, time.time())
    Sampler.generate_initial_samples()