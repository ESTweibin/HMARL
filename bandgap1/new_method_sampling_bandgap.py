import numpy as np
import random
import time
from scipy.stats import qmc  # 用于超立方采样
from A2C_Network_bandgap import FOMCalculator
from generate_bandgap import generate_initial_bounds_bandgap
from simulation_tracker import (
    POWER_TARGET_UW,
    get_tracker,
    is_failed_result,
    run_spectre_simulation,
)
from progress_recorder import record_progress

try:
    from sklearn.feature_selection import mutual_info_regression
    MI_AVAILABLE = True
except ImportError:
    print(
        "[MI] scikit-learn 不可用：互信息分析已禁用，"
        "将采用可解释退化策略（均匀影响维度）。"
    )
    mutual_info_regression = None
    MI_AVAILABLE = False

wlf_raw = [
    3.3, 1000, 7.63,
    2e-6, 2e-6, 5,
    8e-6, 2e-6, 20,
    1.2e-6, 2e-6, 3,
    16e-6, 2e-6, 30,
    32e-6, 2e-6, 32,
    400e-9, 2e-6, 1,
    4e-6, 2e-6, 10,
    2.4e-6, 2e-6, 6,
    8e-6, 2e-6, 20,
    400e-9, 2e-6, 1,
    400e-9, 280e-9, 1,
    400e-9, 280e-9, 1,
    8e-6, 2e-6, 20,
    400e-9, 2e-6, 2,
]


class InitialSampling_DataSet:
    def __init__(self, num_samples, bounds, seed, start_time):
        self.num_samples = num_samples  # 总采样数量
        self.bounds = np.array(bounds)  # 原始参数边界
        self.adjusted_bounds = [b.copy() for b in bounds]  # 动态调整的边界
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        # 对象级 RNG，减少模块间污染全局 RNG
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.dbx = []  # 存储所有设计参数
        self.dby = []  # 存储所有仿真结果
        self.dbfom = []  # 存储所有FOM值
        self.best_fom = -np.inf
        self.initial_finish = False
        self.pvt_pool = [
            "001", "011",   # process 0
            "101", "111",   # process 1
            "201", "211",   # process 2
            "301", "311",   # process 3
            "401", "411",   # process 4
        ]  # 10个较易采样角点（分层）
        self.pvt_pointer = 0
        self.best_y = np.array([1000, 10, 10, 5000])  # 初始极端值 [TC, PM, PSRR, Power]
        self.start_time = start_time
        self.num_transistors = 14
        self.simulation_times = 0
        self.fom_calculator = FOMCalculator()
        # reached_sample_budget | reached_quality_count | mi_budget_exhausted_continue
        self.termination_reason = None

        # 互信息相关配置
        self.high_impact_dims = []
        self.low_impact_dims = []
        self.main_lhs_budget = int(num_samples)
        self.high_search_budget = 100
        self.low_search_budget = 100
        self.mi_analysis_trigger = 30
        self.mi_counter = 0
        self.mi_x = []  # 不含 VDD 的特征
        self.mi_score_target = []  # MI 分析目标为单角点 FoM，FoM 越大越好
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0
        self.mi_score_history = []
        self.mi_enabled = bool(MI_AVAILABLE)

        # 活动候选池：仅 seed_candidate（宽松种子，非正式质量样本）
        self.seed_candidate_x = []
        self.best_tc = np.inf
        self.quality_sample_count = 0
        self.quality_early_stop_count = 200

        # 分批纯 LHS：每批生成最多 30 个纯 LHS 候选，按顺序取用；批次耗尽后生成下一批
        self.lhc_batch_size = max(10, min(30, self.mi_analysis_trigger))
        self.lhc_regen_count = 0
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None
        self.lhc_idx = 0

    def _sync_simulation_times(self):
        """用 tracker 的初始采样相关阶段刷新本地计数（含失败/重试）。"""
        self.simulation_times = get_tracker().initial_sampling_count()

    def _simulate(self, pvt, x, phase):
        """唯一仿真入口：经 SimulationTracker 包装。"""
        y = run_spectre_simulation(pvt, x, phase=phase)
        self._sync_simulation_times()
        print(f"====== 当前初始采样阶段仿真累计：{self.simulation_times} ======")
        # 父进程单角点进度行（prior / initial_lhs / local_search / noise）
        record_progress(str(phase), [(pvt, y)])
        return y

    def sample_pvt(self):
        """从10个分层角点中轮流取样（非随机）。"""
        pvt = self.pvt_pool[self.pvt_pointer]
        self.pvt_pointer = (self.pvt_pointer + 1) % len(self.pvt_pool)
        return pvt

    def is_valid_sample(self, y):
        """valid_sample：仿真成功，可计算 FoM 并保存。"""
        return not is_failed_result(y)

    def quality_score(self, y):
        return self.fom_calculator.get_fom(y)

    def get_param_dim_count(self):
        """可采样维度数（排除固定 VDD）：R, K + 14*(W,L,F) = 44。"""
        return 2 + 3 * self.num_transistors

    def _param_type_name(self, dim):
        """全向量索引 → 参数名。布局 [VDD,R,K,W0,L0,F0,...]。"""
        if dim == 0:
            return "VDD"
        if dim == 1:
            return "R"
        if dim == 2:
            return "K"
        if dim >= 3:
            t = (dim - 3) % 3
            return ["W", "L", "finger"][t]
        return f"dim{dim}"

    def _mi_feat_to_full_dim(self, feat_idx):
        """MI 特征列索引 → 完整参数向量索引（跳过 VDD=0）。"""
        return int(feat_idx) + 1

    def calculate_mutual_info(self):
        """计算互信息；MI 分析目标为单角点 FoM，FoM 越大越好；VDD 不进入特征；不可用时自报并退化。"""
        if len(self.mi_x) < 2:
            return

        weight_idx = min(self.current_mi_index, len(self.mi_weights) - 1)
        current_weight = self.mi_weights[weight_idx]
        X = np.asarray(self.mi_x, dtype=float)
        target = np.asarray(self.mi_score_target, dtype=float)

        if not self.mi_enabled or mutual_info_regression is None:
            print(
                f"[MI] 第{self.current_mi_index + 1}次：互信息不可用，"
                f"退化策略=按方差排序（排除常量列）"
            )
            variances = np.var(X, axis=0)
            # 常量特征不得进入排序前列
            variances = np.where(variances < 1e-18, -1.0, variances)
            mi_scores = variances
        else:
            # 再滤掉近常量列，避免噪声 MI
            col_std = np.std(X, axis=0)
            keep = col_std > 1e-12
            if not np.any(keep):
                print("[MI] 全部特征近常量，跳过本次分析")
                return
            mi_raw = np.zeros(X.shape[1], dtype=float)
            mi_partial = mutual_info_regression(
                X[:, keep],
                target,
                random_state=self.seed,
            )
            mi_raw[keep] = mi_partial
            mi_scores = mi_raw

        weighted_scores = mi_scores * current_weight
        self.mi_score_history.append(weighted_scores)

        print(
            f"\n====== 第{self.current_mi_index + 1}次互信息分析"
            f"（目标=单角点FoM，权重：{current_weight}，特征不含VDD）======"
        )
        sorted_feat = np.argsort(weighted_scores)[::-1]
        # 去掉被标记为无效（方差=-1）的列
        sorted_feat = [i for i in sorted_feat if weighted_scores[i] >= 0]
        top_n = min(10, len(sorted_feat))
        high_feat = sorted_feat[:top_n]
        low_feat = sorted_feat[top_n:]

        # 映射回完整参数索引（+1 跳过 VDD）
        current_high = [
            self._mi_feat_to_full_dim(i)
            for i in high_feat
        ]
        current_low = [
            self._mi_feat_to_full_dim(i)
            for i in low_feat
        ]

        # 断言：VDD 不会被选中
        assert 0 not in current_high + current_low

        print(
            f"本次高影响维度（Top-10，全向量索引）：{current_high} "
            f"名称={[self._param_type_name(d) for d in current_high]}"
        )
        print(
            f"本次低影响维度（其余所有维度，{len(current_low)}个）：{current_low}"
        )

        # adjust_bounds 需要与 full-dim 对齐的分数：在 feat 空间 pad
        full_scores = np.zeros(len(self.bounds), dtype=float)
        for feat_i, sc in enumerate(mi_scores):
            full_scores[self._mi_feat_to_full_dim(feat_i)] = sc
        self.adjust_bounds(current_high, full_scores)

        self.high_impact_dims = np.array(current_high, dtype=int)
        self.low_impact_dims = np.array(current_low, dtype=int)
        self.current_mi_index += 1

    def adjust_bounds(self, high_dims, current_scores):
        """动态调整高影响特征边界。布局：(dim-3)%3 → 0=W, 1=L, 2=finger。"""
        print("\n====== 开始动态调整高影响特征的参数边界 ======")
        max_score = np.max(current_scores) if np.max(current_scores) != 0 else 1e-6
        norm_scores = current_scores / max_score
        base_w, base_l, base_f = 0.3, 0.3, 0.3
        min_adjust_ratio = 0.05
        max_cumulative_ratio = 0.6

        for dim in high_dims:
            dim = int(dim)
            if dim == 0:
                continue
            # R/K 也可调整；晶体管按 W/L/finger
            orig_low, orig_high = self.bounds[dim]
            curr_low, curr_high = self.adjusted_bounds[dim]
            orig_range = orig_high - orig_low
            if orig_range == 0:
                continue
            cumulative_ratio = (curr_low - orig_low) / orig_range
            if cumulative_ratio >= max_cumulative_ratio:
                print(f"特征{dim}已达最大调整幅度（{cumulative_ratio:.2%}），本次不调整")
                continue

            dim_score = norm_scores[dim] if dim < len(norm_scores) else 0.5
            adjust_weight = max(float(dim_score), min_adjust_ratio)
            name = self._param_type_name(dim)

            if dim >= 3:
                param_type = (dim - 3) % 3  # 0=W, 1=L, 2=finger
                if param_type == 0:
                    adjust_ratio = base_w * adjust_weight
                elif param_type == 1:
                    adjust_ratio = base_l * adjust_weight
                else:
                    adjust_ratio = base_f * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                if param_type == 2:
                    self.adjusted_bounds[dim] = [int(new_low), int(curr_high)]
                else:
                    self.adjusted_bounds[dim] = [new_low, curr_high]
            else:
                # R or K
                adjust_ratio = 0.2 * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]

            print(
                f"特征{dim}（{name}）- 调整幅度：{adjust_ratio:.2%}，"
                f"新边界：{self.adjusted_bounds[dim]}"
            )

        print("=========================================\n")


    def calculate_final_top_features(self):
        """计算最终高/低影响维度：
        MI排名前10为高影响维度，其余全部为低影响维度。
        """
        if len(self.mi_score_history) == 0:
            print("警告：无互信息历史，跳过最终特征汇总")
            return
        if len(self.mi_score_history) < len(self.mi_weights):
            print(
                f"警告：仅完成{len(self.mi_score_history)}次互信息分析，"
                f"预期{len(self.mi_weights)}次；仍基于已有历史汇总"
            )

        avg_scores = np.mean(self.mi_score_history, axis=0)
        sorted_feat = [
            int(i)
            for i in np.argsort(avg_scores)[::-1]
            if avg_scores[i] >= 0
        ]

        top_n = min(10, len(sorted_feat))
        high_feat = sorted_feat[:top_n]
        low_feat = sorted_feat[top_n:]

        self.high_impact_dims = np.array(
            [self._mi_feat_to_full_dim(i) for i in high_feat],
            dtype=int,
        )
        self.low_impact_dims = np.array(
            [self._mi_feat_to_full_dim(i) for i in low_feat],
            dtype=int,
        )
        assert 0 not in list(self.high_impact_dims) + list(self.low_impact_dims)

        print("\n====== 最终互信息分析结果（加权平均，全向量索引）======")
        print("MI 分析目标为单角点 FoM，FoM 越大越好")
        print(f"完成分析次数={len(self.mi_score_history)} / 权重列表={self.mi_weights}")
        print(
            f"高影响维度（Top-10）："
            f"{self.high_impact_dims.tolist()} "
            f"名称={[self._param_type_name(d) for d in self.high_impact_dims]}"
        )
        print(
            f"低影响维度（其余所有维度）：{self.low_impact_dims.tolist()}"
        )
        print(f"最佳TC值：{self.best_tc:.4f}")
        print("==========================================")


    def generate_lhc_samples(self, num_samples):
        """按原始参数范围生成纯 LHS 样本，区分连续参数和整数 finger。"""
        samples = []
        # 生成超立方样本（归一化到[0,1]）
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = [3.30]  # VDD 固定（不参与优化）
            # R(1), K(2) — 连续变量：纯LHS直接映射
            param_idx = 0
            for dim in [1, 2]:
                low, high = self.bounds[dim]
                raw_val = low + lhc[i, param_idx] * (high - low)
                x.append(raw_val)
                param_idx += 1

            # 处理晶体管参数 - 区分连续/离散：纯LHS直接映射
            for dim in range(3, 3 * self.num_transistors + 3):
                low, high = self.bounds[dim]
                if (dim - 3) % 3 == 2:  # finger - 离散变量
                    val_range = high - low
                    raw_val = low + int(round(
                        lhc[i, param_idx] * val_range
                    ))
                    x.append(
                        int(np.clip(raw_val, low, high))
                    )
                else:  # W/L 连续变量：(dim-3)%3==0→W, ==1→L
                    raw_val = low + lhc[i, param_idx] * (high - low)
                    x.append(raw_val)
                param_idx += 1

            samples.append(x)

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
        """将人工先验 wlf_raw 仿真一次后加入样本库。

        不计入主 LHS 的 num_samples 有效样本预算，也不进入 MI 批次。
        """
        print("注入先验样本")
        raw_sample = np.asarray(
            wlf_raw,
            dtype=float,
        ).copy()

        pvt = self.sample_pvt()
        y_inject = self._simulate(
            pvt,
            raw_sample,
            phase="prior",
        )

        fom = self.fom_calculator.get_fom(y_inject)
        self.record_sample(
            raw_sample,
            y_inject,
            fom,
        )

        self.append_best_y_and_fom(
            y_inject,
            fom,
        )

        self.register_seed_candidate(
            raw_sample,
            y_inject,
        )

        print(
            f"人工先验已加入样本库 | "
            f"PVT={pvt} | "
            f"FoM={fom:.6f} | "
            f"TC={y_inject[0]:.4f}, "
            f"PM={y_inject[1]:.4f}, "
            f"PSRR={y_inject[2]:.4f}, "
            f"Power={y_inject[3]:.4f}"
        )


    def local_search_around_best(self):
        """高影响维度局部开发：固定 high_search_budget 次仿真预算。"""
        base_samples = self.get_top_fom_indices_and_dbx(top_n=10)
        if len(base_samples) == 0 or len(self.high_impact_dims) == 0:
            print("无基础样本或高影响维度，跳过高影响维度局部开发")
            return

        print(
            f"\n====== 开始高影响维度局部开发"
            f"（预算={self.high_search_budget}，扰动约10%高影响维度）======"
        )

        step_val = 1
        ratio_val = 0.001
        perturb_params = {
            "finger": step_val,
            "length": ratio_val,
            "width": ratio_val,
        }

        for search_idx in range(self.high_search_budget):
            if self.initial_finish:
                print("initial_finish=True，停止高影响维度局部开发")
                break

            base_x = base_samples[search_idx % len(base_samples)]
            new_x = np.asarray(base_x, dtype=float).copy()

            num_perturb = max(
                1,
                round(len(self.high_impact_dims) * 0.1),
            )
            perturb_dims = np.random.choice(
                self.high_impact_dims,
                size=num_perturb,
                replace=False,
            )
            print(
                f"高影响局部开发 {search_idx + 1}/{self.high_search_budget}，"
                f"扰动维度（{num_perturb}个）：{perturb_dims}"
            )

            # 仅跳过固定 VDD；R、K 可被局部搜索修改
            for dim in perturb_dims:
                dim = int(dim)
                if dim == 0:
                    continue

                val = new_x[dim]
                if dim >= 3 and (dim - 3) % 3 == 2:  # finger：±1
                    step = perturb_params["finger"]
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # R/K 或 W/L：保留当前小步相对扰动
                    if dim >= 3 and (dim - 3) % 3 == 0:
                        ratio = perturb_params["width"]
                    elif dim >= 3 and (dim - 3) % 3 == 1:
                        ratio = perturb_params["length"]
                    else:
                        ratio = ratio_val
                    delta = random.uniform(-ratio, ratio) * base_x[dim]
                    new_x[dim] = np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x, phase="local_search")
            if not self.is_valid_sample(y):
                print(f"高影响局部开发仿真失败 | PVT={pvt}，跳过")
                continue
            fom = self.fom_calculator.get_fom(y)

            self.record_sample(
                new_x,
                y,
                fom,
            )

            self.register_seed_candidate(
                new_x,
                y,
            )

            self.append_best_y_and_fom(
                y,
                fom,
            )

            if self.is_quality_sample(y):
                print(
                    f"找到质量样本(Power<={POWER_TARGET_UW})："
                    f"TC={y[0]:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}"
                )

            self.check_finish()

        print("高影响维度局部开发完成")


    def low_impact_exploration(self):
        """低影响维度多样性探索：固定 low_search_budget 次仿真预算。"""
        top_samples = self.get_top_fom_indices_and_dbx(top_n=10)
        candidate_samples = list(
            self.seed_candidate_x[:10]
        )

        base_samples = []
        for sample in list(top_samples) + candidate_samples:
            sample_arr = np.asarray(sample, dtype=float)
            if not any(
                np.allclose(sample_arr, old, rtol=1e-6, atol=1e-12)
                for old in base_samples
            ):
                base_samples.append(sample_arr.copy())

        valid_low_dims = [
            int(dim)
            for dim in self.low_impact_dims
            if int(dim) != 0
        ]

        if len(base_samples) == 0 or len(valid_low_dims) == 0:
            print("无基础样本或低影响维度，跳过低影响维度多样性探索")
            return

        print(
            f"\n====== 开始低影响维度多样性探索"
            f"（预算={self.low_search_budget}，基础样本={len(base_samples)}）======"
        )

        for search_idx in range(self.low_search_budget):
            if self.initial_finish:
                print("initial_finish=True，停止低影响维度多样性探索")
                break

            base_x = base_samples[search_idx % len(base_samples)]
            new_x = base_x.copy()

            num_perturb = min(
                4,
                max(1, round(len(valid_low_dims) * 0.15)),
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
                if dim >= 3 and (dim - 3) % 3 == 2:  # finger：随机±1或±2
                    step = random.choice([1, 2])
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # R/K/W/L：均匀±10%相对扰动
                    ratio = random.uniform(-0.1, 0.1)
                    new_x[dim] = np.clip(
                        val * (1.0 + ratio),
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x, phase="noise")
            if not self.is_valid_sample(y):
                print(f"低影响多样性探索仿真失败 | PVT={pvt}，跳过")
                continue
            fom = self.fom_calculator.get_fom(y)

            self.record_sample(
                new_x,
                y,
                fom,
            )

            self.register_seed_candidate(
                new_x,
                y,
            )

            self.append_best_y_and_fom(
                y,
                fom,
            )

            self.check_finish()

        print("低影响维度多样性探索完成")


    # === 辅助函数 ===
    def is_quality_sample(self, y):
        """正式质量样本：0<Power<=POWER_TARGET_UW。非最终全 PVT 合格判定。

        仅用于提前终止统计与最终返回筛选，不建立独立搜索池。
        """
        if not self.is_valid_sample(y):
            return False
        tc, pm, psrr, power = [float(v) for v in y[:4]]
        return (
            0.0 < tc <= 100.0
            and pm >= 30.0
            and psrr >= 35.0
            and 0.0 < power <= POWER_TARGET_UW
        )

    def is_seed_candidate(self, y):
        """宽松种子门槛：适合作为继续探索的种子，非正式质量样本。"""
        if not self.is_valid_sample(y):
            return False

        tc, pm, psrr, power = [
            float(v)
            for v in y[:4]
        ]

        return (
            0.0 < tc <= 150.0
            and pm >= 25.0
            and psrr >= 30.0
            and 0.0 < power <= 3.0 * POWER_TARGET_UW
        )

    def register_seed_candidate(self, x, y):
        """通过宽松门槛则登记为 seed_candidate（简单去重）。"""
        if not self.is_seed_candidate(y):
            return

        x_copy = np.asarray(
            x,
            dtype=float,
        ).copy()

        if not any(
            np.allclose(
                x_copy,
                old,
                rtol=1e-6,
                atol=1e-12,
            )
            for old in self.seed_candidate_x
        ):
            self.seed_candidate_x.append(x_copy)
            print("样本已登记为 seed_candidate")

    def record_sample(self, x, y, fom):
        """保存一条有效样本；若为正式质量样本则计数加一。"""
        self.dbx.append(
            np.asarray(x, dtype=float).copy()
        )
        self.dby.append(
            np.asarray(y, dtype=float).copy()
        )
        self.dbfom.append(float(fom))

        if self.is_quality_sample(y):
            self.quality_sample_count += 1

    def append_best_y_and_fom(self, y, fom):
        if fom > self.best_fom:
            self.best_fom = float(fom)
            self.best_y = np.asarray(
                y,
                dtype=float,
            ).copy()


    def check_finish(self):
        """达到正式质量样本数量则提前结束（与样本预算、全PVT可行三者区分）。"""
        if (
            self.quality_sample_count
            >= self.quality_early_stop_count
        ):
            self.initial_finish = True
            self.termination_reason = (
                "reached_quality_count"
            )
            print(
                f"已找到{self.quality_sample_count}个"
                f"正式质量样本"
                f"(Power<={POWER_TARGET_UW})，"
                f"提前结束采样"
            )


    def get_top_fom_indices_and_dbx(self, top_n=10):
        """获取 FoM 最高的 top_n 样本。"""
        if len(self.dbfom) == 0:
            return []

        top_n = min(int(top_n), len(self.dbfom))
        indices = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i] for i in indices]


    def print_quality_samples(self):
        """打印所有正式质量样本的详细信息"""
        print("\n\n====== 所有正式质量样本汇总 ======")
        quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if self.is_quality_sample(y):
                quality_samples.append((i+1, x, y, fom))
        
        if not quality_samples:
            print("未找到正式质量样本")
            return
            
        print(f"共找到{len(quality_samples)}个正式质量样本：")
        for idx, x, y, fom in quality_samples:
            tc, pm, psrr, power = y[0], y[1], y[2], y[3]
            print(f"\n样本ID: {idx}")
            print(f"性能指标: TC={tc:.4f}, PM={pm:.4f}, PSRR={psrr:.4f}, Power={power:.4f}")
            print(f"FOM值: {fom:.4f}")
            print(f"VDD: {x[0]}V")
            print("关键晶体管参数（高影响维度）:")
            for dim in self.high_impact_dims:
                if dim >= 3:  # 只打印晶体管参数
                    param_type = (dim - 3) % 3
                    transistor_idx = (dim - 3) // 3
                    # 与布局一致：0=W(宽度), 1=L(长度), 2=finger
                    param_name = ["宽度", "长度", "指数量"][param_type]
                    print(f"  晶体管{transistor_idx} {param_name}: {x[dim]}")
        print("\n======================================")
        
        
    def generate_initial_samples(self):
        print(
            f"开始生成初始数据，共需{self.num_samples}个样本，"
            f"计划最多{len(self.mi_weights)}次互信息分析；"
            f"MI 权重耗尽后仍继续采样直至样本预算（不静默提前结束）"
        )
        simulation_times = 0

        self.inject_prior_high_quality_samples()

        while simulation_times < self.num_samples:
            if self.initial_finish:
                print(
                    f"initial_finish=True（reason={self.termination_reason}），"
                    f"停止主采样循环；已采有效样本={simulation_times}"
                )
                break

            x = self.generate_one_sample()

            pvt = self.sample_pvt()
            y = self._simulate(pvt, x, phase="initial_lhs")
            if not self.is_valid_sample(y):
                print(
                    f"样本{simulation_times + 1} | PVT={pvt} | "
                    f"fatal无效结果，重采样（已计入仿真次数）"
                )
                continue
            tc = y[0]
            print(
                f"样本{simulation_times + 1} | PVT={pvt} | "
                f"TC={tc:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}"
            )

            if tc < self.best_tc and tc > 0:
                self.best_tc = tc
                print(f"更新最佳TC：{self.best_tc:.4f}")

            # MI 特征不含固定 VDD；MI 分析目标为单角点 FoM，FoM 越大越好
            fom = self.quality_score(y)

            self.record_sample(
                x,
                y,
                fom,
            )

            self.register_seed_candidate(
                x,
                y,
            )

            self.mi_x.append(np.asarray(x, dtype=float).flatten()[1:].tolist())
            self.mi_score_target.append(fom)

            simulation_times += 1
            self.mi_counter += 1
            print(
                f"当前样本计数：{simulation_times}，互信息触发计数：{self.mi_counter}"
            )

            if self.mi_counter >= self.mi_analysis_trigger:
                if self.current_mi_index < len(self.mi_weights):
                    self.calculate_mutual_info()
                else:
                    print(
                        "[MI] 权重列表已耗尽，跳过后续互信息分析，"
                        "继续采样直至 num_samples 预算"
                    )
                self.mi_counter = 0
                self.mi_x = []
                self.mi_score_target = []

            self.check_finish()

        if self.termination_reason is None:
            if simulation_times >= self.num_samples:
                self.termination_reason = "reached_sample_budget"
            else:
                self.termination_reason = "stopped_before_budget"

        # 主LHS → 最终MI高低分组 → 高影响局部开发 → 低影响多样性探索
        self.calculate_final_top_features()
        if not self.initial_finish:
            self.local_search_around_best()
            self.low_impact_exploration()
        else:
            print(
                f"跳过高影响维度局部开发/低影响维度多样性探索"
                f"（initial_finish，reason={self.termination_reason}）"
            )

        self.initial_finish = True
        self._sync_simulation_times()
        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳TC：{self.best_tc:.4f}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"termination_reason={self.termination_reason}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )

        self.print_quality_samples()

        quality_samples = [
            x for x, y in zip(self.dbx, self.dby) if self.is_quality_sample(y)
        ]

        if len(quality_samples) >= 50:
            return quality_samples

        top_n = min(200, len(self.dbx))
        idx = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i] for i in idx]


if __name__ == "__main__":
    bounds = generate_initial_bounds_bandgap()
    # 修改采样数量为合理值（原代码00改为100，可根据需要调整）
    Sampler = InitialSampling_DataSet(100, bounds, 10, time.time())
    Sampler.generate_initial_samples()


