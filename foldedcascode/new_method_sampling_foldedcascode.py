import numpy as np
import random
import time
import re
from scipy.stats import qmc  # 用于超立方采样
from A2C_Network_foldedcascode import FOMCalculator, meets_official_specs, is_failed_result
from generate_foldedcascode import generate_initial_bounds_foldedcascode
from simulation_tracker import get_tracker, run_spectre_simulation
from progress_recorder import record_progress

try:
    from sklearn.feature_selection import mutual_info_regression
except ImportError:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None


def _parse_num_with_unit(v):
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    s = str(v).strip().lower()
    m = re.match(r'^([+-]?\d*\.?\d+(?:e[+-]?\d+)?)([fpnumk]?)$', s)
    if not m:
        raise ValueError(f"无法解析参数: {v}")
    num = float(m.group(1))
    unit = m.group(2)
    scale = {
        'f': 1e-15,
        'p': 1e-12,
        'n': 1e-9,
        'u': 1e-6,
        'm': 1e-3,
        'k': 1e3,
        '': 1.0
    }[unit]
    return num * scale

wlf_raw = [
        "3.3",
        "203.49f",
        "30.28K",
        "841",
        "350n", "7u", "1",
        "500n", "500n", "1",
        "3500n", "7u", "1",
        "1u", "2u", "1",
        "500n", "3u", "1",
        "500n", "1u", "1",
        "500n", "3u", "1",
        "3.0u", "1.8u", "3",
        "7.0u", "2.4u", "2",
        "2.4u", "600n", "3",
        "2.4u", "600n", "1",
        "600n", "120n", "2",
        "1.2u", "2.4u", "3",
        "1.8u", "600n", "16",
        "1.2u", "2.4u", "6",
        "600n", "600n", "3",
        "7.0u", "2.4u", "2",
    ]


class InitialSampling_DataSet:
    def __init__(self, num_samples, bounds, seed, start_time):
        self.num_samples = num_samples  # 总采样数量
        self.bounds = np.array(bounds)  # 原始参数边界
        self.adjusted_bounds = [b.copy() for b in bounds]  # 动态调整的边界
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)

        self.dbx = []  # 存储所有设计参数
        self.dby = []  # 存储所有仿真结果
        self.dbfom = []  # 存储所有FOM值
        self.initial_finish = False
        self.pvt_fixed = '011'  # 固定PVT条件
        self.typical_pvt_list = [
            '011', '001', '021', '101', '121',
            '201', '221', '311', '321', '411'
        ]  # 10个典型PVT角
        # 正式约束唯一来源 SPECS：Gain>=40, GBW>=5, 55<=PM<=120, Power<=1000（勿再写 5e6）
        self.start_time = start_time
        self.num_transistors = 17  # 晶体管数量
        self.simulation_times = 0  # 与 tracker 初始采样阶段同步（含失败）
        self.quality_sample_count = 0  # 正式 SPECS 达标的有效样本数
        self.quality_early_stop_count = 200
        self.fom_calculator = FOMCalculator()

        # 互信息相关配置 - 区分高/低影响特征
        # MI 特征列 0..53 对应完整参数维 1..54（完整向量 55 维，排除固定 VDD=0）
        self.high_impact_dims = []  # 高影响维度（top10，完整参数向量索引）
        self.low_impact_dims = []   # 低影响维度（其余 44，完整参数向量索引）
        self.mi_analysis_trigger = 30  # 每30个有效样本触发一次分析
        self.mi_counter = 0  # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本（不含 VDD，54 维）
        self.mi_score_target = []  # MI 目标为当前单角点 FoM
        # 增强后期权重
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0  # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数

        # gain优化相关
        self.seed_candidate_x = []  # 宽松种子候选（非正式 SPECS）
        self.best_gain = -np.inf
        self.best_fom = -np.inf
        self.best_y = None  # 最佳 FoM 对应的仿真结果 y
        # 高/低影响搜索阶段仿真调用预算（失败也消耗；≠有效样本条数）
        self.high_search_budget = 100
        self.low_search_budget = 100

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None  # 存储生成的超立方样本
        self.lhc_idx = 0  # 当前使用的超立方样本索引


    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        # VDD固定，C1/R1/R2 + 晶体管参数(17*3)
        return 3 + 3 * self.num_transistors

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

    def quality_score(self, y):
        return self.fom_calculator.get_fom(y)

    def is_valid_sample(self, y):
        """valid_sample：仿真返回可用，不要求满足正式 SPECS。"""
        return not is_failed_result(y)

    def is_seed_candidate(self, y):
        """宽松探索种子门槛；不能替代 meets_official_specs()。"""
        if not self.is_valid_sample(y):
            return False
        gain, gbw, pm, power = [float(v) for v in y[:4]]
        return (
            gain >= 20.0
            and gbw >= 2.5
            and 25.0 <= pm <= 150.0
            and 0.0 < power <= 3000.0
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
        """保存有效样本到 dbx/dby/dbfom；正式达标时 quality_sample_count += 1（不增加仿真次数）。

        统一在此比较并更新 best_fom / best_y（先验、主 LHS、高/低影响搜索均经此入库；失败不入库故不参与）。
        """
        self.dbx.append(np.asarray(x, dtype=float).copy())
        self.dby.append(np.asarray(y, dtype=float).copy())
        fom_val = float(fom)
        self.dbfom.append(fom_val)
        if self.is_high_quality(y):
            self.quality_sample_count += 1
        if fom_val > self.best_fom:
            self.best_fom = fom_val
            self.best_y = np.asarray(y, dtype=float).copy()

    def _mi_feature_to_full_dim(self, mi_indices):
        """MI 特征列 0..53 → 完整参数维 1..54（排除固定 VDD=0）。"""
        return (np.asarray(mi_indices, dtype=int) + 1).tolist()

    def calculate_mutual_info(self):
        """计算当前批次互信息并加权保存；Top10 高影响 + 其余低影响；MI 目标为当前单角点 FoM。

        mi_x 为 54 维（完整向量 [1:]）；分组结果保存完整参数向量索引。
        """
        if len(self.mi_x) < 2 or mutual_info_regression is None:
            return

        X = np.array(self.mi_x, dtype=float)
        target = np.array(self.mi_score_target, dtype=float)

        if X.ndim != 2 or X.shape[1] != 54:
            print(f"警告：MI 特征维数异常（期望 54，实际 {None if X.ndim != 2 else X.shape[1]}），跳过本次分析")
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
        print("映射：MI 特征列 0..53 ↔ 完整参数维 1..54（VDD=0 不参与）")
        top_n = 10  # 高影响维度数量

        # 按 MI 分数降序；结果转为完整参数向量索引
        sorted_mi = np.argsort(weighted_scores)[::-1]
        sorted_full = self._mi_feature_to_full_dim(sorted_mi)

        current_high = sorted_full[:top_n]
        current_low = sorted_full[top_n:]  # 其余全部 44 维

        print(f"本次高影响维度（top{top_n}，完整索引）：{current_high}")
        print(f"本次低影响维度（其余{len(current_low)}个，完整索引）：{current_low}")

        self.adjust_bounds(current_high, mi_scores)
        self.high_impact_dims = current_high
        self.low_impact_dims = current_low

        self.current_mi_index += 1


    def adjust_bounds(self, high_dims, current_scores):
        """动态调整高影响特征的参数边界。

        high_dims 为完整参数向量索引；对应 MI 分数用 current_scores[dim - 1]。
        C1/R1/R2（dim 1/2/3）保持原策略：不调整边界。
        """
        print("\n====== 开始动态调整高影响特征的参数边界 ======")

        max_score = np.max(current_scores) if np.max(current_scores) != 0 else 1e-6
        norm_scores = current_scores / max_score

        base_width_weight = 0.3
        base_length_weight = 0.3
        base_finger_weight = 0.3
        min_adjust_ratio = 0.05
        max_cumulative_ratio = 0.6

        for dim in high_dims:
            if dim == 0:
                continue

            if dim >= 4:
                param_type = (dim - 4) % 3
            else:
                # C1/R1/R2：原有策略不调整边界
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

            # 完整维 dim 对应 MI 特征列 dim-1
            mi_col = dim - 1
            dim_score = norm_scores[mi_col] if 0 <= mi_col < len(norm_scores) else 0.5
            adjust_weight = max(dim_score, min_adjust_ratio)

            if param_type == 1:  # width
                adjust_ratio = base_width_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(f"特征{dim}（width）- 调整幅度：{adjust_ratio:.2%}，新边界：[{new_low:.4f}, {curr_high:.4f}]")

            elif param_type == 0:  # length
                adjust_ratio = base_length_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(f"特征{dim}（length）- 调整幅度：{adjust_ratio:.2%}，新边界：[{new_low:.4f}, {curr_high:.4f}]")

            elif param_type == 2:  # finger
                adjust_ratio = base_finger_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [int(new_low), int(curr_high)]
                print(f"特征{dim}（finger）- 调整幅度：{adjust_ratio:.2%}，新边界：[{int(new_low)}, {int(curr_high)}]")

        print("=========================================\n")


    def calculate_final_top_features(self):
        """基于已有 MI 历史加权平均，最终分组为 Top10 高影响 + 其余低影响。"""
        if len(self.mi_score_history) == 0:
            print("警告：无互信息分析历史，无法分组高/低影响维度")
            self.high_impact_dims = []
            self.low_impact_dims = []
            return

        n_done = len(self.mi_score_history)
        n_expected = len(self.mi_weights)
        if n_done < n_expected:
            print(
                f"警告：仅完成{n_done}次互信息分析，预期{n_expected}次；"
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
        print("映射：MI 特征列 0..53 ↔ 完整参数维 1..54（VDD=0 不参与）")
        print(f"对 FoM 影响最大的参数维度（top{top_n}，完整索引）：{self.high_impact_dims}")
        print(f"对 FoM 影响较小的参数维度（其余{len(self.low_impact_dims)}个，完整索引）：{self.low_impact_dims}")
        print(f"最佳gain值：{self.best_gain:.4f}")
        print(f"最佳FoM值：{self.best_fom:.4f}")
        print("==========================================")


    def generate_lhc_samples(self, num_samples):
        """纯 LHS：按原始 bounds 将超立方样本映射为设计参数。"""
        samples = []
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = [3.30]  # VDD固定
            param_idx = 0

            # C1 / R1 / R2：连续变量，直接 low + u * (high - low)
            for dim in [1, 2, 3]:
                low, high = self.bounds[dim]
                x.append(low + lhc[i, param_idx] * (high - low))
                param_idx += 1

            # 晶体管参数：W/L 连续映射；finger 映射后四舍五入并裁剪为整数
            for dim in range(4, 3 * self.num_transistors + 4):
                low, high = self.bounds[dim]
                if (dim - 4) % 3 == 2:  # finger
                    val = low + round(lhc[i, param_idx] * (high - low))
                    x.append(int(np.clip(val, low, high)))
                else:  # length / width
                    x.append(low + lhc[i, param_idx] * (high - low))
                param_idx += 1

            samples.append(x)

        return samples


    def generate_one_sample(self):
        """从纯 LHS 样本池取一条；池耗尽后再生成下一批。"""
        if self.lhc_samples is None or self.lhc_idx >= len(self.lhc_samples):
            batch_size = max(10, min(30, self.mi_analysis_trigger))
            self.lhc_samples = self.generate_lhc_samples(batch_size)
            self.lhc_idx = 0

        sample = self.lhc_samples[self.lhc_idx]
        self.lhc_idx += 1
        return sample

    def inject_prior_high_quality_samples(self):
        """将人工先验 wlf_raw 仿真一次后加入样本库。

        不计入主 LHS 的 num_samples 有效样本预算，也不进入 MI 批次。
        计数仅经 SimulationTracker（phase=prior），勿再手工 +=1。
        """
        print("注入先验样本")
        raw_samples = np.array([_parse_num_with_unit(v) for v in wlf_raw], dtype=float)

        # 先验样本固定在011角点注入
        pvt = '011'
        print("====== 开始先验样本仿真（phase=prior）======")
        y_inject = self._simulate(pvt, raw_samples, phase="prior")

        if not self.is_valid_sample(y_inject):
            print(f"先验样本仿真失败 | PVT={pvt} | 返回结果={y_inject}")
            return

        fom = self.fom_calculator.get_fom(y_inject)
        self.record_sample(raw_samples, y_inject, fom)
        self.register_seed_candidate(raw_samples, y_inject)
        self.check_finish()

        print(
            f"人工先验已加入样本库 | "
            f"PVT={pvt} | "
            f"FoM={fom:.6f} | "
            f"正式质量计数={self.quality_sample_count} | "
            f"Gain={float(y_inject[0]):.4f}, "
            f"GBW={float(y_inject[1]):.4f}, "
            f"PM={float(y_inject[2]):.4f}, "
            f"Power={float(y_inject[3]):.4f}"
        )

    def generate_initial_samples(self):
        print(
            f"开始生成初始数据，共需{self.num_samples}个有效样本，"
            f"计划最多{len(self.mi_weights)}次互信息分析；"
            f"MI 权重耗尽后仍继续采样直至有效样本预算"
        )
        simulation_times = 0

        self.inject_prior_high_quality_samples()

        while simulation_times < self.num_samples:
            if self.initial_finish:
                print(
                    f"initial_finish=True，停止主采样循环；"
                    f"已采有效样本={simulation_times}"
                )
                break

            x = self.generate_one_sample()

            print(f"\n====== 开始 LHS 仿真（phase=initial_lhs）======")
            pvt = random.choice(self.typical_pvt_list)
            y = self._simulate(pvt, x, phase="initial_lhs")
            if not self.is_valid_sample(y):
                print(
                    f"样本{simulation_times + 1} | pvt={pvt} | "
                    f"仿真失败/无效，不入库不进 MI（已计入仿真次数）"
                )
                continue

            gain = y[0]
            print(
                f"样本{simulation_times + 1} | pvt={pvt} 的仿真结果："
                f"gain={gain:.4f}, 其他性能={y[1:]}"
            )

            # 更新最佳gain（仅日志）
            if gain > self.best_gain:
                self.best_gain = gain
                print(f"更新最佳gain：{self.best_gain:.4f}")

            fom = self.quality_score(y)
            self.record_sample(x, y, fom)
            self.register_seed_candidate(x, y)

            # 仅有效 LHS 样本进入 MI 批次；排除固定 VDD，特征为完整向量 [1:]（54 维）
            self.mi_x.append(np.asarray(x, dtype=float)[1:].copy())
            self.mi_score_target.append(fom)

            simulation_times += 1
            self.mi_counter += 1
            print(
                f"当前样本计数：{simulation_times}，互信息触发计数：{self.mi_counter}，"
                f"正式质量计数：{self.quality_sample_count}"
            )

            if self.mi_counter >= self.mi_analysis_trigger:
                if self.current_mi_index < len(self.mi_weights):
                    self.calculate_mutual_info()
                else:
                    print(
                        "[MI] 权重列表已耗尽，跳过后续互信息分析，"
                        "继续采样直至 num_samples 有效样本预算"
                    )
                self.mi_counter = 0
                self.mi_x = []
                self.mi_score_target = []

            self.check_finish()

        # 主LHS → 最终MI高低分组 → 高影响局部开发 → 低影响多样性探索
        self.calculate_final_top_features()
        if not self.initial_finish:
            print(
                f"\n====== 阶段切换：高影响局部开发"
                f"（预算={self.high_search_budget}次仿真调用）======"
            )
            self.local_search_around_best()
        else:
            print("已达正式质量提前停止阈值，跳过高影响局部开发")

        if not self.initial_finish:
            print(
                f"\n====== 阶段切换：低影响多样性探索"
                f"（预算={self.low_search_budget}次仿真调用）======"
            )
            self.low_impact_exploration()
        else:
            print("已达正式质量提前停止阈值，跳过低影响多样性探索")

        self.initial_finish = True
        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳gain：{self.best_gain:.4f}，"
            f"最佳FoM：{self.best_fom:.4f}，"
            f"正式质量计数：{self.quality_sample_count}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"高/低影响搜索预算：{self.high_search_budget}/{self.low_search_budget}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )

        # 打印所有高质量样本
        self.print_all_high_quality_samples()

        high_quality_samples = []
        for x, y, fom in zip(self.dbx, self.dby, self.dbfom):
            if self.is_high_quality(y):
                high_quality_samples.append(x)

        # >=50 返回全部正式质量样本；不足 50 统一按 FoM Top-K（至多 200）
        if len(high_quality_samples) >= 50:
            return high_quality_samples

        top_n = min(200, len(self.dbx))
        if top_n == 0:
            return []
        print(
            f"正式质量样本不足50条（当前{len(high_quality_samples)}），"
            f"按 FoM 返回 Top-{top_n}"
        )
        idx = np.argsort(self.dbfom)[::-1][:top_n]
        return [
            self.dbx[i].tolist() if isinstance(self.dbx[i], np.ndarray) else list(self.dbx[i])
            for i in idx
        ]


    def local_search_around_best(self):
        """高影响维度局部开发：固定 high_search_budget 次仿真预算（失败也消耗）。"""
        if self.initial_finish:
            print("initial_finish=True，跳过高影响维度局部开发")
            return

        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0 or len(self.high_impact_dims) == 0:
            print("无基础样本或高影响维度，跳过高影响维度局部开发")
            return

        print(
            f"\n====== 开始高影响维度局部开发"
            f"（预算={self.high_search_budget}次仿真调用，扰动约10%高影响维度）======"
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

            # 仅跳过固定 VDD；C1/R1/R2 与 W/L/finger 均可扰动
            for dim in perturb_dims:
                dim = int(dim)
                if dim == 0:
                    continue

                val = new_x[dim]
                if dim >= 4 and (dim - 4) % 3 == 2:  # finger：±1
                    step = perturb_params["finger"]
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # C1/R1/R2 或 W/L：±0.1% 均匀相对扰动
                    if dim >= 4 and (dim - 4) % 3 == 1:
                        ratio = perturb_params["width"]
                    elif dim >= 4 and (dim - 4) % 3 == 0:
                        ratio = perturb_params["length"]
                    else:
                        ratio = ratio_val
                    delta = random.uniform(-ratio, ratio) * base_x[dim]
                    new_x[dim] = np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            print("====== 开始局部搜索仿真（phase=local_search）======")
            y = self._simulate(self.pvt_fixed, new_x, phase="local_search")
            if not self.is_valid_sample(y):
                print(f"高影响局部开发仿真失败 | PVT={self.pvt_fixed}，消耗预算并跳过入库")
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)

            if self.is_high_quality(y):
                print(f"找到高质量样本（正式质量计数={self.quality_sample_count}）")

            self.check_finish()

        print("高影响维度局部开发完成")


    def low_impact_exploration(self):
        """低影响维度多样性探索：固定 low_search_budget 次仿真预算（失败也消耗）。

        基样本 = 当前 Top10 FoM + seed_candidate_x[:10]，np.allclose 去重后轮流选用。
        phase 保留 "noise"，不新建 phase。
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
            f"（预算={self.low_search_budget}次仿真调用，"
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
                if dim >= 4 and (dim - 4) % 3 == 2:  # finger：随机 ±1 或 ±2
                    step = random.choice([1, 2])
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    # C1/R1/R2 与 W/L：均匀 ±10% 相对扰动
                    ratio = random.uniform(-0.1, 0.1)
                    new_x[dim] = np.clip(
                        val * (1.0 + ratio),
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            print("====== 开始低影响多样性探索仿真（phase=noise）======")
            y = self._simulate(self.pvt_fixed, new_x, phase="noise")
            if not self.is_valid_sample(y):
                print(f"低影响多样性探索仿真失败 | PVT={self.pvt_fixed}，消耗预算并跳过入库")
                continue

            fom = self.fom_calculator.get_fom(y)
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)
            print(f"低影响多样性探索找到有效样本，gain={float(y[0]):.4f}")
            self.check_finish()

        print("低影响维度多样性探索完成")


    # === 辅助函数 ===
    def get_quality_tier(self, y):
        """单目标高质量判定：Gain>=40, GBW>=5, 55<=PM<=120, Power<=1000（正式 SPECS）"""
        if meets_official_specs(y):
            return "target_met"
        return None

    def is_high_quality(self, y, strict=True):
        """判断样本是否为高质量（按正式 SPECS：40/5/[55,120]/1000）"""
        return self.get_quality_tier(y) is not None

    def check_finish(self):
        """正式质量样本达到 early_stop 阈值则提前结束当前及后续搜索。"""
        if self.quality_sample_count >= self.quality_early_stop_count:
            self.initial_finish = True
            print(
                f"已找到{self.quality_early_stop_count}个满足目标约束的高质量样本，"
                f"提前结束采样（quality_sample_count={self.quality_sample_count}）"
            )

    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10):
        """获取FOM最高的top_n个样本"""
        if len(self.dbfom) == 0:
            return []
        top_indices = np.argsort(self.dbfom)[::-1][:top_n]
        return [x_list[i] for i in top_indices]

    def print_all_high_quality_samples(self):
        """打印所有高质量样本的详细信息"""
        print("\n\n====== 所有高质量样本汇总 ======")
        high_quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if self.is_high_quality(y):
                high_quality_samples.append((i + 1, x, y, fom))

        if not high_quality_samples:
            print("未找到高质量样本")
            return

        print(f"共找到{len(high_quality_samples)}个高质量样本：")
        for idx, x, y, fom in high_quality_samples:
            print(f"\n样本ID: {idx}")
            print(f"性能指标: gain={y[0]:.4f}, 其他性能={y[1:]}")
            print(f"FOM值: {fom:.4f}")
            print(f"VDD: {x[0]}V")
            print(f"C1: {x[1]:.4f}, R1: {x[2]:.4f}, R2: {x[3]:.4f}")
            print("关键晶体管参数（高影响维度）:")
            for dim in self.high_impact_dims:
                if dim >= 4:  # 只打印晶体管参数
                    param_type = (dim - 4) % 3
                    transistor_idx = (dim - 4) // 3
                    param_name = ["长度", "宽度", "指数量"][param_type]
                    print(f"  晶体管{transistor_idx} {param_name}: {x[dim]}")
        print("\n======================================")


if __name__ == "__main__":
    bounds = generate_initial_bounds_foldedcascode()
    Sampler =InitialSampling_DataSet(00, bounds, 10, time.time())
    Sampler.generate_initial_samples()