import random
import time
import importlib
import numpy as np
from scipy.stats import qmc

from A2C_Network_vco import FOMCalculator, meets_formal_specs
from generate_vco import generate_initial_bounds_vco
from progress_recorder import record_progress
from simulation_tracker import (
    SEED_CANDIDATE_THRESHOLDS,
    default_presample_pvt_pool,
    get_tracker,
    is_failed_result,
    run_spectre_simulation,
)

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
        self.best_y = None
        self.start_time = start_time
        self.simulation_times = get_tracker().initial_sampling_count()
        self.initial_finish = False
        self.pvt_pool = list(default_presample_pvt_pool())
        self.pvt_pointer = 0
        self.fom_calculator = FOMCalculator()

        # Parameter layout detection
        self.variable_start = 0
        self.transistor_start = self.variable_start
        self.num_transistors = 13    # 晶体管组数
        self.transistor_param_dims = self.num_transistors * 3  # [W, L, NF] * 13 = 39

        # 互信息相关配置：Top-10 高影响 + 其余全部低影响（完整 39 维，索引 0…38）
        self.high_impact_dims = []  # 高影响维度（MI 降序 Top-10）
        self.low_impact_dims = []   # 低影响维度（其余全部）
        self.mi_analysis_trigger = 30   # 每30条有效主LHS样本分析一次
        self.mi_counter = 0     # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本（完整设计向量，不含固定VDD裁剪）
        self.mi_score_target = []  # MI 目标为单角点 FoM
        # 增强后期权重（最多10次；不足时仍按已有历史汇总）
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0   # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数

        # 宽松探索种子（非正式 SPECS；用于后续探索基样本）
        self.seed_candidate_x = []
        self.seed_candidate_thresholds = dict(SEED_CANDIDATE_THRESHOLDS)
        self.high_search_budget = 100  # 高影响局部开发：最多 100 次单角点调用 → phase=local_search
        self.low_search_budget = 100   # 低影响多样性探索：最多 100 次单角点调用 → phase=noise

        # 正式质量提前终止：入库时按 meets_formal_specs 累加，达到阈值则 initial_finish
        self.quality_sample_count = 0
        self.quality_early_stop_count = 200
        self.termination_reason = None

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None     # 存储生成的超立方样本
        self.lhc_idx = 0    # 当前使用的超立方样本索引

    def _sync_simulation_times(self):
        """用 tracker 的初始采样相关阶段刷新本地计数（含失败）。"""
        self.simulation_times = get_tracker().initial_sampling_count()

    def _simulate(self, pvt, x, phase):
        """唯一仿真入口：经 SimulationTracker 包装；父进程写一行进度。"""
        y = run_spectre_simulation(pvt, x, phase=phase)
        self._sync_simulation_times()
        record_progress(str(phase), [(pvt, y)])
        print(f"====== 当前初始采样阶段仿真累计：{self.simulation_times} ======")
        return y

    def get_param_dim_count(self):
        """计算需要采样的参数维度总数"""
        return len(self.bounds)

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
        """正式高质量判定：统一走 meets_formal_specs（SPECS + 有限值 + 物理正性）。"""
        return meets_formal_specs(y)

    def quality_score(self, y):
        # 计算FOM值（统一走 FOMCalculator / compute_fom_components）
        return self.fom_calculator.get_fom(y)

    def is_valid_sample(self, y):
        """有效样本：可解析且仿真成功即可入库，不要求满足正式 SPECS。

        失败判定唯一入口：tracker.is_failed_result（统一占位 + 历史全零）。
        """
        return not is_failed_result(y)

    def is_seed_candidate(self, y):
        """宽松探索种子门槛（非正式可行判定）。

        先要求有效，再要求 seed_candidate_thresholds（默认 -75 / 1.5 / 6.8）；
        正式 SPECS 为 -90 / 2.5 / 3.4。
        """
        if not self.is_valid_sample(y):
            return False
        try:
            phase_noise, output_swing, power = [float(v) for v in list(y)[:3]]
        except (TypeError, ValueError):
            return False
        thr = self.seed_candidate_thresholds
        return (
            phase_noise <= float(thr["phase_noise_max"])
            and output_swing >= float(thr["output_swing_min"])
            and 0.0 < power <= float(thr["power_max"])
        )

    def register_seed_candidate(self, x, y):
        """通过宽松门槛则登记设计向量副本（np.allclose 简单去重）。"""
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
        """统一将设计、仿真结果与 FoM 副本写入 dbx/dby/dbfom，并更新 best_fom/best_y。

        入库后仅当 meets_formal_specs(y) 为真时 quality_sample_count += 1；
        更新最佳 FoM / 登记 seed_candidate 不在此重复计数。
        """
        self.dbx.append(np.asarray(x, dtype=float).copy())
        self.dby.append(np.asarray(y, dtype=float).copy())
        fom_val = float(fom)
        self.dbfom.append(fom_val)
        if fom_val > self.best_fom:
            self.best_fom = fom_val
            self.best_y = np.asarray(y, dtype=float).copy()
        if meets_formal_specs(y):
            self.quality_sample_count += 1

    def calculate_mutual_info(self):
        """计算当前批次互信息并加权保存。
        分组：MI 降序 Top-10 → high_impact_dims；其余全部 → low_impact_dims。
        VCO 无固定 VDD：mi_x 为完整 39 维（索引 0…38），不做列偏移。
        """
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

        weight_idx = min(self.current_mi_index, len(self.mi_weights) - 1)
        current_weight = self.mi_weights[weight_idx]
        weighted_scores = mi_scores * current_weight
        self.mi_score_history.append(weighted_scores)

        print(
            f"\n====== 第{self.current_mi_index + 1}次互信息分析"
            f"（目标=单角点FoM，权重：{current_weight}，特征=完整39维）======"
        )
        sorted_indices = np.argsort(weighted_scores)[::-1]
        top_n = min(10, len(sorted_indices))
        # MI 特征列索引即完整设计向量索引（variable_start=0，无 +1）
        current_high = sorted_indices[:top_n] + self.variable_start
        current_low = sorted_indices[top_n:] + self.variable_start

        self.high_impact_dims = np.array(current_high, dtype=int)
        self.low_impact_dims = np.array(current_low, dtype=int)

        print(f"本次高影响维度（Top-{top_n}）：{self.high_impact_dims.tolist()}")
        print(
            f"本次低影响维度（其余全部，{len(self.low_impact_dims)}个）："
            f"{self.low_impact_dims.tolist()}"
        )

        # adjust_bounds / 搜索均使用完整向量索引；mi_scores 列序与 0…38 一致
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
        """计算最终高/低影响维度：
        MI 排名前 10 为高影响，其余全部为低影响。
        若实际分析不足 10 次，仍基于已有 MI 历史汇总，并打印实际次数。
        """
        if len(self.mi_score_history) == 0:
            print("警告：互信息历史为空，无法计算高/低影响维度")
            return

        actual_n = len(self.mi_score_history)
        if actual_n < len(self.mi_weights):
            print(
                f"提示：仅完成{actual_n}次互信息分析（预期{len(self.mi_weights)}次），"
                f"仍基于已有历史计算最终分组"
            )

        avg_scores = np.mean(self.mi_score_history, axis=0)
        sorted_indices = np.argsort(avg_scores)[::-1]

        top_n = min(10, len(sorted_indices))
        # MI 列索引即完整向量索引（variable_start=0）
        self.high_impact_dims = np.array(
            sorted_indices[:top_n] + self.variable_start, dtype=int
        )
        self.low_impact_dims = np.array(
            sorted_indices[top_n:] + self.variable_start, dtype=int
        )

        print("\n====== 最终互信息分析结果（加权平均，完整向量索引）======")
        print("MI 分析目标为单角点 FoM，FoM 越大越好")
        print(f"完成分析次数={actual_n} / 权重列表={self.mi_weights}")
        print(f"高影响维度（Top-{top_n}）：{self.high_impact_dims.tolist()}")
        print(
            f"低影响维度（其余全部，{len(self.low_impact_dims)}个）："
            f"{self.low_impact_dims.tolist()}"
        )
        print(f"最佳FOM值：{self.best_fom:.4f}")
        print("==========================================")

    def clip(self, x):
        if isinstance(x, list):
            x = np.array(x, dtype=float)
        x = np.clip(x, self.lb, self.ub)

        # round all finger dims
        for dim in range(self.variable_start, len(x)):
            if self.is_finger_dim(dim):
                x[dim] = int(round(x[dim]))

        return x

    def generate_lhc_samples(self, num_samples):
        """纯 LHS：按原始 bounds 将超立方样本映射为设计参数。"""
        samples = []
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = []
            param_idx = 0

            for dim in range(self.variable_start, len(self.bounds)):
                low, high = self.bounds[dim]
                u = lhc[i, param_idx]
                if self.is_finger_dim(dim):
                    # NF：原始范围内映射、四舍五入并裁剪成整数
                    val = int(np.clip(round(low + u * (high - low)), low, high))
                else:
                    # W/L：low + u * (high - low)
                    val = float(low + u * (high - low))
                x.append(val)
                param_idx += 1

            samples.append(self.clip(np.array(x, dtype=float)))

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

    def inject_prior_high_quality_samples(self):
        print("注入先验样本")
        # 注意：这里必须是 float（SI单位），不能用 '2.8u' 这类字符串
        raw_sample = [
            # Grp1  INUHDV3 pch
            2.8e-6, 220e-9, 1,
            # Grp2  INUHDV3 nch
            2.0e-6, 220e-9, 1,
            # Grp3  Tune nch
            6.5e-6, 240e-9, 10,
            # Grp4  Tune nch
            6.5e-6, 240e-9, 10,
            # Grp5  Tune nch
            6.5e-6, 240e-9, 10,
            # Grp6  Tune nch
            6.5e-6, 240e-9, 10,
            # Grp7  Tune pch
            9.2e-6, 240e-9, 16,
            # Grp8  Tune pch
            9.2e-6, 240e-9, 16,
            # Grp9  Tune pch
            9.2e-6, 240e-9, 16,
            # Grp10 NAND pch
            1.8e-6, 220e-9, 1,
            # Grp11 NAND pch
            1.8e-6, 220e-9, 1,
            # Grp12 NAND nch
            700e-9, 220e-9, 1,
            # Grp13 NAND nch
            700e-9, 220e-9, 1
        ]
        x = self.clip(np.array(raw_sample, dtype=float))
        pvt = self.sample_pvt()
        print("====== 开始先验样本仿真 ======")
        y = self._simulate(pvt, x.tolist(), phase="prior")
        if not self.is_valid_sample(y):
            print(f"先验样本仿真失败/无效 | PVT={pvt} | 返回结果={y}，跳过入库")
            return
        fom = self.fom_calculator.get_fom(y)

        print(
            f"先验样本指标 | PVT={pvt} | "
            f"PhaseNoise={y[0]:.6f}, OutputSwing={y[1]:.6f}, Power={y[2]:.6f}, FOM={fom:.6f}"
        )

        # 先验只仿真一次：入库但不占主 LHS 预算，也不进入 MI；正式达标只计一次
        self.record_sample(x, y, fom)
        self.register_seed_candidate(x, y)
        self.check_finish()
        print(
            f"注入完成 | 正式质量计数={self.quality_sample_count} | "
            f"termination_reason={self.termination_reason}"
        )

    def check_finish(self):
        """正式质量样本达到 early_stop 阈值则提前结束（直接读计数器，不扫 dby）。"""
        if self.quality_sample_count >= self.quality_early_stop_count:
            self.initial_finish = True
            self.termination_reason = "reached_quality_count"
            print(
                f"已找到{self.quality_sample_count}个正式质量样本"
                f"（meets_formal_specs），提前结束采样"
            )

    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10):
        """获取FOM最高的top_n个样本"""
        if len(fom_list) == 0:
            return []
        # 按FOM降序排序
        sorted_indices = np.argsort(fom_list)[::-1]
        top_indices = sorted_indices[:top_n]
        return [x_list[i] for i in top_indices]

    def local_search_around_best(self):
        """高影响维度局部开发：最多 high_search_budget 次单角点调用（失败也消耗）。

        Top-10 FoM 轮流作基样本（search_idx % len），避免内层循环耗尽预算在首个基样本；
        每次扰动约 10% 高影响维度。W/L 均匀 ±0.1% 相对扰动，NF ±1；
        按 adjusted_bounds 裁剪后再 clip()，NF 保持整数。仍用 sample_pvt() 15 角点轮转。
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
            f"（预算={self.high_search_budget}次单角点调用，扰动约10%高影响维度）======"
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
                f"基样本索引={search_idx % len(base_samples)}，"
                f"扰动维度（{num_perturb}个）：{perturb_dims}"
            )

            for dim in perturb_dims:
                dim = int(dim)
                if dim < self.variable_start:
                    continue

                val = new_x[dim]
                if self.is_finger_dim(dim):
                    step = perturb_params["finger"]
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    ratio = perturb_params["width"]
                    delta = random.uniform(-ratio, ratio) * max(abs(base_x[dim]), 1e-15)
                    new_x[dim] = np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            new_x = self.clip(new_x)
            print("====== 开始高影响局部开发仿真 ======")
            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x.tolist(), phase="local_search")
            if not self.is_valid_sample(y):
                print(f"高影响局部开发仿真失败/无效 | PVT={pvt}，消耗预算并跳过入库")
                continue

            fom = self.fom_calculator.get_fom(y)
            old_best_fom = self.best_fom
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)
            if self.best_fom > old_best_fom:
                print(f"更新最佳FOM：{self.best_fom:.4f}")
            if self.is_high_quality(y):
                print(
                    f"高影响局部开发找到正式质量样本"
                    f"（quality_sample_count={self.quality_sample_count}）"
                )
            self.check_finish()

        print("高影响维度局部开发完成")

    def low_impact_exploration(self):
        """低影响维度多样性探索：最多 low_search_budget 次单角点调用（失败也消耗）。

        基样本 = Top-10 FoM + seed_candidate_x[:10]，np.allclose 去重后轮流使用；
        每次扰动 min(4, max(1, round(0.15 * 低影响维数))) 个维度；
        W/L 均匀 ±10% 相对扰动，NF 随机 ±1 或 ±2；
        按 adjusted_bounds 裁剪后再 clip()，NF 保持整数。仍用 sample_pvt() 15 角点轮转。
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

        valid_low_dims = [int(dim) for dim in self.low_impact_dims]
        if len(base_samples) == 0 or len(valid_low_dims) == 0:
            print("无基础样本或低影响维度，跳过低影响维度多样性探索")
            return

        print(
            f"\n====== 开始低影响维度多样性探索"
            f"（预算={self.low_search_budget}次单角点调用，"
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
                f"基样本索引={search_idx % len(base_samples)}，"
                f"扰动维度（{num_perturb}个）：{perturb_dims}"
            )

            for dim in perturb_dims:
                dim = int(dim)
                val = new_x[dim]
                if self.is_finger_dim(dim):
                    step = random.choice([1, 2])
                    delta = random.choice([-step, step])
                    new_x[dim] = int(np.clip(
                        val + delta,
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    ))
                else:
                    ratio = random.uniform(-0.1, 0.1)
                    new_x[dim] = np.clip(
                        val * (1.0 + ratio),
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

            new_x = self.clip(new_x)
            print("====== 开始低影响多样性探索仿真 ======")
            pvt = self.sample_pvt()
            y = self._simulate(pvt, new_x.tolist(), phase="noise")
            if not self.is_valid_sample(y):
                print(f"低影响多样性探索仿真失败/无效 | PVT={pvt}，消耗预算并跳过入库")
                continue

            fom = self.fom_calculator.get_fom(y)
            old_best_fom = self.best_fom
            self.record_sample(new_x, y, fom)
            self.register_seed_candidate(new_x, y)
            if self.best_fom > old_best_fom:
                print(f"更新最佳FOM：{self.best_fom:.4f}")
            if self.is_high_quality(y):
                print(
                    f"低影响多样性探索找到正式质量样本"
                    f"（quality_sample_count={self.quality_sample_count}），"
                    f"phase_noise={y[0]:.4f}, output_swing={y[1]:.4f}, power={y[2]:.4f}"
                )
            self.check_finish()

        print("低影响维度多样性探索完成")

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
            phase_noise, output_swing, power = y[0], y[1], y[2]
            print(f"\n样本ID: {idx}")
            print(f"性能指标: phase_noise={phase_noise:.4f}, output_swing={output_swing:.4f}, power={power:.4f}")
            print(f"FOM值: {fom:.4f}")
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
            f"开始生成 vco 初始数据：主LHS有效样本预算={self.num_samples}，"
            f"质量提前终止阈值={self.quality_early_stop_count}，"
            f"计划最多{len(self.mi_weights)}次互信息分析"
            f"（MI权重用尽后仍继续采样至预算或质量提前结束）"
        )
        self.inject_prior_high_quality_samples()
        simulation_times = 0  # 主 LHS 有效样本计数（失败不占这 300 条）

        while simulation_times < self.num_samples:
            if self.initial_finish:
                print(
                    f"initial_finish=True（reason={self.termination_reason}），"
                    f"停止主LHS；已采有效样本={simulation_times}"
                )
                break

            x = self.generate_one_sample()
            print(f"\n====== 开始主LHS仿真（有效样本进度 {simulation_times}/{self.num_samples}）======")

            pvt = self.sample_pvt()
            y = self._simulate(pvt, x.tolist(), phase="initial_lhs")
            if not self.is_valid_sample(y):
                print(
                    f"样本{simulation_times + 1} | 仿真失败/无效 | PVT={pvt} | "
                    f"返回结果={y}，已计入真实仿真尝试、不占主LHS预算、不入库、不进MI"
                )
                continue

            # 有效样本只算一次 FoM，统一入库；违约结果同样入库
            fom = self.quality_score(y)
            print(
                f"样本{simulation_times + 1} | PVT={pvt} | FOM={fom:.4f} | "
                f"phase_noise={y[0]:.6f}, output_swing={y[1]:.6f}, power={y[2]:.6f}"
            )

            self.record_sample(x, y, fom)
            self.register_seed_candidate(x, y)

            if self.is_high_quality(y):
                print(
                    f"样本{simulation_times + 1}满足正式 SPECS "
                    f"（quality_sample_count={self.quality_sample_count}）| "
                    f"phase_noise={y[0]:.6f}, output_swing={y[1]:.6f}, power={y[2]:.6f}"
                )

            # 仅有效主 LHS 进入 MI；权重用尽后停止新分析但仍累计触发批次清空
            if np.isfinite(fom):
                self.mi_x.append(x[self.variable_start:].copy())
                self.mi_score_target.append(fom)
                self.mi_counter += 1
            else:
                print(f"样本{self.simulation_times}分数无效（NaN/Inf），跳过互信息统计")

            simulation_times += 1
            print(
                f"当前主LHS有效样本计数：{simulation_times}/{self.num_samples}，"
                f"互信息触发计数：{self.mi_counter}，"
                f"正式质量计数：{self.quality_sample_count}，"
                f"真实仿真尝试累计：{self.simulation_times}"
            )

            if self.mi_counter >= self.mi_analysis_trigger:
                if self.current_mi_index < len(self.mi_weights):
                    self.calculate_mutual_info()
                else:
                    print(
                        "[MI] 权重列表已耗尽，跳过后续互信息分析，"
                        "继续采样直至主LHS有效样本预算或质量提前结束"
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

        # 初始采样后执行优化流程；提前终止则跳过后续阶段
        self.calculate_final_top_features()
        if not self.initial_finish:
            self.local_search_around_best()
        else:
            print(
                f"已达提前终止条件，跳过高影响局部开发"
                f"（reason={self.termination_reason}）"
            )

        if not self.initial_finish:
            print("\n====== 开始基于低影响特征的多样性探索======")
            self.low_impact_exploration()
        else:
            print(
                f"已达提前终止条件，跳过低影响多样性探索"
                f"（reason={self.termination_reason}）"
            )

        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳FOM：{self.best_fom:.4f}，"
            f"主LHS有效样本：{simulation_times}/{self.num_samples}，"
            f"正式质量计数：{self.quality_sample_count}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"termination_reason={self.termination_reason}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )
        self.print_all_high_quality_samples()

        # 正式质量样本 ≥50 则返回这些；否则返回 FoM 最高至多 200 条（最终可扫库）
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
    bounds = generate_initial_bounds_vco()
    sampler = InitialSampling_DataSet(300, bounds, seed=0, start_time=time.time())
    samples = sampler.generate_initial_samples()
    print(f"returned samples: {len(samples)}")
