import random
import time
import importlib
import numpy as np
from scipy.stats import qmc

from pvtf_comparator import pvtf_comparator_circuit_compat
from A2C_Network_comparator import FOMCalculator
from generate_comparator import generate_initial_bounds_comparator

try:
    mutual_info_regression = importlib.import_module(
        "sklearn.feature_selection"
    ).mutual_info_regression
except Exception:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None


simulate_function = pvtf_comparator_circuit_compat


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
        self.best_fom_list = []
        self.best_fom = -np.inf
        self.best_x = None
        self.best_y = None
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

        # 互信息相关配置 - 区分高/中/低影响特征
        self.high_impact_dims = []  # 高影响维度（top10）
        self.mid_impact_dims = []   # 中影响维度（中间部分）
        self.low_impact_dims = []   # 低影响维度（bottom10）
        self.mi_analysis_trigger = 30   # (可调50)每30次仿真进行一次互信息分析
        self.mi_counter = 0     # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本
        self.mi_score_target = []
        # 增强后期权重
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0   # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数
        self.bounds_adjust_history = []     # 边界调整历史记录

        # 低质量区域标记机制
        self.low_quality_regions = {}   # 低质量区间列表
        self.region_penalty = {}    # 采样惩罚系数
        self.penalty_threshold = 3  # 被标记超过3次视为低质量区域
        self.min_sampling_prob = 0.05   # 最低采样概率

        # 样本搜索池
        self.high_quality_x = []    # 高质量样本池
        self.noise_priority_x = []  # 低噪声通道样本
        self.power_focus_x = []     # 低功耗通道样本
        self.local_search_count = 10

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None     # 存储生成的超立方样本
        self.lhc_idx = 0    # 当前使用的超立方样本索引

    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        return len(self.bounds) - self.variable_start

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

    def normalize_param(self, x):
        """将参数归一化到[0,1]区间（排除VDD）"""
        normalized = []
        for dim in range(self.variable_start, len(x)):
            low, high = self.bounds[dim]
            normalized.append((x[dim] - low) / (high - low + 1e-12))
        return np.clip(normalized, 0, 1)

    def register_quality_sample(self, x, y):
        """记录高质量样本（单阶段逻辑）。"""
        if not self.is_high_quality(y):
            return

        self.high_quality_x.append(x.copy())
        # 兼容旧字段：仍保留通道样本池，但不再作为分阶段控制条件
        if float(y[2]) <= 60.0:
            self.noise_priority_x.append(x.copy())
        if float(y[1]) <= 60.0:
            self.power_focus_x.append(x.copy())

    def is_high_quality(self, y):
        """高质量判定（固定严格阈值）。"""
        vals = np.array(y, dtype=float).flatten()
        if vals.shape[0] < 3:
            return False
        offset, power, noise = vals[:3]
        if not np.all(np.isfinite([offset, power, noise])):
            return False
        if offset <= 0 or power <= 0 or noise <= 0:
            return False

        return (offset <= 650.0) and (power <= 50.0) and (noise <= 30.0)

    def quality_score(self, y):
        # 计算FOM值
        return self.fom_calculator.get_fom(y)

    def is_simulation_failed(self, y):
        """判断仿真是否失败（后端失败回退值或非有限值）"""
        vals = np.array(y, dtype=float).flatten()
        if vals.shape[0] < 3:
            return True
        if not np.all(np.isfinite(vals[:3])):
            return True
        # pvtf_comparator 失败回退值为 [1e9, 1e9, 1e9]
        return bool(np.any(vals[:3] >= 1e8))

    def mark_high_quality_regions(self, x, y):
        """标记高质量样本所在的参数区域，增加该区域的采样概率"""
        if not self.is_high_quality(y):
            return

        x_norm = self.normalize_param(x)    #归一化参数值到[0,1]区间
        for dim_local in range(len(x_norm)):
            actual_dim = dim_local + self.variable_start
            bin_idx = int(np.clip(np.floor(x_norm[dim_local] * 50), 0, 49))
            self.region_penalty[(actual_dim, bin_idx)] = 2.0


    def mark_low_quality_regions(self, x, y):
        """标记低质量样本所在的参数区域，增加该区域的采样惩罚"""
        if self.is_high_quality(y):
            return

        x_norm = self.normalize_param(x)
        for dim_local in range(len(x_norm)):
            actual_dim = dim_local + self.variable_start
            bin_idx = int(np.clip(np.floor(x_norm[dim_local] * 50), 0, 49))
            key = (actual_dim, bin_idx)

            # 更新区域标记计数
            if key not in self.low_quality_regions:
                self.low_quality_regions[key] = 1
            else:
                self.low_quality_regions[key] += 1

            # 计算惩罚系数（被标记次数越多，惩罚越重）
            count = self.low_quality_regions[key]
            if count >= self.penalty_threshold:
                excess = count - self.penalty_threshold
                penalty = 1.0 - (1 - np.exp(-0.5 * excess)) * 0.9
                self.region_penalty[key] = max(penalty, self.min_sampling_prob)

    def get_sampling_probability(self, dim, value):
        """获取指定维度和值的采样概率（受低质量区域惩罚影响）"""
        # 计算归一化值和所在bin
        low, high = self.bounds[dim]
        norm_val = (value - low) / (high - low + 1e-12)
        bin_idx = int(np.clip(np.floor(norm_val * 50), 0, 49))
        # 返回惩罚后的概率（默认1.0）
        return self.region_penalty.get((dim, bin_idx), 1.0)

    def calculate_mutual_info(self):
        """计算当前批次的互信息并加权保存，区分高/中/低影响维度"""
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
        top_n = min(10, len(weighted_scores) // 3 if len(weighted_scores) >= 10 else len(weighted_scores))
        bottom_n = top_n

        # 排序所有维度（从高到低）
        sorted_indices_local = np.argsort(weighted_scores)[::-1]
        current_high_local = sorted_indices_local[:top_n]   #高影响维度
        current_low_local = sorted_indices_local[-bottom_n:] if bottom_n > 0 else np.array([], dtype=int)   #低影响维度

        # 计算中影响维度数量（总维度 - 高 - 低）
        mid_start = top_n
        mid_end = len(sorted_indices_local) - bottom_n
        mid_end = max(mid_start, mid_end)
        current_mid_local = sorted_indices_local[mid_start:mid_end]     #中影响维度

        # map local dim -> global dim
        self.high_impact_dims = current_high_local + self.variable_start
        self.mid_impact_dims = current_mid_local + self.variable_start
        self.low_impact_dims = current_low_local + self.variable_start

        print(f"本次高影响维度：{self.high_impact_dims}")
        print(f"本次中影响维度：{self.mid_impact_dims}")
        print(f"本次低影响维度：{self.low_impact_dims}")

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

        self.bounds_adjust_history.append(
            {
                "mi_index": self.current_mi_index,
                "high_dims": np.array(high_dims).tolist(),
                "adjusted_bounds": [b.copy() for b in self.adjusted_bounds],
            }
        )
        print("=========================================\n")

    def calculate_final_top_features(self):
        """计算最终高/中/低影响维度（高10+低10+中间为中）"""
        if len(self.mi_score_history) == 0:
            print("警告：互信息历史为空，无法计算高/中/低影响维度")
            return

        if len(self.mi_score_history) < len(self.mi_weights):
            print(f"提示：仅完成{len(self.mi_score_history)}次互信息分析，按当前可用结果计算影响维度")

        avg_scores = np.mean(self.mi_score_history, axis=0)
        sorted_local = np.argsort(avg_scores)[::-1]

        top_n = min(10, len(sorted_local))
        bottom_n = min(10, max(0, len(sorted_local) - top_n))

        # 计算中影响维度范围
        mid_start = top_n
        mid_end = len(sorted_local) - bottom_n
        mid_end = max(mid_start, mid_end)
        
        # 最终分类
        self.high_impact_dims = sorted_local[:top_n] + self.variable_start
        self.low_impact_dims = sorted_local[-bottom_n:] + self.variable_start if bottom_n > 0 else np.array([], dtype=int)
        self.mid_impact_dims = sorted_local[mid_start:mid_end] + self.variable_start

        print("\n====== 最终互信息分析结果（加权平均）======")
        print(f"{len(self.mi_weights)}次分析的权重分别为：{self.mi_weights}")
        print(f"对FOM影响最大的{top_n}个维度：{self.high_impact_dims}")
        print(f"对FOM影响中等的{len(self.mid_impact_dims)}个维度：{self.mid_impact_dims}")
        print(f"对FOM影响最小的{len(self.low_impact_dims)}个维度：{self.low_impact_dims}")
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
        """生成超立方采样样本，区分连续/离散变量"""
        samples = []
        lhc = self.lhc_sampler.random(num_samples)

        for i in range(num_samples):
            x = [3.30] if self.variable_start == 1 else []    # VDD固定
            
            param_idx = 0   # 超立方样本参数索引

            for dim in range(self.variable_start, len(self.bounds)):
                low, high = self.bounds[dim]
                # 应用低质量区域惩罚后的采样值
                raw_val = low + lhc[i, param_idx] * (high - low)
                prob = self.get_sampling_probability(dim, raw_val)
                
                # 若概率过低则重新采样（通过增加偏置提升采样值）
                if prob < self.min_sampling_prob + 0.1:
                    bias = 0.4
                    if self.is_finger_dim(dim):
                        span = high - low
                        val = low + int(round((lhc[i, param_idx] * prob + bias) / (1 + bias) * span))
                    else:
                        val = low + (lhc[i, param_idx] * prob + bias) / (1 + bias) * (high - low)
                else:
                    val = raw_val

                # 处理晶体管参数 - 区分连续/离散变量
                if self.is_finger_dim(dim):
                    val = int(round(np.clip(val, low, high)))
                else:
                    val = float(np.clip(val, low, high))

                x.append(val)
                param_idx += 1

            samples.append(self.clip(np.array(x, dtype=float)))

        return samples

    def generate_one_sample(self):
        """生成单个样本参数（使用超立方采样）"""
        # 初始化超立方样本池
        if self.lhc_samples is None:
            # 生成比需要的多20%的样本，用于替换低概率样本
            self.lhc_samples = self.generate_lhc_samples(int(self.num_samples * 1.2))

        # 从超立方样本池中获取样本
        if self.lhc_idx < len(self.lhc_samples):
            sample = self.lhc_samples[self.lhc_idx]
            self.lhc_idx += 1
            return sample
        else:
            # 样本池耗尽时补充生成更多样本
            extra_samples = self.generate_lhc_samples(10)
            self.lhc_samples.extend(extra_samples)
            self.lhc_idx += 1
            return extra_samples[0]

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
        y = simulate_function(pvt, x.tolist())
        if self.is_simulation_failed(y):
            print(f"先验样本仿真失败 | PVT={pvt} | 返回结果={y}")
            return
        fom = self.fom_calculator.get_fom(y)

        print(
            f"先验样本指标 | PVT={pvt} | "
            f"Offset={y[0]:.6f}, Power={y[1]:.6f}, InputNoise={y[2]:.6f}, FOM={fom:.6f}"
        )


        self.dbx.append(x)
        self.dby.append(y)
        self.dbfom.append(fom)
        self.best_fom = fom
        self.best_x = x.copy()
        self.best_y = y

        self.mark_high_quality_regions(x, y)
        if self.is_high_quality(y):
            self.register_quality_sample(x, y)

        print("注入完成")

    def append_best_y_and_fom(self, x, y, fom):
        """更新最佳FOM和性能"""
        if fom > self.best_fom:
            self.best_fom = fom
            self.best_x = x.copy()
            self.best_y = y
            self.best_fom_list.append(fom)

    def check_finish(self):
        """检查是否完成采样"""
        high_quality_count = 0  # 初始化计数器
        for y in self.dby:      # 遍历所有仿真结果
            if self.is_high_quality(y):  # 判断是否为合格样本
                high_quality_count += 1  # 满足条件则计数+1        
        if high_quality_count >= 200:
            self.initial_finish = True
            print("已找到200个高质量样本，提前结束采样")

    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10):
        """获取FOM最高的top_n个样本"""
        if len(fom_list) == 0:
            return []
        # 按FOM降序排序
        sorted_indices = np.argsort(fom_list)[::-1]
        top_indices = sorted_indices[:top_n]
        return [x_list[i] for i in top_indices]


    def local_search_around_best(self):
        """基础局部搜索（按照指定的步长和ratio的高影响维度的[10%]）"""
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0:
            print("无基础样本用于局部搜索")
            return

        print(f"\n====== 开始基础局部搜索（总预算{self.local_search_count}次，仅10%的高影响维度）======")
        if len(self.high_impact_dims) == 0:
            print("高影响维度为空，跳过局部搜索")
            return

        step_val = 1
        ratio_val = 0.001
        perturb_params = {
            "finger": step_val,
            "length": ratio_val,
            "width": ratio_val,
        }

        # 使用高质量样本进行局部搜索（总预算控制，而非每个基样本重复预算）
        local_trials = 0
        for base_x in base_samples:
            if self.initial_finish or local_trials >= self.local_search_count:
                break
            while local_trials < self.local_search_count:
                if self.initial_finish:
                    break
                local_trials += 1
                print(f"局部搜索尝试 {local_trials}/{self.local_search_count}：")
                
                # 创建一个新的样本并进行扰动
                new_x = base_x.copy()
                
                # 仅选择10%的高影响维度进行扰动（至少1个）
                num_perturb = max(1, round(len(self.high_impact_dims) * 0.1))
                perturb_dims = np.random.choice(self.high_impact_dims, size=num_perturb, replace=False)
                print(f"本次扰动的高影响维度（{num_perturb}个）：{perturb_dims}")

                # 针对选中的高影响维度进行小幅度扰动
                for dim in perturb_dims:
                    if dim < self.variable_start:
                        continue

                    val = new_x[dim]
                    if self.is_finger_dim(dim):
                        step = perturb_params["finger"]
                        delta = random.choice([-step, step])
                        new_x[dim] = val + delta
                    else:
                        ratio = perturb_params["length"]
                        delta = random.uniform(-ratio, ratio) * max(abs(base_x[dim]), 1e-15)
                        new_x[dim] = val + delta

                    new_x[dim] = np.clip(new_x[dim], self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1])

                new_x = self.clip(new_x)
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")
                
                # 仿真验证
                pvt = self.sample_pvt()
                y = simulate_function(pvt, new_x.tolist())
                fom = self.fom_calculator.get_fom(y)

                # 更新最佳FOM和性能
                old_best_fom = self.best_fom
                self.append_best_y_and_fom(new_x, y, fom)
                if self.best_fom > old_best_fom:
                    print(f"更新最佳FOM：{self.best_fom:.4f}")

                # 保存样本数据
                if self.is_high_quality(y):
                    self.dbx.append(new_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)
                    self.register_quality_sample(new_x, y)

                # 检查是否已满足高质量样本数量的约束
                self.check_finish()

        print("基于高影响维度的局部搜索完成")

    # === 递归维度探索（中影响维度） ===
    def recursive_dimension_exploration(self, base_x, depth, max_depth, step_val, explore_ratio, search_times=10):
        """仅对20%的中影响维度进行递归搜索。"""
        if depth > max_depth or self.initial_finish:
            return

        # 确保只使用中影响维度进行探索
        valid_dims = [dim for dim in self.mid_impact_dims if dim >= self.variable_start]
        if not valid_dims:
            print("无有效中影响维度，跳过递归探索")
            return

        for t in range(search_times):
            if self.initial_finish:
                break
            print(f"递归搜索（深度{depth}），尝试次数{t + 1}/{search_times}")

            # 从中影响维度中随机选择20%（至少1个,最多len(self.high_impact_dims)*0.2*2）
            num_perturb = max(1, round(len(valid_dims) * 0.2))
            if num_perturb > len(self.high_impact_dims) * 0.2 * 2:
                num_perturb = int(round(len(self.high_impact_dims) * 0.2 * 2))
            num_perturb = max(1, min(num_perturb, len(valid_dims)))
            perturb_dims = np.random.choice(valid_dims, size=num_perturb, replace=False)
            print(f"本次扰动的中影响维度（{num_perturb}个）：{perturb_dims}")

            # 区分连续/离散维度
            continuous_index = []
            discrete_index = []
            for dim in perturb_dims:
                if self.is_finger_dim(dim):
                    discrete_index.append(dim)
                else:
                    continuous_index.append(dim)

            # 生成新样本
            new_x = base_x.copy()
            perturb_params = {
                "finger": step_val,
                "length": explore_ratio,
                "width": explore_ratio,
            }

            # 连续维度扰动
            for dim in continuous_index:
                ratio = perturb_params["length"]
                delta = random.uniform(-ratio, ratio) * max(abs(base_x[dim]), 1e-15)
                new_x[dim] = np.clip(
                    new_x[dim] + delta,
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1],
                )

            # 离散维度扰动
            for dim in discrete_index:
                step = perturb_params["finger"]
                direction = np.random.choice([-1, 1])
                delta = direction * step
                new_x[dim] = np.clip(
                    new_x[dim] + delta,
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1],
                )

            new_x = self.clip(new_x)

            # 去重检查
            if any(np.allclose(new_x, existed_x, rtol=1e-3) for existed_x in self.dbx):
                print("样本重复，跳过")
                continue

            # 仿真验证
            self.simulation_times += 1
            print(f"====== 开始第{self.simulation_times}次仿真 ======")
            pvt = self.sample_pvt()
            y = simulate_function(pvt, new_x.tolist())
            if self.is_simulation_failed(y):
                print(f"递归探索仿真失败 | PVT={pvt}，跳过")
                continue

            fom = self.fom_calculator.get_fom(y)
            self.append_best_y_and_fom(new_x, y, fom)
            self.check_finish()

            if not self.is_high_quality(y):
                print("样本质量不达标，跳过")
                continue

            # 保存高质量样本
            self.dbx.append(new_x)
            self.dby.append(y)
            self.dbfom.append(fom)
            self.register_quality_sample(new_x, y)
            print(
                f"深度{depth}找到有效样本，"
                f"offset={y[0]:.4f}, power={y[1]:.4f}, noise={y[2]:.4f}"
            )

            # 递归探索下一层
            if depth < max_depth:
                self.recursive_dimension_exploration(
                    new_x,
                    depth + 1,
                    max_depth,
                    max(1, step_val - 1),
                    explore_ratio * 0.8,
                    search_times=round(search_times * 0.8),
                )

    # === 噪声扩充（仅20%的低影响维度） ===
    def noise_augmentation(self, bounds):
        """仅对20%的低影响维度添加噪声"""
        # 获取top10 FOM的样本作为基础
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0:
            print("无基础样本用于噪声扩充")
            return

        # 确保只对低影响维度添加噪声
        valid_low_dims = [dim for dim in self.low_impact_dims if dim != 0]
        if not valid_low_dims:
            print("无有效低影响维度，跳过噪声扩充")
            return

        print(f"基于{len(base_samples)}个高质量样本进行噪声扩充（仅20%的低影响维度）")
        for x in base_samples:
            for _ in range(5):      # 每个样本生成5个变体
                if self.initial_finish:
                    break

                noisy_x = x.copy()
                # 仅对20%的低影响维度添加高斯噪声（至少1个）
                num_perturb = max(1, round(len(valid_low_dims) * 0.2))
                perturb_dims = np.random.choice(valid_low_dims, size=num_perturb, replace=False)
                print(f"本次扰动的低影响维度（{num_perturb}个）：{perturb_dims}")

                # 区分连续/离散维度
                continuous_index = []
                discrete_index = []
                for dim in perturb_dims:
                    if self.is_finger_dim(dim):
                        discrete_index.append(dim)
                    else:
                        continuous_index.append(dim)
                
                for dim in continuous_index:
                    noise = np.random.normal(0, 0.2)
                    direction = np.random.choice([-1, 1])
                    noisy_x[dim] = noisy_x[dim] * (1 + direction * noise)
                    noisy_x[dim] = np.clip(
                        noisy_x[dim],
                        self.adjusted_bounds[dim][0],
                        self.adjusted_bounds[dim][1],
                    )

                for dim in discrete_index:
                    step = np.random.normal(0, 0.2)
                    direction = np.random.choice([-1, 1])
                    delta = round(step * direction * noisy_x[dim])
                    noisy_x[dim] = noisy_x[dim] + delta
                    new_val = int(np.clip(noisy_x[dim], self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1]))
                    noisy_x[dim] = new_val

                # 仿真验证
                noisy_x = self.clip(noisy_x)
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")
                pvt = self.sample_pvt()
                y = simulate_function(pvt, noisy_x.tolist())
                if self.is_simulation_failed(y):
                    print(f"噪声扩充仿真失败 | PVT={pvt}，跳过")
                    continue
                fom = self.fom_calculator.get_fom(y)
                self.append_best_y_and_fom(noisy_x, y, fom)

                # 保存高质量噪声样本
                if self.is_high_quality(y):
                    self.dbx.append(noisy_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)
                    self.register_quality_sample(noisy_x, y)
                    print(
                        f"噪声扩充找到高质量样本，"
                        f"offset={y[0]:.4f}, power={y[1]:.4f}, noise={y[2]:.4f}"
                    )
                    self.check_finish()

    def collect_seed_samples(self):
        """收集高质量种子样本（单阶段）。"""
        seed_samples = [x.tolist() if isinstance(x, np.ndarray) else list(x) for x in self.high_quality_x]
        if len(seed_samples) == 0:
            return []
        return seed_samples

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
        print(f"开始生成 comparator 初始数据，共需{self.num_samples}个样本，将进行{len(self.mi_weights)}次互信息分析")
        self.inject_prior_high_quality_samples()
        simulation_times = 0

        while simulation_times < self.num_samples and self.current_mi_index < len(self.mi_weights):
            x = self.generate_one_sample()
            self.simulation_times += 1
            print(f"\n====== 开始第{self.simulation_times}次仿真 ======")

            pvt = self.sample_pvt()
            y = simulate_function(pvt, x.tolist())
            if self.is_simulation_failed(y):
                print(f"样本{simulation_times + 1} | 仿真失败 | PVT={pvt} | 返回结果={y}")
                continue

            score = self.quality_score(y)
            fom = self.fom_calculator.get_fom(y)
            print(f"样本{simulation_times + 1} | PVT={pvt} | FOM={fom:.4f} | offset={y[0]:.6f}, power={y[1]:.6f}, noise={y[2]:.6f}")

            # 标记高低质量区域
            self.mark_low_quality_regions(x, y)
            self.mark_high_quality_regions(x, y)

            # 保存样本数据
            self.dbx.append(x)
            self.dby.append(y)
            self.dbfom.append(fom)
            self.append_best_y_and_fom(x, y, fom)

            # 高质量样本登记（严格阈值）
            if self.is_high_quality(y):
                self.register_quality_sample(x, y)
                print(
                    f"样本{simulation_times + 1}被判定为高质量样本 | "
                    f"offset={y[0]:.6f}, power={y[1]:.6f}, noise={y[2]:.6f}"
                )

            if np.isfinite(score):
                self.mi_x.append(x[self.variable_start:].copy())
                self.mi_score_target.append(score)
                self.mi_counter += 1
            else:
                print(f"样本{self.simulation_times}分数无效（NaN/Inf），跳过互信息统计")

            simulation_times += 1
            print(f"当前样本计数：{simulation_times}，互信息触发计数：{self.mi_counter}")

            if self.mi_counter >= self.mi_analysis_trigger:
                self.calculate_mutual_info()
                self.mi_counter = 0
                self.mi_x = []
                self.mi_score_target = []

        # 初始采样后执行优化流程
        self.calculate_final_top_features()
        self.local_search_around_best()

        if len(self.high_quality_x) > 0 and len(self.mid_impact_dims) > 0:
            print("\n====== 开始基于中影响特征的递归探索======")
            for base_x in self.high_quality_x[:10]:
                self.recursive_dimension_exploration(
                    base_x=base_x,
                    depth=0,
                    max_depth=1,
                    step_val=2,
                    explore_ratio=0.1,
                    search_times=10,
                )

        print("\n====== 开始基于低影响特征的噪声扩充======")
        self.noise_augmentation(bounds=self.bounds)

        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳FOM：{self.best_fom:.4f}，"
            f"初始采样仿真次数：{self.simulation_times}，"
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
