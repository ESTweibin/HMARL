import numpy as np
import random
import sys
import time
from scipy.stats import qmc  # 用于超立方采样
from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit
from A2C_Network_gainboosting import FOMCalculator
from generate_gainboosting import generate_initial_bounds_gainboosting

try:
    from sklearn.feature_selection import mutual_info_regression
except ImportError:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None

simulate_function = pvtf_gainboosting_circuit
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
#   每次调用 simulate_function 计 1 次，作为 Coordinator CSV 的 Simulation_Count 起点。
#   该计数由 Coordinator 通过 initial_sampling_simulation_count 传入并持久化到 pkl。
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
        self.pvt_fixed = '011'  # 固定PVT条件
        # 初始采样轻量筛选角点（避免单角点过拟合）
        self.pvt_screen_list = ['011', '001', '021', '111', '211']
        self.best_y = np.array([10, 10, 10, 10])  # 初始极端值
        self.all_best_y_save = []
        self.all_best_fom_save = []
        self.constraint = [80, 5, 60]
        self.best_target_performance = 10
        self.two_phase_finish = False
        self.times = []
        self.start_time = start_time
        self.num_transistors = 27  # 晶体管组数 (w1..w27)
        self.cap_param_dim = 6     # C_load(2)+C_comp_OP2(2)+C_comp_OP1(2)
        self.trans_start = 1 + self.cap_param_dim  # 全向量中晶体管起始下标(含VDD后)
        self.simulation_times = 0  # 总仿真次数
        self.fom_calculator = FOMCalculator()

        # 互信息相关配置 - 区分高/中/低影响特征
        self.high_impact_dims = []  # 高影响维度（top10）
        self.mid_impact_dims = []   # 中影响维度（中间部分）
        self.low_impact_dims = []   # 低影响维度（bottom10）
        self.mi_analysis_trigger = 30  # 每50个样本触发一次分析
        self.mi_counter = 0  # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本
        self.mi_gain = []  # 对应的gain值
        # 增强后期权重
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0  # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数
        self.bounds_adjust_history = []  # 边界调整历史记录

        # 低质量区域标记机制
        self.low_quality_regions = {}  # {维度: 低质量区间列表}
        self.region_penalty = {}  # {维度: 采样惩罚系数}
        self.hard_exclude_regions = set()  # {(维度,bin)}: 强排除区域（后续不再采样）
        self.penalty_threshold = 3  # 被标记超过3次视为低质量区域
        self.min_sampling_prob = 0.1  # 最低采样概率

        # gain优化相关
        self.near_target_x = []  # 接近gain>0的样本
        self.elite_x = []  # 精英样本池
        self.high_quality_x = []  # 高质量样本（局部探索，噪声拓展，递归探索）
        self.gain_priority_x = []  # 高增益通道样本（用于探索池）
        self.gbw_focus_x = []  # high-GBW channel pool
        self.near_target_threshold = -5
        self.elite_threshold = -1
        self.best_gain = -np.inf
        self.best_gain_x = None
        self.local_search_count = 10
        self.append_times = 0.5
        self.min_seed_samples = 80
        self.max_recursive_base_samples = 6
        self.recursive_search_times = 6
        self.max_recursive_sims = 220
        self.recursive_simulation_count = 0
        self.recursive_gbw_floor = 3.0
        self.gbw_anchor_threshold = 8.0
        self.high_gain_base_ratio = 0.6

        # two-phase sampling: high_gain then high_gbw
        self.phase_plans = [
            {
                "name": "phase_gain",
                "priority": "high_gain",
                "sample_budget": 200,
                "local_search_count": 50,
                "recursive_budget": 100,
                "constraints": {"gain_min": 80.0, "gbw_min": 1.0, "pm_min": 50.0, "pm_max": 120.0, "power_max": 4000.0},
            },
            {
                "name": "phase_gbw",
                "priority": "high_gbw",
                "sample_budget": 150,
                "local_search_count": 50,
                "recursive_budget": 100,
                "constraints": {"gain_min": 30.0, "gbw_min": 5.0, "pm_min": 50.0, "pm_max": 120.0, "power_max": 4000.0},
            },
        ]
        self.active_phase_plan = None
        self.strict_phase_channel = True
        self.phase_gain_seed_pool = []
        self.phase_gbw_seed_pool = []

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None  # 存储生成的超立方样本
        self.lhc_idx = 0  # 当前使用的超立方样本索引

    def register_quality_sample(self, x, y):
        """按双通道高质量标准统一登记样本池，避免阶段间统计不一致。"""
        quality_tier = self.get_quality_tier(y)
        if quality_tier is None:
            return

        self.high_quality_x.append(x.copy())
        if quality_tier == "high_gain":
            self.gain_priority_x.append(x.copy())
            self.phase_gain_seed_pool.append((x.copy(), np.array(y, dtype=float).copy()))
        elif quality_tier == "high_gbw":
            self.gbw_focus_x.append(x.copy())
            self.phase_gbw_seed_pool.append((x.copy(), np.array(y, dtype=float).copy()))

    def reset_phase_state(self):
        """每个阶段开始前重置阶段内缓存，避免前一阶段偏置累积。"""
        self.high_quality_x = []
        self.gain_priority_x = []
        self.gbw_focus_x = []
        self.recursive_simulation_count = 0

        self.high_impact_dims = []
        self.mid_impact_dims = []
        self.low_impact_dims = []
        self.mi_counter = 0
        self.mi_x = []
        self.mi_gain = []
        self.current_mi_index = 0
        self.mi_score_history = []

        self.low_quality_regions = {}
        self.region_penalty = {}
        self.hard_exclude_regions = set()

    def activate_phase(self, phase_plan):
        """切换当前阶段预算与判定约束。"""
        self.active_phase_plan = phase_plan
        self.local_search_count = int(phase_plan["local_search_count"])
        self.max_recursive_sims = int(phase_plan["recursive_budget"])

    def get_gain_priority_seed_weight(self, y):
        """高增益通道权重：保持高权重，避免被高GBW通道压制。"""
        gain = float(y[0])
        if gain >= 100.0:
            return 1.05
        if gain >= 90.0:
            return 1.0
        return 0.95

    def get_gbw_focus_seed_weight(self, y):
        """高GBW通道权重：以GBW为主分档，避免与高增益通道逻辑重叠。"""
        gain = float(y[0])
        gbw = float(y[1])

        # GBW主导分档；增益仅做最低门槛保护，防止低增益样本权重过高。
        if gbw >= 12.0:
            return 0.95 if gain >= 40.0 else 0.92
        if gbw >= self.gbw_anchor_threshold:
            return 0.92 if gain >= 40.0 else 0.88
        return 0.85

    def get_balanced_recursive_bases(self):
        """平衡递归基样本：优先高增益通道，再补高GBW通道。"""
        max_n = self.max_recursive_base_samples
        if max_n <= 0:
            return []

        high_gain_n = min(len(self.gain_priority_x), max(1, int(round(max_n * self.high_gain_base_ratio))))
        gbw_n = min(len(self.gbw_focus_x), max_n - high_gain_n)

        bases = []
        if high_gain_n > 0:
            bases.extend(self.gain_priority_x[:high_gain_n])
        if gbw_n > 0:
            bases.extend(self.gbw_focus_x[:gbw_n])

        # 若仍不足，用总高质量池补齐
        if len(bases) < max_n:
            for x in self.high_quality_x:
                if len(bases) >= max_n:
                    break
                if not any(np.allclose(x, b, rtol=1e-6) for b in bases):
                    bases.append(x)
        return bases

    def get_active_constraints(self):
        """返回当前阶段约束；未激活阶段时使用默认高增益约束。"""
        if self.active_phase_plan is not None:
            return self.active_phase_plan["constraints"]
        return {
            "gain_min": 80.0,
            "gbw_min": 1.0,
            "pm_min": 50.0,
            "pm_max": 120.0,
            "power_max": 4000.0,
        }

    def get_quality_tier(self, y):
        """按当前阶段进行高质量判定，并支持双通道优先级切换。"""
        gain, gbw, pm, power = float(y[0]), float(y[1]), float(y[2]), float(y[3])
        c = self.get_active_constraints()

        high_gain_ok = (
            gain >= c["gain_min"]
            and gbw >= c["gbw_min"]
            and pm >= c["pm_min"]
            and pm <= c["pm_max"]
            and power <= c["power_max"]
        )
        # 第二通道保留增益底线，防止高GBW但增益过低的样本。
        high_gbw_ok = (
            gain >= 30.0
            and gbw >= c["gbw_min"]
            and pm >= c["pm_min"]
            and pm <= c["pm_max"]
            and power <= c["power_max"]
        )

        priority = "high_gain"
        if self.active_phase_plan is not None:
            priority = self.active_phase_plan["priority"]

        if priority == "high_gbw":
            if high_gbw_ok:
                return "high_gbw"
            if self.strict_phase_channel:
                return None
            if high_gain_ok:
                return "high_gain"
            return None

        if high_gain_ok:
            return "high_gain"
        if self.strict_phase_channel:
            return None
        if high_gbw_ok:
            return "high_gbw"
        return None


    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        # VDD固定，电容参数(6) + 晶体管参数(27*3)
        return self.cap_param_dim + 3 * self.num_transistors

    def mark_high_quality_regions(self, x, y):
        """标记高质量样本所在的区域（gain>0的样本）"""
        if y[0] <= 0:  # 只标记高质量样本（gain>0）
            return

        x_norm = self.normalize_param(x)  # 归一化到[0,1]区间便于区间划分
        for dim in range(len(x_norm)):
            # 实际维度索引 (因为x_norm跳过了VDD/索引0)
            actual_dim = dim + 1 
            
            # 将[0,1]区间划分为50个 bins
            bin_idx = int(np.clip(np.floor(x_norm[dim] * 50), 0, 49))
            key = (actual_dim, bin_idx)

            self.region_penalty[key] = 2.0

    def mark_low_quality_regions(self, x, y):
        """标记低质量样本所在的区域（不满足严格约束的样本）"""
        if self.get_quality_tier(y) is not None:
            return

        c = self.get_active_constraints()
        # 接近阶段约束：轻惩罚，保留跨线机会。
        near_strict = (
            y[0] >= c["gain_min"] * 0.75
            and y[1] >= c["gbw_min"] * 0.7
            and y[2] >= c["pm_min"] - 5.0
            and y[2] <= c["pm_max"] + 10.0
            and y[3] <= c["power_max"] * 1.1
        )
        # 次优样本：较重惩罚，但不完全封死。
        heavy_penalty_band = (
            y[0] >= c["gain_min"] * 0.4
            and y[1] >= c["gbw_min"] * 0.5
            and y[2] >= c["pm_min"] - 12.0
            and y[2] <= c["pm_max"] + 15.0
            and y[3] <= c["power_max"] * 1.2
        )
        # 明显坏点：gain<0，强惩罚并加入硬排除，后续不再触碰。
        hard_bad = (y[0] < 0)

        x_norm = self.normalize_param(x)  # 归一化到[0,1]区间便于区间划分
        for dim in range(len(x_norm)):
            # 实际维度索引
            actual_dim = dim + 1
            
            # 将[0,1]区间划分为50个 bins
            bin_idx = int(np.clip(np.floor(x_norm[dim] * 50), 0, 49))
            key = (actual_dim, bin_idx)
            
            # 更新区域标记计数
            if key not in self.low_quality_regions:
                self.low_quality_regions[key] = 1
            else:
                self.low_quality_regions[key] += 1

            if hard_bad:
                self.hard_exclude_regions.add(key)
                self.region_penalty[key] = 0.0
                continue

            if near_strict:
                # 轻惩罚：仅做温和降权，不叠加强惩罚。
                old_prob = self.region_penalty.get(key, 1.0)
                self.region_penalty[key] = min(old_prob, 0.85)
                continue

            if heavy_penalty_band:
                # 较重惩罚：明显降权，但保留少量探索概率。
                old_prob = self.region_penalty.get(key, 1.0)
                self.region_penalty[key] = min(old_prob, 0.55)
                continue

            # 计算惩罚系数（被标记次数越多，惩罚越重）   #负反馈学习机制
            count = self.low_quality_regions[key]
            if count >= self.penalty_threshold:
                excess=count-self.penalty_threshold
                #penalty = 1.0 - (count - self.penalty_threshold) * 0.1
                penalty = 1.0 - (1 - np.exp(-0.5 * excess)) * 0.9   #改为非线性惩罚，初期温和，后期爆炸
                self.region_penalty[key] = max(penalty, self.min_sampling_prob)


    def normalize_param(self, x):
        """将参数归一化到[0,1]区间（排除VDD）"""
        normalized = []
        # 处理 Cap 参数 + 晶体管参数 (下标1起，0为VDD)
        for dim in range(1, len(x)):
            low, high = self.bounds[dim]
            normalized.append((x[dim] - low) / (high - low + 1e-12))
        
        return np.clip(normalized, 0, 1)


    def get_sampling_probability(self, dim, value):
        """获取指定维度和值的采样概率（受低质量区域惩罚影响）"""
        # 计算归一化值和所在bin
        low, high = self.bounds[dim]
        norm_val = (value - low) / (high - low + 1e-12)
        bin_idx = int(np.clip(np.floor(norm_val * 50), 0, 49))
        key = (dim, bin_idx)

        if key in self.hard_exclude_regions:
            return 0.0
        
        # 返回惩罚后的概率（默认1.0）
        return self.region_penalty.get(key, 1.0)


    def calculate_mutual_info(self):
        """计算当前批次的互信息并加权保存，区分高/中/低影响维度"""
        if len(self.mi_x) < 2 or mutual_info_regression is None:
            return

        X = np.array(self.mi_x)
        y = np.array(self.mi_gain)
        mi_scores = mutual_info_regression(X, y, random_state=self.seed)
        
        current_weight = self.mi_weights[self.current_mi_index]
        weighted_scores = mi_scores * current_weight
        self.mi_score_history.append(weighted_scores)
        
        print(f"\n====== 第{self.current_mi_index + 1}次互信息分析（权重：{current_weight}）======")
        top_n = 10  # 高影响维度数量
        bottom_n = 10  # 低影响维度数量
        
        # 排序所有维度（从高到低）
        sorted_indices = np.argsort(weighted_scores)[::-1]
        total_dims = len(sorted_indices)
        
        # 计算中影响维度数量（总维度 - 高 - 低）
        mid_start = top_n
        mid_end = total_dims - bottom_n
        mid_end = max(mid_start, mid_end)  # 确保中影响维度不为负
        
        current_high = sorted_indices[:top_n]
        current_mid = sorted_indices[mid_start:mid_end]  # 中影响维度
        current_low = sorted_indices[mid_end:]  # 低影响维度
        
        print(f"本次高影响维度（top{top_n}）：{current_high}")
        print(f"本次中影响维度（{len(current_mid)}个）：{current_mid}")
        print(f"本次低影响维度（bottom{bottom_n}）：{current_low}")
        
        self.adjust_bounds(current_high, mi_scores)
        # 动态更新影响维度列表
        self.high_impact_dims = current_high
        self.mid_impact_dims = current_mid
        self.low_impact_dims = current_low
        
        self.current_mi_index += 1


    def adjust_bounds(self, high_dims, current_scores):
        """动态调整高影响特征的参数边界"""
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
            
            if dim >= self.trans_start:
                # 0: Width, 1: Length, 2: Finger
                param_type = (dim - self.trans_start) % 3
            else:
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
            
            dim_score = norm_scores[dim] if dim < len(norm_scores) else 0.5
            adjust_weight = max(dim_score, min_adjust_ratio)
            
            if param_type == 0:  # width (Index 5, 8...)
                adjust_ratio = base_width_weight * adjust_weight
                new_low = curr_low + adjust_ratio * orig_range
                new_low = min(new_low, orig_high * 0.90)
                self.adjusted_bounds[dim] = [new_low, curr_high]
                print(f"特征{dim}（width）- 调整幅度：{adjust_ratio:.2%}，新边界：[{new_low:.5f}, {curr_high:.5f}]")
            
            elif param_type == 1:  # length (Index 6, 9...)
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
            "high_dims": high_dims,
            "adjusted_bounds": [b.copy() for b in self.adjusted_bounds]
        })
        print("=========================================\n")


    def calculate_final_top_features(self):
        """计算最终高/中/低影响维度（高10+低10+中间为中）"""
        if len(self.mi_score_history) == 0:
            print("警告：互信息历史为空，无法计算高/中/低影响维度")
            return

        if len(self.mi_score_history) < len(self.mi_weights):
            print(f"提示：仅完成{len(self.mi_score_history)}次互信息分析，按当前可用结果计算影响维度")
        
        avg_scores = np.mean(self.mi_score_history, axis=0)
        top_n = 10  # 高影响维度数量
        bottom_n = 10  # 低影响维度数量
        
        sorted_indices = np.argsort(avg_scores)[::-1]
        total_dims = len(sorted_indices)
        
        # 计算中影响维度范围
        mid_start = top_n
        mid_end = total_dims - bottom_n
        mid_end = max(mid_start, mid_end)  # 确保中影响维度不为负
        
        # 最终分类
        self.high_impact_dims = sorted_indices[:top_n]
        self.mid_impact_dims = sorted_indices[mid_start:mid_end]  # 中影响维度
        self.low_impact_dims = sorted_indices[mid_end:]  # 低影响维度
        
        print("\n====== 最终互信息分析结果（加权平均）======")
        print(f"{len(self.mi_weights)}次分析的权重分别为：{self.mi_weights}")
        print(f"对gain影响最大的{top_n}个维度：{self.high_impact_dims}")
        print(f"对gain影响中等的{len(self.mid_impact_dims)}个维度：{self.mid_impact_dims}")
        print(f"对gain影响最小的{len(self.low_impact_dims)}个维度：{self.low_impact_dims}")
        print(f"最佳gain值：{self.best_gain:.4f}")
        print("==========================================")


    def generate_lhc_samples(self, num_samples):
        """生成超立方采样样本，区分连续/离散变量"""
        samples = []
        # 生成超立方样本（归一化到[0,1]）
        lhc = self.lhc_sampler.random(num_samples)
        
        for i in range(num_samples):
            x = [3.30]  # VDD固定
            
            # 处理电容参数 dims 1..cap_param_dim - 连续变量
            param_idx = 0  # 超立方样本参数索引
            cap_dims = list(range(1, 1 + self.cap_param_dim))
            for dim in cap_dims:
                low, high = self.bounds[dim]
                # 应用低质量区域惩罚后的采样值
                raw_val = low + lhc[i, param_idx] * (high - low)
                prob = self.get_sampling_probability(dim, raw_val)

                if prob <= 0.0:
                    # 硬排除区域：重采样该维度，避免再次命中。
                    for _ in range(8):
                        candidate = low + np.random.random() * (high - low)
                        if self.get_sampling_probability(dim, candidate) > 0.0:
                            raw_val = candidate
                            prob = self.get_sampling_probability(dim, raw_val)
                            break
                
                # 若概率过低则重新采样
                if prob < self.min_sampling_prob + 0.1:
                    # 偏向高质量区域的重新采样
                    high_quality_bias = 0.3  # 偏向高概率区域的权重
                    new_val = low + (lhc[i, param_idx] * prob + high_quality_bias) / (1 + high_quality_bias) * (high - low)
                    x.append(np.clip(new_val, low, high))
                else:
                    x.append(raw_val)
                param_idx += 1
            
            # 处理晶体管参数 - 区分连续/离散
            trans_end = self.trans_start + 3 * self.num_transistors
            for dim in range(self.trans_start, trans_end):
                low, high = self.bounds[dim]
                if (dim - self.trans_start) % 3 == 2:  # finger - 离散变量
                    # 超立方采样映射到整数
                    val_range = high - low
                    raw_val = low + int(round(lhc[i, param_idx] * val_range))
                    # 应用惩罚机制
                    prob = self.get_sampling_probability(dim, raw_val)
                    if prob <= 0.0:
                        # 硬排除区域：对离散变量重采样，避免再次命中。
                        for _ in range(8):
                            candidate = low + int(round(np.random.random() * val_range))
                            if self.get_sampling_probability(dim, candidate) > 0.0:
                                raw_val = candidate
                                prob = self.get_sampling_probability(dim, raw_val)
                                break
                    if prob < self.min_sampling_prob + 0.1:
                        # 向高质量区域偏移
                        new_val = low + int(round((lhc[i, param_idx] * prob + 0.3) / 1.3 * val_range))
                        x.append(np.clip(new_val, low, high))
                    else:
                        x.append(np.clip(raw_val, low, high))
                else:  # length/width - 连续变量
                    raw_val = low + lhc[i, param_idx] * (high - low)
                    prob = self.get_sampling_probability(dim, raw_val)
                    if prob <= 0.0:
                        # 硬排除区域：重采样该维度，避免再次命中。
                        for _ in range(8):
                            candidate = low + np.random.random() * (high - low)
                            if self.get_sampling_probability(dim, candidate) > 0.0:
                                raw_val = candidate
                                prob = self.get_sampling_probability(dim, raw_val)
                                break
                    if prob < self.min_sampling_prob + 0.1:
                        new_val = low + (lhc[i, param_idx] * prob + 0.3) / 1.3 * (high - low)
                        x.append(np.clip(new_val, low, high))
                    else:
                        x.append(raw_val)
                param_idx += 1
            
            samples.append(x)
        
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
            # 样本池耗尽时补充生成
            extra_samples = self.generate_lhc_samples(10)
            self.lhc_samples.extend(extra_samples)
            self.lhc_idx += 1
            return extra_samples[0]

    def clip(self, x):
        # 确保 x 是一个 numpy 数组
        if isinstance(x, list):
            x = np.array(x)
        
        # 使用 np.clip 进行限制
        return np.clip(x, self.lb[1:], self.ub[1:])

    def inject_prior_high_quality_samples(self):
        print(f"注入先验样本")
        raw_samples = wlf_raw

        y_inject, _ = self.evaluate_with_light_pvt_screen(raw_samples)
        print(f"y:{y_inject}")
        self.mark_high_quality_regions(raw_samples,y_inject)

        print(f"注入完成")

    def evaluate_with_light_pvt_screen(self, x):
        """使用少量代表性PVT进行轻量评估，返回聚合性能和每角点结果。"""
        pvt_y_pairs = []
        for pvt in self.pvt_screen_list:
            try:
                y = simulate_function(pvt, x)
            except Exception as e:
                print(f"PVT {pvt} 仿真失败: {e}")
                y = [0, 0, 0, 5000]
            pvt_y_pairs.append((pvt, y))

        ys = np.array([y for _, y in pvt_y_pairs], dtype=float)
        # 使用偏保守的分位聚合，避免中位数掩盖坏角点。
        y_agg = [
            float(np.percentile(ys[:, 0], 30)),  # Gain
            float(np.percentile(ys[:, 1], 30)),  # GBW
            float(np.percentile(ys[:, 2], 30)),  # PM
            float(np.percentile(ys[:, 3], 70)),  # Power
        ]
        return y_agg, pvt_y_pairs
        
    def generate_initial_samples(self):
        print("开始双阶段采样：第一阶段偏高增益，第二阶段偏GBW")
        self.inject_prior_high_quality_samples()
        self.phase_gain_seed_pool = []
        self.phase_gbw_seed_pool = []

        for phase_plan in self.phase_plans:
            self.reset_phase_state()
            self.activate_phase(phase_plan)
            self.initial_finish = False
            phase_samples = int(phase_plan["sample_budget"])

            print(
                f"\n====== 阶段开始: {phase_plan['name']} | 优先方向: {phase_plan['priority']} "
                f"| 初始采样预算: {phase_samples} | 高影响扰动: {self.local_search_count} "
                f"| 中影响递归上限: {self.max_recursive_sims} ======"
            )

            simulation_times = 0
            while simulation_times < phase_samples:
                x = self.generate_one_sample()

                self.simulation_times += 1
                print(f"\n====== 开始第{self.simulation_times}次仿真 ======")

                y, _ = self.evaluate_with_light_pvt_screen(x)
                gain = y[0]
                print(f"阶段样本{simulation_times + 1}结果：gain={gain:.4f}, 其他性能={y[1:]}")

                self.mark_low_quality_regions(x, y)

                if gain > self.best_gain:
                    self.best_gain = gain
                    self.best_gain_x = x.copy()
                    print(f"更新最佳gain：{self.best_gain:.4f}")

                if gain > self.near_target_threshold:
                    self.near_target_x.append(x.copy())
                if gain > self.elite_threshold:
                    self.elite_x.append(x.copy())
                    if self.is_high_quality(y, strict=False):
                        self.register_quality_sample(x, y)
                        tier = self.get_quality_tier(y)
                        if tier == "high_gain":
                            print(f"阶段样本{simulation_times + 1}被标记为高增益通道样本")
                        elif tier == "high_gbw":
                            print(f"阶段样本{simulation_times + 1}被标记为高GBW通道样本")

                self.mi_x.append(x.copy())
                self.mi_gain.append(gain)
                self.dbx.append(x)
                self.dby.append(y)
                fom = self.fom_calculator.get_fom(y)
                self.dbfom.append(fom)

                simulation_times += 1
                self.mi_counter += 1
                print(f"当前阶段样本计数：{simulation_times}，互信息触发计数：{self.mi_counter}")

                if self.mi_counter >= self.mi_analysis_trigger:
                    self.calculate_mutual_info()
                    self.mi_counter = 0
                    self.mi_x = []
                    self.mi_gain = []

            self.calculate_final_top_features()
            self.local_search_around_best()

            recursive_bases = []
            if len(self.high_quality_x) > 0:
                recursive_bases = self.get_balanced_recursive_bases()

            if len(self.mid_impact_dims) > 0 and len(recursive_bases) > 0:
                print("\n====== 开始基于中影响特征的递归探索======")
                print(
                    f"递归基样本分布 | 高增益通道: {len(self.gain_priority_x)} | "
                    f"高GBW通道: {len(self.gbw_focus_x)} | 本轮使用: {len(recursive_bases)}"
                )
                for base_x in recursive_bases:
                    if self.recursive_simulation_count >= self.max_recursive_sims:
                        print(f"中影响递归预算已达上限({self.max_recursive_sims})，提前停止该阶段")
                        break
                    self.recursive_dimension_exploration(
                        base_x=base_x,
                        bounds=self.adjusted_bounds,
                        depth=0,
                        max_depth=1,
                        step_val=2,
                        explore_ratio=0.1,
                        search_times=self.recursive_search_times,
                    )

            print("\n====== 开始基于低影响特征的噪声扩充======")
            self.noise_augmentation(bounds=self.bounds)

            print(
                f"阶段完成: {phase_plan['name']} | 当前累计样本数: {len(self.dbx)} | "
                f"当前累计高质量样本: {sum(1 for y in self.dby if self.get_quality_tier(y) is not None)}"
            )

        self.initial_finish = True
        self.active_phase_plan = None
        elapsed = time.time() - self.start_time
        print(
            f"双阶段采样完成，总样本数：{len(self.dbx)}，最佳gain：{self.best_gain:.4f}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )
        self.print_all_high_quality_samples()
        return self.collect_seed_samples(min_seed_count=self.min_seed_samples)


    def local_search_around_best(self):
        """基础局部搜索（按照指定的步长和ratio的高影响维度的[10%]）"""
        # if self.best_gain_x is None or len(self.high_impact_dims) == 0:
        #     print("无有效样本进行局部搜索")
        #     return
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0:
            print("无基础样本用于局部搜索")
            return

        print(f"\n====== 开始基础局部搜索（总预算{self.local_search_count}次，仅10%的高影响维度）======")
        
        step_val=1
        ratio_val=0.001
        perturb_params = {
            'finger':step_val,
            'length':ratio_val,
            'width':ratio_val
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
                    if dim < self.trans_start:  # 不修改VDD或Cap
                        continue
                    
                    val = new_x[dim]
                    if (dim - self.trans_start) % 3 == 2:  # finger
                        # 离散值的扰动
                        step=perturb_params['finger']
                        delta =random.choice([-step,step])   # 只改变一步
                        new_x[dim] = np.clip(val + delta, self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1])
                    else:  # length/width
                        # 连续值的扰动
                        ratio=perturb_params['length'] if 'length' in locals() else perturb_params['width']
                        delta = random.uniform(-ratio, ratio)*base_x[dim]
                        new_x[dim] = np.clip(val + delta, self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1])

                #打印当前总仿真次数
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")
                
                # 仿真验证
                y, _ = self.evaluate_with_light_pvt_screen(new_x)
                fom = self.fom_calculator.get_fom(y)

                # 更新最佳FOM和性能
                if fom > self.best_fom:
                    self.best_fom = fom
                    self.best_gain_x = new_x.copy()
                    print(f"更新最佳FOM：{self.best_fom:.4f}")
                
                if self.is_high_quality(y, strict=False):
                    tier = self.get_quality_tier(y)
                    if tier == "high_gain":
                        print(f"找到高增益通道样本")
                    elif tier == "high_gbw":
                        print(f"找到高GBW通道样本")

                    # 保存样本数据
                    self.dbx.append(new_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)
                    self.register_quality_sample(new_x, y)

                # 检查是否已满足高质量样本数量的约束
                self.check_finish()

                if self.initial_finish:
                    break

        print("基于高影响维度的局部搜索完成")


    def elite_crossover_search(self):
        """精英样本交叉（重点交叉高影响维度）"""
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10)
        if len(base_samples) == 0:
            print("无基础样本用于遗传交叉")
            return
        
        print("\n====== 开始精英样本交叉搜索（重点交叉高影响维度）======")
        for i in range(30):
            parent1 = random.choice(self.base_samples)
            parent2 = random.choice(self.base_samples)
            if parent1 == parent2:
                continue
            
            child = []
            for dim in range(len(parent1)):
                if dim in self.high_impact_dims:
                    # 高影响维度采用均值交叉+小扰动
                    if dim >= self.trans_start and (dim - self.trans_start) % 3 == 2:  # finger
                        child_val = int((parent1[dim] + parent2[dim]) / 2)
                    else:  # 连续参数
                        child_val = (parent1[dim] + parent2[dim]) / 2
                    child_val *= random.uniform(0.99, 1.01)  # 小扰动
                else:
                    # 中低影响维度随机选择父本参数
                    child_val = random.choice([parent1[dim], parent2[dim]])
                child.append(child_val)
            
            #打印当前总仿真次数
            self.simulation_times += 1
            print(f"====== 开始第{self.simulation_times}次仿真 ======")
            
            y = simulate_function(self.pvt_fixed, child)
            gain = y[0]
            if gain > self.best_gain:
                self.best_gain = gain
                self.best_gain_x = child.copy()
                print(f"精英交叉后新最佳gain：{gain:.4f}（样本{i+1}/30）")


    # === 递归维度探索（中影响维度） ===
    def recursive_dimension_exploration(self, base_x, bounds, depth, max_depth, step_val,explore_ratio, search_times=10):
        """
        仅对20%的中影响维度进行递归搜索：
        1. 每次随机扰动中影响维度中的20%
        2. 区分连续/离散维度分别处理
        3. 递归深度max_depth=1（共两层）
        """
        if depth > max_depth:
            return 

        if self.recursive_simulation_count >= self.max_recursive_sims:
            return
        
        self.constraint_time += 1
        # 确保只使用中影响维度进行探索
        valid_dims = [dim for dim in self.mid_impact_dims if dim != 0]  # 排除VDD
        if not valid_dims:
            print("无有效中影响维度，跳过递归探索")
            return
            
        for t in range(search_times):
            if self.initial_finish:
                break
            if self.recursive_simulation_count >= self.max_recursive_sims:
                print(f"中影响递归预算已达上限({self.max_recursive_sims})，停止递归探索")
                break
            print(f"递归搜索（深度{depth}），尝试次数{t+1}/{search_times}") 
            
            # 从中影响维度中随机选择20%（至少1个,最多lem(self.high_impact_dims)*0.2*2）
            num_perturb = max(1, round(len(valid_dims) * 0.2))
            if num_perturb>len(self.high_impact_dims) * 0.2 * 2:
                num_perturb=int(round(len(self.high_impact_dims) * 0.2 *2))
            dims = np.random.choice(valid_dims, size=num_perturb, replace=False)
            print(f"本次扰动的中影响维度（{num_perturb}个）：{dims}")
            
            # 区分连续/离散维度
            continuous_index = []
            discrete_index = []
            for dim in dims:
                # 晶体管的finger参数（索引=5+3n+2）为离散变量
                if dim >= self.trans_start and (dim - self.trans_start) % 3 == 2:
                    discrete_index.append(dim)
                else:
                    continuous_index.append(dim)
            
            # 生成新样本
            new_x = base_x.copy()
            # 处理连续变量（length/width/C1/R1等）
            
            perturb_params = {
                'finger':step_val,
                'length':explore_ratio,
                'width':explore_ratio
            }
            
            for dim in continuous_index:
                ratio=perturb_params['length'] if "length" in locals() else perturb_params['width']
                delta=random.uniform(-ratio,ratio)*base_x[dim]
                new_x[dim] = np.clip(
                    new_x[dim] + delta,
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1]
                )
            
            # 处理离散变量（finger）
            for dim in discrete_index:
                step=perturb_params['finger']
                direction = np.random.choice([-1, 1])
                # delta = round(direction * step * base_x[dim])
                delta=direction*step
                new_x[dim] = np.clip(
                    new_x[dim] + delta,
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1]
                )
            
            # 去重检查
            if any(np.allclose(new_x, existing_x, rtol=1e-3) for existing_x in self.dbx):
                print("样本重复，跳过")
                continue
            
            #打印当前总仿真次数
            self.simulation_times += 1
            self.recursive_simulation_count += 1
            print(f"====== 开始第{self.simulation_times}次仿真 ======")
            
            # 仿真验证
            y, _ = self.evaluate_with_light_pvt_screen(new_x)
            fom = self.fom_calculator.get_fom(y)
            self.append_best_y_and_fom(y, fom)
            self.check_finish()
            
            # 过滤无效样本
            if any(v < 0 for v in y):
                continue
            
            # 保存高质量样本
            if self.is_high_quality(y, strict=False):
                tier = self.get_quality_tier(y)
                if tier == "high_gain":
                    print(f"找到高增益通道样本")
                elif tier == "high_gbw":
                    print(f"找到高GBW通道样本")
                self.dbx.append(new_x)
                self.dby.append(y)
                self.dbfom.append(fom)
                self.register_quality_sample(new_x, y)
                print(f"深度{depth}找到有效样本，gain={y[0]:.4f}")
                
                # 递归探索下一层
                if depth < max_depth and y[1] >= self.recursive_gbw_floor:
                    self.recursive_dimension_exploration(
                        new_x,
                        bounds,
                        depth + 1,
                        max_depth,
                        step_val-1,
                        explore_ratio * 0.8,  # 缩小探索比例
                        search_times=max(2, round(search_times * 0.7))  # 减少搜索次数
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
        valid_low_dims = [dim for dim in self.low_impact_dims if dim != 0]  # 排除VDD
        if not valid_low_dims:
            print("无有效低影响维度，跳过噪声扩充")
            return

        # # 从低影响维度中随机选择20%（至少1个）
        # num_perturb = max(1, round(len(valid_low_dims) * 0.2))
        # dims = np.random.choice(valid_low_dims, size=num_perturb, replace=False)
        # print(f"本次扰动的低影响维度（{num_perturb}个）：{dims}")
            
        print(f"基于{len(base_samples)}个候选样本进行噪声扩充（仅20%的低影响维度）")
        for x in base_samples:
            for _ in range(5):  # 每个样本生成5个变体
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
                    # 晶体管的finger参数（索引=5+3n+2）为离散变量
                    if dim >= self.trans_start and (dim - self.trans_start) % 3 == 2:
                        discrete_index.append(dim)
                    else:
                        continuous_index.append(dim)
                
                for dim in continuous_index:
                    noise = np.random.normal(0, 0.2)
                    direction = np.random.choice([-1, 1])
                    noisy_x[dim] = noisy_x[dim] * (1 + direction*noise)
                    # 边界裁剪
                    noisy_x[dim] = np.clip(
                        noisy_x[dim], 
                        self.adjusted_bounds[dim][0], 
                        self.adjusted_bounds[dim][1]
                    )
                
                for dim in discrete_index:
                    step=np.random.normal(0,0.2)
                    direction=np.random.choice([-1,1])
                    delta=round(step*direction*noisy_x[dim])
                    noisy_x[dim] = noisy_x[dim]+delta
                    new_val = int(np.clip(noisy_x[dim], self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1]))
                    noisy_x[dim] = new_val
                #打印当前总仿真次数
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")
                
                # 仿真
                y, _ = self.evaluate_with_light_pvt_screen(noisy_x)
                fom = self.fom_calculator.get_fom(y)
                self.append_best_y_and_fom(y, fom)
                
                # 保存高质量噪声样本
                if self.is_high_quality(y, strict=False):
                    self.dbx.append(noisy_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)
                    self.register_quality_sample(noisy_x, y)
                    tier = self.get_quality_tier(y)
                    if tier == "high_gain":
                        print(f"噪声扩充找到高增益通道样本，gain={y[0]:.4f}")
                    elif tier == "high_gbw":
                        print(f"噪声扩充找到高GBW通道样本，gain={y[0]:.4f}")
                    self.check_finish()


    # === 辅助函数 ===
    def is_high_quality(self, y, strict=True, times=None):
        """判断样本是否为高质量（基于FOM和约束）"""
        if times is None:
            times = self.append_times
        # 统一使用双通道高质量判定。
        return self.get_quality_tier(y) is not None
        


    def append_best_y_and_fom(self, y, fom):
        """更新最佳FOM和性能"""
        if fom > self.best_fom:
            self.best_fom = fom
            self.best_y = y.copy()
            self.best_fom_list.append(fom)
            self.all_best_y_save.append(y.copy())
            self.all_best_fom_save.append(fom)


    def check_finish(self):
        """检查是否完成采样"""
        # 若找到足够多高质量样本则提前结束
        high_quality_count = sum(1 for y in self.dby if self.is_high_quality(y, strict=False))
        if high_quality_count >= 200:
            self.initial_finish = True
            print("已找到200个高质量样本（双通道），提前结束采样")


    def collect_seed_samples(self, min_seed_count=5):
        """Collect seed samples from both phases; fill with top-FOM if needed."""
        high_gain_samples = list(self.phase_gain_seed_pool)
        high_gbw_samples = list(self.phase_gbw_seed_pool)

        seed_samples = [
            {
                "x": np.array(s, dtype=float).copy(),
                "tier": "gain_priority",
                "seed_weight": self.get_gain_priority_seed_weight(y),
            }
            for s, y in high_gain_samples
        ]
        seed_samples.extend([
            {
                "x": np.array(s, dtype=float).copy(),
                "tier": "gbw_focus",
                "seed_weight": self.get_gbw_focus_seed_weight(y),
            }
            for s, y in high_gbw_samples
        ])

        top_fom_fill_count = 0
        if len(seed_samples) < min_seed_count and len(self.dbfom) > 0:
            need = min_seed_count - len(seed_samples)
            sorted_indices = np.argsort(self.dbfom)[::-1]
            for idx in sorted_indices:
                x = self.dbx[idx]
                if any(np.allclose(x, s["x"], rtol=1e-6, atol=1e-12) for s in seed_samples):
                    continue
                seed_samples.append({
                    "x": np.array(x, dtype=float).copy(),
                    "tier": "top_fom_fill",
                    "seed_weight": 0.9,
                })
                top_fom_fill_count += 1
                if top_fom_fill_count >= need:
                    break
            print(
                f"dual-channel seeds insufficient "
                f"({len(seed_samples) - top_fom_fill_count}<{min_seed_count}), "
                f"top-FOM fill={top_fom_fill_count}"
            )

        if len(seed_samples) == 0:
            print("warning: empty seed list after dual-channel + top-FOM fill")
        elif len(seed_samples) < min_seed_count:
            print(
                f"warning: still < min_seed_count={min_seed_count} "
                f"(now={len(seed_samples)}, pool={len(self.dbx)})"
            )

        print(
            f"seed stats | gain_priority={len(high_gain_samples)} | "
            f"gbw_focus={len(high_gbw_samples)} | top_fom_fill={top_fom_fill_count} | "
            f"return={len(seed_samples)}"
        )
        return seed_samples


    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10):
        """获取FOM最高的top_n个样本"""
        if len(fom_list) == 0:
            return []
        # 按FOM降序排序
        sorted_indices = np.argsort(fom_list)[::-1]
        top_indices = sorted_indices[:top_n]
        return [x_list[i] for i in top_indices]


    def print_all_high_quality_samples(self):
        """打印所有高质量样本的详细信息"""
        print("\n\n====== 所有高质量样本汇总 ======")
        high_quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if self.is_high_quality(y, strict=False):
                high_quality_samples.append((i+1, x, y, fom))
        
        if not high_quality_samples:
            print("未找到高质量样本")
            return
            
        print(f"共找到{len(high_quality_samples)}个高质量样本：")
        for idx, x, y, fom in high_quality_samples:
            print(f"\n样本ID: {idx}")
            print(f"性能指标: gain={y[0]:.4f}, 其他性能={y[1:]}")
            print(f"FOM值: {fom:.4f}")
            print(f"VDD: {x[0]}V")
            print(f"C_load_W: {x[1]:.4e}, C_load_L: {x[2]:.4e}")
            print(f"C_comp_OP2_W: {x[3]:.4e}, C_comp_OP2_L: {x[4]:.4e}")
            print(f"C_comp_OP1_W: {x[5]:.4e}, C_comp_OP1_L: {x[6]:.4e}")
            print("关键晶体管参数（高影响维度）:")
            for dim in self.high_impact_dims:
                if dim >= self.trans_start:  # 只打印晶体管参数
                    param_type = (dim - self.trans_start) % 3
                    transistor_idx = (dim - self.trans_start) // 3
                    param_name = ["宽度", "长度", "指数量"][param_type]
                    print(f"  晶体管{transistor_idx+1} {param_name}: {x[dim]}")
        print("\n======================================")


if __name__ == "__main__":
    bounds = generate_initial_bounds_gainboosting()
    # num_samples 设为 300，以匹配 30(触发阈值) * 10(权重阶段) 的互信息分析逻辑
    Sampler =InitialSampling_DataSet(300, bounds, 10, time.time())
    Sampler.generate_initial_samples()