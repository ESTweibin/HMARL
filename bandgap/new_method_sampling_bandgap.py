import numpy as np
import random
import sys
import time
from scipy.stats import qmc  # 用于超立方采样
import math
from pvtf_bandgap_final import pvtf_bandgap_circuit
from A2C_Network_bandgap import FOMCalculator
from generate_bandgap import generate_initial_bounds_bandgap

try:
    from sklearn.feature_selection import mutual_info_regression
except ImportError:
    print("Warning: scikit-learn not found. Mutual Information disabled.")
    mutual_info_regression = None

simulate_function = pvtf_bandgap_circuit
calculate_FOM = lambda y: FOMCalculator().get_fom(y)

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
        self.pvt_pool = [
            "001", "011",   # process 0
            "101", "111",   # process 1
            "201", "211",   # process 2
            "301", "311",   # process 3
            "401", "411",   # process 4
        ]  # 10个较易采样角点（分层）
        self.pvt_pointer = 0
        self.best_y = np.array([1000, 10, 10, 5000])  # 初始极端值 [TC, PM, PSRR, Power]
        self.all_best_y_save = []
        self.all_best_fom_save = []
        self.constraint = [10, 55, 60, 1000]  # TC, PM, PSRR, Power
        self.best_target_performance = 10
        self.two_phase_finish = False
        self.times = []
        self.start_time = start_time
        self.num_transistors = 14  # bandgap 晶体管数量
        self.simulation_times = 0  # 总仿真次数
        self.fom_calculator = FOMCalculator()

        # 互信息相关配置 - 区分高/中/低影响特征
        self.high_impact_dims = []  # 高影响维度（top10）
        self.mid_impact_dims = []   # 中影响维度（中间部分）
        self.low_impact_dims = []   # 低影响维度（bottom10）
        self.mi_analysis_trigger = 30  # 每30个样本触发一次分析
        self.mi_counter = 0  # 互信息触发计数器
        self.mi_x = []  # 用于互信息分析的样本
        self.mi_tc = []  # 对应的TC值（替代原来的gain）
        # 增强后期权重
        self.mi_weights = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0]
        self.current_mi_index = 0  # 当前分析次数（0-9）
        self.mi_score_history = []  # 加权后的互信息分数
        self.bounds_adjust_history = []  # 边界调整历史记录

        # 低质量区域标记机制
        self.low_quality_regions = {}  # {维度: 低质量区间列表}
        self.region_penalty = {}  # {维度: 采样惩罚系数}
        self.penalty_threshold = 3  # 被标记超过3次视为低质量区域
        self.min_sampling_prob = 0.1  # 最低采样概率

        # TC优化相关
        self.near_target_x = []  # 接近TC目标的样本
        self.elite_x = []  # 精英样本池
        self.high_quality_x = []  # 高质量样本（局部探索，噪声拓展，递归探索）
        self.near_target_threshold = 5  # TC接近目标的阈值（TC越小越好）
        self.elite_threshold = 500  # 精英样本的TC阈值
        self.best_tc = np.inf  # 最佳TC值（初始化为无穷大，越小越好）
        self.best_tc_x = None
        self.local_search_count = 10
        self.append_times = 0.5  # 用于高质量样本判断

        # 超立方采样初始化
        self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)
        self.lhc_samples = None  # 存储生成的超立方样本
        self.lhc_idx = 0  # 当前使用的超立方样本索引

    def sample_pvt(self):
        """从10个分层角点中轮流取样（非随机）。"""
        pvt = self.pvt_pool[self.pvt_pointer]
        self.pvt_pointer = (self.pvt_pointer + 1) % len(self.pvt_pool)
        return pvt

    def is_valid_simulation(self, y):
        """判断仿真是否有效，fatal样本直接丢弃。"""
        if y is None or len(y) < 4:
            return False
        tc, pm, psrr, power = [float(v) for v in y]
        if any([math.isnan(v) or math.isinf(v) for v in [tc, pm, psrr, power]]):
            return False
        if tc <= 0 or power <= 0:
            return False
        return True


    def get_param_dim_count(self):
        """计算需要采样的参数维度总数（排除固定的VDD）"""
        # VDD固定，C1/R1/R2 + 晶体管参数(14*3)
        return 2 + 3 * self.num_transistors

    def mark_high_quality_regions(self, x, y):
        """标记高质量样本所在的区域（TC小的样本）"""
        tc = y[0]
        if tc >= 100 or tc <= 0:  # TC过大/非法，不标记为高质量
            return

        x_norm = self.normalize_param(x)  # 归一化到[0,1]区间便于区间划分
        for dim in range(len(x_norm)):
            # 实际维度索引
            actual_dim = dim + 1  # 跳过VDD(索引0)
            
            # 将[0,1]区间划分为50个 bins
            bin_idx = int(np.clip(np.floor(x_norm[dim] * 50), 0, 49))
            key = (actual_dim, bin_idx)

            self.region_penalty[key] = 2.0  # 高质量区域提高采样概率

    def mark_low_quality_regions(self, x, y):
        """标记低质量样本所在的区域（TC大或Power大的样本）"""
        tc = y[0]
        power = y[3]
        psrr = y[2]
        pm = y[1]
        if tc <= 100 and tc >=0 and power >=0 and power <= 1000:  # 高质量区域，不标记
            return

        x_norm = self.normalize_param(x)  # 归一化到[0,1]区间便于区间划分
        for dim in range(len(x_norm)):
            # 实际维度索引
            actual_dim = dim + 1  # 跳过VDD(索引0)
            
            # 将[0,1]区间划分为50个 bins
            bin_idx = int(np.clip(np.floor(x_norm[dim] * 50), 0, 49))
            key = (actual_dim, bin_idx)
            
            # 更新区域标记计数
            if key not in self.low_quality_regions:
                self.low_quality_regions[key] = 1
            else:
                self.low_quality_regions[key] += 1

            # 计算惩罚系数（被标记次数越多，惩罚越重）   #负反馈学习机制
            count = self.low_quality_regions[key]
            if count >= self.penalty_threshold:
                excess = count - self.penalty_threshold
                # 非线性惩罚，初期温和，后期爆炸
                penalty = 1.0 - (1 - np.exp(-0.5 * excess)) * 0.9
                self.region_penalty[key] = max(penalty, self.min_sampling_prob)


    def normalize_param(self, x):
        """将参数归一化到[0,1]区间（排除VDD）"""
        normalized = []
        # 处理C1(1), R1(2), R2(3)
        for dim in [1, 2]:
            low, high = self.bounds[dim]
            normalized.append((x[dim] - low) / (high - low + 1e-12))
        
        # 处理晶体管参数(4及以后)
        for dim in range(3, len(x)):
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
        
        # 返回惩罚后的概率（默认1.0）
        return self.region_penalty.get(key, 1.0)


    def calculate_mutual_info(self):
        """计算当前批次的互信息并加权保存，区分高/中/低影响维度"""
        if len(self.mi_x) < 2 or mutual_info_regression is None:
            return

        X = np.array(self.mi_x)
        y = np.array(self.mi_tc)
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
            
            if dim >= 3:
                param_type = (dim - 3) % 3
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
        
        self.bounds_adjust_history.append({
            "mi_index": self.current_mi_index,
            "high_dims": high_dims,
            "adjusted_bounds": [b.copy() for b in self.adjusted_bounds]
        })
        print("=========================================\n")


    def calculate_final_top_features(self):
        """计算最终高/中/低影响维度（高10+低10+中间为中）"""
        if len(self.mi_score_history) < len(self.mi_weights):
            print(f"警告：仅完成{len(self.mi_score_history)}次互信息分析，预期{len(self.mi_weights)}次")
            return
        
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
        print(f"对TC影响最大的{top_n}个维度：{self.high_impact_dims}")
        print(f"对TC影响中等的{len(self.mid_impact_dims)}个维度：{self.mid_impact_dims}")
        print(f"对TC影响最小的{len(self.low_impact_dims)}个维度：{self.low_impact_dims}")
        print(f"最佳TC值：{self.best_tc:.4f}")
        print("==========================================")


    def generate_lhc_samples(self, num_samples):
        """生成超立方采样样本，区分连续/离散变量"""
        samples = []
        # 生成超立方样本（归一化到[0,1]）
        lhc = self.lhc_sampler.random(num_samples)
        
        for i in range(num_samples):
            x = [3.30]  # VDD固定
            
            # 处理C1(1), R1(2), R2(3) - 连续变量
            param_idx = 0  # 超立方样本参数索引
            for dim in [1, 2]:
                low, high = self.bounds[dim]
                # 应用低质量区域惩罚后的采样值
                raw_val = low + lhc[i, param_idx] * (high - low)
                prob = self.get_sampling_probability(dim, raw_val)
                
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
            for dim in range(3, 3 * self.num_transistors + 3):
                low, high = self.bounds[dim]
                if (dim - 3) % 3 == 2:  # finger - 离散变量
                    # 超立方采样映射到整数
                    val_range = high - low
                    raw_val = low + int(round(lhc[i, param_idx] * val_range))
                    # 应用惩罚机制
                    prob = self.get_sampling_probability(dim, raw_val)
                    if prob < self.min_sampling_prob + 0.1:
                        # 向高质量区域偏移
                        new_val = low + int(round((lhc[i, param_idx] * prob + 0.3) / 1.3 * val_range))
                        x.append(np.clip(new_val, low, high))
                    else:
                        x.append(np.clip(raw_val, low, high))
                else:  # length/width - 连续变量
                    raw_val = low + lhc[i, param_idx] * (high - low)
                    prob = self.get_sampling_probability(dim, raw_val)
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

        pvt = self.sample_pvt()
        y_inject = simulate_function(pvt, raw_samples)
        if not self.is_valid_simulation(y_inject):
            print(f"注入样本PVT={pvt}仿真失败，跳过先验注入")
            return
        print(f"注入样本PVT={pvt} | 性能：TC={y_inject[0]}, PM={y_inject[1]}, PSRR={y_inject[2]}, Power={y_inject[3]}")
        self.mark_high_quality_regions(raw_samples, y_inject)

        print(f"注入完成")
        

    def local_search_around_best(self):
        """基础局部搜索（按照指定的步长和ratio的高影响维度的[10%]）"""
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10, self.dby)
        if len(base_samples) == 0:
            print("无基础样本用于局部搜索")
            return

        print(f"\n====== 开始基础局部搜索（{self.local_search_count}个样本，仅10%的高影响维度）======")
        
        step_val = 1
        ratio_val = 0.001
        perturb_params = {
            'finger': step_val,
            'length': ratio_val,
            'width': ratio_val
        }
        # 使用高质量样本进行局部搜索
        for base_x in base_samples:
            for i in range(self.local_search_count):
                print(f"局部搜索尝试 {i + 1}/{self.local_search_count}：")

                # 创建一个新的样本并进行扰动
                new_x = base_x.copy()

                # 仅选择10%的高影响维度进行扰动（至少1个）
                num_perturb = max(1, round(len(self.high_impact_dims) * 0.1))
                perturb_dims = np.random.choice(self.high_impact_dims, size=num_perturb, replace=False)
                print(f"本次扰动的高影响维度（{num_perturb}个）：{perturb_dims}")

                # 针对选中的高影响维度进行小幅度扰动
                for dim in perturb_dims:
                    if dim < 3:  # 不修改VDD
                        continue
                    
                    val = new_x[dim]
                    if (dim - 3) % 3 == 2:  # finger
                        # 离散值的扰动
                        step = perturb_params['finger']
                        delta = random.choice([-step, step])   # 只改变一步
                        new_x[dim] = np.clip(val + delta, self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1])
                    else:  # length/width
                        # 连续值的扰动
                        ratio = perturb_params['length'] if (dim - 3) % 3 == 0 else perturb_params['width']
                        delta = random.uniform(-ratio, ratio) * base_x[dim]
                        new_x[dim] = np.clip(val + delta, self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1])

                #打印当前总仿真次数
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")

                # 仿真验证
                pvt = self.sample_pvt()
                y = simulate_function(pvt, new_x)
                if not self.is_valid_simulation(y):
                    print(f"局部搜索仿真失败 | PVT={pvt}，跳过")
                    continue
                fom = self.fom_calculator.get_fom(y)

                # 更新最佳FOM和性能
                if fom > self.best_fom:
                    self.best_fom = fom
                    self.best_tc_x = new_x.copy()
                    print(f"更新最佳FOM：{self.best_fom:.4f}")
                
                if self.is_high_quality(y, strict=True):
                    print(f"找到高质量样本：TC={y[0]:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}")

                    # 保存样本数据
                    self.dbx.append(new_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)

                # 检查是否已满足高质量样本数量的约束
                self.check_finish()

        print("基于高影响维度的局部搜索完成")


    def elite_crossover_search(self):
        """精英样本交叉（重点交叉高影响维度）"""
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10, self.dby)
        if len(base_samples) == 0:
            print("无基础样本用于遗传交叉")
            return
        
        print("\n====== 开始精英样本交叉搜索（重点交叉高影响维度）======")
        for i in range(30):
            parent1 = random.choice(base_samples)
            parent2 = random.choice(base_samples)
            if parent1 == parent2:
                continue
            
            child = []
            for dim in range(len(parent1)):
                if dim in self.high_impact_dims:
                    # 高影响维度采用均值交叉+小扰动
                    if (dim - 3) % 3 == 2:  # finger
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

            pvt = self.sample_pvt()
            y = simulate_function(pvt, child)
            if not self.is_valid_simulation(y):
                print(f"精英交叉仿真失败 | PVT={pvt}，跳过")
                continue
            tc = y[0]
            if tc < self.best_tc:
                self.best_tc = tc
                self.best_tc_x = child.copy()
                print(f"精英交叉后新最佳TC：{tc:.4f}（样本{i+1}/30）")


    # === 递归维度探索（中影响维度） ===
    def recursive_dimension_exploration(self, base_x, bounds, depth, max_depth, step_val, explore_ratio, search_times=10):
        """
        仅对20%的中影响维度进行递归搜索：
        1. 每次随机扰动中影响维度中的20%
        2. 区分连续/离散维度分别处理
        3. 递归深度max_depth=1（共两层）
        """
        if depth > max_depth:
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
            print(f"递归搜索（深度{depth}），尝试次数{t+1}/{search_times}") 
            
            # 从中影响维度中随机选择20%（至少1个,最多len(self.high_impact_dims)*0.2*2）
            num_perturb = max(1, round(len(valid_dims) * 0.2))
            if num_perturb > len(self.high_impact_dims) * 0.2 * 2:
                num_perturb = int(round(len(self.high_impact_dims) * 0.2 * 2))
            dims = np.random.choice(valid_dims, size=num_perturb, replace=False)
            print(f"本次扰动的中影响维度（{num_perturb}个）：{dims}")
            
            # 区分连续/离散维度
            continuous_index = []
            discrete_index = []
            for dim in dims:
                # 晶体管的finger参数（索引=3+3n+2）为离散变量
                if dim >= 3 and (dim - 3) % 3 == 2:
                    discrete_index.append(dim)
                else:
                    continuous_index.append(dim)
            
            # 生成新样本
            new_x = base_x.copy()
            # 处理连续变量（length/width/C1/R1等）
            
            perturb_params = {
                'finger': step_val,
                'length': explore_ratio,
                'width': explore_ratio
            }
            
            for dim in continuous_index:
                ratio = perturb_params['length'] if (dim - 3) % 3 == 0 else perturb_params['width']
                delta = random.uniform(-ratio, ratio) * base_x[dim]
                new_x[dim] = np.clip(
                    new_x[dim] + delta,
                    self.adjusted_bounds[dim][0],
                    self.adjusted_bounds[dim][1]
                )
            
            # 处理离散变量（finger）
            for dim in discrete_index:
                step = perturb_params['finger']
                direction = np.random.choice([-1, 1])
                delta = direction * step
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
            print(f"====== 开始第{self.simulation_times}次仿真 ======")

            # 仿真验证
            pvt = self.sample_pvt()
            y = simulate_function(pvt, new_x)
            if not self.is_valid_simulation(y):
                print(f"递归探索仿真失败 | PVT={pvt}，跳过")
                continue
            fom = self.fom_calculator.get_fom(y)
            self.append_best_y_and_fom(y, fom)
            self.check_finish()
            
            # 过滤无效样本
            if any(v < 0 for v in y):
                continue
            
            # 保存高质量样本
            if self.is_high_quality(y, strict=True):
                self.dbx.append(new_x)
                self.dby.append(y)
                self.dbfom.append(fom)
                print(f"深度{depth}找到有效样本，TC={y[0]:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}")
                
                # 递归探索下一层
                if depth < max_depth:
                    self.recursive_dimension_exploration(
                        new_x,
                        bounds,
                        depth + 1,
                        max_depth,
                        step_val - 1,
                        explore_ratio * 0.8,  # 缩小探索比例
                        search_times=round(search_times * 0.8)  # 减少搜索次数
                    )


    # === 噪声扩充（仅20%的低影响维度） ===
    def noise_augmentation(self, bounds):
        """仅对20%的低影响维度添加噪声"""
        # 获取top10 FOM的样本作为基础
        base_samples = self.get_top_fom_indices_and_dbx(self.dbfom, self.dbx, 10, self.dby)
        if len(base_samples) == 0:
            print("无基础样本用于噪声扩充")
            return
        
        # 确保只对低影响维度添加噪声
        valid_low_dims = [dim for dim in self.low_impact_dims if dim != 0]  # 排除VDD
        if not valid_low_dims:
            print("无有效低影响维度，跳过噪声扩充")
            return

        print(f"基于{len(base_samples)}个高质量样本进行噪声扩充（仅20%的低影响维度）")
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
                    # 晶体管的finger参数（索引=3+3n+2）为离散变量
                    if dim >= 3 and (dim - 3) % 3 == 2:
                        discrete_index.append(dim)
                    else:
                        continuous_index.append(dim)
                
                for dim in continuous_index:
                    noise = np.random.normal(0, 0.2)
                    direction = np.random.choice([-1, 1])
                    noisy_x[dim] = noisy_x[dim] * (1 + direction * noise)
                    # 边界裁剪
                    noisy_x[dim] = np.clip(
                        noisy_x[dim], 
                        self.adjusted_bounds[dim][0], 
                        self.adjusted_bounds[dim][1]
                    )
                
                for dim in discrete_index:
                    step = np.random.normal(0, 0.2)
                    direction = np.random.choice([-1, 1])
                    delta = round(step * direction * noisy_x[dim])
                    noisy_x[dim] = noisy_x[dim] + delta
                    new_val = int(np.clip(noisy_x[dim], self.adjusted_bounds[dim][0], self.adjusted_bounds[dim][1]))
                    noisy_x[dim] = new_val
                    
                #打印当前总仿真次数
                self.simulation_times += 1
                print(f"====== 开始第{self.simulation_times}次仿真 ======")

                # 仿真
                pvt = self.sample_pvt()
                y = simulate_function(pvt, noisy_x)
                if not self.is_valid_simulation(y):
                    print(f"噪声扩充仿真失败 | PVT={pvt}，跳过")
                    continue
                fom = self.fom_calculator.get_fom(y)
                self.append_best_y_and_fom(y, fom)
                
                # 保存高质量噪声样本
                if self.is_high_quality(y, strict=True):
                    self.dbx.append(noisy_x)
                    self.dby.append(y)
                    self.dbfom.append(fom)
                    print(f"噪声扩充找到高质量样本，TC={y[0]:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}")
                    self.check_finish()


    # === 辅助函数 ===
    def is_high_quality(self, y, strict=True, times=None):
        """判断样本是否为高质量（基于TC、PM、PSRR、Power约束）"""
        

        tc, pm, psrr, power = [float(v) for v in y]

        # 防御：无效仿真
        if any([math.isnan(v) or math.isinf(v) for v in [tc, pm, psrr, power]]):
            return False
        if tc <= 0 or power <= 0:
            return False
        if strict:
            # 严格：最终目标
            return (tc <= 100) and (pm >= 30) and (psrr >= 35) and (power <= 2000)
        else:
            # 宽松：用于初期收集有效样本
            return (tc <= 150) and (pm >= 25) and (psrr >= 30) and (power <= 3000)
            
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
        # 若找到200个高质量样本则提前结束
        high_quality_count = sum(1 for y in self.dby if self.is_high_quality(y, strict=False))
        if high_quality_count >= 200:
            self.initial_finish = True
            print("已找到200个高质量样本，提前结束采样")


    def get_priority_score(self, y, fom):
        tc, pm, psrr, power = [float(v) for v in y]
        tc_score = np.exp(-max(0.0, tc - 10.0) / 120.0)
        pm_score = np.clip((pm - 25.0) / 55.0, 0.0, 1.0)
        psrr_score = np.clip((psrr - 30.0) / 40.0, 0.0, 1.0)
        power_score = np.exp(-max(0.0, power - 500.0) / 1500.0)
        return 0.7 * float(fom) + 0.9 * tc_score + 0.2 * (pm_score + psrr_score + power_score)


    def get_top_fom_indices_and_dbx(self, fom_list, x_list, top_n=10, y_list=None):
        """获取综合分最高的top_n样本（FOM+低TC优先）"""
        if len(fom_list) == 0 or len(x_list) == 0:
            return []

        if y_list is None or len(y_list) != len(fom_list):
            sorted_indices = np.argsort(fom_list)[::-1]
            top_indices = sorted_indices[:top_n]
            return [x_list[i] for i in top_indices]

        scores = [self.get_priority_score(y, fom) for y, fom in zip(y_list, fom_list)]
        sorted_indices = np.argsort(scores)[::-1]
        top_indices = sorted_indices[:top_n]
        return [x_list[i] for i in top_indices]


    def print_all_high_quality_samples(self):
        """打印所有高质量样本的详细信息"""
        print("\n\n====== 所有高质量样本汇总 ======")
        high_quality_samples = []
        for i, (x, y, fom) in enumerate(zip(self.dbx, self.dby, self.dbfom)):
            if self.is_high_quality(y, strict=True):
                high_quality_samples.append((i+1, x, y, fom))
        
        if not high_quality_samples:
            print("未找到高质量样本")
            return
            
        print(f"共找到{len(high_quality_samples)}个高质量样本：")
        for idx, x, y, fom in high_quality_samples:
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
                    param_name = ["长度", "宽度", "指数量"][param_type]
                    print(f"  晶体管{transistor_idx} {param_name}: {x[dim]}")
        print("\n======================================")
        
        
    def generate_initial_samples(self):
        print(f"开始生成初始数据，共需{self.num_samples}个样本，将进行{len(self.mi_weights)}次互信息分析")
        simulation_times = 0

        self.inject_prior_high_quality_samples()

        while simulation_times < self.num_samples and self.current_mi_index < len(self.mi_weights):
            x = self.generate_one_sample()
            
            #打印当前总仿真次数（全局计数）
            self.simulation_times += 1
            print(f"\n====== 开始第{self.simulation_times}次仿真 ======")

            pvt = self.sample_pvt()
            y = simulate_function(pvt, x)
            if not self.is_valid_simulation(y):
                print(f"样本{simulation_times + 1} | PVT={pvt} | fatal无效结果，重采样")
                continue
            tc = y[0]
            print(f"样本{simulation_times + 1} | PVT={pvt} | TC={tc:.4f}, PM={y[1]:.4f}, PSRR={y[2]:.4f}, Power={y[3]:.4f}")
            
            # 标记低质量区域
            self.mark_low_quality_regions(x, y)
            
            # 更新最佳TC和样本池
            if tc < self.best_tc and tc> 0:  # TC越小越好
                self.best_tc = tc
                self.best_tc_x = x.copy()
                print(f"更新最佳TC：{self.best_tc:.4f}")
            
            if tc < self.near_target_threshold and tc>=0:  # TC小于阈值
                self.near_target_x.append(x.copy())
            if tc < self.elite_threshold and tc>=0:  # TC更小，精英样本
                self.elite_x.append(x.copy())
                # 判断是否为高质量样本（用于后续递归探索）
                if self.is_high_quality(y, strict=False):
                    self.high_quality_x.append(x.copy())
                    print(f"样本{simulation_times + 1}被标记为高质量样本")
            
            # 保存分析数据
            self.mi_x.append(x.copy())
            self.mi_tc.append(-tc)  # 使用 -TC 作为互信息目标（越大越好）  # 保存TC值用于互信息分析
            self.dbx.append(x)
            self.dby.append(y)
            self.dbfom.append(self.fom_calculator.get_fom(y))
            
            simulation_times += 1
            self.mi_counter += 1
            print(f"当前样本计数：{simulation_times}，互信息触发计数：{self.mi_counter}")
            
            if self.mi_counter >= self.mi_analysis_trigger:
                self.calculate_mutual_info()
                self.mi_counter = 0
                self.mi_x = []
                self.mi_tc = []  # 清空TC数据
        
        # 初始采样后执行优化流程
        self.calculate_final_top_features()
        self.local_search_around_best()  # 高影响维度局部搜索
        
        # 基于中影响特征的递归探索
        if len(self.high_quality_x) > 0 and len(self.mid_impact_dims) > 0:
            print("\n====== 开始基于中影响特征的递归探索======")
            for base_x in self.high_quality_x[:10]:  # 取前10个高质量样本
                self.recursive_dimension_exploration(
                    base_x=base_x,
                    bounds=self.adjusted_bounds,
                    depth=0,
                    max_depth=1,
                    step_val=2,
                    explore_ratio=0.1,
                    search_times=10
                )
        
        # 基于低影响特征的噪声扩充
        print("\n====== 开始基于低影响特征的噪声扩充======")
        self.noise_augmentation(bounds=self.bounds)
        
        # self.elite_crossover_search()
        self.initial_finish = True
        elapsed = time.time() - self.start_time
        print(
            f"所有优化完成，总样本数：{len(self.dbx)}，最佳TC：{self.best_tc:.4f}，"
            f"初始采样仿真次数：{self.simulation_times}，"
            f"流程累计耗时：{elapsed:.2f}秒"
        )

        self.print_all_high_quality_samples()

        high_quality_samples = []
        for x, y in zip(self.dbx, self.dby):
            if self.is_high_quality(y, strict=True):
                high_quality_samples.append(x)

        if len(high_quality_samples) >= 50:
            return high_quality_samples

        top_n = min(200, len(self.dbx))
        idx = np.argsort(self.dbfom)[::-1][:top_n]
        return [self.dbx[i] for i in idx]


if __name__ == "__main__":
    bounds = generate_initial_bounds_bandgap()
    # 修改采样数量为合理值（原代码00改为100，可根据需要调整）
    Sampler = InitialSampling_DataSet(100, bounds, 10, time.time())
    Sampler.generate_initial_samples()


