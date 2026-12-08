# Bandgap 项目代码说明

本文档按“从头到尾”的顺序梳理 `bandgap` 目录下的核心代码，目标是让你可以从项目入口一路看懂到最终训练与输出结果。

---

## 1. 项目要解决什么问题

这个项目是在做 **bandgap 基准源电路的自动参数优化**。核心目标是在不同 PVT 条件下，同时尽量满足下面四个指标：

- `TC` 尽量小，表示温漂更低
- `PM` 尽量大，表示相位裕度更好
- `PSRR` 尽量大，表示抗电源扰动能力更强
- `Power` 尽量小，表示功耗更低

项目的整体思路不是只做一次固定角落的优化，而是：

1. 先生成一批初始样本；
2. 对这些样本进行 PVT 约束违例分析；
3. 将 PVT 聚成几个“容易/中等/困难”的组；
4. 再用 A2C 强化学习分阶段优化；
5. 在训练过程中不断迁移好样本、合并不同 cluster 的经验；
6. 最终把优质样本记录下来。

可以把它理解成一个“**采样 + 仿真 + 聚类 + 强化学习 + 再采样**”的闭环优化系统。

---

## 2. 六个核心文件的职责

### 2.1 `pvtf_bandgap_final.py`

这是**真实仿真入口**。它会：

- 把参数写入 bandgap 网表
- 根据 PVT 替换 corner、VDD、温度
- 调用 Spectre 仿真
- 从结果里提取 `TC`、`PM`、`PSRR`、`Power`

它相当于整个项目与电路仿真器之间的桥梁。

### 2.2 `generate_bandgap.py`

这个文件非常简单，作用是：

- 定义所有设计变量的搜索范围
- 给初始采样和强化学习提供边界

它本质上就是“参数空间定义器”。

### 2.3 `new_method_sampling_bandgap.py`

这是**初始样本生成器**。它不只是随机采样，而是结合了：

- Latin Hypercube Sampling
- 互信息分析
- 高质量样本局部搜索
- 中影响维度递归探索
- 低影响维度噪声扩充

目标是尽快积累一批“有价值”的初始数据。

### 2.4 `Initial_sample_violation_bandgap.py`

这个文件负责对初始样本做**PVT 约束违例分析**：

- 把样本在不同 PVT 下跑仿真
- 计算每个 PVT 条件下的平均违例
- 用 KMeans 把 PVT 分成 5 类
- 输出每个 cluster 的中心违例值

它的结果会直接影响后面强化学习的训练顺序。

### 2.5 `Coordinator_bandgap.py`

这是整个项目的**总调度器**。它把下面所有环节串起来：

- 加载/保存初始样本
- 加载/保存 PVT 聚类结果
- 创建多个 A2C Agent
- 分三层训练
- 做样本迁移和 cluster 合并
- 统计仿真次数与运行时间
- 输出 CSV 结果

可以说它是项目的主流程入口。

### 2.6 `A2C_Network_bandgap.py`

这是最重要的核心文件。它定义了：

- `FOMCalculator`
- reward 计算逻辑
- Actor / Critic 网络
- 状态编码方法
- 单个 PVT 的仿真封装
- `RobustA2CAgent`

强化学习如何表示电路参数、如何选动作、如何计算 reward、如何生成候选点，几乎都在这个文件里。

------------------------------------------------------------------------------------------------------------

## 3. 真实仿真层：`pvtf_bandgap_final.py`

这个文件做的是“把参数真正送进 Spectre，然后读取输出”。它是最底层、最接近电路仿真的模块。

### 3.1 关键映射

文件开头定义了 PVT 映射：

- `CORNER_MAP`：把数字编码映射到工艺角，例如 `tt_lib`、`ss_lib`、`ff_lib`、`sf_lib`、`fs_lib`
- `VDD_MAP`：把电压档位映射到具体 VDD 值
- `TEMP_MAP`：当前只保留 `27°C`

这里默认只做 `5 * 3 * 1 = 15` 个 PVT 组合。

### 3.2 参数替换逻辑

`pvtf_bandgap_circuit(xyz, wlf_values)` 做的事情是：

1. 根据 `xyz` 解析出 `corner / vdd / temp`
2. 把参数列表转换成网表参数字典
3. 替换网表中的 `parameters` 块
4. 把 `toplevel.scs` 的 section、`simulatorOptions` 的温度、V9 的电压等内容替换掉
5. 生成临时网表文件
6. 调用 Spectre
7. 从 raw 结果里提取指标

### 3.3 指标提取

`Calculate_amplifier_performance()` 从仿真结果中提取四个指标：

- `TC`：通过 `VOUT` 随温度的变化计算
- `PM`：从 `stb` 结果里的 `loopGain` 估算
- `Power`：根据电流和 AVDD 估算
- `PSRR`：从 AC 结果中读取 100Hz 处的输出衰减

最后返回顺序固定为：

- `[tc_ppm, pm, psrr_db, power_uw]`

### 3.4 鲁棒性处理

这个文件里还有几个比较重要的工程细节：

- 每次仿真创建唯一工作目录，避免并行冲突
- 仿真失败时返回兜底值 `[1000, 10, 10, 5000]`
- 默认清理临时文件，除非环境变量 `KEEP_BG_RAW=1`

也就是说，它不仅负责仿真，还负责让并发仿真更稳定。

------------------------------------------------------------------------------------------------------------

## 4. 参数边界定义：`generate_bandgap.py`

这个文件内容很短，但很重要，因为它定义了参数搜索空间。

### 4.1 参数顺序

边界的顺序对应参数向量：

- 第 1 个参数是固定 `3.3V`
- 第 2 个参数是 `R`
- 第 3 个参数是 `K`
- 后面每个晶体管有 3 个参数：`w / l / f`

总共 14 个晶体管，所以总边界长度是：

- `1 + 2 + 14 * 3 = 45`

### 4.2 边界含义

- `VDD` 基本固定在 3.3V 附近
- `R` 范围是 `1e2 ~ 5e3`
- `K` 范围是 `1.0 ~ 20.0`
- 晶体管 `W`、`L`、`F` 都有各自的上下界

这个文件的作用就是把“设计变量空间”规范化，供采样与训练使用。

------------------------------------------------------------------------------------------------------------

## 5. 初始样本生成：`new_method_sampling_bandgap.py`

这一部分是整个项目前半段最重要的数据构建模块，它的任务不是简单地“随机造点”，而是尽可能在进入 `Coordinator_bandgap.py` 的主训练流程之前，先做出一批**高信息密度、高质量、可继续优化**的初始样本。

在 `Coordinator_bandgap.py` 的主流程里（约 `871-932` 行），它的调用位置非常明确：

1. 先尝试 `load_samples(seed)` 读取缓存初始样本；
2. 如果缓存不存在，就创建 `InitialSampling_DataSet(300, bounds, seed, pipeline_start_time)`；
3. 调用 `sampler.generate_initial_samples()`；
4. 把返回的 `dbx` 作为后续 `Coordinator` 的 `initial_samples`；
5. 再继续做 PVT 聚类、agent 创建和分层训练。

所以，`new_method_sampling_bandgap.py` 的作用可以概括为：**为整个强化学习训练系统准备“第一桶金”**。如果这部分样本质量不够，后面的 `Coordinator` 和 `A2C` 再强，也会很难找到方向。

---

### 5.1 模块开头的导入与全局对象

文件开头（约 `1-33` 行）引入了几个关键依赖：

- `numpy`、`random`、`math`、`time`：用于数值计算、随机采样与时间统计；
- `scipy.stats.qmc`：用于 Latin Hypercube Sampling；
- `mutual_info_regression`：用于互信息分析；
- `pvtf_bandgap_circuit`：真实仿真接口；
- `FOMCalculator`：用于把四个性能指标转换成 FOM；
- `generate_initial_bounds_bandgap()`：虽然这里主要在 `__main__` 或外部调用时使用，但它决定了整个采样空间的上限和下限。

同时，文件里定义了：

- `simulate_function = pvtf_bandgap_circuit`：将真实仿真函数统一成一个别名，后面所有采样、扰动、搜索都通过它评估；
- `calculate_FOM = lambda y: FOMCalculator().get_fom(y)`：为后续样本排序和筛选提供统一的综合评分；
- `wlf_raw`：一个先验高质量样本，后面会被显式注入到采样流程中。

这几个全局对象决定了整个采样逻辑不是纯随机，而是“**有目标地寻找有效设计区域**”。

---

### 5.2 `InitialSampling_DataSet` 类的总体职责（约 `39` 行开始）

核心类是 `InitialSampling_DataSet`，它把整个初始采样过程封装起来。这个类不是只负责“生成样本”，而是同时承担了六类任务：

1. 维护采样边界和采样器；
2. 轮流选择 PVT 条件；
3. 判断仿真结果是否有效；
4. 记录高质量样本和低质量区域；
5. 通过互信息分析更新“重要维度”；
6. 在初始采样结束后继续做局部搜索、递归探索和噪声扩充。

在 `Coordinator_bandgap.py` 的全流程里，`Coordinator` 并不是直接自己采样，而是把这部分工作完全交给该类完成。因此，这个类就是“初始阶段的数据发动机”。

---

### 5.3 初始化阶段：`__init__`（约 `39-111` 行）

`__init__(self, num_samples, bounds, seed, start_time)` 负责建立整个采样系统的运行状态。这里面有几个非常关键的成员变量：

#### 1）采样规模与边界

- `num_samples`：希望生成的初始样本数量；
- `bounds`：来自 `generate_bandgap.py` 的参数边界；
- `lb` / `ub`：上下界数组；
- `adjusted_bounds`：动态边界，后续会被互信息分析逐步收缩。

#### 2）样本缓存

- `dbx`：保存所有设计参数 `x`；
- `dby`：保存对应的仿真结果 `y`；
- `dbfom`：保存每个样本的 FOM；
- `best_fom`、`best_y`、`best_tc` 等：记录全局最优样本。

#### 3）PVT 轮转池

- `pvt_pool = ["001", "011", "101", "111", "201", "211", "301", "311", "401", "411"]`

这说明初始阶段不是随机挑 PVT，而是从一个较容易的 10 个角点中轮流取样。`sample_pvt()` 会顺序轮转这些角点，而不是用完全随机的方式。

#### 4）互信息分析相关状态

- `high_impact_dims` / `mid_impact_dims` / `low_impact_dims`：记录当前对 `TC` 影响最大的、中等的、最小的维度；
- `mi_analysis_trigger = 30`：每累计 30 个样本就触发一次互信息分析；
- `mi_x` / `mi_tc`：存储参与互信息分析的数据；
- `mi_weights`：10 轮互信息分析的加权系数，后期权重更大。

这部分机制的意义是：**随着采样越来越多，算法会越来越清楚哪些变量更关键**。

#### 5）低质量区域惩罚

- `low_quality_regions`：记录低质量区域的出现次数；
- `region_penalty`：记录对应区域的采样惩罚或偏置；
- `penalty_threshold = 3`：一个区域被反复标记后，就被认为是真正的低质量区域。

这意味着采样器不是只会“记住好区域”，它也会主动避开“坏区域”。

#### 6）TC 优化相关

- `near_target_x`、`elite_x`、`high_quality_x`：分别保存接近目标、精英、高质量样本；
- `near_target_threshold = 5`、`elite_threshold = 500`：定义样本分类阈值；
- `best_tc`、`best_tc_x`：记录全局最小 TC。

这里的核心目标非常明确：**优先找 TC 更低的样本**，因为后续很多探索策略都围绕 TC 展开。

#### 7）Latin Hypercube 采样器

- `self.lhc_sampler = qmc.LatinHypercube(d=self.get_param_dim_count(), seed=seed)`

这个采样器是整个初始数据生成的起点。它比纯随机更均匀，能在高维空间里更好地覆盖参数范围。

---

### 5.4 `sample_pvt()`（约 `113-117` 行）

这个函数很短，但很关键。它从 `pvt_pool` 中轮流取出一个 PVT 编码，然后把指针往后移一位，循环使用。

它的作用是：

- 保证初始采样阶段 PVT 不会长期偏在某个角点；
- 让样本在不同工艺/电压角之间更均衡；
- 为后面的互信息分析和高质量样本积累提供更丰富的分布。

这也是为什么初始采样并不是单纯在一个固定角点里“刷样本”。

---

### 5.5 `is_valid_simulation()`（约 `119-128` 行）

这个函数用于过滤无效仿真结果。它会检查：

- `y` 是否为空；
- `y` 的长度是否至少为 4；
- 四个指标是否存在 `NaN` 或 `Inf`；
- `TC` 和 `Power` 是否大于 0。

如果任意条件不满足，就返回 `False`，样本会被丢弃并重新采样。

这个判断是很必要的，因为电路仿真里经常会出现不收敛、异常值、极端失败点。如果不先过滤掉，这些坏数据会污染互信息分析和后续的局部搜索。

---

### 5.6 参数维度管理：`get_param_dim_count()`（约 `131-134` 行）

这个函数返回采样维度数量，公式是：

- 固定 `VDD` 不参与采样；
- 2 个公共连续变量（文中代码注释里说明是 `C1/R1/R2` 的简化写法，但从实际向量结构看，它最终用于 `R`、`K` 以及后续晶体管参数）；
- `14` 个晶体管，每个晶体管 3 个变量。

因此这里返回：

- `2 + 3 * num_transistors`

也就是 44 维采样空间（不含固定 VDD）。

这个函数的意义是让 Latin Hypercube 采样器知道要在多少维空间里生成样本。

---

### 5.7 高/低质量区域标记：`mark_high_quality_regions()` 与 `mark_low_quality_regions()`（约 `136-184` 行）

这是采样器里非常有特点的一组机制。

#### `mark_high_quality_regions(x, y)`

这个函数会把 `TC` 较低的样本所在区域标记成“高质量区域”。具体过程是：

1. 如果 `TC >= 100` 或 `TC <= 0`，直接不标记；
2. 将 `x` 归一化到 `[0, 1]`；
3. 对每个维度按 50 个 bin 划分；
4. 记录对应区域的 `region_penalty[key] = 2.0`。

虽然变量名叫 `penalty`，但这里的值 `2.0` 实际上是在采样阶段起到“鼓励”的作用，也就是说它在逻辑上更像一个“区域偏好权重”。

#### `mark_low_quality_regions(x, y)`

这个函数则用于标记坏区域。规则是：

- 如果样本整体看起来还不错，比如 `TC <= 100` 且 `Power <= 1000`，就不标记；
- 否则按 50 bins 记录低质量区域的访问次数；
- 超过 `penalty_threshold=3` 后，惩罚会越来越强；
- 最后用一个非线性函数把某些区域的采样概率压低到 `min_sampling_prob` 附近。

它的作用是：**防止采样器反复撞到已经证明质量很差的区域**。

    低质量区域标记后，数据存到哪里了
    在这里，低质量样本会先被写进两个结构里：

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
    这里的含义是：

    self.low_quality_regions[key] += 1
    记录某个参数区域被判定为“低质量”的次数；
    当次数超过 penalty_threshold 后， 会计算一个新的 penalty；
    最后把这个惩罚写进 self.region_penalty[key]。
    所以严格说，真正被后续采样机制用到的，不是 low_quality_regions 计数本身，而是它推导出来的 region_penalty。

    这些数据后续到底用到哪里了
    先进入 get_sampling_probability()
    def get_sampling_probability(self, dim, value):
        """获取指定维度和值的采样概率（受低质量区域惩罚影响）"""
        # 计算归一化值和所在bin
        low, high = self.bounds[dim]
        norm_val = (value - low) / (high - low + 1e-12)
        bin_idx = int(np.clip(np.floor(norm_val * 50), 0, 49))
        key = (dim, bin_idx)
        
        # 返回惩罚后的概率（默认1.0）
        return self.region_penalty.get(key, 1.0)
    这个函数会在未来采样时查询某个维度、某个 bin 的“采样概率”。

    它的逻辑是：

    如果这个区域曾经被标记过低质量，就返回一个小于 1 的惩罚值；
    如果没被标记过，就返回默认值 1.0。
    所以，低质量区域的历史记录，会通过 region_penalty 反映到这里。

    再进入 generate_lhc_samples()
    这个是最关键的后续使用点。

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
    这里可以看到：

    在生成新样本时，会先用 Latin Hypercube 抽一个初值；
    然后立即调用 get_sampling_probability()；
    如果概率太低，就会做“偏向高质量区域”的重新映射；
    也就是说，低质量区域会影响新样本的实际落点。
    后面对晶体管参数也一样：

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
    所以这里的链路很清楚：

    mark_low_quality_regions() → region_penalty → get_sampling_probability() → generate_lhc_samples() → 新样本分布改变

    generate_initial_samples() 里怎么触发这个机制
    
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
    这里就是“使用”的时机。

    流程是：

    生成一个样本 x；
    跑真实仿真 y = simulate_function(pvt, x)；
    如果这个样本性能差，就调用 mark_low_quality_regions(x, y)；
    这个标记结果会保留在对象内部；
    后面继续生成样本时，generate_lhc_samples() 会读取这些标记。
    也就是说，低质量区域信息是在采样过程中边生成边积累、边反馈给后续采样的。    

---

### 5.8 参数归一化：`normalize_param()`（约 `186-199` 行）

这个函数把参数映射到 `[0,1]` 空间，但会排除 `VDD`。它的用途主要是：

- 给区域划分提供统一尺度；
- 给高质量/低质量区域的 bin 统计提供基础；
- 避免不同参数量纲差异过大。

它的实现方式是：

- 对 `bounds[1]`、`bounds[2]` 等连续参数分别做线性归一化；
- 对晶体管参数从 `dim=3` 开始逐个归一化；
- 最终 `np.clip` 到 `[0,1]`。

这是后面区域偏置机制的底层支撑。

---

### 5.9 区域采样概率：`get_sampling_probability()`（约 `202-211` 行）

这个函数的逻辑很简单：

1. 根据某个维度值算出它所在的 bin；
2. 查 `region_penalty` 中有没有对应记录；
3. 如果有，返回惩罚后的概率；
4. 如果没有，就返回默认 `1.0`。

它配合 `generate_lhc_samples()` 一起使用，用来在采样时对低质量区域进行抑制。

---

### 5.10 互信息分析：`calculate_mutual_info()`（约 `214-255` 行）

这个函数是整个初始采样策略里最重要的分析模块之一。

它做了以下几件事：

#### 第一步：准备数据

- `X = np.array(self.mi_x)`：当前一批样本参数；
- `y = np.array(self.mi_tc)`：对应的 `-TC` 值。

这里用 `-TC` 是因为互信息分析里更希望“越大越好”的方向，TC 越小越好，所以取负号。

#### 第二步：计算互信息

调用 `mutual_info_regression(X, y, random_state=self.seed)`，得到每个维度对 `TC` 的影响。

#### 第三步：加权

根据当前分析轮次取 `mi_weights[current_mi_index]`，然后把互信息分数乘以权重。这样做是为了让后期分析拥有更高影响力。

#### 第四步：排序并分类

- `top_n = 10`：高影响维度；
- `bottom_n = 10`：低影响维度；
- 中间部分就是中影响维度。

然后更新：

- `high_impact_dims`
- `mid_impact_dims`
- `low_impact_dims`

#### 第五步：调用 `adjust_bounds()`

互信息分析不仅是“看一眼”，还会直接驱动参数边界收缩。也就是说，分析结果会反馈到采样空间里。

---

### 5.11 动态边界收缩：`adjust_bounds()`（约 `257-319` 行）

这个函数会根据当前互信息分数，对高影响维度的可采样范围进行收缩。它的核心思想是：

> 既然某些维度对 `TC` 更敏感，那就优先围绕这些维度的高质量区间继续收缩搜索。

具体流程如下：

1. 找到互信息最大值 `max_score`，并归一化所有维度分数；
2. 对每个高影响维度判断它属于 `width / length / finger` 哪种参数；
3. 根据维度类型设置不同的基础调整权重；
4. 计算当前累积收缩比例，如果已经收缩太多就跳过；
5. 将 `adjusted_bounds[dim][0]` 往上抬一点，也就是收紧下界；
6. finger 是离散变量，最后会转成整数边界。

这说明初始采样不是一次性静态采样，而是一个“**边采边缩**”的自适应过程。

---

### 5.12 最终特征总结：`calculate_final_top_features()`（约 `322-350` 行）

当互信息分析完成 10 轮之后，函数会对所有互信息分数求平均，再重新划分：

- 前 10 个最高分维度 = 高影响维度；
- 后 10 个最低分维度 = 低影响维度；
- 中间剩余 = 中影响维度。

这一步的意义是：

- 不依赖某一轮局部波动；
- 用多轮加权后的平均结果得到更稳定的变量重要性排序；
- 作为后续局部搜索、递归探索和噪声扩充的最终依据。

---

### 5.13 Latin Hypercube 采样：`generate_lhc_samples()`（约 `354-409` 行）

这是初始样本的主生成方法。

它的工作方式是：

1. 先在 `[0,1]` 的超立方空间里生成 `num_samples` 个点；
2. 对每个样本逐维映射回真实参数范围；
3. 连续变量直接映射；
4. `finger` 作为离散变量，映射成整数；
5. 在每个维度上调用 `get_sampling_probability()` 检查该值是否落在低质量区域；
6. 如果概率过低，就通过带偏置的方式重新采样，向更优区域靠拢。

这一步的关键点是：

- 它不是纯随机；
- 它考虑了低质量区域惩罚；
- 它对连续和离散变量分别处理；
- 它尽量保证初始样本分布均匀且有偏好。

---

### 5.14 单点生成：`generate_one_sample()`（约 `411-435` 行）

这个函数负责一次找一个可用样本。逻辑是：

- 第一次调用时，先批量生成比需要量多 20% 的 LHC 样本；
- 然后按顺序从缓存池中取样；
- 如果缓存池用完了，再补充生成 10 个样本。

---

### 5.15 先验样本注入：`inject_prior_high_quality_samples()`（约 `438-449` 行）

这是一个很重要但容易被忽略的步骤。

它会直接取 `wlf_raw` 作为一个先验样本，先做一次真实仿真。如果仿真有效，就调用 `mark_high_quality_regions()` 把这组参数所在区域记成“高质量区域”。

这一步的意义很明显：

- 让采样器在一开始就知道大概什么区域“值得靠近”；
- 相当于给采样过程注入一个人工经验先验；
- 帮助后续 LHC 和局部搜索更快收敛。

如果这个先验样本本身仿真失败，它就会被跳过，不会污染采样器。

---

### 5.16 样本质量判定：`is_high_quality()`（约 `868-883` 行）

这个函数定义了什么样的样本算高质量。

它先做基础防御：

- 不能有 NaN / Inf；
- `TC` 和 `Power` 必须为正。

然后分两种模式：

#### 严格模式 `strict=True`

要求：

- `TC <= 100`
- `PM >= 30`
- `PSRR >= 35`
- `Power <= 2000`

#### 宽松模式 `strict=False`

要求：

- `TC <= 150`
- `PM >= 25`
- `PSRR >= 30`
- `Power <= 3000`

这个设计很合理：

- 前期采样可以宽松一些，先积累数据；
- 后期筛选则更严格，确保输出质量。

---

### 5.17 FOM 与最优样本记录：`append_best_y_and_fom()`（约 `886-893` 行）

这个函数会在 `fom > best_fom` 时更新：

- `best_fom`
- `best_y`
- `best_fom_list`
- `all_best_y_save`
- `all_best_fom_save`

也就是说，它是一个全局最优记录器。

在后续递归探索和噪声扩充里，这个记录器会不断积累更优结果，形成历史轨迹。

---

### 5.18 提前结束条件：`check_finish()`（约 `896-902` 行）

这个函数判断：如果宽松高质量样本已经达到 200 个，就认为初始采样任务完成，设置 `initial_finish = True`。

这是一种防止无限采样的停止条件。

---

### 5.19 综合评分排序：`get_priority_score()`（约 `905-912` 行）

这个函数用于给样本打一个“优先级分数”，不是只看 FOM，还会综合：

- 更低的 TC
- 更高的 PM
- 更高的 PSRR
- 更低的 Power

它的公式大致是：

- `0.7 * fom`
- `+ 0.9 * tc_score`
- `+ 0.2 * (pm_score + psrr_score + power_score)`

这个分数会用于后续选 top 样本，而不是单纯按 FOM 排序。

---

### 5.20 选 Top 样本：`get_top_fom_indices_and_dbx()`（约 `914-927` 行）

这个函数根据 `fom_list` 和可选的 `y_list`，返回前 `top_n` 个样本。

- 如果没有 `y_list`，就直接按 FOM 排序；
- 如果有 `y_list`，就按 `get_priority_score()` 排序。

也就是说，它支持两种排序模式：

- 简单模式：只看 FOM；
- 强化模式：看 FOM + 其他性能偏好。

这个函数在局部搜索、递归探索和噪声扩充里都会被调用，是一个非常常用的样本筛选入口。

---

### 5.21 汇总打印：`print_all_high_quality_samples()`（约 `930-950` 行）

这个函数会遍历整个 `dbx / dby / dbfom`，把满足严格高质量条件的样本全部打印出来，并展示：

- `TC / PM / PSRR / Power`
- `FOM`
- `VDD`
- 当前高影响维度对应的晶体管参数

它的作用是给最终调试和结果分析提供完整清单，也方便后续人工检查最优参数分布。

---

### 5.22 主采样流程：`generate_initial_samples()`（约 `452-551` 行）

这就是整个文件的核心主流程，也是 `Coordinator_bandgap.py` 里真正调用的入口。

它的执行顺序非常清晰：

#### 第一步：打印采样开始信息

会说明总样本数 `num_samples(设定300)`，以及总共有多少轮互信息分析。

#### 第二步：先注入先验样本

调用 `inject_prior_high_quality_samples()`。

#### 第三步：进入主循环

循环条件是：

- `simulation_times < num_samples(设定300)`
- 且 `current_mi_index < len(mi_weights)`

也就是说，采样不只是看总数，还受互信息分析轮数约束。

#### 第四步：生成一个候选样本

调用 `generate_one_sample()`。

#### 第五步：轮流取 PVT 并做仿真

调用 `sample_pvt()` 和 `simulate_function(pvt, x)`。

#### 第六步：无效结果直接重采样

调用 `is_valid_simulation(y)` 检查是否为有效样本，如果失败就 `continue`。

#### 第七步：记录仿真结果

打印：

- `TC`
- `PM`
- `PSRR`
- `Power`

#### 第八步：更新低质量区域

调用 `mark_low_quality_regions(x, y)`。

#### 第九步：更新全局最优 TC

如果当前样本 `tc < self.best_tc(初始设定为正无穷)`，就更新最优 TC 和最优样本。

#### 第十步：分类样本

根据 TC 阈值，把样本放入：

- `near_target_x`
- `elite_x`
- `high_quality_x`

如果样本满足宽松高质量标准，就会被 `high_quality_x` 收录，为后续递归探索做准备。

#### 第十一步：保存分析数据

把当前样本加入：

- `mi_x`
- `mi_tc`
- `dbx`
- `dby`
- `dbfom`

其中 `mi_tc.append(-tc)` 是为了互信息分析服务。

#### 第十二步：触发互信息分析

每当 `mi_counter >= mi_analysis_trigger(设定为30次互信息)`，就调用：

- `calculate_mutual_info()`

进行一次互信息分析，计算每一个参数维度和目标 -TC 之间的信息相关性

---

### 第十三步：初始采样后的三段式优化

当主循环结束后，`generate_initial_samples()` 并不会立刻返回，而是继续执行三个后处理步骤。

#### 1）`calculate_final_top_features()`

整理最终的高/中/低影响维度。

#### 2）`local_search_around_best()`

围绕高分样本做高影响维度局部搜索。从 FOM 排名前 10 的样本里挑基础点，然后对高影响维度进行非常小的扰动。
它的关键特点是：
- 只扰动高影响维度中的约 10%；
- finger 只改变一步；
- length / width 只做非常小的比例扰动；
- 每次扰动后都重新跑真实仿真；
- 如果样本质量足够高，就把新样本加入数据库。
这一步相当于在“最有希望的局部区域”做细致挖掘。

#### 3）`recursive_dimension_exploration()` 

在中影响维度上继续扩展样本。它的逻辑比较复杂，可以拆成以下几步：
#### 第一步：递归深度控制
- 如果 `depth > max_depth`，直接返回；
- 默认 `max_depth=1`，也就是两层探索。
#### 第二步：筛选有效中影响维度
- 排除 VDD；
- 如果没有可用维度，就直接返回。
#### 第三步：每轮随机选 20% 中影响维度
- 至少选 1 个；
- 上限还会参考高影响维度的比例，避免过度扰动。
#### 第四步：区分连续/离散变量
- length / width / 公共连续参数：做比例扰动；
- finger：做整数步长扰动。
#### 第五步：去重检查
如果新样本和已有样本非常接近，就跳过，避免浪费仿真。
#### 第六步：真实仿真验证
调用 `simulate_function(pvt, new_x)`。
#### 第七步：保存高质量样本并递归下一层
如果当前样本满足严格高质量条件，就加入数据库，并在满足 `depth < max_depth` 时继续下一层递归。
这个函数的意义是：它并不只是在局部做一点点扰动，而是尝试沿着“中等重要变量”把搜索往更深层推进。

#### 4）`noise_augmentation()`

在低影响维度上继续扩展样本
它的逻辑是：
- 只挑选低影响维度中的约 20%；
- 对连续变量加高斯噪声；
- 对离散变量做随机整数扰动；
- 每个基础样本生成 5 个变体。
也就是说，前面的局部搜索是“往正确方向精细找”，这里则是“在不太重要的维度上做适度扩张”。

### 第十四步：打印所有搜集到的高质量样本

调用`print_all_high_quality_samples()`函数输出所有高质量样本详细信息

------------------------------------------------------------------------------------------------------------

## 6. 初始样本违例分析：`Initial_sample_violation_bandgap.py`

这个文件负责把初始样本按 PVT 条件做“难度评估”。

### 处理流程

#### 第一步：生成 PVT 组合

`generate_PVT_conbination()` 会生成 P 5个，V 3个，T 1个，共15个组合，格式类似：`001``011``101``111`

#### 第二步：对每个 PVT 分配样本

`split_into_groups()` 会从初始样本库里为每个 PVT 组合随机抽一批样本。

#### 第三步：计算违例值

`calculate_violation()` 会对每个样本调用真实仿真函数，然后把仿真结果 `results = [TC, PM, PSRR, Power]` 和规格阈值做比较，计算“约束违例”。它采用的是**按指标逐项累加**的方式：

- 对于“越大越好”的指标 `PM`、`PSRR`：
  
  `violation = (bound - actual) / bound`，如果实际值已经超过阈值，则该项违例为 0。

- 对于“越小越好”的指标 `TC`、`Power`：
  
  `violation = (actual - bound) / bound`，如果实际值已经低于阈值，则该项违例为 0。

代码里实际实现时等价于：

- `PM` / `PSRR`：`indicator_violation = -((min(actual, bound) - bound) / bound)`
- `TC` / `Power`：`indicator_violation = (max(actual, bound) - bound) / bound`

然后把四个指标的违例值加起来，得到某个样本的总违例；再对一个 PVT 下抽到的所有样本求平均，得到这个 PVT 的平均违例值 `average_violation`。

所以这里的“违例值”本质上表示：**这个 PVT 下的样本离规格要求还有多远**。值越大，说明这个 PVT 越难满足约束；值越小，说明越容易满足。

#### 第四步：KMeans 聚类

`Grouped_by_KMeans_Based_On_Violations()` 会先把 15 个 PVT 的平均违例值从小到大排序，然后把这些一维违例值输入 `KMeans(n_clusters=5)` 做聚类。也就是说，它聚类的对象不是原始参数，而是“每个 PVT 的平均违例程度”。

聚类后得到 5 个 cluster：

- 违例值最小的一类：更接近“易” PVT，通常说明这些角点更容易满足约束
- 中间的几类：中等难度 PVT
- 违例值最大的那一类：更接近“难” PVT，通常说明这些角点更容易触发约束失败

因此，这里的“易”和“难”并不是人为硬分的，而是根据平均违例值自动聚出来的：

- **平均违例值低** → 更容易
- **平均违例值高** → 更困难

这一步的作用是把后续 `Coordinator` 的训练顺序从“无序 PVT”变成“由易到难”的分层训练。这样做通常更稳定，也更利于后面的样本迁移和 cluster 合并。

---

## 7. 总调度器：`Coordinator_bandgap.py`

这一部分是项目的“总指挥中心”。前面的初始采样、PVT 违例分析、A2C 训练都不是孤立运行的，而是由 `Coordinator` 串成一条完整流水线。对应的主入口在 `Coordinator_bandgap.py:871-932`，运行顺序大致是：

1. 先读取日志与随机种子；
2. 再尝试加载初始样本缓存；
3. 若缓存不存在，就调用 `InitialSampling_DataSet.generate_initial_samples()` 重新生成；
4. 再加载或生成 PVT 聚类结果；
5. 最后创建 `Coordinator` 并执行 `run()`。

因此，这个文件的核心职责不是“单点求解”，而是**调度整个 bandgap 训练系统按阶段推进**。

### 7.1 `Coordinator` 初始化阶段做了什么（约 `141-428` 行）

`Coordinator.__init__()` 不是简单存参数，它实际上把整个训练体系的结构都搭起来了：

- `initial_samples`：来自初始采样器的样本库，后续会作为种子数据；
- `grouped_pvt_dict`：PVT 聚类后的结果；
- `center_result`：每个 cluster 的平均违例值，用于排序“易/难”；
- `bounds`：参数边界，传给后面的 `RobustA2CAgent`；
- `n_clusters=5`：PVT 被分成 5 类；
- `seed`：保证采样和训练可复现；
- `initial_sampling_simulation_count`：把前面的仿真次数带入统一统计；
- `pipeline_start_time`：用于贯穿整条流水线统计总耗时。

#### 7.1.1 cluster 顺序怎么确定

```python
self.cluster_order = sorted(
    [(i, center_result[f"cluster_{i}"]) for i in range(self.n_clusters)],
    key=lambda x: x[1]
)
```

这句的意思是：

- 把 5 个 cluster 按“平均违例值”从小到大排序；
- 违例越小，说明这个 cluster 对电路越“友好”；
- 违例越大，说明这个 cluster 越“困难”。

所以后续训练会按**从易到难**的顺序进行，而不是随机选一个 cluster 开始。

#### 7.1.2 每个 cluster 的 PVT 列表怎么得到

```python
self.pvt_groupes = [
    [item[0] for item in grouped_pvt_dict[f"cluster_{i}"]]
    for i in range(self.n_clusters)
]
```

这里的 `pvt_groupes` 是每个 cluster 对应的 PVT 编码列表，例如：

- `cluster_0` 里可能是最容易的一批 PVT；
- `cluster_4` 里可能是最难的一批 PVT。

#### 7.1.3 Agent 是怎么初始化的

```python
self.original_agents = [RobustA2CAgent(self.pvt_groupes[i], self.bounds, 1) for i in range(self.n_clusters)]
```

也就是说一开始就创建了 5 个原始 Agent，每个 Agent 只负责自己那一组 PVT。它们不是共享一个模型，而是先分开训练，再在后面做合并。

#### 7.1.4 一些全局统计与约束

初始化里还设置了很多全局变量：

- `self.simulation_count`：累计仿真次数；
- `self.success_simulation_count`：有效仿真次数；
- `self.best_median_power`：最终 CSV 记录时用于筛选更优样本；
- `self.all_pvt_list`：完整 15 个 PVT，用于后续发现优质样本时做全 PVT 复核；
- `self.K1 / self.K2 / self.K3`：三阶段鲁棒性系数，分别对应探索、平衡、收敛；
- `self.Constraint_Weight_C` / `self.Constraint_Smooth_S`：平滑约束惩罚参数；
- `self.initial_learning_rate` / `self.initial_exploration_noise`：训练稳定性参数。

这些参数说明 `Coordinator` 并不只是“调用几个函数”，而是在管理一个完整的训练策略。

#### 7.1.5 为什么一初始化就调用 `inject_initial_samples()`

`Coordinator.__init__()` 的最后会直接调用：

```python
self.inject_initial_samples()
```

这一步表示：

- 先把初始样本库中一部分样本注入到最容易的 cluster；
- 这样最开始的 Agent 不会完全空白；
- 后续训练可以直接在已有样本基础上继续探索。

这也是整个系统“先易后难”的第一步。

---

### 7.2 初始样本如何注入：`inject_initial_samples()`

这个函数的作用是把初始采样阶段得到的 `dbx` 中一部分样本，塞进最容易的 cluster 对应 Agent。流程如下：

1. 如果 `initial_samples` 为空，直接返回；
2. 找到 `cluster_order[0]`，也就是最容易的 cluster；
3. 从初始样本中随机抽取最多 100 个；
4. 对每个样本去掉最前面的 `VDD`，只保留参数向量；
5. 调用 `self.original_agents[easy_idx].evaluate(x)` 计算该样本在该 cluster 下的 `robust`；
6. 将 `x` 和 `robust` 作为初始状态和 reward 存入 Agent。

这里需要注意的是：

- 注入时并不是直接把初始采样结果原样塞进去；
- 它会重新在当前 cluster 的 PVT 集合下做评估；
- 所以同一个样本在不同 cluster 下的 reward 可能不同。

这一步的意义是给最容易的 Agent 一批“带标签的启动数据”，避免 RL 从零冷启动。

---

### 7.3 训练前的几个关键辅助函数

在正式训练之前，`Coordinator` 还定义了几个非常重要的判断函数。

#### `_is_valid_simulation_result(y)`

这个函数用来判断一次仿真是否成功，主要检查：

- `y` 是否存在且长度足够；
- `TC/PM/PSRR/Power` 是否是有限数；
- 是否掉进了默认失败值，比如 `[1000, 10, 10, 5000]`；
- `TC` 和 `Power` 是否大于 0。

它的作用是防止把失败仿真当成有效数据统计。

#### `_count_success_from_pairs(pvt_y_pairs)`

统计一组 `(pvt, y)` 中有效仿真的数量，用于累加总成功次数。

#### `_meets_stage_sample(pvt_y_pairs, stage_level)`

这个函数很重要，它决定“当前样本是否值得进一步进入全 PVT 复核”。

它不是简单看一个指标，而是结合当前阶段设置门槛：

- 第一层门槛最宽松；
- 第二层更严格；
- 第三层最严格。

同时它还带有一个 `relaxed` 放宽策略：

- 如果大多数指标都不错，但某一项略差；
- 且 `best_tc` 足够优秀；
- 也可以先放行进入全 PVT 复核。

所以这里是一个“**阶段性筛选器**”。

#### `_meets_final_csv_sample(pvt_y_pairs)`

这个函数定义最终写 CSV 的硬门槛：

- 所有 PVT 下都必须满足：
  - `TC <= 30`
  - `PM >= 55`
  - `PSRR >= 60`
  - `Power <= 1000`

也就是说，只有真正满足全局严格约束的样本，才会进入最后输出文件。

---

### 7.4 全 PVT 复核与 CSV 记录

#### `_simulate_all_pvt(params, max_workers=10)`

当一个样本在当前子集 PVT 下表现足够好时，`Coordinator` 会把它提升到“全 PVT 复核”：

- 对 `self.all_pvt_list` 中的 15 个 PVT 全部仿真；
- 并行执行；
- 得到完整的 `pvt_y_pairs`。

这一步的含义是：

> 当前 cluster 里看起来不错，并不代表全局也不错，所以必须再跨所有 PVT 做最终确认。

#### `_save_good_candidate_to_csv(pvt_y_pairs, tag="")`

当样本通过全 PVT 复核后，还要进一步看它的 `Power` 中位数是否比历史最佳更小。只有更优才会写入 CSV。

写入的内容包括：

- `Candidate_Index`
- `PVT`
- `TC / PM / PSRR / Power`
- `Simulation_Count`
- `Running_Time_seconds`
- `best_median_power`

所以 CSV 不是简单记录所有好样本，而是记录**不断改进的候选样本序列**。

#### `_maybe_full_pvt_and_log(current_pvt_y_pairs, params, tag, stage_level)`

这个函数把前面几个步骤串起来：

1. 先判断当前阶段子集是否达标；
2. 如果达标，就触发全 PVT 复核；
3. 如果全 PVT 也达标，再写 CSV。

它是 `Coordinator` 里一个非常关键的“晋级门”函数。

---

### 7.5 样本迁移：`transfer_samples_with_estimation()`

这是整个 `Coordinator` 中最有特色的函数之一。它做的事情不是简单复制样本，而是**带偏差估计的样本迁移**。

#### 它的输入

- `source_agents`：源 Agent 列表；
- `target_agent`：目标 Agent；
- `top_k`：最多迁移多少个高质量样本；
- `min_reward_threshold`：低于这个 reward 的样本不进入迁移池。

#### 第一步：收集候选样本池

从源 Agent 的 `states/rewards` 中筛出 reward 足够高的样本，放入 `candidates_pool`。

#### 第二步：分层抽样锚点

对每个源 Agent，它会把候选样本按 reward 排序后，分成四层：

- Top 20%
- High-Mid 30%
- Low-Mid 30%
- Bottom 20%

然后从每层中抽少量“锚点样本”。

这样做的目的不是只看最好的样本，而是要用不同质量层次去估计源 Agent 与目标 Agent 之间的 reward 偏差。

#### 第三步：锚点真实评估

对这些锚点调用目标 Agent 的 `evaluate(anchor['state'])`，得到真实 robust reward。然后计算：


i.e. `diff = real_robust - anchor['old_reward']`

把这些差值统计成：

- `mean_bias`
- `std_bias`

这一步非常关键，因为它说明：

> 同一个样本，从源 Agent 看和从目标 Agent 看，reward 可能会不一样，所以迁移时要校正偏差。

#### 第四步：对所有候选样本做 reward 估计

它不是每个候选都重新仿真，而是直接做：

- `est_reward = old_reward + mean_bias - confidence_k * std_bias`

也就是用“偏差均值 - 标准差惩罚”来估计更保守的新 reward。

#### 第五步：挑选前 `top_k` 个注入目标 Agent

估分最高的样本会直接被塞进目标 Agent 的 `states/rewards`，而且这里是**免仿真注入**，所以效率很高。

这一整套机制的意义是：

- 少做重复仿真；
- 利用已有经验跨 cluster 迁移；
- 用偏差估计减小错误传播。

#### 数值小例子（帮助串起来）

下面用一组**假数据**走一遍「Agent_A → Agent_B」迁移。为方便计算，把 `top_k` 缩成 5（真实代码里常是 60）；`min_reward_threshold=0.0`，`confidence_k=1.0`；源只有 Agent_A 一个。

**Agent_A 经验池（参数用代号）：**

| 参数点 | 在 A 上的旧奖励 `old_reward` |
|--------|------------------------------|
| P1 | 12.0 |
| P2 | 10.0 |
| P3 | 8.0 |
| P4 | 6.0 |
| P5 | 4.0 |
| P6 | 2.0 |
| P7 | 1.0 |
| P8 | 0.5 |
| P9 | -3.0 |
| P10 | -8.0 |

**1）进候选池**

只收 `r > 0`，所以 P9、P10 丢掉。候选池按旧奖励从高到低：

```text
P1(12), P2(10), P3(8), P4(6), P5(4), P6(2), P7(1), P8(0.5)
```

共 `n=8`，刚好够四层分层。

**2）分层抽锚点**

| 层 | 区间 | 包含的点 | 本例抽到的锚点 |
|----|------|----------|----------------|
| Top 20% | 前约 20% | P1 | P1 |
| High-Mid | 20%–50% | P2,P3,P4 | P2, P4（随机，此处固定） |
| Low-Mid | 50%–80% | P5,P6 | P5, P6 |
| Bottom 20% | 80% 以后 | P7,P8 | P7, P8 |

锚点集合：`P1, P2, P4, P5, P6, P7, P8`（约 7 个要在 B 上真仿真）。  
注意：真实代码用 `random.sample`，每层抽到谁会变；这里为好算固定一组。

**3）锚点在 Agent_B 上真仿真，算偏差**

同一参数放到 B 的更难 PVT 上，分数通常会掉。假设结果：

| 锚点 | 旧分(A) | 新分(B) `real_robust` | `diff = 新 − 旧` |
|------|---------|------------------------|------------------|
| P1 | 12.0 | 7.0 | -5.0 |
| P2 | 10.0 | 6.0 | -4.0 |
| P4 | 6.0 | 1.5 | -4.5 |
| P5 | 4.0 | 0.0 | -4.0 |
| P6 | 2.0 | -1.0 | -3.0 |
| P7 | 1.0 | -2.5 | -3.5 |
| P8 | 0.5 | -3.5 | -4.0 |

```text
mean_bias ≈ mean([-5,-4,-4.5,-4,-3,-3.5,-4]) ≈ -4.0
std_bias  ≈ 0.58
```

含义：从 A 迁到 B，分数大概掉约 4 分，波动约 0.6。  
真仿真结果主要用来校准偏差；若某个锚点特别好，还可能触发 `_maybe_full_pvt_and_log`（本例略）。

**4）给池子里所有点估新分（多数不再仿真）**

```text
est = old_reward + mean_bias − k × std_bias
    = old_reward + (−4.0) − 1.0 × 0.58
    = old_reward − 4.58
```

| 点 | 旧分 | 估计分 `est` | 在 B 上真仿真了吗？ |
|----|------|--------------|---------------------|
| P1 | 12.0 | 7.42 | 是（锚点；注入时仍用 est） |
| P2 | 10.0 | 5.42 | 是 |
| P3 | 8.0 | 3.42 | **否** ← 典型「免仿真」 |
| P4 | 6.0 | 1.42 | 是 |
| P5 | 4.0 | -0.58 | 是 |
| P6 | 2.0 | -2.58 | 是 |
| P7 | 1.0 | -3.58 | 是 |
| P8 | 0.5 | -4.08 | 是 |

P3 从没在 B 上跑过，但靠「A→B 大约掉 4.58」估出了 3.42——这就是省仿真的地方。

补充：锚点虽有真分（如 P1 的 7.0），代码注入时仍统一用 `est`（如 7.42），方便全池同一尺度排序，并带保守惩罚。

**5）按估分排序，注入前 `top_k=5`**

```text
1. P1  7.42
2. P2  5.42
3. P3  3.42
4. P4  1.42
5. P5 -0.58
（P6/P7/P8 被挤掉）
```

写入 Agent_B：

```text
B.states  += [P1, P2, P3, P4, P5]
B.rewards += [7.42, 5.42, 3.42, 1.42, -0.58]   # 全是估计值，免仿真
```

之后 B 的 `train_step()` 可直接用这些 `(state, reward)` 作种子。

**和外面「坏样本注入」的分工**

本函数只迁偏正面样本（默认旧奖励 > 0）。第一/二/三层里另有逻辑从最差样本里拷参数、压低奖励当负例——那部分不走锚点估计。

---

### 7.6 两层和三层合并：`merge_two_clusters()` / `merge_three_clusters()`

#### `merge_two_clusters()`

这个函数把两个 cluster 合成一个新的 Agent：

1. 合并两个 PVT 列表并去重；
2. 创建新的 `RobustA2CAgent`；
3. 用 `transfer_samples_with_estimation()` 把高质量样本迁移过去；
4. 再从两个旧 Agent 中挑一些低质量样本注入进去。

为什么还要补充低质量样本？

因为新 Agent 不仅要知道“什么是好的”，也要知道“什么是坏的”，这样它的价值函数和策略边界会更稳。

#### `merge_three_clusters()`

逻辑和两簇合并类似，只不过一次合并三个 Agent，进入最终层。它也会：

- 迁移高质量样本；
- 注入低质量样本；
- 给最终层 Agent 提供更大范围的训练经验。

---

### 7.7 三层训练流程：`train_first_layer()` / `train_second_layer()` / `train_last_layer()`

#### 第一层 `train_first_layer()`

这一层对 `self.original_agents` 里的 5 个原始 `RobustA2CAgent` **串行**训练（不是同时训）。默认参数 `steps_per_agent=20`；`run()` 里通常传入更大的轮数（如 50）。

**外层循环（按易→难选 Agent）**

1. 用 `for i in range(self.n_clusters)` 遍历；
2. 从 `self.cluster_order[i][0]` 取出当前 cluster 编号 `current_cid`（`cluster_order` 已按 violation 从易到难排好）；
3. 取 `agent = self.original_agents[current_cid]`；
4. 设本 Agent 训练轮数 `num_iteration = steps_per_agent`。

**内层循环（单 Agent：训一步 → 采样 → 评估 → 入库）**

对每个 Agent 执行 `for j in range(num_iteration)`，每轮顺序为：

1. `agent.train_step()`：用当前已有的 `states` / `rewards` 更新策略；
2. `agent.generate_candidates_step(num_candidates=3)`：生成 3 个候选参数；
3. 对每个候选 `c`：
   - 转成 `np.array(c)`；
   - 调用 `agent.evaluate(c)`，得到 `avg, var, robust, _, pvt_y_pairs`（在该 Agent 的 **PVT 子集** 上仿真）；
   - `self.simulation_count += len(pvt_y_pairs)` 累计仿真次数；
   - 若 `robust <= self.min_pool_robust`（默认约 `-12.0`），打印后 `continue`，不入库；
   - 否则 `agent.states.append(c)`；
   - 再调用 `self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag=..., stage_level=1)`：若当前子集已阶段合规，可能触发 `_simulate_all_pvt()` 全 PVT 仿真，并通过 `_meets_final_csv_sample()` / `_save_good_candidate_to_csv()` 决定是否写 CSV；
   - `agent.rewards.append(robust)`（与 `states` 成对）；
4. 本轮结束后执行 `agent.candidates = []`，清空候选列表，避免早期低质量候选影响下一轮。

**Agent 训完后：向「下一个更难」的 Agent 播种（最后一个 cluster 不做）**

若 `i < self.n_clusters - 1`，且 `self.have_seed[next_cid]` 仍为 `False`：

1. 取 `next_cid = self.cluster_order[i+1][0]`，`new_agent = self.original_agents[next_cid]`；
2. 调用 `self.transfer_samples_with_estimation(source_agents=[agent], target_agent=new_agent, top_k=60, stage=1)`，把约 60 个高质量样本（分层锚点真仿真 + 其余估计奖励）迁到下一 Agent；
3. 再从当前 `agent.rewards` 中用 `np.argsort` 取最差一批，向 `new_agent` 额外注入约 50 个低质量样本：
   - 奖励在 `(-30, 0)` 的：同一参数拷贝过去，奖励乘 `1.2`（故意标得更差）；
   - 奖励 `<= -30` 的：奖励截断为 `floor_reward = -30.0`；
4. 置 `self.have_seed[next_cid] = True`，保证每个下一 Agent **只播种一次**。

**这一层在做什么（总结）**

- 先在简单 cluster 上通过 `train_step` / `generate_candidates_step` / `evaluate` 学到初步策略与经验池；
- 用 `transfer_samples_with_estimation` 把高质量样本迁给下一个更难 cluster 作种子，并手工注入负例；
- 用 `_maybe_full_pvt_and_log` 把「子集上够好」的点升级到全 PVT 验证与落盘。

#### 第二层 `train_second_layer()`

这一层先扩 PVT 域（合并），再只训练合并出来的 Agent。默认 `steps_per_agent=30`；`run()` 里通常传入更大轮数（如 50）。合并用的是 **cluster 编号 0–4**，不是第一层的 `cluster_order` 易难顺序。

**合并阶段（写入 `self.merged_agents`）**

1. 设 `stage = 2`；
2. 调用 `self.merge_two_clusters(self.original_agents[1], self.original_agents[2], stage)`：
   - 内部把两路 `pvt_list` 去重合并，新建 `RobustA2CAgent`；
   - 再调用 `transfer_samples_with_estimation(..., top_k=60, stage=2)` 迁高质量样本；
   - 并从两个源 Agent 各注入约 50 个低质量样本；
3. `self.merged_agents.append(merged_agent_firstone)`（下标 0）；
4. 同理 `merge_two_clusters(self.original_agents[3], self.original_agents[4], stage)`，append 为下标 1；
5. `self.merged_agents.append(self.original_agents[0])`：Agent0 **原对象直接挂上**，不新建、不 merge（下标 2）。

此时列表为：`[merge(1,2), merge(3,4), agent0]`。

**训练阶段（只训前两个合并 Agent）**

1. `for i in range(len(self.merged_agents)-1)`：只训下标 0、1；最后一个（Agent0）本层不训；
2. 基础轮数 `num_iteration = steps_per_agent`，再按 PVT 数量微调：
   - `len(pvt_list) > 15` → `+5`；
   - `len(pvt_list) < 10` → `-5`；
3. 每轮顺序：
   - `self.merged_agents[i].train_step()`；
   - `generate_candidates_step(num_candidates=3)`；
   - `random.sample(candidates, num_to_select)`（候选恰为 3 时等价于全选，仅打乱顺序）；
   - 对每个候选调用 `evaluate(c)`，累加 `self.simulation_count`；
   - 若 `robust <= self.min_pool_robust` 则过滤；
   - 否则先 `_maybe_full_pvt_and_log(..., stage_level=2)`，再 `states.append` / `rewards.append`；
4. 该 Agent 全部轮次结束后执行 `candidates = []`（注意：清空在外层 `j` 循环外，不是每轮清空）。

**这一层在做什么（总结）**

- 用 `merge_two_clusters` 扩大单个 Agent 负责的 PVT 范围，并继承好/坏样本；
- 在更大 PVT 集合上继续 `train_step` / `evaluate`，门槛升为 `stage_level=2`；
- Agent0 本层不训，留给第三层三合一。

#### 第三层 `train_last_layer()`

这一层把第二层的 3 个 Agent 合成唯一的 `self.last_agent`，在（接近）全 PVT 上做最终训练。默认 `steps_per_agent=20`；`run()` 里通常传入更大轮数（如 50）。

**合并阶段**

1. 设 `stage = 3`；
2. 调用 `self.merge_three_clusters(self.merged_agents[0], self.merged_agents[1], self.merged_agents[2], stage)`：
   - 三路 `pvt_list` 去重合并，新建最终 `RobustA2CAgent`；
   - `transfer_samples_with_estimation(..., top_k=100, stage=3)` 迁高质量样本（比两合一时的 60 更多）；
   - 再从三个源各注入约 50 个低质量样本（`floor_reward=-30`）；
3. 结果赋给 `self.last_agent`。

**训练阶段（只有一个 Agent）**

对 `for count in range(steps_per_agent)` 每轮：

1. `self.last_agent.train_step()`；
2. `self.last_agent.generate_candidates_step(num_candidates=3)`（注释说明：已改为评估全部候选，不再做二次随机抽样）；
3. 对每个候选 `c`：
   - `self.last_agent.evaluate(c)` → `avg, var, robust, _, pvt_y_pairs`；
   - `self.simulation_count += len(pvt_y_pairs)`；
   - 若 `robust <= self.min_pool_robust` 则过滤；
   - 否则先 `states.append` / `rewards.append`，再 `_maybe_full_pvt_and_log(..., tag="[Stage3|LastAgent]", stage_level=3)`；
4. 每轮结束 `self.last_agent.candidates = []`。

**收尾**

- 原计划用 `self.Validation_set` 调 `last_agent.verify(...)` 做验证，相关循环已注释；
- 当前只打印 `最后层验证跳过(Validation_set为空)`。

**这一层在做什么（总结）**

- 用 `merge_three_clusters` 统一前两层经验与 PVT；
- 在最终 Agent 上继续搜索，并以最严的 `stage_level=3` 决定是否全 PVT 落盘 CSV。

---

### 7.8 `run()` 做了什么

`run()` 是整个 `Coordinator` 的总入口：

1. 打印开始信息；
2. 设置每层训练轮数；
3. 依次调用：
   - `train_first_layer()`
   - `train_second_layer()`
   - `train_last_layer()`
4. 打印总运行时间。

所以 `run()` 的本质就是：

> 把“初始样本 → 分层训练 → 样本迁移 → 全局合并 → 最终筛选”的全过程串起来。

---

## 8. 核心强化学习模块：`A2C_Network_bandgap.py`

这一部分是项目里真正决定“怎么优化参数”的大脑。它把 bandgap 电路优化问题转成了一个带连续动作和离散动作的强化学习任务。

### 8.1 状态空间怎么表示

bandgap 的状态由两部分组成：

- 连续参数：`R`、`K`、每个晶体管的 `W/L`
- 离散参数：每个晶体管的 `finger`

因此网络输入不是简单的纯数值向量，而是：

- 连续特征 + 离散特征 embedding

这里的离散 finger 通过 `nn.Embedding` 映射成向量，再和连续部分拼接。

### 8.2 `prepare_state()` 在做什么

`prepare_state(params, embedding_layer)` 的作用是把一组物理参数转换成 Actor/Critic 可以直接吃的 state：

- 取出 `R`、`K`；
- 取出所有 `W`、`L`；
- 把所有 `finger` 转成整数并查 embedding；
- 把连续特征和 embedding 向量拼起来。

这一步是状态建模的核心，因为它决定了网络看到的是什么。

---

### 8.3 `FOMCalculator` 和 reward 的关系

#### `FOMCalculator`

它把 `[TC, PM, PSRR, Power]` 压缩成一个 0 到 4 之间的综合评分：

- `TC` 和 `Power` 超标时会指数衰减；
- `PM` 和 `PSRR` 在目标范围内越高越好；
- 最后四项相加并截断到 `[0, 4]`。

#### `calculate_reward()`

reward 比 FOM 更“训练导向”，它在 FOM 的基础上又加了：

- 硬阈值惩罚；
- TC 的额外驱动项；
- 功耗相关项；
- 约束罚项；

所以 reward 的作用不是单纯评价样本，而是让 Actor 更容易朝着“更鲁棒、更低功耗、更低 TC”的方向更新。

---

### 8.4 仿真封装：`_simulate_single_pvt()` 和 `evaluate()`

#### `_simulate_single_pvt(pvt, params)`

这个函数做的是单个 PVT 下的真实仿真：

1. 根据 `pvt[1]` 取出 VDD；
2. 把 `params` 拼回完整参数向量；
3. 调用 `pvtf_bandgap_circuit()`；
4. 得到 `[TC, PM, PSRR, Power]`；
5. 计算 FOM；
6. 再计算 reward。

#### `evaluate(params)`

这个函数不是只跑一个角，而是跑一组代表性 PVT：

- 先从 `pvt_list` 里挑代表性角点；
- 用 `ProcessPoolExecutor` 并行仿真；
- 得到所有角点的 reward；
- 再计算：
  - 均值 `avg`
  - 方差 `var`
  - 最差尾部均值 `worst_tail_mean`
  - 鲁棒值 `robust`

它的鲁棒值大致是：


a robust score = 0.60 × 平均 reward + 0.40 × 最差尾部均值 - 方差惩罚

这说明这个 Agent 并不是只追求平均表现，而是很重视最差 PVT 的表现。

---

### 8.5 Actor / Critic 的结构

#### Actor

Actor 网络输出两类动作：

- `cont_delta`：连续参数的变化量；
- `disc_finger`：每个晶体管的 finger 取值。

Actor 先经过共享层，再分成连续头和离散头。

#### Critic

Critic 是一个标准的状态价值网络，输入 state，输出一个标量 value，表示当前参数状态的好坏程度。

---

### 8.6 `apply_action()` 做了什么

这个函数把 Actor 的输出真正应用到参数上：

1. 连续部分先在归一化空间里加上 `cont_delta`；
2. 再反归一化回物理空间；
3. finger 部分直接替换为离散动作结果；
4. 最后做一次边界裁剪，防止越界。

所以 Actor 并不是直接输出“最终参数”，而是输出“如何修改当前参数”。

---

### 8.7 `select_action()` 的含义

`select_action()` 会同时采样连续动作和离散动作：

- 连续动作用 `Normal(mu, std)`；
- 离散动作用 `Categorical(logits)`；
- 再把两部分的 log_prob 加起来；
- 同时计算 entropy 作为探索奖励。

这说明它是一个典型的“混合动作空间”策略。

---

### 8.8 `train_step()`：A2C 怎么更新

这是训练核心，流程分成两部分。

#### Critic 更新

- 把当前 batch state 输入 Critic；
- 用当前 reward 监督拟合；
- 让 Critic 学会预测状态价值。

#### Actor 更新

- 用 Actor 采样一批动作；
- 把动作作用到参数上，得到 next state；
- 再让 Critic 计算当前 state 和 next state 的差；
- 把这个差当成 advantage；
- 用 `-(log_prob * advantage + entropy_bonus)` 更新 Actor。

也就是说，Actor 会更倾向于产生能让 Critic 判断“更好”的参数变化。

另外还做了：

- 梯度裁剪；
- 温度退火 `self.temp *= 0.995`；
- 熵系数衰减；
- 批量训练时的样本裁剪。

这些都是为了稳定训练。

---

### 8.9 `generate_candidates_step()` 为什么比随机采样更强

这个方法会：

1. 从 reward 最高的样本池里选起点；
2. 每个起点重复采样多次动作；
3. 生成多个候选参数；
4. 用 Critic 给所有候选打分；
5. 每个起点只保留最优候选。

所以它实际上是：

- “策略采样” + “价值筛选” 的组合；
- 比单次随机扰动更有方向；
- 也比只用 Actor 单点输出更稳。

这正是 `Coordinator` 后续不断生成新样本、再评估、再训练的基础。

---

## 9. 项目主流程串联起来是什么样

如果按执行顺序看，整个项目大概是这样的：

### 第一步：生成初始边界

通过 `generate_bandgap.py` 获取所有参数范围。

### 第二步：初始采样

通过 `new_method_sampling_bandgap.py`：

- 生成初始样本
- 找到高质量样本
- 扩充数据池

### 第三步：PVT 违例分析

通过 `Initial_sample_violation_bandgap.py`：

- 统计每个 PVT 的平均违例
- 聚类成 5 个 cluster

### 第四步：建立 Coordinator

通过 `Coordinator_bandgap.py`：

- 创建 5 个初始 Agent
- 把初始样本注入最容易的 cluster
- 按 cluster 难度顺序训练

### 第五步：A2C 训练与样本迁移

通过 `A2C_Network_bandgap.py`：

- 每个 Agent 不断训练
- 持续生成候选点
- 对候选点做仿真
- 把高质量样本迁移到后续 cluster

### 第六步：合并 cluster

- 先两两合并
- 再三合一
- 最终形成更强的整体优化能力

### 第七步：输出结果

当样本满足全 PVT 严格约束时，写入 CSV，并记录最优 candidate。

---

## 10. 你读代码时最该抓住的几个重点

如果你要真正从头到尾理解这个项目，建议重点盯住下面 4 个问题：

### 1）参数是怎么表示的

- `pvtf_bandgap_final.py` 负责真实仿真输入
- `A2C_Network_bandgap.py` 负责把参数编码为状态
- `generate_bandgap.py` 定义边界

### 2）reward 是怎么来的

- FOM 先做一个综合评分
- reward 再加入约束惩罚和驱动项
- `evaluate()` 会用多个 PVT 的 reward 算 robust 值

### 3）为什么要分 cluster

- 不同 PVT 难度差异很大
- 先学容易的，再学困难的，收敛更稳
- cluster 合并可以逐步扩大鲁棒性

### 4）为什么不是单纯随机采样

因为这个项目的核心目标不是“多跑几次仿真”，而是：

- 通过初始采样提高信息密度
- 通过互信息找关键变量
- 通过 A2C 学会更优搜索方向
- 通过迁移和合并减少重复探索

---

## 11. 代码之间的依赖关系

可以简单理解为：

- `generate_bandgap.py` 先定义边界
- `pvtf_bandgap_final.py` 负责真实仿真
- `new_method_sampling_bandgap.py` 先构造样本池
- `Initial_sample_violation_bandgap.py` 评估 PVT 难度并聚类
- `A2C_Network_bandgap.py` 负责学习与生成新样本
- `Coordinator_bandgap.py` 把以上全部串起来

---


## 13. 总结

这个 bandgap 项目不是一个简单的脚本，而是一个完整的“**电路仿真驱动的鲁棒强化学习优化系统**”。

它的核心特点是：

- 用真实仿真作为反馈，而不是纯数学代理
- 用初始采样 + 互信息分析提高数据质量
- 用 PVT 聚类做课程式训练
- 用 A2C 学习连续参数与离散 finger 的联合优化
- 用样本迁移和 cluster 合并增强鲁棒性

如果你接下来要继续深入，建议优先顺序是：

1. 先看 `generate_bandgap.py`，理解参数边界
2. 再看 `pvtf_bandgap_final.py`，理解真实仿真
3. 然后看 `A2C_Network_bandgap.py`，理解 reward 和强化学习
4. 再看 `new_method_sampling_bandgap.py` 和 `Initial_sample_violation_bandgap.py`
5. 最后看 `Coordinator_bandgap.py` 把全流程串起来

这样你会比较容易把整个项目从“参数空间”一路理解到“最终结果输出”。
