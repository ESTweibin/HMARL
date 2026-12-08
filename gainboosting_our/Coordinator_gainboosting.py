# Coordinator.py
#倒二叉树结构（5-->3-->1）
import random
import numpy as np
import torch
import pickle  # 导入pickle模块
import os
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit
from A2C_Network_gainboosting import FOMCalculator,RobustA2CAgent
from generate_gainboosting import generate_initial_bounds_gainboosting
from new_method_sampling_gainboosting import InitialSampling_DataSet
from Initial_sample_violation_gainboosting import Initial_Sampling_With_Constraint_Violation
import A2C_Network_gainboosting
import csv

#=======================================全局=============================================
simulation_function = pvtf_gainboosting_circuit
VDD_MAP = {0: 3.20, 1: 3.30, 2: 3.40}

# 获取当前脚本所在目录作为基准路径
current_dir = os.path.dirname(os.path.abspath(__file__))

SAVE_DIRECTORY = os.path.join(current_dir, "initial_sampling", "save_data")
RESULT_DIRECTORY = os.path.join(current_dir, "my_model_result")
#打印日志
LOG_FILE_PATH = os.path.join(current_dir, "log.txt")

if not os.path.exists(SAVE_DIRECTORY):
    os.makedirs(SAVE_DIRECTORY)
if not os.path.exists(RESULT_DIRECTORY):
    os.makedirs(RESULT_DIRECTORY)
log_dir = os.path.dirname(LOG_FILE_PATH)
if log_dir and not os.path.exists(log_dir):
    try:
        os.makedirs(log_dir)
    except OSError:
        pass # ignore if creation fails, execution will likely fail later on file open

class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding='utf-8', buffering=1) # buffering=1 for line buffering

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()




def save_samples(seed, dbx, initial_sampling_simulation_count=0):
    """保留初始化采样结果（含 new_method_sampling 仿真次数，供 CSV 累计起点）。"""
    filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_dbx_seed_{seed}.pkl")
    with open(filename, 'wb') as f:
        pickle.dump(
            {
                "dbx": dbx,
                "initial_sampling_simulation_count": int(initial_sampling_simulation_count),
            },
            f,
        )

def load_samples(seed):
    """加载初始化采样结果；若文件不存在则返回 (None, 0)。"""
    filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_dbx_seed_{seed}.pkl")
    if not os.path.exists(filename):
        return None, 0

    with open(filename, 'rb') as f:
        payload = pickle.load(f)

    if isinstance(payload, dict):
        return payload.get("dbx"), int(payload.get("initial_sampling_simulation_count", 0))
    return payload, 0


def save_results(seed, grouped_result, center_result):   
    """
    保存分组结果和中心结果到指定目录
    :param seed: 随机种子（用于生成文件名）
    :param grouped_result: 分组结果数据
    :param center_result: 中心结果数据
    """
    # 确保保存目录存在
    if not os.path.exists(SAVE_DIRECTORY):
        os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    
    # 生成两个结果文件的路径
    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_center_result_seed_{seed}.pkl")
    
    # 保存分组结果
    with open(grouped_filename, 'wb') as f:
        pickle.dump(grouped_result, f)
    
    # 保存中心结果
    with open(center_filename, 'wb') as f:
        pickle.dump(center_result, f)


def load_results(seed):
    """
    从指定目录加载分组结果和中心结果（若文件存在）
    :param seed: 随机种子（用于匹配文件名）
    :return: 若文件存在则返回 (grouped_result, center_result)，否则返回 (None, None)
    """
    # 生成两个结果文件的路径
    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Gainboosting_center_result_seed_{seed}.pkl")
    
    # 检查文件是否存在
    if os.path.exists(grouped_filename) and os.path.exists(center_filename):
        # 加载分组结果
        with open(grouped_filename, 'rb') as f:
            grouped_result = pickle.load(f)
        
        # 加载中心结果
        with open(center_filename, 'rb') as f:
            center_result = pickle.load(f)
        
        return grouped_result, center_result
    else:
        return None, None



#===================================Coodinator===============================================
#
# CSV Simulation_Count 口径：
#   = new_method_sampling 阶段的 simulation_times（传入 initial_sampling_simulation_count）
#   + run() 内训练阶段仿真（evaluate / 锚点迁移 / 全 PVT 校验等）
# 不含：inject_initial_samples 的 evaluate、Initial_sample_violation 聚类仿真
#
# Running_Time_seconds / Elapsed_seconds 口径：
#   从 __main__ 每个 seed 流程起点（pipeline_start_time）起算，覆盖初始采样、PVT 聚类、
#   inject 与 run() 训练；若加载 pkl 跳过前置阶段，则仅统计本次运行实际经历的阶段。
class Coordinator:
    def __init__(
        self,
        initial_samples,
        grouped_pvt_dict,
        center_result,
        bounds,
        n_clusters=5,
        seed=0,
        initial_sampling_simulation_count=0,
        pipeline_start_time=None,
    ):
        self.n_clusters = n_clusters
        self.bounds = np.array(bounds)
        self.initial_samples = initial_samples

        self.seed = seed

        #-----------------cluster排序：从易到难--------------------
        self.cluster_order = sorted(
            [(i,center_result[f"cluster_{i}"]) for i in range(self.n_clusters)],
            key=lambda x: x[1]      #按照violation排序
        )
        print(f"优化顺序：",[f"cluster_{i}" for i, _ in self.cluster_order])

        #--------------------提取每个cluster的PVT列表---------------------
        self.pvt_groupes = [
            [item[0] for item in grouped_pvt_dict[f"cluster_{i}"]] for i in range(self.n_clusters)
        ]
        print(f"pvt_groupes:{self.pvt_groupes}")

        #---------------------创建Agent和数据集--------------------------
        # 注意：Agent 不需要 VDD 参数，所以传入 bounds 时跳过 index 0
        agent_bounds = self.bounds[1:]
        self.original_agents = [RobustA2CAgent(self.pvt_groupes[i], agent_bounds, 1) for i in range(self.n_clusters)]
        self.original_datasets=[[] for _ in range(self.n_clusters)]

        self.merged_agents = []
        self.merged_pvt_list = []
        self.merged_datasets = []

        self.last_agent = None
        self.last_pvt_list = []
        self.last_datasets = []

        #阶段控制
        self.have_seed = [False] * self.n_clusters
        self.current_phase = 0  #0~4,正在给第一个Agent注入样本

        self.guided_done = False
        self.cycle = 0

        self.Validation_set = []

        self.initial_sampling_simulation_count = int(initial_sampling_simulation_count)
        self.simulation_count = self.initial_sampling_simulation_count
        print(
            f"CSV 仿真计数起点（初始采样）: {self.initial_sampling_simulation_count}"
        )
        self.success_simulation_count = 0

        self.best_median_power = float('inf')
        self.candidate_counter = -1
        self.csv_path = os.path.join(RESULT_DIRECTORY, f"Gainboosting_mymodel_seed_{seed}.csv")
        self.progress_csv_path = os.path.join(RESULT_DIRECTORY, f"GAINBOOSTING_progress_seed_{seed}.csv")

        self.overall_start_time = (
            float(pipeline_start_time) if pipeline_start_time is not None else time.time()
        )
        self.best_paper_score = -np.inf


        # ----------------- 全PVT列表（用于发现优质样本后触发全PVT仿真） --------------------
        # 与 Initial_sample_violation.generate_PVT_conbination() 保持一致：5*3*3 = 45
        self.all_pvt_list = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(3)]
        # -----------------动态鲁棒性系数 K (探索与利用的平衡) --------------------

        self.K1 = 1.5      # 第一层: 探索优先，鲁棒性惩罚较轻
        self.K2 = 2.5      # 第二层: 平衡阶段，鲁棒性惩罚中等
        self.K3 = 3.0      # 最终层: 严格收敛，追求鲁棒性

        # -----------------约束惩罚权重 C (用于平滑惩罚项) --------------------
        self.Constraint_Weight_C = 0.5 
        self.Constraint_Smooth_S = 5.0 # 平滑因子，控制 tanh 的陡峭程度
        
        # -----------------RL 稳定性参数 --------------------
        self.initial_learning_rate = 1e-4 # 降低学习率，提高训练稳定性
        self.initial_exploration_noise = 1.0 # 初始探索噪声，将在训练中衰减

        # 论文指标参数（仅用于记录，不参与训练优化）
        self.paper_weights = {
            "gain": 0.30,
            "gbw": 0.25,
            "pm": 0.20,
            "power": 0.25,
        }
        self.paper_targets = {
            "gain": 80.0,
            "gbw": 5.0,
            "pm": 60.0,
            "power": 2500.0,
        }
        self.paper_scales = {
            "gain_span": 120.0,
            "gbw_span": 5.0,
            "pm_span": 60.0,
            "power": 1600.0,
        }

        self._init_progress_csv()
        self.inject_initial_samples()

    def _init_progress_csv(self):
        """初始化训练过程记录CSV（用于论文画图）。"""
        with open(self.progress_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Seed', 'Simulation_Count', 'Elapsed_seconds',
                'Stage', 'Event', 'Tag',
                'Avg_Reward', 'Var_Reward', 'Robust',
                'PaperScore', 'BestPaperScore'
            ])

    def _compute_paper_score_single(self, y):
        """将单个 y=[Gain,GBW,PM,Power] 映射为同向可比较的论文分数。"""
        gain, gbw, pm, power = [float(v) for v in y]
        eps = 1e-12

        gain_term = np.clip((min(gain, self.paper_scales['gain_span']) - 0.0) / max(self.paper_targets['gain'], eps), 0.0, 1.0)
        gbw_term = np.clip((gbw - 0.0) / max(self.paper_scales['gbw_span'], eps), 0.0, 1.0)
        pm_term = np.clip((pm - 0.0) / max(self.paper_scales['pm_span'], eps), 0.0, 1.0)
        power_term = np.exp(-max(0.0, power - self.paper_targets['power']) / max(self.paper_scales['power'], eps))

        score = (
            self.paper_weights['gain'] * gain_term +
            self.paper_weights['gbw'] * gbw_term +
            self.paper_weights['pm'] * pm_term +
            self.paper_weights['power'] * power_term
        )
        return float(np.clip(score, 0.0, 1.0))

    def _compute_paper_score_from_pairs(self, pvt_y_pairs, aggregate_mode='mean'):
        """从一组PVT结果计算论文分数，aggregate_mode 支持 mean/worst。"""
        if pvt_y_pairs is None or len(pvt_y_pairs) == 0:
            return None
        scores = [self._compute_paper_score_single(y) for _, y in pvt_y_pairs]
        if len(scores) == 0:
            return None
        if aggregate_mode == 'worst':
            return float(np.min(scores))
        return float(np.mean(scores))

    def _append_progress_row(self, stage, event, tag='', avg=None, var=None, robust=None, paper_score=None):
        """记录一条训练轨迹。"""
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)

        if paper_score is not None:
            self.best_paper_score = max(self.best_paper_score, float(paper_score))

        with open(self.progress_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                self.seed,
                int(self.simulation_count),
                f"{elapsed:.2f}",
                stage,
                event,
                tag,
                '' if avg is None else float(avg),
                '' if var is None else float(var),
                '' if robust is None else float(robust),
                '' if paper_score is None else float(paper_score),
                '' if not np.isfinite(self.best_paper_score) else float(self.best_paper_score),
            ])

    def _is_valid_simulation_result(self, y):
        """判定仿真是否成功（用于统计成功次数）。"""
        if y is None or len(y) < 4:
            return False
        gain, gbw, pm, power = [float(v) for v in y]
        if any([np.isnan(v) or np.isinf(v) for v in [gain, gbw, pm, power]]):
            return False
        if np.allclose([gain, gbw, pm, power], [0.0, 0.0, 0.0, 5000.0], rtol=0.0, atol=1e-12):
            return False
        return True

    def _count_success_from_pairs(self, pvt_y_pairs):
        return sum(1 for _, y in pvt_y_pairs if self._is_valid_simulation_result(y))
    
    
    
    def _meets_good_sample(self, pvt_y_pairs):
        """判断是否为优质样本：在当前(或全)PVT下满足性能和功耗约束。"""
        ys = [y for _, y in pvt_y_pairs]
        # 最终入库使用硬门槛：Gain/GBW/PM/Power 必须同时满足。
        # 注意：必须限制 PM 上限，避免 PM 异常高(如300+)样本被误判为优质。
        pm_upper = 100.0
        return len(ys) > 0 and all(
            (y[0] >= 80 and y[1] >= 5 and y[2] >= 50 and y[2] <= pm_upper and y[3] <= 2500)
            for y in ys
        )

    def _simulate_all_pvt(self, params, max_workers=10):
        """对全PVT列表进行一次真实仿真，返回 pvt_y_pairs（不计算robust）。"""
        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)
        elif isinstance(params, np.ndarray):
            params = params.astype(np.float32)
        else:
            params = np.array(params, dtype=np.float32)

        params = params.flatten()

        pvt_y_pairs = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(A2C_Network_gainboosting._simulate_single_pvt, pvt, params): pvt for pvt in self.all_pvt_list}
            for future in as_completed(futures):
                pvt = futures[future]
                try:
                    _, y = future.result()
                except Exception as e:
                    print(f"仿真错误: {str(e)}")
                    y = [0, 0, 0, 5000]
                pvt_y_pairs.append((pvt, y))

        # 保持输出顺序稳定
        pvt_y_pairs.sort(key=lambda t: t[0])

        # 统计仿真次数（这次全PVT是额外仿真）
        self.simulation_count += len(self.all_pvt_list)
        self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
        return pvt_y_pairs

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        """将当前优质样本(全PVT)写入CSV，并更新 best_median_power。"""
        ys = [y for _, y in pvt_y_pairs]
        if len(ys) == 0:
            return

        powers = [y[3] for y in ys]
        median_power = float(np.median(powers))

        current_running_time = 0.0
        if self.overall_start_time is not None:
            current_running_time = time.time() - self.overall_start_time

        # 通过全PVT约束的样本且要求新的Power要更小，记录到csv
        if median_power < self.best_median_power:
            self.best_median_power = median_power
            self.candidate_counter += 1

            # 确保目录存在
            try:
                os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)
            except Exception:
                pass

            mode = 'w' if self.candidate_counter == 0 else 'a'
            with open(self.csv_path, mode, newline='') as f:
                writer = csv.writer(f)
                if mode == 'w':
                    writer.writerow([
                        'Candidate_Index', 'PVT',
                        'Gain', 'GBW', 'PM', 'Power',
                        'Simulation_Count', 'Running_Time_seconds','best_median_power'
                    ])
                for pvt, y in pvt_y_pairs:
                    writer.writerow([
                        self.candidate_counter,
                        pvt,
                        y[0], y[1], y[2], y[3],
                        self.simulation_count,
                        f"{current_running_time:.2f}",
                        self.best_median_power
                    ])

            print(f"🎉 {tag} Candidate {self.candidate_counter} | "
                f"Power中位数: {median_power:.2f} | "
                f"仿真次数: {self.simulation_count} | "
                f"运行时间: {current_running_time/60:.1f} min")

    def _maybe_full_pvt_and_log(self, current_pvt_y_pairs, params, tag="", stage_level=1):
        """在当前PVT子集上发现优质样本后，触发一次全PVT仿真并记录。"""
        if not self._meets_good_sample(current_pvt_y_pairs):
            self._append_progress_row(stage_level, 'stage_gate_failed', tag=tag)
            return

        print("!!!!!!!!!!!!!!!!!发现优质样本(当前PVT子集合规)!!!!!!!!!!!!!!!!!!")
        print(f"当前对{len(current_pvt_y_pairs)}个PVT条件进行仿真")

        # 若当前不是全PVT，则触发全PVT仿真
        if len(current_pvt_y_pairs) != len(self.all_pvt_list):
            print("触发对全部PVT条件仿真")
            full_pvt_y_pairs = self._simulate_all_pvt(params)
        else:
            full_pvt_y_pairs = current_pvt_y_pairs

        # 只有全PVT也合规才写入CSV
        if self._meets_good_sample(full_pvt_y_pairs):
            full_paper_score = self._compute_paper_score_from_pairs(full_pvt_y_pairs, aggregate_mode='worst')
            self._append_progress_row(stage_level, 'full_pvt_feasible', tag=tag, paper_score=full_paper_score)
            self._save_good_candidate_to_csv(full_pvt_y_pairs, tag=tag)
        else:
            print("⚠️ 该样本在全PVT下未满足当前门槛(Gain>=80, GBW>=5, 60<=PM<=100, Power<=2500)，不写入CSV。")
            full_paper_score = self._compute_paper_score_from_pairs(full_pvt_y_pairs, aggregate_mode='worst')
            self._append_progress_row(stage_level, 'full_pvt_failed', tag=tag, paper_score=full_paper_score)

    def transfer_samples_with_estimation(self,source_agents,target_agent,top_k=60,min_reward_threshold=0.0,stage=0):
        """
        锚点估计，从源Agent迁移到目标Agent。
        1. 分层比例：Top 20% / High-Mid 30% / Low-Mid 30% / Bottom 20%。
        2. 注入数量：如果候选样本 < top_k，则全部注入；否则注入 top_k 个。
        3. 仅对锚点进行真实仿真，其余样本使用估计值注入。
        """
        candidates_pool = []
        
        # 1. 收集候选样本
        for agent in source_agents:
            if len(agent.states) == 0:
                continue
            for x,r in zip(agent.states,agent.rewards):
                # 只将相对高于阈值的样本放入估算池 (min_reward_threshold=0.0)
                if r > min_reward_threshold:
                    candidates_pool.append({"state":x,"old_reward":r,"agent_id":id(agent)})

        if not candidates_pool:
            print(f"样本池中没有有效样本，跳过迁移")
            return
            
        # 2. 分 Agent 计算偏差（分层抽样和置信度）
        agent_biases = {} # 存储 {ag_id: {'mean': mean_bias, 'std': std_bias}}
        n_anchors_per_sratum = 2 # 每层抽取2个样本
        confidence_k = 1.0

        unique_agent_ids = set(item['agent_id'] for item in candidates_pool)
        print(f"正在对{len(unique_agent_ids)}个源Agent进行分层抽样与校准偏差")

        for ag_id in unique_agent_ids:
            agent_samples = [item for item in candidates_pool if item['agent_id'] == ag_id]
            agent_samples.sort(key=lambda x:x['old_reward'],reverse=True)

            n = len(agent_samples)
            if n < 8: # 4层 * 2个样本，至少需要8个样本进行分层
                # 样本少于8个，随机抽取 min(n, 5) 个作为锚点
                anchors = random.sample(agent_samples,min(n,5))
            else:
                # 四层分层抽样比例 (0-20, 20-50, 50-80, 80-100) ======
                anchors = []
                
                # Layer 1: Top 20% (0% - 20%)
                top_slice = agent_samples[:max(1,int(n*0.2))]
                # Layer 2: High-Mid 30% (20% - 50%)
                mid_high_slice = agent_samples[int(n*0.2):int(n*0.5)]
                # Layer 3: Low-Mid 30% (50% - 80%)
                mid_low_slice = agent_samples[int(n*0.5):int(n*0.8)]
                # Layer 4: Bottom 20% (80% - 100%)
                bottom_slice = agent_samples[int(n*0.8):]

                anchors.extend(random.sample(top_slice,min(len(top_slice),n_anchors_per_sratum)))
                anchors.extend(random.sample(mid_high_slice,min(len(mid_high_slice),n_anchors_per_sratum)))
                anchors.extend(random.sample(mid_low_slice,min(len(mid_low_slice),n_anchors_per_sratum)))
                anchors.extend(random.sample(bottom_slice,min(len(bottom_slice),n_anchors_per_sratum)))
                
                anchors = list({id(a):a for a in anchors}.values()) # 确保去重
            
            # 计算锚点在真实环境下的表现（唯一需要仿真的地方）
            diffs = []
            print(f"  > 正在对 Agent {str(ag_id)[-4:]} 运行 {len(anchors)} 个锚点仿真...")
            for anchor in anchors:
                _,_,real_robust,_,pvt_y_pairs= target_agent.evaluate(anchor['state']) # <--- 真实仿真
                
                self.simulation_count += len(target_agent.pvt_list)
                self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)

                if stage in [1, 2, 3]:
                    # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs,
                        anchor['state'],
                        tag=f"[Anchor|stage={stage}]",
                        stage_level=stage
                    )

                diff = real_robust - anchor['old_reward']
                diffs.append(diff)
            
            mean_bias = np.mean(diffs)
            std_bias = np.std(diffs) + 1e-6
            
            agent_biases[ag_id] = {"mean":mean_bias,'std':std_bias}
            print(f"偏差统计: Mean_Bias={mean_bias:.3f}, Std={std_bias:.3f}, 基于{len(anchors)}个锚点")
            
        # 3. 估算所有样本的新 Reward 并排序
        estimated_candidates = []
        for item in candidates_pool:
            stats = agent_biases.get(item['agent_id'])

            # Est = Old + Mean_Bias - k * Std_Bias
            bias_correction = stats['mean']-(confidence_k*stats['std'])
            est_reward = item['old_reward'] + bias_correction

            estimated_candidates.append((est_reward,item['state']))
            
        estimated_candidates.sort(key=lambda x:x[0],reverse=True)

        # 4. 决定注入数量，并使用估计值注入 (跳过仿真)
        
        # 如果候选样本数量不足 top_k，则全部注入；否则取前 top_k 个
        select_num = max(top_k, len(estimated_candidates))
        top_candidates = estimated_candidates[:select_num]

        valid_count = 0
        print(f"筛选出估分最高的{len(top_candidates)}个样本，进行【免仿真注入】")

        # 迭代器获取 (estimated_reward, state)
        for est_r, state in top_candidates:
            # 跳过 evaluate()，直接使用 est_r 注入**
            target_agent.states.append(state.copy())
            target_agent.rewards.append(est_r) # <--- 使用估计值注入
            valid_count += 1
            
        print(f"成功注入{valid_count}个高质量样本 (Rewards为估算值)")
                


    def inject_initial_samples(self):   #样本注入给最容易的cluster
        if not self.initial_samples:
            print(f"无初始样本")
            return 
        easy_idx = self.cluster_order[0][0]  #最容易的cluster编号
        #agent = self.original_agents[easy_idx]
        print(f"最容易的cluster编号：{easy_idx}")
        #current_datasets = self.initial_samples
        current_datasets = self.initial_samples
        print(f"给Agent_{easy_idx}注入{len(current_datasets)}个初始样本")
        count = 0
        strict_seed_count = 0
        gain_priority_seed_count = 0
        gbw_focus_seed_count = 0
        top_fom_fill_count = 0
        for seed_item in current_datasets:
            seed_weight = 1.0
            seed_tier = "legacy"

            if isinstance(seed_item, dict):
                full_x = seed_item.get("x", None)
                seed_tier = seed_item.get("tier", "legacy")
                try:
                    seed_weight = float(seed_item.get("seed_weight", 1.0))
                except Exception:
                    seed_weight = 1.0
            else:
                full_x = seed_item

            if full_x is None:
                continue

            x = np.array(full_x, dtype=float)
            if x.shape[0] <= 1:
                continue

            # 全向量含 VDD，期望与 bounds 同长 (88)；注入 Agent 时去掉 VDD -> 87
            if x.shape[0] != len(self.bounds):
                raise ValueError(
                    f"初始样本维度错误: 期望 {len(self.bounds)} (含VDD), 实际 {x.shape[0]}。"
                    f"请删除旧版 Gainboosting_dbx_seed_*.pkl 后重新初始采样。"
                )

            x = x[1:]
            avg,var,robust,_,_ = self.original_agents[easy_idx].evaluate(x)
            self.original_agents[easy_idx].states.append(x.copy())
            weighted_robust = robust * seed_weight
            self.original_agents[easy_idx].rewards.append(weighted_robust)

            if seed_tier == "strict":
                strict_seed_count += 1
            elif seed_tier == "gain_priority":
                gain_priority_seed_count += 1
            elif seed_tier == "gbw_focus":
                gbw_focus_seed_count += 1
            elif seed_tier == "top_fom_fill":
                top_fom_fill_count += 1

            count += 1
            print(
                f"当前已注入：{count}个样本 | tier={seed_tier} | "
                f"seed_weight={seed_weight:.2f} | robust={robust:.4f} -> {weighted_robust:.4f}"
            )

        self.have_seed[easy_idx] = True
        print(
            f"初始样本成功注入！cluster_{easy_idx}获得{count}个样本 "
            f"(strict={strict_seed_count}, gain_priority={gain_priority_seed_count}, "
            f"gbw_focus={gbw_focus_seed_count}, top_fom_fill={top_fom_fill_count})"
        )


    def merge_two_clusters(self,agent1:RobustA2CAgent,agent2:RobustA2CAgent,stage):
        """合并两个cluster,包括样本数据和pvt"""
        #merged_pvt = agent1.pvt_list + agent2.pvt_list
        merged_pvt = list(set(agent1.pvt_list + agent2.pvt_list))  # 去重
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        agent_bounds = self.bounds[1:]
        new_agent = RobustA2CAgent(merged_pvt, agent_bounds, stage)

        print(f"正在筛选并迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1,agent2],
            target_agent=new_agent,
            top_k=60,
            stage=2
        )
        print(f"高质量样本迁移完成")
        #填充免仿真样本
        count_bad = 0
        target_bad_count_per_agent = 50   #找到最差的样本有哪些
        floor_reward = -30.0

        #从已有的样本中各自抽取50个预计低质量的样本
        for agent in [agent1,agent2]:

            if not agent.rewards:
                continue
            rewards_np = np.array(agent.rewards)
            bottom_indices = np.argsort(rewards_np)[:int(target_bad_count_per_agent*1.5)]

            inject_count = 0 
            for idx in bottom_indices:
                #确保注入的是极差的样本，reward<-10一定是极差的，均值低或者方差大
                if agent.rewards[idx] < 0.0 and agent.rewards[idx]> floor_reward and inject_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    worse_rewards = agent.rewards[idx] * 1.2
                    new_agent.rewards.append(worse_rewards)
                    inject_count +=1
                    count_bad +=1
                
                if agent.rewards[idx] <= floor_reward and inject_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    new_agent.rewards.append(floor_reward)
                    inject_count += 1
                    count_bad += 1
            
        print(f"合并填充了{count_bad}个低质量样本（免去仿真）")
        return new_agent





    def merge_three_clusters(self,agent1:RobustA2CAgent,agent2:RobustA2CAgent,agent3:RobustA2CAgent,stage):
        """合并两个cluster,包括样本数据和pvt"""
        #merged_pvt = agent1.pvt_list + agent2.pvt_list
        merged_pvt = list(set(agent1.pvt_list + agent2.pvt_list + agent3.pvt_list))  # 去重
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        agent_bounds = self.bounds[1:]
        new_agent = RobustA2CAgent(merged_pvt, agent_bounds, stage)

        print(f"从三个Agent筛选迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1,agent2,agent3],
            target_agent=new_agent,
            top_k=100,
            stage=3
        )

        count_bad = 0
        target_bad_count_per_agent = 50
        floor_reward = -30.0

        for agent in [agent1,agent2,agent3]:
            if not agent.rewards:
                continue
            rewards_np = np.array(agent.rewards)
            bottom_indices = np.argsort(rewards_np)[:int(target_bad_count_per_agent*1.5)]

            injected_count = 0
            for idx in bottom_indices:
                if agent.rewards[idx] < 0.0 and agent.rewards[idx] > floor_reward and injected_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    worse_y = agent.rewards[idx]*1.2
                    new_agent.states.append(x)
                    new_agent.rewards.append(worse_y)
                    injected_count += 1
                    count_bad += 1
                
                if  agent.rewards[idx] <= floor_reward and injected_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    new_agent.rewards.append(floor_reward)
                    injected_count += 1
                    count_bad += 1
        
        print(f"最后一层填充了{count_bad}个低质量样本（免仿真）")
        return new_agent


    

    def train_first_layer(self,steps_per_agent=20):

        best_reward = 0

        for i in range(self.n_clusters):
            current_cid = self.cluster_order[i][0]
            agent = self.original_agents[current_cid]

            num_iteration = steps_per_agent

            if len(agent.pvt_list) > 6:
                num_iteration += 5
            elif len(agent.pvt_list) < 6:
                num_iteration -= 5
            
            # elite_samples = []
            # elite_rewards = []
            # top_idx = np.argsort(agent.rewards)[-int(0.1*len(agent.rewards)):]
            # elite_samples.extend([agent.states[i] for i in top_idx])
            # elite_rewards.extend([agent.rewards[i] for i in top_idx])

            # agent.warm_up_on_elite_samples(elite_samples,elite_rewards,epochs=4)
            

            for j in range(num_iteration):
                print(f"第一层，第{current_cid}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                agent.train_step()
                candidates = agent.generate_candidates_step(num_candidates=3)
                for c in candidates:
                    c = np.array(c)
                    avg,var,robust,_,pvt_y_pairs = agent.evaluate(c)
                    self.simulation_count += len(agent.pvt_list)
                    self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
                    paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode='mean')
                    self._append_progress_row(
                        1, 'candidate_evaluated', tag=f"agent_{current_cid}",
                        avg=avg, var=var, robust=robust, paper_score=paper_score
                    )
                    # if robust<0:
                    #     continue
                    agent.states.append(c)
                

                    # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs,
                        c,
                        tag=f"[Stage1|Agent_{current_cid}]",
                        stage_level=1
                    )
                    print(f"agent[i]_samples: {len(self.original_agents[current_cid].states)}")
                    agent.rewards.append(robust)
                    if robust > best_reward:
                        best_reward = robust
                
                agent.candidates = []       #candidates清空，为下一轮新的样本做准备，否则前期低质量样本影响效果
                 

            if i < self.n_clusters - 1:
                next_cid = self.cluster_order[i+1][0]
                new_agent = self.original_agents[next_cid]
                if not self.have_seed[next_cid]:

                    top_k =  60
                    self.transfer_samples_with_estimation(
                        source_agents=[agent],
                        target_agent=new_agent,
                        top_k=60,
                        stage=1
                    )   
                    print(f"对Agent_{next_cid}迁移{top_k}个高质量样本")

                    count_bad = 0
                    target_bad_count_per_agent = 50
                    floor_reward = -30.0

                    reward_np = np.array(agent.rewards)
                    bottom_indices = np.argsort(reward_np)[:int(target_bad_count_per_agent*1.5)]
                    injected_count = 0
                    
                    for idx in bottom_indices:
                        if agent.rewards[idx] < 0.0 and agent.rewards[idx] > floor_reward and injected_count < target_bad_count_per_agent:
                            x = agent.states[idx].copy()
                            worse_reward = agent.rewards[idx] * 1.2
                            new_agent.states.append(x)
                            new_agent.rewards.append(worse_reward)
                            injected_count += 1
                            count_bad += 1
                        
                        if agent.rewards[idx] <= floor_reward and injected_count < target_bad_count_per_agent:
                            x = agent.states[idx].copy()
                            new_agent.states.append(x)
                            new_agent.rewards.append(floor_reward)
                            injected_count += 1
                            count_bad += 1
                
                    print(f"对Agent_{next_cid}迁移{target_bad_count_per_agent}个低质量样本")

                    self.have_seed[next_cid] = True



        print(f"第一层训练完毕！！！")
    
    def train_second_layer(self,steps_per_agent=30):
        """(1,2合并),(3,4合并),(0不变直接拉下来)"""
        print(f"Original Agent begin to integrate")
        print(f"1,2合并")
        print(f"Agent_1_samples: {len(self.original_agents[1].states)}个")
        print(f"Agent_2_samples: {len(self.original_agents[2].states)}个")

        stage = 2

        merged_agent_firstone = self.merge_two_clusters(self.original_agents[1],self.original_agents[2],stage)
        self.merged_agents.append(merged_agent_firstone)

        print(f"Agent_3_samples: {len(self.original_agents[3].states)}个")
        print(f"Agent_4_samples: {len(self.original_agents[4].states)}个")

        merged_agent_secondone = self.merge_two_clusters(self.original_agents[3],self.original_agents[4],stage)
        self.merged_agents.append(merged_agent_secondone)

        print(f"Agent_0_samples: {len(self.original_agents[0].states)}")
        self.merged_agents.append(self.original_agents[0])

        for i in range(len(self.merged_agents)-1):   #最后一个不用训练，没变化

            num_iteration = steps_per_agent
            if len(self.merged_agents[i].pvt_list) > 15:
                num_iteration += 5
            elif len(self.merged_agents[i].pvt_list) < 10:
                num_iteration -= 5

            # elite_samples = []
            # elite_rewards = []
            # top_idx = np.argsort(self.merged_agents[i].rewards)[-int(0.1*len(self.merged_agents[i].rewards)):]
            # elite_samples.extend([self.merged_agents[i].states[k] for k in top_idx])
            # elite_rewards.extend([self.merged_agents[i].rewards[k] for k in top_idx])

            # self.merged_agents[i].warm_up_on_elite_samples(elite_samples,elite_rewards,epochs=4)

            for j in range(num_iteration):
                print(f"第二层，第{i}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                self.merged_agents[i].train_step()
                candidates = self.merged_agents[i].generate_candidates_step(num_candidates=3)
                num_to_select = min(3, len(candidates))
                selected_candidates = random.sample(candidates,num_to_select)
                for c in selected_candidates:
                    avg,var,robust,_,pvt_y_pairs = self.merged_agents[i].evaluate(c)

                    self.simulation_count += len(self.merged_agents[i].pvt_list)
                    self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
                    paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode='mean')
                    self._append_progress_row(
                        2, 'candidate_evaluated', tag=f"merged_agent_{i}",
                        avg=avg, var=var, robust=robust, paper_score=paper_score
                    )


                # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs,
                        c,
                        tag=f"[Stage2|MergedAgent_{i}]",
                        stage_level=2
                    )
                    self.merged_agents[i].states.append(c)
                    self.merged_agents[i].rewards.append(robust)
                
            self.merged_agents[i].candidates = []

    def train_last_layer(self,steps_per_agent=20):
        """3合1"""

        stage = 3
        
        self.last_agent = self.merge_three_clusters(self.merged_agents[0],self.merged_agents[1],self.merged_agents[2],stage)

        # elite_samples = []
        # elite_rewards = []
        # top_idx = np.argsort(self.last_agent.rewards)[-int(0.1*len(self.last_agent.rewards)):]
        # elite_samples.extend([self.last_agent.states[i] for i in top_idx])
        # elite_rewards.extend([self.last_agent.rewards[i] for i in top_idx])

        # self.last_agent.warm_up_on_elite_samples(elite_samples,elite_rewards,epochs=4)

        for count in range(steps_per_agent):
            self.last_agent.train_step()
            candidates = self.last_agent.generate_candidates_step(num_candidates=3)
            print(f"最后一层，第{count}轮,最大训练轮次：{steps_per_agent}")
            
           # 策略简化：评估所有候选样本（原逻辑两次随机抽样冗余，已优化）
            
            for c in candidates:
                avg,var,robust,_,pvt_y_pairs = self.last_agent.evaluate(c)

                self.simulation_count += len(self.last_agent.pvt_list)
                self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
                paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode='mean')
                self._append_progress_row(
                    3, 'candidate_evaluated', tag='last_agent',
                    avg=avg, var=var, robust=robust, paper_score=paper_score
                )
                self.last_agent.states.append(c)
                self.last_agent.rewards.append(robust)

                # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                self._maybe_full_pvt_and_log(
                    pvt_y_pairs,
                    c,
                    tag="[Stage3|LastAgent]",
                    stage_level=3
                )

            self.last_agent.candidates = []

        
        #进行验证
        # for verification_unit in self.Validation_set:
        #    self.last_agent.verify(verification_unit)
        print("最后层验证跳过(Validation_set为空)")
         

    def run(self):

        self._append_progress_row(0, 'run_start', tag='coordinator')
        start_time = time.time()
        print(f"开始训练")
        original_train_iteration = 50
        merged_train_iteration = 50
        final_train_iteration = 50
        # original_train_iteration = 2  # 原本是 35，先跑一下试试水
        # merged_train_iteration = 2    # 原本是 35
        # final_train_iteration = 2     # 原本是 50  

        self.train_first_layer(original_train_iteration)  #仿真次数：20*5*3*5 = 1500次     1500
        self.train_second_layer(merged_train_iteration)   #仿真次数：25*2*3*10 = 1500次    1500
        self.train_last_layer(final_train_iteration)      #仿真次数：30*1*3*20 = 1500 次   1500

                                                          #训练的仿真总次数为：2小时30分钟  如果改为5多线程  300+300+300 时间预计30-50分钟    预计可以提升3-5倍
        endtime = time.time()


        print(f"总时间：{endtime-start_time}")

if __name__ == "__main__":
    #打印日志
    # 重定向 stdout 到 Logger
    sys.stdout = Logger(LOG_FILE_PATH)
    print(f"日志文件路径: {LOG_FILE_PATH}")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")

    for seed in [4,5,6,8,9]:   #（0,10）
    # for seed in [0]:             # 先跑一个来测试
        pipeline_start_time = time.time()
        np.random.seed(seed)
        random.seed(seed)

        dbx, initial_sampling_simulation_count = load_samples(seed)

        # PVT违例聚类每个角点需要无放回抽 violation_sample_size 个样本；
        # 缓存样本数不足时视为无效（例如中断后落盘的残缺 dbx），强制重采。
        violation_sample_size = 5
        if dbx is None or len(dbx) < violation_sample_size:
            print(
                f"load失败或缓存样本不足 | dbx="
                f"{None if dbx is None else len(dbx)} "
                f"(需要>={violation_sample_size})，重新初始采样"
            )
            bounds = generate_initial_bounds_gainboosting()
            Sampler = InitialSampling_DataSet(300, bounds, seed, pipeline_start_time)
            dbx = Sampler.generate_initial_samples()
            initial_sampling_simulation_count = Sampler.simulation_times
            save_samples(seed, dbx, initial_sampling_simulation_count)
        else:
            print(
                f"加载初始采样缓存 | 样本数={len(dbx)} | "
                f"初始采样仿真次数={initial_sampling_simulation_count}"
            )

        grouped_result,center_result=load_results(seed)
        if grouped_result is None or center_result is None:
            violation_calculator = Initial_Sampling_With_Constraint_Violation(
                dbx, seed, violation_sample_size
            )
            grouped_result, center_result = violation_calculator.violation_optimizer()
            save_results(seed,grouped_result,center_result)

        print(f"grouped_result:{grouped_result}")
        print(f"center_result:{center_result}")

        bounds = generate_initial_bounds_gainboosting()
        coordinator = Coordinator(
            initial_samples=dbx,
            grouped_pvt_dict=grouped_result,
            center_result=center_result,
            bounds=bounds,
            n_clusters=5,
            seed=seed,
            initial_sampling_simulation_count=initial_sampling_simulation_count,
            pipeline_start_time=pipeline_start_time,
        )

        coordinator.run()

        end_time = time.time()
        print(
            f"Seed_{seed}: 全流程 running time : {end_time - pipeline_start_time:.2f}秒 "
            f"(含初始采样/PVT聚类/inject/run)"
        )
