import os
import csv
import sys
import time
import pickle
import random
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from A2C_Network_vco import RobustA2CAgent, _simulate_single_pvt, SPECS, calculate_reward, FOMCalculator
from generate_vco import generate_initial_bounds_vco
from new_method_sampling_vco import InitialSampling_DataSet
from Initial_sample_violation_vco import Initial_Sampling_With_Constraint_Violation


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIRECTORY = os.path.join(CURRENT_DIR, "initial_sampling", "save_data")
RESULT_DIRECTORY = os.path.join(CURRENT_DIR, "my_model_result")
LOG_FILE_PATH = os.path.join(CURRENT_DIR, "log.txt")

os.makedirs(SAVE_DIRECTORY, exist_ok=True)
os.makedirs(RESULT_DIRECTORY, exist_ok=True)


class Logger:
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8", buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


# 保留初始化采样的结果（含 new_method_sampling 仿真次数，供 CSV 累计起点）
def save_samples(seed, dbx, initial_sampling_simulation_count=0):
    filename = os.path.join(SAVE_DIRECTORY, f"VCO_dbx_seed_{seed}.pkl")
    with open(filename, "wb") as f:
        pickle.dump(
            {
                "dbx": dbx,
                "initial_sampling_simulation_count": int(initial_sampling_simulation_count),
            },
            f,
        )


# 加载初始化采样结果；若文件不存在则返回 (None, 0)
def load_samples(seed):
    filename = os.path.join(SAVE_DIRECTORY, f"VCO_dbx_seed_{seed}.pkl")
    if not os.path.exists(filename):
        return None, 0

    with open(filename, "rb") as f:
        payload = pickle.load(f)

    # 兼容旧版仅保存 dbx 列表的 pkl
    if isinstance(payload, dict):
        return payload.get("dbx"), int(payload.get("initial_sampling_simulation_count", 0))
    return payload, 0


# 保留初始样本分组和中心点的结果
def save_results(seed, grouped_pvt_dict, center_result):
    group_filename = os.path.join(SAVE_DIRECTORY, f"VCO_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"VCO_center_result_seed_{seed}.pkl")
    with open(group_filename, "wb") as f:
        pickle.dump(grouped_pvt_dict, f)
    with open(center_filename, "wb") as f:
        pickle.dump(center_result, f)


# 加载初始样本分组和中心点的结果，如果文件不存在则返回 (None, None)
def load_results(seed):
    group_filename = os.path.join(SAVE_DIRECTORY, f"VCO_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"VCO_center_result_seed_{seed}.pkl")
    if os.path.exists(group_filename) and os.path.exists(center_filename):
        with open(group_filename, "rb") as f:
            grouped = pickle.load(f)
        with open(center_filename, "rb") as f:
            center = pickle.load(f)
        return grouped, center
    return None, None


# 整个 vco 优化流程的核心协调者，负责：
# 1) 管理不同 PVT 组合的分组和训练顺序
# 2) 维护每个阶段的 A2C agent，并在阶段间进行样本迁移
# 3) 监控训练过程中的约束满足情况，并在发现优质候选时触发全 PVT 验证和结果记录
# 4) 最终输出优化结果到 CSV 文件，供后续分析使用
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
        self.grouped_pvt_dict = grouped_pvt_dict
        self.seed = seed

        # 从易到难对cluster进行排序，优先训练约束违例较少的cluster
        self.cluster_order = sorted(
            [(i, center_result[f"cluster_{i}"]) for i in range(self.n_clusters)],
            key=lambda x: x[1],
        )
        print("优化顺序：", [f"cluster_{i}" for i, _ in self.cluster_order])

        # 提取每个 cluster 的 PVT 组合列表
        self.pvt_groupes = [
            [item[0] for item in grouped_pvt_dict[f"cluster_{i}"]]
            for i in range(self.n_clusters)
        ]
        print(f"pvt_groupes:{self.pvt_groupes}")
        
        # 创建每个 cluster 对应的 A2C agent，初始阶段使用原始分组的 PVT 组合，后续阶段会进行合并
        # VCO 当前参数已移除 VC 维度，直接使用全参数边界
        agent_bounds = self.bounds
        self.original_agents = [RobustA2CAgent(self.pvt_groupes[i], agent_bounds, 1) for i in range(self.n_clusters)]
        self.merged_agents = []
        self.last_agent = None

        # 阶段控制
        self.have_seed = [False] * self.n_clusters
        # CSV 仿真次数 = 初始采样(new_method_sampling) + run() 内训练阶段；不含注入样本 evaluate
        self.initial_sampling_simulation_count = int(initial_sampling_simulation_count)
        self.simulation_count = self.initial_sampling_simulation_count
        print(
            f"CSV 仿真计数起点（初始采样）: {self.initial_sampling_simulation_count}"
        )

        self.best_median_power = float("inf")
        self.candidate_counter = -1
        self.overall_start_time = float(pipeline_start_time) if pipeline_start_time is not None else time.time()
        self.best_paper_score = -np.inf

        self.csv_path = os.path.join(RESULT_DIRECTORY, f"VCO_mymodel_seed_{seed}.csv")
        self.progress_csv_path = os.path.join(RESULT_DIRECTORY, f"VCO_progress_seed_{seed}.csv")

        # 全PVT：5(corner) * 3(VDD) * 2(temp: -40/27) = 30
        self.all_pvt_list = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(2)]

        # 论文指标参数（仅用于记录，不参与训练优化）
        self.paper_weights = {
            "phase_noise": 0.4,
            "output_swing": 0.2,
            "power": 0.4,
        }
        self.paper_targets = {
            "phase_noise": float(SPECS["PhaseNoise"]["bound"]),
            "output_swing": float(SPECS["OutputSwing"]["bound"]),
            "power": float(SPECS["Power"]["bound"]),
        }
        self.paper_scales = {
            "phase_noise": max(1.0, abs(float(SPECS["PhaseNoise"]["bound"]))),
            "output_swing": max(1.0, abs(float(SPECS["OutputSwing"]["bound"]))),
            "power": max(1.0, float(SPECS["Power"]["bound"])),
        }

        # 快速筛选配置：候选点先在少量代表PVT上预筛，避免劣质点进入训练缓冲区
        self.fast_prescreen_pvt_count = 5
        self.fast_phase_noise_hard_limit = 0.0       # dBc/Hz，相噪劣于 0 直接拒绝
        self.fast_power_hard_limit = 10.0            # mW，功耗爆炸直接拒绝
        self.fast_fom_calculator = FOMCalculator()

        self._init_progress_csv()

        self.inject_initial_samples()

    def _init_progress_csv(self):
        """初始化训练过程记录CSV（用于论文画图）。"""
        with open(self.progress_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Seed", "Simulation_Count", "Elapsed_seconds",
                "Stage", "Event", "Tag",
                "Avg_Reward", "Var_Reward", "Robust",
                "PaperScore", "BestPaperScore",
            ])

    def _compute_paper_score_single(self, y):
        """将单个 y=[PhaseNoise,OutputSwing,Power] 映射为同向可比较分数（越大越好）。"""
        phase_noise, output_swing, power = [float(v) for v in y]

        def exp_penalty_upper(value, target, scale):
            """越小越好指标：超过上限 target 后指数惩罚。"""
            if not np.isfinite(value):
                return 0.0
            return float(np.exp(-max(0.0, value - target) / max(scale, 1e-12)))

        def exp_penalty_lower(value, target, scale):
            """越大越好指标：低于下限 target 后指数惩罚。"""
            if not np.isfinite(value):
                return 0.0
            return float(np.exp(-max(0.0, target - value) / max(scale, 1e-12)))

        # PhaseNoise 越小(越负)越好，超过 bound(变差)时惩罚
        phase_noise_term = exp_penalty_upper(phase_noise, self.paper_targets["phase_noise"], self.paper_scales["phase_noise"])
        # OutputSwing 越大越好，低于 bound 时惩罚
        output_swing_term = exp_penalty_lower(output_swing, self.paper_targets["output_swing"], self.paper_scales["output_swing"])
        # Power 越小越好，超过 bound 时惩罚
        power_term = exp_penalty_upper(power, self.paper_targets["power"], self.paper_scales["power"])

        score = (
            self.paper_weights["phase_noise"] * phase_noise_term
            + self.paper_weights["output_swing"] * output_swing_term
            + self.paper_weights["power"] * power_term
        )
        return float(np.clip(score, 0.0, 1.0))

    def _compute_paper_score_from_pairs(self, pvt_y_pairs, aggregate_mode="mean"):
        if not pvt_y_pairs:
            return None
        scores = [self._compute_paper_score_single(y) for _, y in pvt_y_pairs]
        if not scores:
            return None
        if aggregate_mode == "worst":
            return float(np.min(scores))
        return float(np.mean(scores))

    def _append_progress_row(self, stage, event, tag="", avg=None, var=None, robust=None, paper_score=None):
        """记录一条训练轨迹。"""
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)

        if paper_score is not None:
            self.best_paper_score = max(self.best_paper_score, float(paper_score))

        with open(self.progress_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                self.seed,
                int(self.simulation_count),
                f"{elapsed:.2f}",
                stage,
                event,
                tag,
                "" if avg is None else float(avg),
                "" if var is None else float(var),
                "" if robust is None else float(robust),
                "" if paper_score is None else float(paper_score),
                "" if not np.isfinite(self.best_paper_score) else float(self.best_paper_score),
            ])

    def _meets_good_sample(self, pvt_y_pairs):
        """判断是否为优质样本：所有 PVT 组合都满足相噪/功耗约束。"""
        ys = [y for _, y in pvt_y_pairs]
        if not ys:
            return False
        return all(
            (
                y[0] <= SPECS["PhaseNoise"]["bound"]
                and y[2] <= SPECS["Power"]["bound"]
            )
            for y in ys
        )

    def _simulate_all_pvt(self, params, max_workers=10):
        """对全PVT列表进行一次真实仿真，返回 pvt_y_pairs 列表，格式为 [(pvt, y), ...]"""
        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)
        params = params.flatten()

        pvt_y_pairs = []
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_simulate_single_pvt, pvt, params): pvt for pvt in self.all_pvt_list}
            for future in as_completed(futures):
                pvt = futures[future]
                try:
                    _, y = future.result()
                except Exception:
                    y = [1e6, 1e6, 1e6]
                pvt_y_pairs.append((pvt, y))

        # 按照 PVT 组合的自然顺序排序，确保后续分析的一致性
        pvt_y_pairs.sort(key=lambda t: t[0])
        
        # 更新仿真计数：每个候选点仿真全PVT一次，仿真次数增加 len(self.all_pvt_list)
        self.simulation_count += len(self.all_pvt_list)
        return pvt_y_pairs

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        """保存优质候选点的详细信息到 CSV 文件，包括每个 PVT 组合的仿真结果、当前仿真次数、运行时间等。"""
        ys = [y for _, y in pvt_y_pairs]
        if not ys:
            return

        # y = [PhaseNoise, OutputSwing, Power]
        powers = [y[2] for y in ys]
        median_power = float(np.median(powers))

        current_running_time = 0.0
        if self.overall_start_time is not None:
            current_running_time = time.time() - self.overall_start_time

        self.candidate_counter += 1
        if median_power < self.best_median_power:
            self.best_median_power = median_power

            mode = "w" if self.candidate_counter == 0 else "a"
            with open(self.csv_path, mode, newline="") as f:
                writer = csv.writer(f)
                if mode == "w":
                    writer.writerow([
                        "Candidate_Index", "PVT",
                        "PhaseNoise(dBc/Hz)", "OutputSwing(Vpp)", "Power(mW)",
                        "Simulation_Count", "Running_Time_seconds", "best_median_power"
                    ])
                for pvt, y in pvt_y_pairs:
                    writer.writerow([
                        self.candidate_counter,
                        pvt,
                        float(y[0]), float(y[1]), float(y[2]),
                        self.simulation_count,
                        f"{current_running_time:.2f}",
                        float(self.best_median_power),
                    ])

            print(
                f"🎉 {tag} Candidate {self.candidate_counter} | "
                f"Power中位数: {median_power:.6f} | 仿真次数: {self.simulation_count} | 运行时间: {current_running_time:.1f}秒 | 更新CSV记录"
            )

    def _maybe_full_pvt_and_log(self, current_pvt_y_pairs, params, tag=""):
        """在当前PVT子集上发现优质样本后，触发一次全PVT仿真并记录。"""
        if not self._meets_good_sample(current_pvt_y_pairs):
            self._append_progress_row(0, "stage_gate_failed", tag=tag)
            return

        print("!!!!!!!!!!!!!!!!!!!发现候选优质样本，触发全 PVT 校验!!!!!!!!!!!!!!!!!!!!!")
        print(f"当前对{len(current_pvt_y_pairs)}个PVT条件进行仿真")
        
        # 如果当前仿真结果的 PVT 组合数量不等于全PVT列表长度，说明是子集仿真，需要补全为全PVT仿真
        if len(current_pvt_y_pairs) != len(self.all_pvt_list):
            full_pvt_y_pairs = self._simulate_all_pvt(params)
        else:
            full_pvt_y_pairs = current_pvt_y_pairs

        # 只有真正全PVT都满足约束时才记录到 CSV 中
        if self._meets_good_sample(full_pvt_y_pairs):
            full_paper_score = self._compute_paper_score_from_pairs(full_pvt_y_pairs, aggregate_mode="worst")
            self._append_progress_row(0, "full_pvt_feasible", tag=tag, paper_score=full_paper_score)
            self._save_good_candidate_to_csv(full_pvt_y_pairs, tag=tag)
        else:
            full_paper_score = self._compute_paper_score_from_pairs(full_pvt_y_pairs, aggregate_mode="worst")
            self._append_progress_row(0, "full_pvt_failed", tag=tag, paper_score=full_paper_score)
            print(f"⚠️ {tag} 全 PVT 校验未通过，当前样本不记录到 CSV")

    def _fast_prescreen_candidate(self, params, agent, stage=0, tag=""):
        """候选点快速预筛：仅抽样少量PVT，若明显劣化则直接丢弃。"""
        if not agent.pvt_list:
            return False, None, None, None, []

        sample_n = min(self.fast_prescreen_pvt_count, len(agent.pvt_list))
        selected_pvts = random.sample(agent.pvt_list, sample_n)
        rewards = []
        pvt_y_pairs = []

        for pvt in selected_pvts:
            try:
                _, y = _simulate_single_pvt(pvt, np.array(params, dtype=float))
            except Exception:
                y = [1e6, 1e6, 1e6]

            fom = self.fast_fom_calculator.get_fom(y)
            r = calculate_reward(y, fom)
            rewards.append(float(r))
            pvt_y_pairs.append((pvt, y))

            # 硬规则：相噪/功耗/摆幅明显劣化直接拒绝
            if float(y[0]) > self.fast_phase_noise_hard_limit:
                print(
                    f"[快筛拒绝|相噪超限] {tag} | stage={stage} | PVT={pvt} | "
                    f"phase_noise={float(y[0]):.4f} > {self.fast_phase_noise_hard_limit}"
                )
                return False, None, None, None, pvt_y_pairs
            if float(y[2]) > self.fast_power_hard_limit:
                print(
                    f"[快筛拒绝|功耗超限] {tag} | stage={stage} | PVT={pvt} | "
                    f"power={float(y[2]):.4f} > {self.fast_power_hard_limit}"
                )
                return False, None, None, None, pvt_y_pairs
            if float(y[1]) <= 0.0:
                print(
                    f"[快筛拒绝|摆幅无效] {tag} | stage={stage} | PVT={pvt} | "
                    f"output_swing={float(y[1]):.4f}"
                )
                return False, None, None, None, pvt_y_pairs

        avg = float(np.mean(rewards))
        var = float(np.var(rewards) / max(1, sample_n))
        robust = float(avg - agent.variance_penalty * var)

        if robust <= 0.0:
            print(
                f"[快筛拒绝|robust<=0] {tag} | stage={stage} | robust={robust:.6f} | "
                f"avg={avg:.6f} | var={var:.6f}"
            )
            return False, avg, var, robust, pvt_y_pairs

        return True, avg, var, robust, pvt_y_pairs

    def transfer_samples_with_estimation(self,source_agents,target_agent,top_k=60,min_reward_threshold=0.0,stage=0):
        """
        锚点估计迁移（vco 版本）。
        1) 收集源 agent 中高于阈值的样本作为候选池。
        2) 每个源 agent 采用四层分层抽样锚点做真实仿真，估计 reward 偏差。
        3) 对全部候选做偏差修正后排序，选 Top-K 免仿真注入目标 agent。
        """
        print(
            f"开始锚点估计迁移 | source_agents={len(source_agents)} | "
            f"top_k={top_k} | min_reward_threshold={min_reward_threshold} | stage={stage}"
        )

        # 1) 收集候选样本池：仅保留 reward 高于阈值的样本
        candidates_pool = []
        for agent in source_agents:
            if len(agent.states) == 0:
                continue
            for x, r in zip(agent.states, agent.rewards):
                if r > min_reward_threshold:
                    candidates_pool.append((r, x, id(agent)))

        if not candidates_pool:
            print("样本池中没有有效样本，跳过迁移")
            return

        unique_agent_ids = set(v[2] for v in candidates_pool)
        print(
            f"候选池构建完成 | candidates={len(candidates_pool)} | "
            f"source_agent_ids={len(unique_agent_ids)}"
        )

        if not target_agent.pvt_list:
            print("警告：target_agent 的 pvt_list 为空，跳过锚点偏差估计，按原reward直接注入")
            estimated_candidates = sorted(
                [(r, x) for r, x, _ in candidates_pool],
                key=lambda z: z[0],
                reverse=True,
            )
            select_num = min(top_k, len(estimated_candidates))
            top_candidates = estimated_candidates[:select_num]

            valid_count = 0
            for est_r, state in top_candidates:
                target_agent.states.append(np.array(state, dtype=float).copy())
                target_agent.rewards.append(float(est_r))
                valid_count += 1

            print(f"成功注入{valid_count}个高质量样本 (空PVT目标，使用原reward)")
            return

        # 2) 分 Agent 进行分层抽样锚点仿真，估计 reward 偏差
        agent_biases = {}   # 存储 {ag_id: {'mean': mean_bias, 'std': std_bias}}
        n_anchors_per_stratum = 2   # 每层抽取的锚点数量
        confidence_k = 1.0

        print(f"正在对{len(unique_agent_ids)}个源Agent进行分层抽样与校准偏差")

        for ag_id in unique_agent_ids:
            agent_samples = [item for item in candidates_pool if item[2] == ag_id]
            agent_samples = sorted(agent_samples, key=lambda z: z[0], reverse=True)
            n = len(agent_samples)

            if n < 8:
                # 4层*2锚点至少需要8个样本；不足时随机抽最多5个兜底
                anchors = random.sample(agent_samples, min(n, 5))
            else:
                # 四层分层抽样比例 (0-20, 20-50, 50-80, 80-100)
                anchors = []
                top_slice = agent_samples[: max(1, int(n * 0.2))]
                mid_high_slice = agent_samples[int(n * 0.2): int(n * 0.5)]
                mid_low_slice = agent_samples[int(n * 0.5): int(n * 0.8)]
                bottom_slice = agent_samples[int(n * 0.8):]

                anchors.extend(random.sample(top_slice, min(len(top_slice), n_anchors_per_stratum)))
                anchors.extend(random.sample(mid_high_slice, min(len(mid_high_slice), n_anchors_per_stratum)))
                anchors.extend(random.sample(mid_low_slice, min(len(mid_low_slice), n_anchors_per_stratum)))
                anchors.extend(random.sample(bottom_slice, min(len(bottom_slice), n_anchors_per_stratum)))

                # 去重，避免分层边界导致重复抽到同一对象
                anchors = list({id(a): a for a in anchors}.values())

            print(f"  > Agent {str(ag_id)[-4:]} | 总样本={n} | 锚点数={len(anchors)}")

            # 计算每个锚点的 reward 偏差：真实仿真得到的 reward 与原 reward 之差
            diffs = []
            print(f"    正在对 Agent {str(ag_id)[-4:]} 的锚点进行全 PVT 仿真以估计偏差")
            for old_r, x, _ in anchors:
                _, _, robust, _, pvt_y_pairs = target_agent.evaluate(np.array(x, dtype=float))
                self.simulation_count += len(target_agent.pvt_list)
                if stage in [1, 2, 3]:
                    # 发现优质样本时，触发全 PVT 校验并记录到 CSV
                    self._maybe_full_pvt_and_log(pvt_y_pairs, x, tag=f"[Anchor|stage={stage}]")
                diffs.append(robust - old_r)

            mean_bias = float(np.mean(diffs)) if diffs else 0.0
            std_bias = float(np.std(diffs)) + 1e-6 if diffs else 1e-6
            
            agent_biases[ag_id] = {"mean": mean_bias, "std": std_bias}
            print(f"    偏差统计 | mean={mean_bias:.4f} | std={std_bias:.4f} | 锚点仿真数={len(anchors) * len(target_agent.pvt_list)}")

        # 3) 估算所有样本的新 Reward 并排序
        estimated_candidates = []
        for r, x, ag_id in candidates_pool:
            stats = agent_biases.get(ag_id)
            bias_correction = stats["mean"] - (confidence_k * stats["std"])
            est_reward = r + bias_correction
            estimated_candidates.append((est_reward, x))

        estimated_candidates.sort(key=lambda z: z[0], reverse=True)

        # 4) 决定注入数量，并使用估计值注入 (跳过仿真)
        # 如果候选样本数量不足 top_k，则全部注入；否则取前 top_k 个
        select_num = min(top_k, len(estimated_candidates))
        top_candidates = estimated_candidates[:select_num]

        valid_count = 0
        print(f"筛选出估分最高的{len(top_candidates)}个样本，进行【免仿真注入】")

        # 迭代器获取 (estimated_reward, state)
        for est_r, state in top_candidates:
            # 跳过 evaluate()，直接使用 est_r 注入
            target_agent.states.append(np.array(state, dtype=float).copy())
            target_agent.rewards.append(float(est_r))
            valid_count += 1

        print(f"成功注入{valid_count}个高质量样本 (Rewards为估算值)")

    def inject_initial_samples(self):
        # 样本注入给最容易的 cluster
        if not self.initial_samples:
            print("无初始样本")
            return

        easy_idx = self.cluster_order[0][0]  # 最容易的 cluster 编号
        print(f"最容易的cluster编号：{easy_idx}")

        agent = self.original_agents[easy_idx]
        current_datasets = random.sample(self.initial_samples, min(100, len(self.initial_samples)))
        print(f"给Agent_{easy_idx}注入{len(current_datasets)}个初始样本")

        count = 0
        skipped = 0
        skipped_robust = 0
        for sample_idx, x in enumerate(current_datasets, start=1):
            x = np.array(x, dtype=float)

            # 当前 VCO 参数已移除 VC 维度，仅接受与 bounds 同维度样本
            if len(x) != len(self.bounds):
                skipped += 1
                print(f"[初始注入跳过|格式不匹配] sample_idx={sample_idx} | len(x)={len(x)} | 期望长度={len(self.bounds)}")
                continue

            _, _, robust, _, _ = agent.evaluate(x)

            if robust <= 0.0:
                skipped_robust += 1
                print(
                    f"[初始注入跳过|robust<=0] sample_idx={sample_idx} | robust={float(robust):.6f} | "
                    f"累计跳过(robust)={skipped_robust}"
                )
                continue

            agent.states.append(x.copy())
            agent.rewards.append(float(robust))

            count += 1
            print(f"当前已注入：{count}个样本 | robust={float(robust):.6f}")

        self.have_seed[easy_idx] = True
        print(f"初始样本成功注入！cluster_{easy_idx}获得{count}个样本")
        if skipped > 0:
            print(f"⚠️ 跳过{skipped}个格式不匹配样本")
        if skipped_robust > 0:
            print(f"⚠️ 跳过{skipped_robust}个robust<=0样本")

    def merge_two_clusters(self, agent1, agent2, stage):
        """合并两个cluster,包括样本数据和pvt"""
        merged_pvt = list(set(agent1.pvt_list + agent2.pvt_list))  # 去重
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        agent_bounds = self.bounds
        new_agent = RobustA2CAgent(merged_pvt, agent_bounds, stage)

        print(f"正在筛选并迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1, agent2],
            target_agent=new_agent,
            top_k=60,
            stage=2,
        )
        print(f"高质量样本迁移完成")

        # 填充免仿真样本
        count_bad = 0
        target_bad_count_per_agent = 50
        floor_reward = -30.0

        # 从已有样本中各自抽取预计低质量样本
        for agent in [agent1, agent2]:
            if not agent.rewards:
                continue

            rewards_np = np.array(agent.rewards)
            bottom_indices = np.argsort(rewards_np)[: int(target_bad_count_per_agent * 1.5)]

            inject_count = 0
            for idx in bottom_indices:
                if (
                    agent.rewards[idx] < 0.0
                    and agent.rewards[idx] > floor_reward
                    and inject_count < target_bad_count_per_agent
                ):
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    worse_rewards = agent.rewards[idx] * 1.2
                    new_agent.rewards.append(worse_rewards)
                    inject_count += 1
                    count_bad += 1

                if agent.rewards[idx] <= floor_reward and inject_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    new_agent.rewards.append(floor_reward)
                    inject_count += 1
                    count_bad += 1

        print(f"合并填充了{count_bad}个低质量样本（免去仿真）")
        return new_agent

    def merge_three_clusters(self, agent1, agent2, agent3, stage):
        """合并三个cluster,包括样本数据和pvt"""
        merged_pvt = list(set(agent1.pvt_list + agent2.pvt_list + agent3.pvt_list))  # 去重
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        agent_bounds = self.bounds
        new_agent = RobustA2CAgent(merged_pvt, agent_bounds, stage)

        print(f"从三个Agent筛选迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1, agent2, agent3],
            target_agent=new_agent,
            top_k=100,
            stage=3,
        )

        # 填充免仿真低质量样本
        count_bad = 0
        target_bad_count_per_agent = 50
        floor_reward = -30.0

        for agent in [agent1, agent2, agent3]:
            if not agent.rewards:
                continue

            rewards_np = np.array(agent.rewards)
            bottom_indices = np.argsort(rewards_np)[: int(target_bad_count_per_agent * 1.5)]

            injected_count = 0
            for idx in bottom_indices:
                if (
                    agent.rewards[idx] < 0.0
                    and agent.rewards[idx] > floor_reward
                    and injected_count < target_bad_count_per_agent
                ):
                    x = agent.states[idx].copy()
                    worse_y = agent.rewards[idx] * 1.2
                    new_agent.states.append(x)
                    new_agent.rewards.append(worse_y)
                    injected_count += 1
                    count_bad += 1

                if agent.rewards[idx] <= floor_reward and injected_count < target_bad_count_per_agent:
                    x = agent.states[idx].copy()
                    new_agent.states.append(x)
                    new_agent.rewards.append(floor_reward)
                    injected_count += 1
                    count_bad += 1

        print(f"最后一层填充了{count_bad}个低质量样本（免仿真）")
        return new_agent

    # def _warm_up_agent_on_elite_samples(self, agent, epochs=4, tag=""):
    #     # 1) 取 reward 前10% 作为精英样本
    #     # 2) 调用 agent.warm_up_on_elite_samples 进行预热
    #     n_rewards = len(agent.rewards)
    #     if n_rewards == 0:
    #         print(f"{tag} warmup跳过：当前无样本")
    #         return

    #     if n_rewards < 3:
    #         print(f"{tag} warmup跳过：样本数={n_rewards}，少于3")
    #         return

    #     elite_samples = []
    #     elite_rewards = []

    #     # 关键修复：至少取3个精英样本，否则 agent 内 warmup 会直接 return
    #     top_n = max(3, int(0.1 * n_rewards))
    #     top_n = min(top_n, n_rewards)
    #     top_idx = np.argsort(agent.rewards)[-top_n:]

    #     elite_samples.extend([agent.states[i] for i in top_idx])
    #     elite_rewards.extend([agent.rewards[i] for i in top_idx])

    #     print(f"{tag} warmup触发：elite={len(elite_samples)} | total={n_rewards} | epochs={epochs}")
    #     agent.warm_up_on_elite_samples(elite_samples, elite_rewards, epochs=epochs)

    # def _train_agent(self, agent, steps, tag):
    #     self._warm_up_agent_on_elite_samples(agent, epochs=4, tag=tag)

    #     for step in range(steps):
    #         print(f"{tag} step {step + 1}/{steps}")
    #         agent.train_step()
    #         candidates = agent.generate_candidates_step(num_candidates=3)
    #         for c in candidates:
    #             avg, var, robust, _, pvt_y_pairs = agent.evaluate(c)
    #             self.simulation_count += len(agent.pvt_list)
    #             agent.states.append(np.array(c, dtype=float).copy())
    #             agent.rewards.append(float(robust))
    #             self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag=tag)

    #         agent.candidates = []

    def train_first_layer(self, steps_per_agent=20):
        # 第一层：按 cluster 难度从低到高逐个训练，并向下一组迁移样本
        best_reward = 0.0

        for i in range(self.n_clusters):
            current_cid = self.cluster_order[i][0]
            agent = self.original_agents[current_cid]

            num_iteration = steps_per_agent
            if len(agent.pvt_list) > 6:
                num_iteration += 5
            elif len(agent.pvt_list) < 6:
                num_iteration -= 5

            # 1) 选取当前 agent 奖励前 10% 的样本做 warm-up
            elite_samples = []
            elite_rewards = []
            top_idx = np.argsort(agent.rewards)[-int(0.1 * len(agent.rewards)) :]
            elite_samples.extend([agent.states[k] for k in top_idx])
            elite_rewards.extend([agent.rewards[k] for k in top_idx])
            agent.warm_up_on_elite_samples(elite_samples, elite_rewards, epochs=4)

            # 2) 正式训练：每轮 train_step -> 生成候选 -> evaluate -> 回写样本
            for j in range(num_iteration):
                print(f"第一层，第{current_cid}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                agent.train_step()
                candidates = agent.generate_candidates_step(num_candidates=2)

                for c in candidates:
                    c = np.array(c)

                    passed, _, _, _, _ = self._fast_prescreen_candidate(
                        c, agent, stage=1, tag=f"[Stage1|Agent_{current_cid}]"
                    )
                    if not passed:
                        continue

                    avg, var, robust, _, pvt_y_pairs = agent.evaluate(c)
                    self.simulation_count += len(agent.pvt_list)

                    if robust <= 0.0:
                        print(
                            f"[训练入库跳过|robust<=0] [Stage1|Agent_{current_cid}] "
                            f"robust={float(robust):.6f}"
                        )
                        continue

                    agent.states.append(c)
                    paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode="mean")
                    self._append_progress_row(
                        1,
                        "candidate_evaluated",
                        tag=f"agent_{current_cid}",
                        avg=avg,
                        var=var,
                        robust=robust,
                        paper_score=paper_score,
                    )

                    # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag=f"[Stage1|Agent_{current_cid}]")
                    print(f"agent[{current_cid}]_samples: {len(self.original_agents[current_cid].states)}")

                    agent.rewards.append(float(robust))
                    if robust > best_reward:
                        best_reward = robust

                # candidates 清空，避免历史低质量候选持续干扰
                agent.candidates = []

            # 3) 将当前 agent 的样本迁移给下一组（高质量 + 低质量）
            if i < self.n_clusters - 1:
                next_cid = self.cluster_order[i + 1][0]
                new_agent = self.original_agents[next_cid]
                if not self.have_seed[next_cid]:
                    top_k = 60
                    self.transfer_samples_with_estimation(
                        source_agents=[agent],
                        target_agent=new_agent,
                        top_k=top_k,
                        stage=1,
                    )
                    print(f"对Agent_{next_cid}迁移{top_k}个高质量样本")

                    count_bad = 0
                    target_bad_count_per_agent = 50
                    floor_reward = -30.0

                    reward_np = np.array(agent.rewards)
                    bottom_indices = np.argsort(reward_np)[: int(target_bad_count_per_agent * 1.5)]
                    injected_count = 0

                    for idx in bottom_indices:
                        if (
                            agent.rewards[idx] < 0.0
                            and agent.rewards[idx] > floor_reward
                            and injected_count < target_bad_count_per_agent
                        ):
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

    def train_second_layer(self, steps_per_agent=30):
        """第二层：(1,2)合并，(3,4)合并，(0)保留并下拉。"""
        print("Original Agent begin to integrate")
        print("1,2合并")
        print(f"Agent_1_samples: {len(self.original_agents[1].states)}个")
        print(f"Agent_2_samples: {len(self.original_agents[2].states)}个")

        stage = 2
        merged_agent_firstone = self.merge_two_clusters(self.original_agents[1], self.original_agents[2], stage)
        self.merged_agents.append(merged_agent_firstone)

        print(f"Agent_3_samples: {len(self.original_agents[3].states)}个")
        print(f"Agent_4_samples: {len(self.original_agents[4].states)}个")

        merged_agent_secondone = self.merge_two_clusters(self.original_agents[3], self.original_agents[4], stage)
        self.merged_agents.append(merged_agent_secondone)

        print(f"Agent_0_samples: {len(self.original_agents[0].states)}")
        self.merged_agents.append(self.original_agents[0])

        # 最后一个只是原始 Agent_0 下拉，不在本层训练
        for i in range(len(self.merged_agents) - 1):
            num_iteration = steps_per_agent
            if len(self.merged_agents[i].pvt_list) > 15:
                num_iteration += 5
            elif len(self.merged_agents[i].pvt_list) < 10:
                num_iteration -= 5

            elite_samples = []
            elite_rewards = []
            # 选取当前 agent 奖励前 10% 的样本做 warm-up
            top_idx = np.argsort(self.merged_agents[i].rewards)[-int(0.1 * len(self.merged_agents[i].rewards)) :]
            elite_samples.extend([self.merged_agents[i].states[k] for k in top_idx])
            elite_rewards.extend([self.merged_agents[i].rewards[k] for k in top_idx])
            self.merged_agents[i].warm_up_on_elite_samples(elite_samples, elite_rewards, epochs=4)

            for j in range(num_iteration):
                print(f"第二层，第{i}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                self.merged_agents[i].train_step()
                candidates = self.merged_agents[i].generate_candidates_step(num_candidates=2)

                for c in candidates:
                    passed, _, _, _, _ = self._fast_prescreen_candidate(
                        c, self.merged_agents[i], stage=2, tag=f"[Stage2|MergedAgent_{i}]"
                    )
                    if not passed:
                        continue

                    avg, var, robust, _, pvt_y_pairs = self.merged_agents[i].evaluate(c)
                    self.simulation_count += len(self.merged_agents[i].pvt_list)

                    if robust <= 0.0:
                        print(
                            f"[训练入库跳过|robust<=0] [Stage2|MergedAgent_{i}] "
                            f"robust={float(robust):.6f}"
                        )
                        continue

                    paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode="mean")
                    self._append_progress_row(
                        2,
                        "candidate_evaluated",
                        tag=f"merged_agent_{i}",
                        avg=avg,
                        var=var,
                        robust=robust,
                        paper_score=paper_score,
                    )
                    
                    # 在子集中发现优质样本时，触发全 PVT 校验并记录到 CSV
                    self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag=f"[Stage2|MergedAgent_{i}]")
                    self.merged_agents[i].states.append(c)
                    self.merged_agents[i].rewards.append(float(robust))

            self.merged_agents[i].candidates = []

    def train_last_layer(self, steps_per_agent=20):
        """最后一层：3合1。"""
        stage = 3
        self.last_agent = self.merge_three_clusters(
            self.merged_agents[0], self.merged_agents[1], self.merged_agents[2], stage
        )

        elite_samples = []
        elite_rewards = []
        # 选取当前 agent 奖励前 10% 的样本做 warm-up
        top_idx = np.argsort(self.last_agent.rewards)[-int(0.1 * len(self.last_agent.rewards)) :]
        elite_samples.extend([self.last_agent.states[i] for i in top_idx])
        elite_rewards.extend([self.last_agent.rewards[i] for i in top_idx])
        self.last_agent.warm_up_on_elite_samples(elite_samples, elite_rewards, epochs=4)

        for count in range(steps_per_agent):
            self.last_agent.train_step()
            candidates = self.last_agent.generate_candidates_step(num_candidates=2)
            print(f"最后一层，第{count}轮,最大训练轮次：{steps_per_agent}")

            # 评估所有候选样本
            for c in candidates:
                passed, _, _, _, _ = self._fast_prescreen_candidate(
                    c, self.last_agent, stage=3, tag="[Stage3|LastAgent]"
                )
                if not passed:
                    continue

                avg, var, robust, _, pvt_y_pairs = self.last_agent.evaluate(c)
                self.simulation_count += len(self.last_agent.pvt_list)

                if robust <= 0.0:
                    print(
                        f"[训练入库跳过|robust<=0] [Stage3|LastAgent] "
                        f"robust={float(robust):.6f}"
                    )
                    continue

                paper_score = self._compute_paper_score_from_pairs(pvt_y_pairs, aggregate_mode="mean")
                self._append_progress_row(
                    3,
                    "candidate_evaluated",
                    tag="last_agent",
                    avg=avg,
                    var=var,
                    robust=robust,
                    paper_score=paper_score,
                )

                self.last_agent.states.append(c)
                self.last_agent.rewards.append(float(robust))

                # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag="[Stage3|LastAgent]")

            self.last_agent.candidates = []

        print("最后层验证跳过(Validation_set为空)")

    def run(self):
        self._append_progress_row(0, "run_start", tag="coordinator")
        t0 = time.time()
        
        print("开始训练")

        self.train_first_layer(30)
        self.train_second_layer(30)
        self.train_last_layer(40)

        print(f"总时间：{time.time() - t0}")


if __name__ == "__main__":
    sys.stdout = Logger(LOG_FILE_PATH)
    print(f"日志文件路径: {LOG_FILE_PATH}")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")

    for seed in [9]:
        pipeline_start_time = time.time()
        np.random.seed(seed)
        random.seed(seed)

        dbx, initial_sampling_simulation_count = load_samples(seed)
        if dbx is None:
            print(f"load失败")
            bounds = generate_initial_bounds_vco()
            sampler = InitialSampling_DataSet(300, bounds, seed, pipeline_start_time)
            dbx = sampler.generate_initial_samples()
            initial_sampling_simulation_count = sampler.simulation_times
            save_samples(seed, dbx, initial_sampling_simulation_count)
        else:
            print(
                f"加载初始采样缓存 | 样本数={len(dbx)} | "
                f"初始采样仿真次数={initial_sampling_simulation_count}"
            )

        grouped_pvt_dict, center_result = load_results(seed)
        if grouped_pvt_dict is None or center_result is None:
            violation = Initial_Sampling_With_Constraint_Violation(dbx, seed, sample_size=5)
            grouped_pvt_dict, center_result = violation.violation_optimizer()
            save_results(seed, grouped_pvt_dict, center_result)

        print(f"grouped_pvt_dict:{grouped_pvt_dict}")
        print(f"center_result:{center_result}")

        bounds = generate_initial_bounds_vco()
        coordinator = Coordinator(
            initial_samples=dbx,
            grouped_pvt_dict=grouped_pvt_dict,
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
