# Coordinator.py
#倒二叉树结构（5-->3-->1）
import random
import numpy as np
import torch
import pickle
import os
import time
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from A2C_Network_foldedcascode import (
    RobustA2CAgent,
    FAIL_Y_EXCEPTION,
    meets_official_specs,
)
from generate_foldedcascode import generate_initial_bounds_foldedcascode  #Folded cascode
from new_method_sampling_foldedcascode import InitialSampling_DataSet
from Initial_sample_violation_foldedcascode import Initial_Sampling_With_Constraint_Violation
import A2C_Network_foldedcascode
from simulation_tracker import (
    POWER_TARGET_UW,
    FINAL_CONSTRAINTS,
    check_full_pvt_coverage,
    compute_config_id,
    get_tracker,
    is_failed_result,
    is_full_pvt_feasible,
    reset_tracker,
)
from progress_recorder import record_progress, reset_progress_recorder
import csv

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE_PATH = os.path.join(CURRENT_DIR, "log.txt")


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


# 缓存模式：
#   cold（默认，论文正式实验）：不恢复历史 Tracker 次数。
#   restored（调试/断点续跑）：配置指纹一致时可恢复。
# FOLDEDCASCODE_DISABLE_CACHE=1 时强制不读/不写 pkl（仍写 simulation_count CSV）。
def _env_cache_mode() -> str:
    mode = os.environ.get("FOLDEDCASCODE_CACHE_MODE", "cold").strip().lower()
    return mode if mode in ("cold", "restored") else "cold"


def _env_disable_cache() -> bool:
    return os.environ.get("FOLDEDCASCODE_DISABLE_CACHE", "0").strip() in (
        "1", "true", "True", "YES", "yes",
    )


#=======================================全局=============================================
VDD_MAP = {0: 3.20, 1: 3.30, 2: 3.40}
SAVE_DIRECTORY = os.path.join(CURRENT_DIR, "initial_sampling", "save_data")
RESULT_DIRECTORY = os.path.join(CURRENT_DIR, "my_model_results")

os.makedirs(SAVE_DIRECTORY, exist_ok=True)
os.makedirs(RESULT_DIRECTORY, exist_ok=True)


def save_samples(seed, dbx, initial_sampling_simulation_count=0, tracker_snapshot=None, config_id=None):
    """保留初始化采样结果 + SimulationTracker 快照。"""
    if _env_disable_cache():
        print("[cache] FOLDEDCASCODE_DISABLE_CACHE=1，跳过 save_samples")
        return
    filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_dbx_seed_{seed}.pkl")
    with open(filename, "wb") as f:
        pickle.dump(
            {
                "dbx": dbx,
                "initial_sampling_simulation_count": int(initial_sampling_simulation_count),
                "tracker_snapshot": tracker_snapshot,
                "config_id": config_id,
            },
            f,
        )


def load_samples(seed):
    """返回 (dbx, initial_sampling_simulation_count, tracker_snapshot, config_id)。"""
    filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_dbx_seed_{seed}.pkl")
    if not os.path.exists(filename):
        return None, 0, None, None

    with open(filename, "rb") as f:
        payload = pickle.load(f)

    if isinstance(payload, dict):
        return (
            payload.get("dbx"),
            int(payload.get("initial_sampling_simulation_count", 0)),
            payload.get("tracker_snapshot"),
            payload.get("config_id"),
        )
    return payload, 0, None, None


def save_results(seed, grouped_result, center_result, tracker_snapshot=None, config_id=None):
    """保存分组/中心结果及 Tracker 快照。"""
    if _env_disable_cache():
        print("[cache] FOLDEDCASCODE_DISABLE_CACHE=1，跳过 save_results")
        return
    if not os.path.exists(SAVE_DIRECTORY):
        os.makedirs(SAVE_DIRECTORY, exist_ok=True)

    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_sim_tracker_seed_{seed}.pkl")

    with open(grouped_filename, 'wb') as f:
        pickle.dump(grouped_result, f)

    with open(center_filename, 'wb') as f:
        pickle.dump(center_result, f)

    if tracker_snapshot is not None:
        snap = dict(tracker_snapshot)
        if config_id is not None:
            snap["config_id"] = config_id
        with open(meta_filename, "wb") as f:
            pickle.dump(snap, f)


def load_results(seed):
    """返回 (grouped_result, center_result, tracker_snapshot)。"""
    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Foldedcascode_sim_tracker_seed_{seed}.pkl")

    if os.path.exists(grouped_filename) and os.path.exists(center_filename):
        with open(grouped_filename, 'rb') as f:
            grouped_result = pickle.load(f)
        with open(center_filename, 'rb') as f:
            center_result = pickle.load(f)
        tracker_snapshot = None
        if os.path.exists(meta_filename):
            with open(meta_filename, "rb") as f:
                tracker_snapshot = pickle.load(f)
        return grouped_result, center_result, tracker_snapshot
    return None, None, None


def build_run_config_id(
    seed,
    bounds,
    initial_sample_count=300,
    n_clusters=5,
    sampling_method_overrides=None,
):
    """稳定配置指纹：seed / bounds / 30-PVT / SPECS / 影响预采样的主要方法设置。

    仅纳入方法配置，不含运行时间与动态抽样结果。
    Prompt 2 若改高/低维预算或低维搜索策略，必须同步更新本指纹字段，
    以免旧缓存在 restored 模式下被当成新方法结果。
    """
    all_pvt = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(2)]
    bounds_list = bounds.tolist() if hasattr(bounds, "tolist") else list(bounds)

    # 与 InitialSampling_DataSet 当前方法对齐；改采样逻辑时务必同步改这里
    sampling_method = {
        "pure_lhs_method_version": "pure_lhs_batch_v1",
        "valid_sample_target": int(initial_sample_count),
        "mi_batch_size": 30,
        "mi_weights": [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 3.0],
        "mi_top_n_high_impact": 10,
        "prior_enabled": True,
        "seed_candidate_threshold": {
            "gain_min": 20.0,
            "gbw_min": 2.5,
            "pm_min": 25.0,
            "pm_max": 150.0,
            "power_max": 3000.0,
        },
        # 高维：Top-10 FoM 轮流基样本，high_search_budget 次仿真调用，约 10% 高影响维
        "high_dim_search_strategy": "local_top10_rotate_budget100_10pct_hi_step1_ratio0p001_v2",
        "high_search_budget": 100,
        # 低维：Top10 FoM + seed[:10] 去重轮流，low_search_budget 次调用，约 15% 低影响维（上限 4）
        "low_dim_search_strategy": "low_impact_div_top10_seed10_budget100_15pct_cap4_uniform10pct_v2",
        "low_search_budget": 100,
    }
    if sampling_method_overrides:
        sampling_method.update(dict(sampling_method_overrides))

    return compute_config_id(
        bounds=bounds_list,
        pvt_list=all_pvt,
        constraints=dict(FINAL_CONSTRAINTS),
        initial_sample_count=initial_sample_count,
        seed=seed,
        extra={
            "n_clusters": int(n_clusters),
            "POWER_TARGET_UW": float(POWER_TARGET_UW),
            "pipeline": "foldedcascode_coordinator_v1",
            "fom_definition": "single_corner_V_G_equal_weight_v1",
            "original_train_iteration": 50,
            "merged_train_iteration": 50,
            "final_train_iteration": 50,
            "pvt_count": 30,
            "sampling_method": sampling_method,
        },
    )


# Simulation_Count 口径（SimulationTracker，单位=设计×单PVT角的评估尝试）：
#   prior / initial_lhs / local_search / noise
#   + pvt_clustering + initial_injection + transfer_anchor
#   + stage1/2/3 + full_pvt_validation + verify
# 失败也计入；全 30 角点验证通常 +30。不得与旧 _add_sim_count 双重计数。
#
# spectre_retry_launches：同一次评估内 AHDL 额外 Spectre 启动（另列，≠主列）。
# ===================================Coodinator===============================================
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
        self.original_agents = [RobustA2CAgent(self.pvt_groupes[i],self.bounds,1) for i in range(self.n_clusters)]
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
        self.tracker = get_tracker()
        self.simulation_count = self.tracker.total_attempted_calls
        print(
            f"SimulationTracker 当前累计: {self.simulation_count} "
            f"(初始采样阶段合计={self.tracker.initial_sampling_count()}, "
            f"传入initial_sampling={self.initial_sampling_simulation_count})"
        )

        # 仅用于 FOLDCASCODE_mymodel_seed CSV：全 PVT 合格且功耗改善的候选筛选。
        # 与 ProgressRecorder.best_median_power（含不合格设计的全阶段历史最小功耗）相互独立。
        self.best_candidate_median_power = float('inf')
        self.candidate_counter = -1
        self.csv_path = os.path.join(RESULT_DIRECTORY, f"FOLDCASCODE_mymodel_seed_{seed}.csv")
        self.overall_start_time = (
            float(pipeline_start_time) if pipeline_start_time is not None else time.time()
        )

        # ----------------- 全PVT列表（用于发现优质样本后触发全PVT仿真） --------------------
        # 与 Initial_sample_violation.generate_PVT_conbination() 保持一致：5*3*2 = 30
        self.all_pvt_list = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(2)]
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

        self.inject_initial_samples()

    def _refresh_simulation_count(self):
        """与全局 SimulationTracker 同步 simulation_count。"""
        self.simulation_count = get_tracker().total_attempted_calls
        return self.simulation_count

    def save_simulation_count_csv(self):
        """写出 simulation_count_seed_{seed}.csv 与最新快照。

        final_best_metrics.best_median_power = 优质候选 CSV 口径
        （仅全 PVT 合格且功耗改善），不是进度 CSV 的全阶段 best。
        """
        tracker = get_tracker()
        if self.best_candidate_median_power < float("inf"):
            tracker.set_final_best_metrics(
                {"best_median_power": float(self.best_candidate_median_power)}
            )
        path = os.path.join(RESULT_DIRECTORY, f"simulation_count_seed_{self.seed}.csv")
        tracker.save_csv(path, seed=self.seed)
        latest = os.path.join(RESULT_DIRECTORY, "simulation_count.csv")
        tracker.save_csv(latest, seed=self.seed)
        return path

    def _checkpoint_tracker(self, label=""):
        try:
            path = self.save_simulation_count_csv()
            print(f"[SimulationTracker] checkpoint {label}: {path}")
        except Exception as e:
            print(f"[SimulationTracker] checkpoint 保存失败 ({label}): {e}")

    def _meets_good_sample(self, pvt_y_pairs):
        """判断是否为优质样本：正式 SPECS Gain>=40, GBW>=5, 55<=PM<=120, Power<=1000。"""
        ys = [y for _, y in pvt_y_pairs]
        return len(ys) > 0 and all(meets_official_specs(y) for y in ys)

    def _meets_final_csv_sample(self, pvt_y_pairs):
        return is_full_pvt_feasible(pvt_y_pairs, self.all_pvt_list)

    def _has_complete_pvt_coverage(self, pvt_y_pairs):
        return check_full_pvt_coverage(pvt_y_pairs, self.all_pvt_list)

    def _simulate_all_pvt(self, params, max_workers=10):
        """对全 30-PVT 真实仿真：计 30 次（并行也不合并）。

        稳健提交流程：先创建进程池，再对每个成功 submit 的任务 begin_call。
        """
        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)
        elif isinstance(params, np.ndarray):
            params = params.astype(np.float32)
        else:
            params = np.array(params, dtype=np.float32)

        params = params.flatten()
        phase = "full_pvt_validation"
        tracker = get_tracker()
        tracker.note_workers(max_workers)
        tracker.begin_full_pvt_check()

        call_index_by_pvt = {}
        pvt_y_pairs = []
        batch_completed = False

        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for pvt in self.all_pvt_list:
                    fut = executor.submit(
                        A2C_Network_foldedcascode._simulate_single_pvt, pvt, params, phase
                    )
                    call_index_by_pvt[pvt] = tracker.begin_call(phase)
                    futures[fut] = pvt

                for future in as_completed(futures):
                    pvt = futures[future]
                    spectre_retries = 0
                    try:
                        result = future.result()
                        if len(result) == 4:
                            _, y, failed, spectre_retries = result
                        elif len(result) == 3:
                            _, y, failed = result
                        else:
                            _, y = result
                            failed = is_failed_result(y)
                    except Exception as e:
                        print(f"仿真错误: {str(e)}")
                        y = list(FAIL_Y_EXCEPTION)
                        failed = True
                    tracker.finish_call(
                        failed=failed,
                        y=y,
                        call_id=call_index_by_pvt.get(pvt),
                        spectre_retries=spectre_retries,
                    )
                    pvt_y_pairs.append((pvt, y))

            if len(pvt_y_pairs) == len(self.all_pvt_list):
                tracker.complete_full_pvt_check(feasible=False)
                batch_completed = True
        except Exception as e:
            print(f"[full_pvt_validation] 批次异常（不记 completed）: {e}")
            finished_pvts = {p for p, _ in pvt_y_pairs}
            for pvt, cid in call_index_by_pvt.items():
                if pvt not in finished_pvts:
                    tracker.finish_call(failed=True, call_id=cid)
            raise
        finally:
            if not batch_completed and len(pvt_y_pairs) == len(self.all_pvt_list):
                pass

        pvt_y_pairs.sort(key=lambda t: t[0])
        self._refresh_simulation_count()
        # 全 30 角点批次：计数通常 +30，进度 CSV 只写一行（父进程）
        record_progress(
            "full_pvt_validation",
            pvt_y_pairs,
            expected_pvts=self.all_pvt_list,
        )
        return pvt_y_pairs

    def _register_full_pvt_feasibility(self, pvt_y_pairs, tag=""):
        tracker = get_tracker()
        if not self._meets_final_csv_sample(pvt_y_pairs):
            return False
        tracker.record_full_pvt_feasible()
        is_first = tracker.mark_first_feasible()
        if is_first:
            snap = tracker.to_dict()
            print(
                f"✅ 首次全PVT可行设计确认 {tag} | "
                f"first_feasible_call={snap['first_feasible_call']} | "
                f"first_feasible_time={snap['first_feasible_time_seconds']:.2f}s"
            )
        return True

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        """将当前优质样本(全PVT)写入CSV，并更新 best_candidate_median_power。"""
        ys = [y for _, y in pvt_y_pairs]
        if len(ys) == 0:
            return

        powers = [y[3] for y in ys]
        median_power = float(np.median(powers))
        current_running_time = get_tracker().elapsed_seconds()

        if median_power < self.best_candidate_median_power:
            self.candidate_counter += 1
            self.best_candidate_median_power = median_power
            get_tracker().set_final_best_metrics(
                {"best_median_power": float(self.best_candidate_median_power)}
            )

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
                        'Simulation_Count',
                        'Running_Time_seconds', 'best_median_power'
                    ])
                self._refresh_simulation_count()
                for pvt, y in pvt_y_pairs:
                    writer.writerow([
                        self.candidate_counter,
                        pvt,
                        y[0], y[1], y[2], y[3],
                        self.simulation_count,
                        f"{current_running_time:.2f}",
                        self.best_candidate_median_power
                    ])

            print(f"🎉 {tag} Candidate {self.candidate_counter} | "
                f"Power中位数: {median_power:.2f} | "
                f"仿真次数: {self.simulation_count} | "
                f"运行时间: {current_running_time/60:.1f} min")

    def _maybe_full_pvt_and_log(self, current_pvt_y_pairs, params, tag="", stage=None):
        """在当前PVT子集上发现优质样本后，触发一次全PVT仿真并记录。

        进度行由 evaluate / _simulate_all_pvt 写入；此处不再写额外进度行。
        若当前子集已是完整 30 角点，不再重复仿真，也不重复写进度行。
        """
        if not self._meets_good_sample(current_pvt_y_pairs):
            return

        print("!!!!!!!!!!!!!!!!!发现优质样本(当前PVT子集合规)!!!!!!!!!!!!!!!!!!")
        print(f"当前对{len(current_pvt_y_pairs)}个PVT条件进行仿真")

        tracker = get_tracker()
        if not self._has_complete_pvt_coverage(current_pvt_y_pairs):
            print("触发对全部PVT条件仿真")
            full_pvt_y_pairs = self._simulate_all_pvt(params)
        else:
            tracker.begin_full_pvt_check()
            tracker.complete_full_pvt_check(feasible=False)
            full_pvt_y_pairs = current_pvt_y_pairs

        if self._register_full_pvt_feasibility(full_pvt_y_pairs, tag=tag):
            self._save_good_candidate_to_csv(full_pvt_y_pairs, tag=tag)
            self._checkpoint_tracker(label=f"first_or_feasible|{tag}")
        else:
            print(
                "⚠️ 该样本在全PVT下未全部满足"
                "(Gain>=40, GBW>=5, 55<=PM<=120, Power<=1000)，不写入CSV。"
            )

    def transfer_samples_with_estimation(self,source_agents,target_agent,top_k=60,min_reward_threshold=-3.0,stage=0):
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
                _, _, real_robust, _, pvt_y_pairs = target_agent.evaluate(
                    anchor['state'], phase="transfer_anchor"
                )
                self._refresh_simulation_count()

                if stage in [1, 2, 3]:
                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs,
                        anchor['state'],
                        tag=f"[Anchor|stage={stage}]",
                        stage=stage,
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
        select_num = min(top_k, len(estimated_candidates))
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
        print(f"最容易的cluster编号：{easy_idx}")
        current_datasets = random.sample(self.initial_samples, min(100, len(self.initial_samples)))
        print(f"给Agent_{easy_idx}注入{len(current_datasets)}个初始样本")
        count = 0
        for x in current_datasets:
            x = x[1:]

            # 注入阶段仅做一次评估；计数 phase=initial_injection（勿用 stage1）
            avg, var, robust, _, pvt_y_pairs = self.original_agents[easy_idx].evaluate(
                x, phase="initial_injection"
            )
            self._refresh_simulation_count()

            # 若任一PVT下 gain 或 gbw 或 pm <= 0，则直接丢弃
            bad_basic_metric = any((y[0] <= 0 or y[1] <= 0 or y[2] <= 0) for _, y in pvt_y_pairs)
            if bad_basic_metric:
                print(f"[注入丢弃|基础指标<=0] robust={robust:.6f}")
                continue

            # 注入阶段：robust <= -3 才丢弃
            if robust <= -3:
                print(f"[注入丢弃|robust<=-3] robust={robust:.6f}")
                continue

            self.original_agents[easy_idx].states.append(x.copy())
            self.original_agents[easy_idx].rewards.append(robust)

            count += 1
            print(f"当前已注入：{count}个样本 | 累计仿真={self.simulation_count}")

        self.have_seed[easy_idx] = True
        print(f"初始样本成功注入！cluster_{easy_idx}实际注入{count}个样本")


    def merge_two_clusters(self,agent1:RobustA2CAgent,agent2:RobustA2CAgent,stage):
        """合并两个cluster,包括样本数据和pvt"""
        #merged_pvt = agent1.pvt_list + agent2.pvt_list
        merged_pvt = list(set(agent1.pvt_list + agent2.pvt_list))  # 去重
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        new_agent = RobustA2CAgent(merged_pvt,self.bounds,stage)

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

        new_agent = RobustA2CAgent(merged_pvt,self.bounds,stage)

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

            for j in range(num_iteration):
                print(f"第一层，第{current_cid}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                agent.train_step()
                candidates = agent.generate_candidates_step(num_candidates=2)
                if candidates is None or len(candidates) == 0:
                    print(f"Agent_{current_cid}当前可用状态不足，跳过本轮候选生成")
                    continue
                for c in candidates:
                    c = np.array(c)

                    # 候选先做快速筛选（计数走 stage1，与正式评估同阶段）
                    f_avg, f_var, f_robust, _, pvt_y_pairs_fast = agent.evaluate_fast_screen(
                        c, phase="stage1"
                    )
                    fast_noise_bad = any((y[3] > agent.fast_noise_threshold) for _, y in pvt_y_pairs_fast)
                    if f_robust <= agent.fast_robust_threshold or fast_noise_bad:
                        continue

                    avg, var, robust, _, pvt_y_pairs = agent.evaluate(c, phase="stage1")
                    self._refresh_simulation_count()

                    # robust 太差直接跳过入库，避免污染样本
                    if robust <= -3:
                        print(f"[Stage1][Agent_{current_cid}] 候选未入库: robust={robust:.4f} <= -3")
                        continue

                    before_n = len(agent.states)
                    agent.states.append(c)

                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs, c, tag=f"[Stage1|Agent_{current_cid}]", stage=1
                    )
                    agent.rewards.append(robust)
                    print(
                        f"[Stage1][Agent_{current_cid}] 候选已入库: "
                        f"states {before_n}->{len(agent.states)}, reward={robust:.4f}"
                    )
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
        """按 cluster_order（易→难）合并第1+2、第4+5，保留第3不变拉下。"""
        ordered_cluster_ids = [cid for cid, _ in self.cluster_order]
        if len(ordered_cluster_ids) < 5:
            raise ValueError(
                f"train_second_layer 需要至少 5 个 cluster，收到 {len(ordered_cluster_ids)}"
            )

        s0, s1, s2, s3, s4 = ordered_cluster_ids[:5]
        print(f"Original Agent begin to integrate (by difficulty rank)")
        print(
            f"难度排名合并: ({s0},{s1}) | ({s3},{s4}) | 保留 {s2} | "
            f"ordered={ordered_cluster_ids}"
        )

        stage = 2

        print(f"Agent_{s0}_samples: {len(self.original_agents[s0].states)}个")
        print(f"Agent_{s1}_samples: {len(self.original_agents[s1].states)}个")
        merged_agent_firstone = self.merge_two_clusters(
            self.original_agents[s0], self.original_agents[s1], stage
        )
        self.merged_agents.append(merged_agent_firstone)

        print(f"Agent_{s3}_samples: {len(self.original_agents[s3].states)}个")
        print(f"Agent_{s4}_samples: {len(self.original_agents[s4].states)}个")
        merged_agent_secondone = self.merge_two_clusters(
            self.original_agents[s3], self.original_agents[s4], stage
        )
        self.merged_agents.append(merged_agent_secondone)

        print(f"Agent_{s2}_samples: {len(self.original_agents[s2].states)} (保留)")
        self.merged_agents.append(self.original_agents[s2])

        for i in range(len(self.merged_agents)-1):   #最后一个不用训练，没变化

            num_iteration = steps_per_agent
            if len(self.merged_agents[i].pvt_list) > 15:
                num_iteration += 5
            elif len(self.merged_agents[i].pvt_list) < 10:
                num_iteration -= 5

            for j in range(num_iteration):
                print(f"第二层，第{i}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                self.merged_agents[i].train_step()
                candidates = self.merged_agents[i].generate_candidates_step(num_candidates=3)
                num_to_select = min(2, len(candidates))
                selected_candidates = random.sample(candidates,num_to_select)
                for c in selected_candidates:
                    avg, var, robust, _, pvt_y_pairs = self.merged_agents[i].evaluate(
                        c, phase="stage2"
                    )
                    self._refresh_simulation_count()

                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs, c, tag=f"[Stage2|MergedAgent_{i}]", stage=2
                    )
                    before_n = len(self.merged_agents[i].states)
                    self.merged_agents[i].states.append(c)
                    self.merged_agents[i].rewards.append(robust)
                    print(
                        f"[Stage2][MergedAgent_{i}] 候选已入库: "
                        f"states {before_n}->{len(self.merged_agents[i].states)}, "
                        f"reward={robust:.4f}"
                    )

            self.merged_agents[i].candidates = []

    def train_last_layer(self,steps_per_agent=20):
        """3合1"""

        stage = 3
        
        # a_temp = self.merge_twclusters(self.merged_agents[0],self.merged_agents[1],stage)
        # self.last_agent = self.merge_two_clusters(a_temp,self.merged_agents[2],stage)   #最后一层合并完成
        self.last_agent = self.merge_three_clusters(self.merged_agents[0],self.merged_agents[1],self.merged_agents[2],stage)
        for count in range(steps_per_agent):
            self.last_agent.train_step()
            candidates = self.last_agent.generate_candidates_step(num_candidates=3)
            print(f"最后一层，第{count}轮,最大训练轮次：{steps_per_agent}")
            num_to_select = min(2, len(candidates))
            selected_candidates = random.sample(candidates,num_to_select)
            for c in selected_candidates:
                avg, var, robust, _, pvt_y_pairs = self.last_agent.evaluate(
                    c, phase="stage3"
                )
                self._refresh_simulation_count()
                before_n = len(self.last_agent.states)
                self.last_agent.states.append(c)
                self.last_agent.rewards.append(robust)
                print(
                    f"[Stage3][LastAgent] 候选已入库: "
                    f"states {before_n}->{len(self.last_agent.states)}, reward={robust:.4f}"
                )

                self._maybe_full_pvt_and_log(
                    pvt_y_pairs, c, tag="[Stage3|LastAgent]", stage=3
                )

            self.last_agent.candidates = []

        # 进行验证（Validation_set 非空时；计数 phase=verify）
        for verification_unit in self.Validation_set:
            self.last_agent.verify(verification_unit, phase="verify")
            self._refresh_simulation_count()

    def run(self):
        start_time = time.time()
        print(f"开始训练")
        original_train_iteration = 50
        merged_train_iteration = 50
        final_train_iteration = 50
        tracker = get_tracker()
        raised = None

        try:
            self.train_first_layer(original_train_iteration)
            self._checkpoint_tracker(label="after_stage1")
            self.train_second_layer(merged_train_iteration)
            self._checkpoint_tracker(label="after_stage2")
            self.train_last_layer(final_train_iteration)
            self._checkpoint_tracker(label="after_stage3")

            if tracker.first_feasible_call is not None:
                tracker.set_termination_reason("first_feasible_found")
            else:
                tracker.set_termination_reason("training_completed_no_feasible")
        except KeyboardInterrupt as e:
            raised = e
            tracker.set_termination_reason("keyboard_interrupt")
            print("[run] KeyboardInterrupt — 保存 Tracker 后重新抛出")
        except Exception as e:
            raised = e
            tracker.set_termination_reason("exception")
            print(f"[run] 异常: {type(e).__name__}: {e} — 保存 Tracker 后重新抛出")
        finally:
            endtime = time.time()
            try:
                self._refresh_simulation_count()
                csv_path = self.save_simulation_count_csv()
                snap = tracker.to_dict()
                print(
                    f"[SimulationTracker] seed={self.seed} | "
                    f"total={snap['total_attempted_calls']} failed={snap['failed_calls']} | "
                    f"retry={snap['retry_calls']} | "
                    f"spectre_retries={snap['spectre_retry_launches']} | "
                    f"first_feasible_call={snap['first_feasible_call']} | "
                    f"full_pvt_checks={snap['full_pvt_checks_attempted']}/"
                    f"{snap['full_pvt_checks_completed']}/"
                    f"{snap['full_pvt_checks_feasible']} | "
                    f"termination={snap['termination_reason']} | "
                    f"csv={csv_path}"
                )
                print(f"phase_calls: {snap['phase_calls']}")
                print(f"总时间：{endtime - start_time}")
                print(f"Simulation_Count(累计评估尝试): {self.simulation_count}")
            except Exception as save_err:
                print(f"[run] finally 保存失败: {save_err}")

        if raised is not None:
            raise raised

def _restore_tracker_for_cached_prefix(
    *,
    samples_from_cache,
    snap_samples,
    initial_sampling_simulation_count,
    clustering_from_cache,
    snap_cluster,
    expected_config_id=None,
    cache_mode="cold",
):
    """从 pkl 快照恢复前置阶段仿真次数（仅 restored 模式）。

    cold：不恢复历史次数。旧缓存无可信快照时不得把 CSV 称为完整端到端调用数；
    不得伪造漏掉的聚类/注入次数。
    """
    tracker = get_tracker()

    if cache_mode == "cold":
        tracker.set_meta(cache_mode="cold", config_id=expected_config_id)
        print(
            "[SimulationTracker] cold 模式：不恢复历史 Tracker 次数；"
            "正式论文统计请确保前置阶段重新运行或 FOLDEDCASCODE_DISABLE_CACHE=1。"
        )
        return "cold"

    if samples_from_cache and clustering_from_cache and snap_cluster:
        status = tracker.restore(
            snap_cluster,
            keep_start_time=True,
            restore_runtime=True,
            expected_config_id=expected_config_id,
            allow_legacy=False,
        )
        if status == "ok":
            print(
                f"[SimulationTracker] restored：已从聚类缓存恢复 | "
                f"total={tracker.total_attempted_calls} | "
                f"prefix_runtime={tracker.prefix_runtime_seconds:.2f}s"
            )
        elif status == "legacy":
            print(
                "[SimulationTracker] legacy 缓存无 config_id，拒绝用于 restored 统计；"
                "请 cold 重跑或删除旧 pkl。"
            )
        elif status == "mismatch":
            print(
                "[SimulationTracker] 配置指纹不匹配，拒绝恢复；"
                "将按 cold 口径继续（次数从当前累计）。"
            )
            tracker.set_meta(cache_mode="cold", config_id=expected_config_id)
        return status

    if samples_from_cache:
        if snap_samples:
            status = tracker.restore(
                snap_samples,
                keep_start_time=True,
                restore_runtime=True,
                expected_config_id=expected_config_id,
                allow_legacy=False,
            )
            if status == "ok":
                print(
                    f"[SimulationTracker] restored：已从初始采样缓存恢复 | "
                    f"total={tracker.total_attempted_calls}"
                )
            return status
        if initial_sampling_simulation_count > 0:
            print(
                "[SimulationTracker] 旧版初始采样缓存无 config_id/明细，"
                "restored 模式拒绝静默回退记账；请 cold 重跑。"
            )
            tracker.set_meta(cache_mode="cold", config_id=expected_config_id)
            return "legacy"
        print(
            "[SimulationTracker] 警告：初始采样来自缓存但无仿真次数快照，"
            "前置阶段计数可能偏少；本次 CSV 不可称为完整端到端调用数。"
        )
        tracker.set_meta(time_comparable=False)
        return "empty"

    if clustering_from_cache and not (samples_from_cache and snap_cluster):
        print(
            "[SimulationTracker] 警告：PVT聚类来自缓存但未能恢复 pvt_clustering 计数"
            "（缺快照；理论上约 30×5=150）。"
            "不得伪造漏计次数；建议删除对应 grouped/center/sim_tracker pkl 后重跑聚类。"
        )
        tracker.set_meta(time_comparable=False)
    return "empty"


def _save_tracker_best_effort(seed, label=""):
    """异常路径下尽最大可能保存 Tracker CSV。"""
    try:
        tracker = get_tracker()
        path = os.path.join(RESULT_DIRECTORY, f"simulation_count_seed_{seed}.csv")
        tracker.save_csv(path, seed=seed)
        latest = os.path.join(RESULT_DIRECTORY, "simulation_count.csv")
        tracker.save_csv(latest, seed=seed)
        print(f"[SimulationTracker] best-effort save ({label}): {path}")
    except Exception as e:
        print(f"[SimulationTracker] best-effort save 失败 ({label}): {e}")


if __name__ == "__main__":
    sys.stdout = Logger(LOG_FILE_PATH)
    print(f"日志文件路径: {LOG_FILE_PATH}")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")

    cache_mode = _env_cache_mode()
    disable_cache = _env_disable_cache()
    print(f"[cache] FOLDEDCASCODE_CACHE_MODE={cache_mode} | DISABLE_CACHE={disable_cache}")

    for seed in [9]:  #（0,10）
        pipeline_start_time = time.time()
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        raised = None

        tracker = reset_tracker(start_time=pipeline_start_time)
        # 进度 CSV 必须在初始采样前创建，覆盖 prior / LHS / 聚类等前置仿真
        progress_csv_path = os.path.join(
            RESULT_DIRECTORY, f"FOLDCASCODE_progress_seed_{seed}.csv"
        )
        reset_progress_recorder(seed=seed, csv_path=progress_csv_path)
        print(f"[progress] 已创建 {progress_csv_path}")

        bounds = generate_initial_bounds_foldedcascode()
        config_id = build_run_config_id(
            seed, bounds, initial_sample_count=300, n_clusters=5
        )
        tracker.set_meta(
            config_id=config_id,
            cache_mode=cache_mode,
            pvt_count=30,
            time_comparable=True,
        )
        print(f"[config] seed={seed} config_id={config_id}")

        try:
            samples_from_cache = False
            dbx = None
            initial_sampling_simulation_count = 0
            snap_samples = None

            # cold（默认/论文）：不读缓存，前置阶段全部重跑。
            # restored：可读缓存并在 config_id 一致时恢复 Tracker。
            # FOLDEDCASCODE_DISABLE_CACHE=1：强制等同 cold（不读不写 pkl）。
            allow_read_cache = (cache_mode == "restored") and (not disable_cache)
            if allow_read_cache:
                dbx, initial_sampling_simulation_count, snap_samples, _cfg = load_samples(seed)
                samples_from_cache = dbx is not None
            else:
                print(
                    f"[cache] seed={seed} 使用 cold 口径：跳过样本缓存读取，"
                    f"将重新运行初始采样（FOLDEDCASCODE_CACHE_MODE={cache_mode}, "
                    f"DISABLE={disable_cache}）"
                )

            if not samples_from_cache:
                print(f"重新进行初始采样 | seed={seed}")
                sampler = InitialSampling_DataSet(300, bounds, seed, pipeline_start_time)
                dbx = sampler.generate_initial_samples()
                initial_sampling_simulation_count = sampler.simulation_times
                if not dbx:
                    print(f"错误：seed={seed} 初始采样未返回任何样本，跳过本 seed")
                    tracker.set_termination_reason("initial_sampling_empty")
                    _save_tracker_best_effort(seed, "initial_sampling_empty")
                    continue
                save_samples(
                    seed,
                    dbx,
                    initial_sampling_simulation_count,
                    tracker_snapshot=get_tracker().to_dict(),
                    config_id=config_id,
                )
                print(
                    f"初始采样完成并缓存 | 样本数={len(dbx)} | "
                    f"初始采样仿真次数={initial_sampling_simulation_count}"
                )
                _save_tracker_best_effort(seed, "after_initial_sampling")
            else:
                print(
                    f"加载初始采样缓存 | 样本数={len(dbx)} | "
                    f"初始采样仿真次数={initial_sampling_simulation_count} | "
                    f"cache_mode={cache_mode}"
                )

            if not dbx:
                print(f"错误：seed={seed} 无可用初始样本（dbx 为空），跳过本 seed")
                tracker.set_termination_reason("initial_sampling_empty")
                _save_tracker_best_effort(seed, "empty_dbx")
                continue

            grouped_result, center_result, snap_cluster = (None, None, None)
            clustering_from_cache = False
            if allow_read_cache:
                grouped_result, center_result, snap_cluster = load_results(seed)
                clustering_from_cache = (
                    grouped_result is not None and center_result is not None
                )

            if not clustering_from_cache:
                _restore_tracker_for_cached_prefix(
                    samples_from_cache=samples_from_cache,
                    snap_samples=snap_samples,
                    initial_sampling_simulation_count=initial_sampling_simulation_count,
                    clustering_from_cache=False,
                    snap_cluster=None,
                    expected_config_id=config_id,
                    cache_mode=cache_mode,
                )
                violation_calculator = Initial_Sampling_With_Constraint_Violation(
                    dbx, seed, 5
                )
                grouped_result, center_result = violation_calculator.violation_optimizer()
                save_results(
                    seed,
                    grouped_result,
                    center_result,
                    tracker_snapshot=get_tracker().to_dict(),
                    config_id=config_id,
                )
                print(
                    f"PVT聚类完成并缓存 | tracker.total={get_tracker().total_attempted_calls}"
                )
                _save_tracker_best_effort(seed, "after_pvt_clustering")
            else:
                status = _restore_tracker_for_cached_prefix(
                    samples_from_cache=samples_from_cache,
                    snap_samples=snap_samples,
                    initial_sampling_simulation_count=initial_sampling_simulation_count,
                    clustering_from_cache=True,
                    snap_cluster=snap_cluster,
                    expected_config_id=config_id,
                    cache_mode=cache_mode,
                )
                print(
                    f"加载PVT聚类缓存 | restore_status={status} | "
                    f"tracker.total={get_tracker().total_attempted_calls}"
                )

            print(f"grouped_result:{grouped_result}")
            print(f"center_result:{center_result}")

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

        except KeyboardInterrupt as e:
            raised = e
            get_tracker().set_termination_reason("keyboard_interrupt")
            print(f"Seed_{seed}: KeyboardInterrupt")
        except Exception as e:
            raised = e
            get_tracker().set_termination_reason("exception")
            print(f"Seed_{seed}: 异常 {type(e).__name__}: {e}")
        finally:
            end_time = time.time()
            _save_tracker_best_effort(seed, "pipeline_finally")
            snap = get_tracker().to_dict()
            print(
                f"Seed_{seed}: SimulationTracker 终态 | {snap}"
            )
            print(
                f"Seed_{seed}: 全流程 running time : "
                f"{get_tracker().elapsed_seconds():.2f}秒 "
                f"(wall={end_time - pipeline_start_time:.2f}s) "
                f"(含初始采样/PVT聚类/inject/run)"
            )

        if raised is not None:
            raise raised
