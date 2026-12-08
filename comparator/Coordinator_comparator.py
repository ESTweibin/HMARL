import os
import csv
import sys
import time
import pickle
import random
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

import A2C_Network_comparator as A2C_Network
from A2C_Network_comparator import (
    RobustA2CAgent,
    SPECS,
    calculate_reward,
    FOMCalculator,
    is_failed_result,
)
from generate_comparator import generate_initial_bounds_comparator
from new_method_sampling_comparator import InitialSampling_DataSet
from Initial_sample_violation_comparator import Initial_Sampling_With_Constraint_Violation
from progress_recorder import record_progress, reset_progress_recorder
from simulation_tracker import (
    FINAL_CONSTRAINTS,
    FAIL_Y_EXCEPTION,
    check_full_pvt_coverage,
    compute_config_id,
    get_tracker,
    is_full_pvt_feasible,
    reset_tracker,
    run_spectre_simulation,
)


# 缓存模式：
#   cold（默认，论文正式实验）：不恢复历史 Tracker 次数；次数与时间同属本次完整运行。
#   restored（调试/断点续跑）：配置指纹一致时可恢复历史次数与 prefix 运行时间。
# COMPARATOR_DISABLE_CACHE=1 时强制不读/不写 pkl 缓存（仍写 simulation_count CSV）。
def _env_cache_mode() -> str:
    mode = os.environ.get("COMPARATOR_CACHE_MODE", "cold").strip().lower()
    return mode if mode in ("cold", "restored") else "cold"


def _env_disable_cache() -> bool:
    return os.environ.get("COMPARATOR_DISABLE_CACHE", "0").strip() in ("1", "true", "True", "YES", "yes")


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIRECTORY = os.path.join(CURRENT_DIR, "initial_sampling", "save_data")
RESULT_DIRECTORY = os.path.join(CURRENT_DIR, "my_model_results")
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


def save_samples(seed, dbx, initial_sampling_simulation_count=0, tracker_snapshot=None, config_id=None):
    if _env_disable_cache():
        print("[cache] COMPARATOR_DISABLE_CACHE=1，跳过 save_samples")
        return
    filename = os.path.join(SAVE_DIRECTORY, f"Comparator_dbx_seed_{seed}.pkl")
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
    filename = os.path.join(SAVE_DIRECTORY, f"Comparator_dbx_seed_{seed}.pkl")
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


def save_results(seed, grouped_pvt_dict, center_result, tracker_snapshot=None, config_id=None):
    if _env_disable_cache():
        print("[cache] COMPARATOR_DISABLE_CACHE=1，跳过 save_results")
        return
    group_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_sim_tracker_seed_{seed}.pkl")
    with open(group_filename, "wb") as f:
        pickle.dump(grouped_pvt_dict, f)
    with open(center_filename, "wb") as f:
        pickle.dump(center_result, f)
    if tracker_snapshot is not None:
        snap = dict(tracker_snapshot)
        if config_id is not None:
            snap["config_id"] = config_id
        with open(meta_filename, "wb") as f:
            pickle.dump(snap, f)


def load_results(seed):
    """返回 (grouped_pvt_dict, center_result, tracker_snapshot)。"""
    group_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_grouped_results_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Comparator_sim_tracker_seed_{seed}.pkl")
    if os.path.exists(group_filename) and os.path.exists(center_filename):
        with open(group_filename, "rb") as f:
            grouped = pickle.load(f)
        with open(center_filename, "rb") as f:
            center = pickle.load(f)
        tracker_snapshot = None
        if os.path.exists(meta_filename):
            with open(meta_filename, "rb") as f:
                tracker_snapshot = pickle.load(f)
        return grouped, center, tracker_snapshot
    return None, None, None


def build_run_config_id(seed, bounds, initial_sample_count=300, n_clusters=5):
    """稳定配置指纹，覆盖会影响仿真次数/行为的关键项。"""
    all_pvt = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(3)]
    bounds_list = bounds.tolist() if hasattr(bounds, "tolist") else list(bounds)
    return compute_config_id(
        bounds=bounds_list,
        pvt_list=all_pvt,
        constraints=dict(FINAL_CONSTRAINTS),
        initial_sample_count=initial_sample_count,
        seed=seed,
        extra={
            "n_clusters": int(n_clusters),
            "pipeline": "comparator_coordinator_v2",
            "fom_definition": "single_corner_offset_power_noise_v1",
            "original_train_iteration": 30,
            "merged_train_iteration": 30,
            "final_train_iteration": 40,
            "pvt_count": 45,
        },
    )


# 整个 comparator 优化流程的核心协调者，负责：
# 1) 管理不同 PVT 组合的分组和训练顺序
# 2) 维护每个阶段的 A2C agent，并在阶段间进行样本迁移
# 3) 监控训练过程中的约束满足情况，并在发现优质候选时触发全 PVT 验证和结果记录
# 4) 最终输出优化结果到 CSV 文件，供后续分析使用
#
# CSV Simulation_Count 口径（SimulationTracker，单位=设计×单PVT角的 Spectre 调用）：
#   prior / initial_lhs / local_search / noise
#   + pvt_clustering + initial_injection + fast_prescreen + transfer_anchor
#   + stage1/2/3 + full_pvt_validation
# 失败与重试均计入 total_attempted_calls；并行全PVT仍按角点数计。
# 正式论文实验默认 cold：不把旧缓存次数当作本次真实耗时。
#
# Running_Time_seconds / Elapsed_seconds 口径：
#   从 __main__ 每个 seed 流程起点（pipeline_start_time）起算；restored 模式可恢复 prefix。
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
        # 注意：Agent 不需要 VDD 参数，所以传入 bounds 时跳过 index 0的 VDD 占位符
        agent_bounds = self.bounds[1:]  # strip fixed VDD
        self.original_agents = [RobustA2CAgent(self.pvt_groupes[i], agent_bounds, 1) for i in range(self.n_clusters)]
        self.merged_agents = []
        self.last_agent = None

        # 阶段控制
        self.have_seed = [False] * self.n_clusters
        self.initial_sampling_simulation_count = int(initial_sampling_simulation_count)
        self.tracker = get_tracker()
        self.simulation_count = self.tracker.total_attempted_calls
        print(
            f"SimulationTracker 当前累计: {self.simulation_count} "
            f"(初始采样阶段合计={self.tracker.initial_sampling_count()}, "
            f"传入initial_sampling={self.initial_sampling_simulation_count})"
        )

        # 仅用于 Comparator_mymodel_seed CSV：全 PVT 合格且功耗改善的候选筛选。
        # 与 ProgressRecorder.best_median_power（含不合格设计的全阶段历史最小功耗）相互独立。
        self.best_candidate_median_power = float("inf")
        self.candidate_counter = -1
        self.overall_start_time = (
            float(pipeline_start_time) if pipeline_start_time is not None else time.time()
        )

        self.csv_path = os.path.join(RESULT_DIRECTORY, f"Comparator_mymodel_seed_{seed}.csv")

        self.all_pvt_list = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(3)]

        # 快速筛选配置：候选点先在少量代表PVT上预筛，避免劣质点进入训练缓冲区
        self.fast_prescreen_pvt_count = 5
        self.fast_noise_hard_limit = 100.0
        self.fast_fom_calculator = FOMCalculator()

        self.inject_initial_samples()

    def _refresh_simulation_count(self):
        """与全局 SimulationTracker 同步（候选 CSV 的 Simulation_Count 列）。"""
        self.simulation_count = get_tracker().total_attempted_calls
        return self.simulation_count

    def save_simulation_count_csv(self):
        """写出 simulation_count_seed_{seed}.csv；并额外写最新快照 simulation_count.csv。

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
        """关键阶段结束后保存 Tracker CSV 检查点。"""
        try:
            path = self.save_simulation_count_csv()
            print(f"[SimulationTracker] checkpoint {label}: {path}")
        except Exception as e:
            print(f"[SimulationTracker] checkpoint 保存失败 ({label}): {e}")

    def _meets_good_sample(self, pvt_y_pairs):
        """子集触发条件：各角点三项均不超过上限。

        只决定要不要去做全 PVT 仿真。最终可行登记不使用本函数，
        因为这里不要求指标大于 0，Offset=0 这类非物理结果也会通过。
        """
        ys = [y for _, y in pvt_y_pairs]
        if not ys:
            return False
        return all(
            (
                y[0] <= SPECS["Offset"]["bound"]
                and y[1] <= SPECS["Power"]["bound"]
                and y[2] <= SPECS["InputNoise"]["bound"]
            )
            for y in ys
        )

    def _simulate_all_pvt(self, params, max_workers=10):
        """对全PVT列表真实仿真：45 角点计 45 次（并行也不合并）。

        稳健提交流程：先创建进程池，再对每个成功 submit 的任务 begin_call；
        避免池创建失败时提前虚增 45 次计数。批次完成后 complete_full_pvt_check。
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
                        A2C_Network._simulate_single_pvt, pvt, params, phase
                    )
                    call_index_by_pvt[pvt] = tracker.begin_call(phase)
                    futures[fut] = pvt

                for future in as_completed(futures):
                    pvt = futures[future]
                    try:
                        result = future.result()
                        if len(result) == 3:
                            _, y, failed = result
                        else:
                            _, y = result
                            failed = is_failed_result(y)
                    except Exception as e:
                        print(f"仿真错误: {str(e)}")
                        y = list(FAIL_Y_EXCEPTION)
                        failed = True
                    tracker.finish_call(
                        failed=failed, y=y, call_id=call_index_by_pvt.get(pvt)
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
        # 全 45 角点批次：计数通常 +45，进度 CSV 只写一行（父进程）
        record_progress(
            "full_pvt_validation",
            pvt_y_pairs,
            expected_pvts=self.all_pvt_list,
        )
        return pvt_y_pairs

    def _register_full_pvt_feasibility(self, pvt_y_pairs, tag=""):
        """在完整全PVT验证结果上登记可行批次与首次可行事件。

        使用 is_full_pvt_feasible：恰好覆盖正式 45 角点，且每角点
        0<Offset<=650、0<Power<=50、0<InputNoise<=30。
        返回 False 时调用方不会写优质候选 CSV。
        """
        tracker = get_tracker()
        if not is_full_pvt_feasible(pvt_y_pairs, self.all_pvt_list):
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
        """保存优质候选点到 CSV，并更新 best_candidate_median_power。

        唯一调用点在全 PVT 登记成功之后。登记改为 is_full_pvt_feasible 后，
        非物理结果不再进入本 CSV，功耗改善比较和列格式保持不变。
        """
        ys = [y for _, y in pvt_y_pairs]
        if not ys:
            return

        powers = [y[1] for y in ys]
        median_power = float(np.median(powers))

        current_running_time = get_tracker().elapsed_seconds()

        if median_power < self.best_candidate_median_power:
            self.candidate_counter += 1
            self.best_candidate_median_power = median_power
            get_tracker().set_final_best_metrics(
                {"best_median_power": float(self.best_candidate_median_power)}
            )

            mode = "w" if self.candidate_counter == 0 else "a"
            with open(self.csv_path, mode, newline="") as f:
                writer = csv.writer(f)
                if mode == "w":
                    writer.writerow([
                        "Candidate_Index", "PVT", "Offset(uV)", "Power(uW)", "InputNoise(uV)",
                        "Simulation_Count", "Running_Time_seconds", "best_median_power"
                    ])
                self._refresh_simulation_count()
                for pvt, y in pvt_y_pairs:
                    writer.writerow([
                        self.candidate_counter,
                        pvt,
                        float(y[0]), float(y[1]), float(y[2]),
                        self.simulation_count,
                        f"{current_running_time:.2f}",
                        float(self.best_candidate_median_power),
                    ])

            print(
                f"🎉 {tag} Candidate {self.candidate_counter} | "
                f"Power中位数: {median_power:.6f} | 仿真次数: {self.simulation_count} | "
                f"运行时间: {current_running_time:.1f}秒 | 更新CSV记录"
            )

    def _maybe_full_pvt_and_log(self, current_pvt_y_pairs, params, tag=""):
        """在当前PVT子集上发现优质样本后，触发一次全PVT仿真并记录。

        进度行由 evaluate / _simulate_all_pvt 写入；此处不再写额外进度行。
        若当前子集已是完整 45 角点，不再重复仿真，也不重复写进度行。
        """
        if not self._meets_good_sample(current_pvt_y_pairs):
            return

        print("!!!!!!!!!!!!!!!!!!!发现候选优质样本，触发全 PVT 校验!!!!!!!!!!!!!!!!!!!!!")
        print(f"当前对{len(current_pvt_y_pairs)}个PVT条件进行仿真")

        tracker = get_tracker()
        if not check_full_pvt_coverage(current_pvt_y_pairs, self.all_pvt_list):
            full_pvt_y_pairs = self._simulate_all_pvt(params)
        else:
            # 已有完整 45 角点结果：计一次全PVT检查批次（不再重复仿真 / 不重复写进度）
            tracker.begin_full_pvt_check()
            tracker.complete_full_pvt_check(feasible=False)
            full_pvt_y_pairs = current_pvt_y_pairs

        if self._register_full_pvt_feasibility(full_pvt_y_pairs, tag=tag):
            self._save_good_candidate_to_csv(full_pvt_y_pairs, tag=tag)
            self._checkpoint_tracker(label=f"first_or_feasible|{tag}")
        else:
            print(f"⚠️ {tag} 全 PVT 校验未通过，当前样本不记录到 CSV")

    def _fast_prescreen_candidate(self, params, agent, stage=0, tag=""):
        """候选点快速预筛：仅抽样少量PVT，若明显劣化则直接丢弃。

        按实际执行次数计入 fast_prescreen；提前拒绝时只计已尝试角点。
        进度 phase 带训练层：fast_prescreen_stage1/2/3。计数阶段仍是 fast_prescreen。
        无论提前拒绝 / robust 拒绝 / 通过，只对实际尝试的角点记录一行进度。
        """
        if not agent.pvt_list:
            return False, None, None, None, []

        progress_kind = (
            f"fast_prescreen_stage{int(stage)}"
            if int(stage) in (1, 2, 3)
            else "fast_prescreen"
        )
        sample_n = min(self.fast_prescreen_pvt_count, len(agent.pvt_list))
        selected_pvts = random.sample(agent.pvt_list, sample_n)
        rewards = []
        pvt_y_pairs = []
        VDD_VALUES = A2C_Network.VDD_VALUES

        for pvt in selected_pvts:
            vdd = VDD_VALUES[int(str(pvt)[1])]
            full_x = np.concatenate([[vdd], np.array(params, dtype=float).flatten()])
            y = run_spectre_simulation(pvt, full_x.tolist(), phase="fast_prescreen")

            fom = self.fast_fom_calculator.get_fom(y)
            r = calculate_reward(y, fom)
            rewards.append(float(r))
            pvt_y_pairs.append((pvt, y))

            # 硬规则：noise爆炸直接拒绝（已执行角点已由 tracker 记账）
            if float(y[2]) > self.fast_noise_hard_limit:
                print(
                    f"[快筛拒绝|noise超限] {tag} | stage={stage} | PVT={pvt} | "
                    f"noise={float(y[2]):.4f} > {self.fast_noise_hard_limit}"
                )
                self._refresh_simulation_count()
                record_progress(progress_kind, pvt_y_pairs)
                return False, None, None, None, pvt_y_pairs

        avg = float(np.mean(rewards))
        var = float(np.var(rewards) / max(1, sample_n))
        robust = float(avg - agent.variance_penalty * var)
        self._refresh_simulation_count()
        record_progress(progress_kind, pvt_y_pairs)

        if robust <= 0.0:
            print(
                f"[快筛拒绝|robust<=0] {tag} | stage={stage} | robust={robust:.6f} | "
                f"avg={avg:.6f} | var={var:.6f}"
            )
            return False, avg, var, robust, pvt_y_pairs

        return True, avg, var, robust, pvt_y_pairs

    def transfer_samples_with_estimation(self,source_agents,target_agent,top_k=60,min_reward_threshold=0.0,stage=0):
        """
        锚点估计迁移（comparator 版本）。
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
                _, _, robust, _, pvt_y_pairs = target_agent.evaluate(
                    np.array(x, dtype=float), phase="transfer_anchor"
                )
                self._refresh_simulation_count()
                if stage in [1, 2, 3]:
                    # 发现优质样本时，触发全 PVT 校验并记录到 CSV
                    self._maybe_full_pvt_and_log(pvt_y_pairs, x, tag=f"[Anchor|stage={stage}]")
                diffs.append(robust - old_r)

            mean_bias = float(np.mean(diffs)) if diffs else 0.0
            std_bias = float(np.std(diffs)) + 1e-6 if diffs else 1e-6
            
            agent_biases[ag_id] = {"mean": mean_bias, "std": std_bias}
            print(
                f"    偏差统计 | mean={mean_bias:.4f} | std={std_bias:.4f} | "
                f"锚点数={len(anchors)} | tracker.total={self.simulation_count}"
            )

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

            # 兼容两种历史样本格式：
            # 1) 含 VDD 占位: len == len(bounds) -> 去掉第0维
            # 2) 不含 VDD:    len == len(bounds)-1 -> 直接使用
            if len(x) == len(self.bounds):
                x = x[1:]
            elif len(x) == len(self.bounds) - 1:
                pass
            else:
                skipped += 1
                print(f"[初始注入跳过|格式不匹配] sample_idx={sample_idx} | len(x)={len(x)} | 期望长度={len(self.bounds)-1}或{len(self.bounds)}")
                continue

            _, _, robust, _, _ = agent.evaluate(x, phase="initial_injection")
            self._refresh_simulation_count()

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
            print(
                f"当前已注入：{count}个样本 | robust={float(robust):.6f} | "
                f"累计仿真={self.simulation_count}"
            )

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

        agent_bounds = self.bounds[1:]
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

        agent_bounds = self.bounds[1:]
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

                    avg, var, robust, _, pvt_y_pairs = agent.evaluate(c, phase="stage1")
                    self._refresh_simulation_count()

                    if robust <= 0.0:
                        print(
                            f"[训练入库跳过|robust<=0] [Stage1|Agent_{current_cid}] "
                            f"robust={float(robust):.6f}"
                        )
                        continue

                    agent.states.append(c)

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
        """第二层：按 cluster_order（易→难）合并第1+2、第4+5，保留第3。"""
        ordered_cluster_ids = [cid for cid, _ in self.cluster_order]
        if len(ordered_cluster_ids) < 5:
            raise ValueError(
                f"train_second_layer 需要至少 5 个 cluster，收到 {len(ordered_cluster_ids)}"
            )

        s0, s1, s2, s3, s4 = ordered_cluster_ids[:5]
        print("Original Agent begin to integrate (by difficulty rank)")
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

        # 最后一个是中间原始 Agent 下拉，不在本层训练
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

                    avg, var, robust, _, pvt_y_pairs = self.merged_agents[i].evaluate(
                        c, phase="stage2"
                    )
                    self._refresh_simulation_count()

                    if robust <= 0.0:
                        print(
                            f"[训练入库跳过|robust<=0] [Stage2|MergedAgent_{i}] "
                            f"robust={float(robust):.6f}"
                        )
                        continue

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

                avg, var, robust, _, pvt_y_pairs = self.last_agent.evaluate(
                    c, phase="stage3"
                )
                self._refresh_simulation_count()

                if robust <= 0.0:
                    print(
                        f"[训练入库跳过|robust<=0] [Stage3|LastAgent] "
                        f"robust={float(robust):.6f}"
                    )
                    continue

                self.last_agent.states.append(c)
                self.last_agent.rewards.append(float(robust))

                # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                self._maybe_full_pvt_and_log(pvt_y_pairs, c, tag="[Stage3|LastAgent]")

            self.last_agent.candidates = []

        print("最后层验证跳过(Validation_set为空)")

    def run(self):
        t0 = time.time()
        tracker = get_tracker()
        raised = None

        print("开始训练")

        try:
            self.train_first_layer(30)
            self._checkpoint_tracker(label="after_stage1")
            self.train_second_layer(30)
            self._checkpoint_tracker(label="after_stage2")
            self.train_last_layer(40)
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
            try:
                csv_path = self.save_simulation_count_csv()
                snap = tracker.to_dict()
                print(
                    f"[SimulationTracker] seed={self.seed} | "
                    f"total={snap['total_attempted_calls']} failed={snap['failed_calls']} | "
                    f"retry={snap['retry_calls']} | "
                    f"first_feasible_call={snap['first_feasible_call']} | "
                    f"full_pvt_checks={snap['full_pvt_checks_attempted']}/"
                    f"{snap['full_pvt_checks_completed']}/"
                    f"{snap['full_pvt_checks_feasible']} | "
                    f"termination={snap['termination_reason']} | "
                    f"csv={csv_path}"
                )
                print(f"phase_calls: {snap['phase_calls']}")
                print(f"总时间：{time.time() - t0}")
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

    cold 模式：不恢复历史次数，保持本次 pipeline 从 0 起的冷启动口径。
    """
    tracker = get_tracker()

    if cache_mode == "cold":
        tracker.set_meta(cache_mode="cold", config_id=expected_config_id)
        print(
            "[SimulationTracker] cold 模式：不恢复历史 Tracker 次数；"
            "正式论文统计请确保前置阶段重新运行或 COMPARATOR_DISABLE_CACHE=1。"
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
            print("[SimulationTracker] 配置指纹不匹配，拒绝恢复；将按 cold 口径继续。")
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
        elif initial_sampling_simulation_count > 0:
            print(
                "[SimulationTracker] 旧版初始采样缓存无 config_id/明细，"
                "restored 模式拒绝静默回退记账；请 cold 重跑。"
            )
            tracker.set_meta(cache_mode="cold", config_id=expected_config_id)
            return "legacy"
        else:
            print(
                "[SimulationTracker] 警告：初始采样来自缓存但无仿真次数快照，"
                "前置阶段计数可能偏少"
            )
            return "empty"

    if clustering_from_cache and not (samples_from_cache and snap_cluster):
        print(
            "[SimulationTracker] 警告：PVT聚类来自缓存但未能恢复 pvt_clustering 计数"
            "（缺快照，或初始采样已重跑与旧聚类缓存不一致）。"
            "建议删除对应 Comparator_grouped/center/sim_tracker pkl 后重跑聚类。"
        )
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
    print(f"[cache] COMPARATOR_CACHE_MODE={cache_mode} | DISABLE_CACHE={disable_cache}")

    for seed in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
        pipeline_start_time = time.time()
        np.random.seed(seed)
        random.seed(seed)
        raised = None

        # 每个 seed 独立的端到端计数器
        tracker = reset_tracker(start_time=pipeline_start_time)
        # 进度 CSV 必须在初始采样前创建，覆盖 prior / LHS / 聚类等前置仿真
        progress_csv_path = os.path.join(
            RESULT_DIRECTORY, f"COMPARATOR_progress_seed_{seed}.csv"
        )
        reset_progress_recorder(seed=seed, csv_path=progress_csv_path)
        print(f"[progress] 已创建 {progress_csv_path}")

        bounds = generate_initial_bounds_comparator()
        config_id = build_run_config_id(
            seed, bounds, initial_sample_count=300, n_clusters=5
        )
        tracker.set_meta(
            config_id=config_id,
            cache_mode=cache_mode,
            pvt_count=45,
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
            # COMPARATOR_DISABLE_CACHE=1：强制等同 cold（不读不写 pkl）。
            allow_read_cache = (cache_mode == "restored") and (not disable_cache)
            if allow_read_cache:
                dbx, initial_sampling_simulation_count, snap_samples, _cfg = load_samples(seed)
                samples_from_cache = dbx is not None
            else:
                print(
                    f"[cache] seed={seed} 使用 cold 口径：跳过样本缓存读取，"
                    f"将重新运行初始采样（COMPARATOR_CACHE_MODE={cache_mode}, "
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

            grouped_pvt_dict, center_result, snap_cluster = (None, None, None)
            clustering_from_cache = False
            if allow_read_cache:
                grouped_pvt_dict, center_result, snap_cluster = load_results(seed)
                clustering_from_cache = (
                    grouped_pvt_dict is not None and center_result is not None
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
                violation = Initial_Sampling_With_Constraint_Violation(
                    dbx, seed, sample_size=5
                )
                grouped_pvt_dict, center_result = violation.violation_optimizer()
                save_results(
                    seed,
                    grouped_pvt_dict,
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

            print(f"grouped_pvt_dict:{grouped_pvt_dict}")
            print(f"center_result:{center_result}")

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
            print(
                f"Seed_{seed}: 全流程 running time : "
                f"{get_tracker().elapsed_seconds():.2f}秒 "
                f"(wall={end_time - pipeline_start_time:.2f}s) "
                f"(含初始采样/PVT聚类/inject/run)"
            )
            print(
                f"Seed_{seed}: SimulationTracker 终态 | "
                f"{get_tracker().to_dict()}"
            )

        if raised is not None:
            raise raised
