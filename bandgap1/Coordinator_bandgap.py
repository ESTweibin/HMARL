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
from A2C_Network_bandgap import RobustA2CAgent
import A2C_Network_bandgap as A2C_Network
from generate_bandgap import generate_initial_bounds_bandgap
from new_method_sampling_bandgap import InitialSampling_DataSet
from Initial_sample_violation_bandgap import Initial_Sampling_With_Constraint_Violation
from simulation_tracker import (
    POWER_TARGET_UW,
    FINAL_CONSTRAINTS,
    FAIL_Y_PVTF,
    check_full_pvt_coverage,
    compute_config_id,
    get_tracker,
    is_failed_result,
    is_full_pvt_feasible,
    reset_tracker,
)
from progress_recorder import record_progress, reset_progress_recorder
from A2C_Network_bandgap import (
    REWARD_MERGE_BAD_FLOOR,
    REWARD_TRANSFER_FLOOR,
)
import csv

# 缓存模式：
#   cold（默认，论文正式实验）：不恢复历史 Tracker 次数；次数与时间同属本次完整运行。
#   restored（调试/断点续跑）：配置指纹一致时可恢复历史次数与 prefix 运行时间。
# BANDGAP_DISABLE_CACHE=1 时强制不读/不写 pkl 缓存（仍写 simulation_count CSV）。
def _env_cache_mode() -> str:
    mode = os.environ.get("BANDGAP_CACHE_MODE", "cold").strip().lower()
    return mode if mode in ("cold", "restored") else "cold"


def _env_disable_cache() -> bool:
    return os.environ.get("BANDGAP_DISABLE_CACHE", "0").strip() in ("1", "true", "True", "YES", "yes")

#=======================================全局=============================================
VDD_MAP = {0: 3.2, 1: 3.3, 2: 3.4}

# 获取当前脚本所在目录作为基准路径
current_dir = os.path.dirname(os.path.abspath(__file__))
SAVE_DIRECTORY = os.path.join(current_dir, "initial_sampling", "save_data")
RESULT_DIRECTORY = os.path.join(current_dir, "my_model_results")
LOG_FILE_PATH = os.path.join(current_dir, "log.txt")

# Ensure the directory exists
if not os.path.exists(SAVE_DIRECTORY):
    os.makedirs(SAVE_DIRECTORY)
if not os.path.exists(RESULT_DIRECTORY):
    os.makedirs(RESULT_DIRECTORY)

log_dir = os.path.dirname(LOG_FILE_PATH)
if log_dir and not os.path.exists(log_dir):
    try:
        os.makedirs(log_dir)
    except OSError:
        pass


class Logger(object):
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
        print("[cache] BANDGAP_DISABLE_CACHE=1，跳过 save_samples")
        return
    filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_dbx_seed_{seed}.pkl")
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
    filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_dbx_seed_{seed}.pkl")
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
    """
    保存分组结果和中心结果到指定目录
    :param seed: 随机种子（用于生成文件名）
    :param grouped_pvt_dict: 分组结果数据
    :param center_result: 中心结果数据
    :param tracker_snapshot: SimulationTracker 快照（含 pvt_clustering 等）
    :param config_id: 配置指纹
    """
    if _env_disable_cache():
        print("[cache] BANDGAP_DISABLE_CACHE=1，跳过 save_results")
        return
    if not os.path.exists(SAVE_DIRECTORY):
        os.makedirs(SAVE_DIRECTORY, exist_ok=True)

    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_grouped_pvt_dicts_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_sim_tracker_seed_{seed}.pkl")

    with open(grouped_filename, 'wb') as f:
        pickle.dump(grouped_pvt_dict, f)

    with open(center_filename, 'wb') as f:
        pickle.dump(center_result, f)

    if tracker_snapshot is not None:
        snap = dict(tracker_snapshot)
        if config_id is not None:
            snap["config_id"] = config_id
        with open(meta_filename, "wb") as f:
            pickle.dump(snap, f)


def load_results(seed):
    """
    从指定目录加载分组结果和中心结果（若文件存在）
    :return: (grouped_pvt_dict, center_result, tracker_snapshot)
    """
    grouped_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_grouped_pvt_dicts_seed_{seed}.pkl")
    center_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_center_result_seed_{seed}.pkl")
    meta_filename = os.path.join(SAVE_DIRECTORY, f"Bandgap_sim_tracker_seed_{seed}.pkl")

    if os.path.exists(grouped_filename) and os.path.exists(center_filename):
        with open(grouped_filename, 'rb') as f:
            grouped_pvt_dict = pickle.load(f)

        with open(center_filename, 'rb') as f:
            center_result = pickle.load(f)

        tracker_snapshot = None
        if os.path.exists(meta_filename):
            with open(meta_filename, "rb") as f:
                tracker_snapshot = pickle.load(f)

        return grouped_pvt_dict, center_result, tracker_snapshot
    else:
        return None, None, None


def build_run_config_id(seed, bounds, initial_sample_count=300, n_clusters=5):
    """稳定配置指纹，覆盖会影响仿真次数/行为的关键项。"""
    all_pvt = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in [1]]
    bounds_list = bounds.tolist() if hasattr(bounds, "tolist") else list(bounds)
    return compute_config_id(
        bounds=bounds_list,
        pvt_list=all_pvt,
        constraints=dict(FINAL_CONSTRAINTS),
        initial_sample_count=initial_sample_count,
        seed=seed,
        extra={
            "n_clusters": int(n_clusters),
            "POWER_TARGET_UW": float(POWER_TARGET_UW),
            "pipeline": "bandgap_coordinator_v2",
            "fom_definition": "single_corner_V_G_equal_weight_v1",
            "original_train_iteration": 50,
            "merged_train_iteration": 50,
            "final_train_iteration": 50,
            "eval_target_pvts_stage1": 3,
            "eval_target_pvts_stage2": 4,
            "eval_target_pvts_stage3": 6,
        },
    )



#===================================Coodinator===============================================
# Simulation_Count 口径（SimulationTracker，单位=设计×单PVT角的 Spectre 调用）：
#   prior / initial_lhs / local_search / recursive_search / noise
#   + pvt_clustering + initial_injection + transfer_anchor
#   + stage1/2/3 + full_pvt_validation
# 失败与重试均计入 total_attempted_calls；并行全PVT仍按角点数计。
#
# Running_Time_seconds 口径：
#   从 __main__ 每个 seed 流程起点（pipeline_start_time）起算，覆盖初始采样、PVT 聚类、
#   inject 与 run() 训练；若加载 pkl 跳过前置阶段，则用快照恢复历史仿真次数。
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
        # robust 候选过滤阈值（多角点聚合分），≠单角点 Reward 下界；本任务不改
        self.min_pool_robust = -12.0

        self.initial_sampling_simulation_count = int(initial_sampling_simulation_count)
        self.tracker = get_tracker()
        self.simulation_count = self.tracker.total_attempted_calls
        self.success_simulation_count = 0
        print(
            f"SimulationTracker 当前累计: {self.simulation_count} "
            f"(初始采样阶段合计={self.tracker.initial_sampling_count()}, "
            f"传入initial_sampling={self.initial_sampling_simulation_count})"
        )

        # 仅用于 BANDGAP_mymodel_seed CSV：全 PVT 合格且功耗改善的候选筛选。
        # 与 ProgressRecorder.best_median_power（含不合格设计的全阶段历史最小功耗）相互独立。
        self.best_candidate_median_power = float('inf')
        self.candidate_counter = -1
        self.csv_path = os.path.join(RESULT_DIRECTORY, f"BANDGAP_mymodel_seed_{seed}.csv")
        self.overall_start_time = (
            float(pipeline_start_time) if pipeline_start_time is not None else time.time()
        )


        # ----------------- 全PVT列表（用于发现优质样本后触发全PVT仿真） --------------------
        # 与 Initial_sample_violation.generate_PVT_conbination() 保持一致：5*3*1 = 15
        self.all_pvt_list = [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in [1]]  # 15个PVT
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
        """与全局 SimulationTracker 同步（候选 CSV 的 Simulation_Count 列）。"""
        self.simulation_count = get_tracker().total_attempted_calls
        return self.simulation_count

    def _is_valid_simulation_result(self, y):
        """判定仿真是否成功（用于统计成功次数）。"""
        return not is_failed_result(y)

    def _count_success_from_pairs(self, pvt_y_pairs):
        return sum(1 for _, y in pvt_y_pairs if self._is_valid_simulation_result(y))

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
        """关键阶段结束后保存 Tracker CSV 检查点（异常退出也不丢统计）。"""
        try:
            path = self.save_simulation_count_csv()
            print(f"[SimulationTracker] checkpoint {label}: {path}")
        except Exception as e:
            print(f"[SimulationTracker] checkpoint 保存失败 ({label}): {e}")

    def _meets_stage_sample(self, pvt_y_pairs, stage_level=1):
        """分阶段宽松触发门槛（relaxed_trigger_gate）：仅决定是否值得做全 PVT 复核。

        不是 Power target / 最终合格约束。最终可行仍要求 Power <= POWER_TARGET_UW。
        """
        ys = [y for _, y in pvt_y_pairs]
        if len(ys) == 0:
            return False

        # relaxed_trigger_gate：阶段性放宽触发门槛（>POWER_TARGET_UW 的 Power 仅出现于此）
        # 相对宽松程度与旧 1000μW 目标一致，一律写成目标倍数。
        if stage_level == 1:
            trigger_gate = {
                "tc": 35.0, "pm": 52.0, "psrr": 57.0,
                "power": 1.30 * POWER_TARGET_UW,
            }
            relaxed_trigger_gate = {
                "tc": 40.0, "pm": 50.0, "psrr": 40.0,
                "power": 1.50 * POWER_TARGET_UW, "tc_best": 25.0,
            }
        elif stage_level == 2:
            trigger_gate = {
                "tc": 30.0, "pm": 54.0, "psrr": 59.0,
                "power": 1.10 * POWER_TARGET_UW,
            }
            relaxed_trigger_gate = {
                "tc": 35.0, "pm": 52.0, "psrr": 45.0,
                "power": 1.30 * POWER_TARGET_UW, "tc_best": 23.0,
            }
        else:
            trigger_gate = {
                "tc": 28.0, "pm": 55.0, "psrr": 60.0,
                "power": 1.05 * POWER_TARGET_UW,
            }
            relaxed_trigger_gate = {
                "tc": 32.0, "pm": 54.0, "psrr": 50.0,
                "power": 1.20 * POWER_TARGET_UW, "tc_best": 20.0,
            }

        trigger_pass_count = 0
        relaxed_all_pass = True
        best_tc = float("inf")

        for y in ys:
            tc, pm, psrr, power = [float(v) for v in y]
            if is_failed_result(y) or not (tc > 0 and power > 0):
                print(f"relaxed_trigger_gate 未通过：无效结果 tc={tc:.4f}, power={power:.4f}")
                return False
            best_tc = min(best_tc, tc)

            trigger_ok = (
                tc <= trigger_gate["tc"]
                and pm >= trigger_gate["pm"]
                and psrr >= trigger_gate["psrr"]
                and power <= trigger_gate["power"]
            )
            if trigger_ok:
                trigger_pass_count += 1
            else:
                print(
                    f"relaxed_trigger_gate 未通过：tc={tc:.4f}(<= {trigger_gate['tc']}), "
                    f"pm={pm:.4f}(>= {trigger_gate['pm']}), "
                    f"psrr={psrr:.4f}(>= {trigger_gate['psrr']}), "
                    f"power={power:.4f}(<= {trigger_gate['power']}) "
                    f"[非最终约束；最终 Power<={POWER_TARGET_UW}]"
                )

            relaxed_ok = (
                tc <= relaxed_trigger_gate["tc"]
                and pm >= relaxed_trigger_gate["pm"]
                and psrr >= relaxed_trigger_gate["psrr"]
                and power <= relaxed_trigger_gate["power"]
            )
            if not relaxed_ok:
                relaxed_all_pass = False

        if trigger_pass_count == len(ys):
            return True

        if relaxed_all_pass and best_tc <= relaxed_trigger_gate["tc_best"]:
            print(
                f"relaxed_trigger_gate 放宽通过：trigger {trigger_pass_count}/{len(ys)} | "
                f"best_tc={best_tc:.4f}"
            )
            return True

        return False

    def _meets_final_csv_sample(self, pvt_y_pairs):
        """最终可行门槛：完整覆盖 expected 15-PVT + 每角点满足最终约束。"""
        return is_full_pvt_feasible(pvt_y_pairs, self.all_pvt_list)

    def _has_complete_pvt_coverage(self, pvt_y_pairs):
        return check_full_pvt_coverage(pvt_y_pairs, self.all_pvt_list)

    def _simulate_all_pvt(self, params, max_workers=10):
        """对全PVT列表真实仿真：15 角点计 15 次（并行也不合并）。

        稳健提交流程：先创建进程池，再对每个成功 submit 的任务 begin_call；
        避免池创建失败时提前虚增 15 次计数。批次完成后 complete_full_pvt_check。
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
                    # 仅在成功提交后计数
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
                        y = list(FAIL_Y_PVTF)
                        failed = True
                    tracker.finish_call(
                        failed=failed, y=y, call_id=call_index_by_pvt.get(pvt)
                    )
                    pvt_y_pairs.append((pvt, y))

            # 15 个角点均已返回（含失败占位）→ completed
            if len(pvt_y_pairs) == len(self.all_pvt_list):
                tracker.complete_full_pvt_check(feasible=False)
                batch_completed = True
        except Exception as e:
            print(f"[full_pvt_validation] 批次异常（不记 completed）: {e}")
            # 已提交但未 finish 的调用记为失败
            finished_pvts = {p for p, _ in pvt_y_pairs}
            for pvt, cid in call_index_by_pvt.items():
                if pvt not in finished_pvts:
                    tracker.finish_call(failed=True, call_id=cid)
            raise
        finally:
            if not batch_completed and len(pvt_y_pairs) == len(self.all_pvt_list):
                # 防御：正常路径应已 complete；此处不重复
                pass

        pvt_y_pairs.sort(key=lambda t: t[0])

        self._refresh_simulation_count()
        self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
        # 全 15 角点批次：计数通常 +15，进度 CSV 只写一行（父进程）
        record_progress(
            "full_pvt_validation",
            pvt_y_pairs,
            expected_pvts=self.all_pvt_list,
        )
        return pvt_y_pairs

    def _register_full_pvt_feasibility(self, pvt_y_pairs, tag=""):
        """在完整全PVT验证结果上登记可行批次与首次可行事件。

        与 best_candidate_median_power 是否刷新无关：第一个全PVT合格设计必须登记。
        """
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
        """将当前优质样本(全PVT)写入CSV，并更新 best_candidate_median_power。

        注意：CSV 写入仍要求功耗中位数刷新历史最佳；首次可行登记不依赖本函数。
        CSV 列名仍为 best_median_power（优质候选口径），与进度 CSV 全阶段 best 分离。
        """
        ys = [y for _, y in pvt_y_pairs]
        if len(ys) == 0:
            return

        powers = [y[3] for y in ys]
        median_power = float(np.median(powers))

        current_running_time = get_tracker().elapsed_seconds()

        # 通过全PVT约束的样本且要求新的Power要更小，记录到csv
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
                        'TC', 'PM', 'PSRR', 'Power',
                        'Simulation_Count', 'Running_Time_seconds','best_median_power'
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

    def _maybe_full_pvt_and_log(self, current_pvt_y_pairs, params, tag="", stage_level=1):
        """在当前PVT子集上发现优质样本后，触发一次全PVT仿真并记录。

        进度行由 evaluate / _simulate_all_pvt 写入；此处不再写额外进度行。
        若当前子集已是完整 15 角点，不再重复仿真，也不重复写进度行。
        """
        if not self._meets_stage_sample(current_pvt_y_pairs, stage_level=stage_level):
            return

        print("!!!!!!!!!!!!!!!!!发现优质样本(当前PVT子集合规)!!!!!!!!!!!!!!!!!!")
        print(f"当前对{len(current_pvt_y_pairs)}个PVT条件进行仿真")

        tracker = get_tracker()
        # 若当前结果尚未完整覆盖全部 expected PVT，则触发全PVT仿真
        if not self._has_complete_pvt_coverage(current_pvt_y_pairs):
            print("触发对全部PVT条件仿真")
            full_pvt_y_pairs = self._simulate_all_pvt(params)
        else:
            # 已有完整 15 角点结果：计一次全PVT检查批次（不再重复仿真/不重复写进度）
            tracker.begin_full_pvt_check()
            tracker.complete_full_pvt_check(feasible=False)
            full_pvt_y_pairs = current_pvt_y_pairs

        # 首次可行与候选 CSV（功耗刷新）解耦
        if self._register_full_pvt_feasibility(full_pvt_y_pairs, tag=tag):
            self._save_good_candidate_to_csv(full_pvt_y_pairs, tag=tag)
            self._checkpoint_tracker(label=f"first_or_feasible|{tag}")
        else:
            print(
                "⚠️ 该样本未通过严格全15-PVT可行判定"
                f"(覆盖完整且 TC∈(0,{FINAL_CONSTRAINTS['tc_max']}], "
                f"PM∈[{FINAL_CONSTRAINTS['pm_min']},{FINAL_CONSTRAINTS['pm_max']}], "
                f"PSRR>={FINAL_CONSTRAINTS['psrr_min']}, "
                f"Power∈(0,{POWER_TARGET_UW}])，不写入CSV。"
            )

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
                # 只迁移正分样本（min_reward_threshold=0.0）；新 Reward 下可行点 ≥0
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
                _,_,real_robust,_,pvt_y_pairs= target_agent.evaluate(
                    anchor['state'], phase="transfer_anchor"
                )

                self._refresh_simulation_count()
                self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)

                if stage in [1, 2, 3]:
                    # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(pvt_y_pairs, anchor['state'], tag=f"[Anchor|stage={stage}]", stage_level=stage)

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
            # 估计 reward：免仿真注入；不得作为最终全 PVT 可行证据
            if hasattr(target_agent, "append_sample"):
                target_agent.append_sample(
                    state,
                    est_r,
                    estimated=True,
                    meta={"source": "transfer_estimation", "stage": stage},
                )
            else:
                target_agent.states.append(state.copy())
                target_agent.rewards.append(est_r)
                if hasattr(target_agent, "reward_is_estimated"):
                    target_agent.reward_is_estimated.append(True)
            valid_count += 1

        print(
            f"成功注入{valid_count}个样本 (Rewards 为估计值 estimated=True，"
            f"非最终可行证据)"
        )
                


    def inject_initial_samples(self):   #样本注入给最容易的cluster
        if not self.initial_samples:
            print(f"无初始样本")
            return 
        easy_idx = self.cluster_order[0][0]  #最容易的cluster编号
        #agent = self.original_agents[easy_idx]
        print(f"最容易的cluster编号：{easy_idx}")
        #current_datasets = self.initial_samples
        current_datasets = random.sample(self.initial_samples,min(100,len(self.initial_samples)))
        print(f"给Agent_{easy_idx}注入{len(current_datasets)}个初始样本")
        count = 0
        for x in current_datasets:
            x = x[1:]
            avg,var,robust,_,pvt_y_pairs = self.original_agents[easy_idx].evaluate(
                x, phase="initial_injection"
            )
            self.original_agents[easy_idx].append_sample(
                x, robust, estimated=False, meta={"source": "initial_injection"}
            )

            count += 1
            self._refresh_simulation_count()
            self.success_simulation_count += self._count_success_from_pairs(pvt_y_pairs)
            print(f"当前已注入：{count}个样本 | 累计仿真={self.simulation_count}")

        self.have_seed[easy_idx] = True
        print(f"初始样本成功注入！cluster_{easy_idx}获得{len(current_datasets)}个样本")


    def _inject_bad_samples(self, source_agents, new_agent, floor_reward, per_agent=50):
        """免仿真注入低质量样本（估计标签）；floor 语义见 REWARD_* 常量。"""
        count_bad = 0
        for agent in source_agents:
            if not agent.rewards:
                continue
            rewards_np = np.array(agent.rewards)
            bottom_indices = np.argsort(rewards_np)[: int(per_agent * 1.5)]
            injected_count = 0
            for idx in bottom_indices:
                if injected_count >= per_agent:
                    break
                r = agent.rewards[idx]
                x = agent.states[idx].copy()
                if r < 0.0 and r > floor_reward:
                    new_agent.append_sample(
                        x, r * 1.2, estimated=True, meta={"source": "bad_fill"}
                    )
                    injected_count += 1
                    count_bad += 1
                elif r <= floor_reward:
                    new_agent.append_sample(
                        x, floor_reward, estimated=True, meta={"source": "bad_floor"}
                    )
                    injected_count += 1
                    count_bad += 1
        return count_bad

    def merge_two_clusters(self, agent1: RobustA2CAgent, agent2: RobustA2CAgent, stage):
        """合并两个 cluster（稳定去重 PVT 顺序）。"""
        merged_pvt = list(dict.fromkeys(list(agent1.pvt_list) + list(agent2.pvt_list)))
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        new_agent = RobustA2CAgent(merged_pvt, self.bounds, stage)
        print("正在筛选并迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1, agent2],
            target_agent=new_agent,
            top_k=60,
            stage=2,
        )
        print("高质量样本迁移完成")
        count_bad = self._inject_bad_samples(
            [agent1, agent2], new_agent, floor_reward=REWARD_MERGE_BAD_FLOOR
        )
        print(f"合并填充了{count_bad}个低质量样本（免仿真，estimated=True）")
        return new_agent

    def merge_three_clusters(
        self,
        agent1: RobustA2CAgent,
        agent2: RobustA2CAgent,
        agent3: RobustA2CAgent,
        stage,
    ):
        """合并三个 cluster（稳定去重 PVT 顺序）。"""
        merged_pvt = list(
            dict.fromkeys(
                list(agent1.pvt_list) + list(agent2.pvt_list) + list(agent3.pvt_list)
            )
        )
        print(f"合并clusters -->new_Agent负责{len(merged_pvt)}个PVT条件")

        new_agent = RobustA2CAgent(merged_pvt, self.bounds, stage)
        print("从三个Agent筛选迁移高质量样本")
        self.transfer_samples_with_estimation(
            source_agents=[agent1, agent2, agent3],
            target_agent=new_agent,
            top_k=100,
            stage=3,
        )
        count_bad = self._inject_bad_samples(
            [agent1, agent2, agent3],
            new_agent,
            floor_reward=REWARD_TRANSFER_FLOOR,
        )
        print(f"最后一层填充了{count_bad}个低质量样本（免仿真，estimated=True）")
        return new_agent


    

    def train_first_layer(self,steps_per_agent=20):

        best_reward = 0

        for i in range(self.n_clusters):
            current_cid = self.cluster_order[i][0]
            agent = self.original_agents[current_cid]

            num_iteration = steps_per_agent

            # if len(agent.pvt_list) > 6:
            #     num_iteration += 5
            # elif len(agent.pvt_list) < 6:
            #     num_iteration -= 5

            for j in range(num_iteration):
                print(f"第一层，第{current_cid}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                agent.train_step()
                candidates = agent.generate_candidates_step(num_candidates=3)
                for c in candidates:
                    c = np.array(c)
                    avg,var,robust,_,pvt_y_pairs = agent.evaluate(c, phase="stage1")

                    self._refresh_simulation_count()

                    if robust <= self.min_pool_robust:
                        print(f"样本被过滤(robust={robust:.3f} <= {self.min_pool_robust})")
                        continue

                    agent.append_sample(
                        c, robust, estimated=False, meta={"source": "stage1_eval"}
                    )

                    # 若当前PVT子集中满足约束，则触发一次全PVT仿真并记录
                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs, c, tag=f"[Stage1|Agent_{current_cid}]", stage_level=1
                    )
                    print(f"agent[i]_samples: {len(self.original_agents[current_cid].states)}")
                    if robust > best_reward:
                        best_reward = robust

                agent.candidates = []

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
                    count_bad = self._inject_bad_samples(
                        [agent], new_agent, floor_reward=REWARD_TRANSFER_FLOOR
                    )
                    print(f"对Agent_{next_cid}迁移{count_bad}个低质量样本")
                    self.have_seed[next_cid] = True

        print("第一层训练完毕！！！")

    def train_second_layer(self, steps_per_agent=30):
        """按 cluster_order（易→难）排名合并：第1+2、第4+5，保留第3。

        merged_agents 顺序：[易组合并结果, 难组合并结果, 中间原始 Agent]。
        """
        ordered_cluster_ids = [cid for cid, _ in self.cluster_order]
        if len(ordered_cluster_ids) < 5:
            raise ValueError(
                f"train_second_layer 需要至少 5 个 cluster，收到 {len(ordered_cluster_ids)}"
            )

        c0, c1, c2, c3, c4 = ordered_cluster_ids[:5]
        print("Original Agent begin to integrate (by difficulty rank)")
        print(
            f"难度排名合并: ({c0},{c1}) | ({c3},{c4}) | 保留 {c2} | "
            f"ordered={ordered_cluster_ids}"
        )

        stage = 2
        # 易组：难度排名第 1、2 名
        print(
            f"Agent_{c0}_samples={len(self.original_agents[c0].states)} | "
            f"Agent_{c1}_samples={len(self.original_agents[c1].states)}"
        )
        merged_agent_firstone = self.merge_two_clusters(
            self.original_agents[c0], self.original_agents[c1], stage
        )
        self.merged_agents.append(merged_agent_firstone)

        # 难组：难度排名第 4、5 名
        print(
            f"Agent_{c3}_samples={len(self.original_agents[c3].states)} | "
            f"Agent_{c4}_samples={len(self.original_agents[c4].states)}"
        )
        merged_agent_secondone = self.merge_two_clusters(
            self.original_agents[c3], self.original_agents[c4], stage
        )
        self.merged_agents.append(merged_agent_secondone)

        # 中间组：难度排名第 3 名，不合并
        print(f"Agent_{c2}_samples={len(self.original_agents[c2].states)} (保留)")
        self.merged_agents.append(self.original_agents[c2])

        for i in range(len(self.merged_agents) - 1):  # 最后一个未变，不训练
            num_iteration = steps_per_agent
            if len(self.merged_agents[i].pvt_list) > 15:
                num_iteration += 5
            elif len(self.merged_agents[i].pvt_list) < 10:
                num_iteration -= 5

            for j in range(num_iteration):
                print(f"第二层，第{i}个Agent,训练第{j}轮 | 最大训练轮次：{num_iteration}")
                self.merged_agents[i].train_step()
                candidates = self.merged_agents[i].generate_candidates_step(num_candidates=3)
                # 评估全部返回的候选（num_candidates=3 时不再二次随机抽样）
                for c in candidates:
                    avg, var, robust, _, pvt_y_pairs = self.merged_agents[i].evaluate(
                        c, phase="stage2"
                    )

                    self._refresh_simulation_count()

                    if robust <= self.min_pool_robust:
                        print(f"样本被过滤(robust={robust:.3f} <= {self.min_pool_robust})")
                        continue

                    self._maybe_full_pvt_and_log(
                        pvt_y_pairs,
                        c,
                        tag=f"[Stage2|MergedAgent_{i}]",
                        stage_level=2,
                    )
                    self.merged_agents[i].append_sample(
                        c, robust, estimated=False, meta={"source": "stage2_eval"}
                    )

            self.merged_agents[i].candidates = []

    def train_last_layer(self, steps_per_agent=20):
        """按难度排名合并后的三个 Agent 再合并为最终 Agent。"""
        stage = 3
        self.last_agent = self.merge_three_clusters(
            self.merged_agents[0], self.merged_agents[1], self.merged_agents[2], stage
        )

        for count in range(steps_per_agent):
            self.last_agent.train_step()
            candidates = self.last_agent.generate_candidates_step(num_candidates=3)
            print(f"最后一层，第{count}轮,最大训练轮次：{steps_per_agent}")
            # 评估全部返回的候选（不再二次随机抽样）

            for c in candidates:
                avg, var, robust, _, pvt_y_pairs = self.last_agent.evaluate(
                    c, phase="stage3"
                )

                self._refresh_simulation_count()

                if robust <= self.min_pool_robust:
                    print(f"样本被过滤(robust={robust:.3f} <= {self.min_pool_robust})")
                    continue

                self.last_agent.append_sample(
                    c, robust, estimated=False, meta={"source": "stage3_eval"}
                )
                self._maybe_full_pvt_and_log(
                    pvt_y_pairs, c, tag="[Stage3|LastAgent]", stage_level=3
                )

            self.last_agent.candidates = []

        
        #进行验证
        # for verification_unit in self.Validation_set:
        #    self.last_agent.verify(verification_unit)
        print("最后层验证跳过(Validation_set为空)")
            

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
                print(f"总时间：{endtime - start_time}")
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
            "正式论文统计请确保前置阶段重新运行或 BANDGAP_DISABLE_CACHE=1。"
        )
        return "cold"

    # restored 模式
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
            print("[SimulationTracker] 配置指纹不匹配，拒绝恢复；将按 cold 口径继续（次数从当前累计）。")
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
            "（缺快照，或初始采样已重跑与旧聚类缓存不一致；理论上约 15×5=75）。"
            "建议删除对应 Bandgap_grouped/center/sim_tracker pkl 后重跑聚类。"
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
    # 重定向 stdout 到 Logger
    sys.stdout = Logger(LOG_FILE_PATH)
    print(f"日志文件路径: {LOG_FILE_PATH}")
    print(f"开始时间: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime())}")

    cache_mode = _env_cache_mode()
    disable_cache = _env_disable_cache()
    print(f"[cache] BANDGAP_CACHE_MODE={cache_mode} | DISABLE_CACHE={disable_cache}")

    for seed in [2,3,5,6,7,8,9]:
        pipeline_start_time = time.time()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        raised = None

        # 每个 seed 独立的端到端计数器
        tracker = reset_tracker(start_time=pipeline_start_time)
        # 进度 CSV 必须在初始采样前创建，覆盖 prior / LHS / 聚类等前置仿真
        progress_csv_path = os.path.join(
            RESULT_DIRECTORY, f"BANDGAP_progress_seed_{seed}.csv"
        )
        reset_progress_recorder(seed=seed, csv_path=progress_csv_path)
        print(f"[progress] 已创建 {progress_csv_path}")

        bounds = generate_initial_bounds_bandgap()
        config_id = build_run_config_id(
            seed, bounds, initial_sample_count=300, n_clusters=5
        )
        tracker.set_meta(
            config_id=config_id,
            cache_mode=cache_mode,
            pvt_count=15,
            time_comparable=True,
        )
        print(f"[config] seed={seed} config_id={config_id}")

        try:
            samples_from_cache = False
            dbx = None
            initial_sampling_simulation_count = 0
            snap_samples = None

            # cold（默认/论文）：不读缓存，前置阶段全部重跑，次数与时间同属本次运行。
            # restored：可读缓存并在 config_id 一致时恢复 Tracker。
            # BANDGAP_DISABLE_CACHE=1：强制等同 cold（不读不写 pkl）。
            allow_read_cache = (cache_mode == "restored") and (not disable_cache)
            if allow_read_cache:
                dbx, initial_sampling_simulation_count, snap_samples, _cfg = load_samples(seed)
                samples_from_cache = dbx is not None
            else:
                print(
                    f"[cache] seed={seed} 使用 cold 口径：跳过样本缓存读取，"
                    f"将重新运行初始采样（BANDGAP_CACHE_MODE={cache_mode}, "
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
                violation_calculator = Initial_Sampling_With_Constraint_Violation(
                    dbx, seed, sample_size=5, n_clusters=5, n_init=10, random_state=seed
                )
                grouped_pvt_dict, center_result = violation_calculator.violation_optimizer()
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
                # restored 被拒绝时，若仍想用缓存的分组结果可以继续，但次数口径为 cold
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

