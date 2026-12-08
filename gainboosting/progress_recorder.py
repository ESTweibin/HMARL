"""
Gainboosting 进度评价记录器（仅用于 GAINBOOSTING_progress_seed_{seed}.csv）。

- 整个 seed 生命周期共用；由父进程写文件。
- 不改 SimulationTracker 计数语义；Simulation_Count / running_time 取自 tracker。
- score 仅用于进度 CSV，不进入 Agent / FoM / reward。
- 正式边界取 SPECS / FINAL_CONSTRAINTS：Gain>=80, GBW>=5, 60<=PM<=120, 0<Power<=2500。
- best_median_power 统计所有有效阶段（含不合格设计），
  与 Coordinator 优质候选 CSV 的 best_candidate_median_power 相互独立。
- 全 PVT 仅当恰好覆盖 45 个唯一规定角点时标为 _full_45pvt。
"""

from __future__ import annotations

import csv
import math
import os
import threading
from typing import Any, List, Optional, Sequence, Tuple

from simulation_tracker import (
    FINAL_CONSTRAINTS,
    check_full_pvt_coverage,
    default_all_pvt_list,
    get_tracker,
    is_failed_result,
)

PROGRESS_CSV_COLUMNS = [
    "seed",
    "Simulation_Count",
    "running_time",
    "phase",
    "median_power",
    "best_median_power",
    "score",
    "best_score",
]

_GLOBAL_RECORDER: Optional["ProgressRecorder"] = None
_RECORDER_LOCK = threading.Lock()


def _clip01(z: float) -> float:
    return min(1.0, max(0.0, float(z)))


def _load_specs():
    """延迟导入正式 SPECS，避免与 A2C_Network 形成顶层循环依赖。"""
    from A2C_Network_gainboosting import SPECS

    return SPECS


def _constraint_bounds():
    """优先 SPECS；与 FINAL_CONSTRAINTS 保持一致。"""
    try:
        specs = _load_specs()
        return (
            float(specs["Gain"]["bound"]),
            float(specs["GBW"]["bound"]),
            float(specs["PM"]["min"]),
            float(specs["PM"]["max"]),
            float(specs["Power"]["bound"]),
        )
    except Exception:
        return (
            float(FINAL_CONSTRAINTS["gain_min"]),
            float(FINAL_CONSTRAINTS["gbw_min"]),
            float(FINAL_CONSTRAINTS["pm_min"]),
            float(FINAL_CONSTRAINTS["pm_max"]),
            float(FINAL_CONSTRAINTS["power_max"]),
        )


def _parse_y(y) -> Optional[List[float]]:
    if y is None:
        return None
    try:
        vals = [float(v) for v in y[:4]]
    except (TypeError, ValueError, IndexError):
        return None
    if len(vals) < 4:
        return None
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        return None
    return vals


def _is_nonphysical_metrics(vals: Sequence[float]) -> bool:
    """Gain/GBW/PM/Power 出现非物理值（<=0）。"""
    gain, gbw, pm, power = vals
    return gain <= 0.0 or gbw <= 0.0 or pm <= 0.0 or power <= 0.0


def compute_progress_score(pvt_y_pairs: Sequence[Tuple[Any, Any]]) -> float:
    """统一进度分数 S（不替换 FoM / reward）。

    V = max{所有已评价角点的四项违规量}；
    失败/无效/非物理 → -1；
    V>0 → -V；
    V==0 → 最差优化余量均值（PM 分母固定 30）。
    """
    if not pvt_y_pairs:
        return -1.0

    gain_min, gbw_min, pm_min, pm_max, power_max = _constraint_bounds()
    pm_margin_den = 30.0  # min(PM-60, 120-PM)/30

    parsed: List[List[float]] = []
    for _, y in pvt_y_pairs:
        if is_failed_result(y):
            return -1.0
        vals = _parse_y(y)
        if vals is None or _is_nonphysical_metrics(vals):
            return -1.0
        parsed.append(vals)

    if not parsed:
        return -1.0

    v_all: List[float] = []
    for gain, gbw, pm, power in parsed:
        v_all.append(_clip01((gain_min - gain) / gain_min))
        v_all.append(_clip01((gbw_min - gbw) / gbw_min))
        v_all.append(
            _clip01(max((pm_min - pm) / pm_min, (pm - pm_max) / pm_max, 0.0))
        )
        v_all.append(_clip01((power - power_max) / power_max))

    V = max(v_all) if v_all else 1.0
    if V > 0.0:
        return float(-V)

    g_gain = min(_clip01((g - gain_min) / gain_min) for g, _, _, _ in parsed)
    g_gbw = min(_clip01((gbw - gbw_min) / gbw_min) for _, gbw, _, _ in parsed)
    g_pm = min(
        _clip01(min(pm - pm_min, pm_max - pm) / pm_margin_den)
        for _, _, pm, _ in parsed
    )
    g_power = min(
        _clip01((power_max - power) / power_max) for _, _, _, power in parsed
    )
    return float((g_gain + g_gbw + g_pm + g_power) / 4.0)


def compute_median_power(pvt_y_pairs: Sequence[Tuple[Any, Any]]) -> Optional[float]:
    """整批功耗中位数（µW）；任一方失败/无效/非有限/非正功耗则返回 None（留空）。"""
    if not pvt_y_pairs:
        return None

    powers: List[float] = []
    for _, y in pvt_y_pairs:
        if is_failed_result(y):
            return None
        vals = _parse_y(y)
        if vals is None:
            return None
        power = float(vals[3])
        if power <= 0.0:
            return None
        powers.append(power)

    if not powers:
        return None

    powers_sorted = sorted(powers)
    n = len(powers_sorted)
    mid = n // 2
    if n % 2 == 1:
        return float(powers_sorted[mid])
    return float(0.5 * (powers_sorted[mid - 1] + powers_sorted[mid]))


def format_phase_label(
    kind: str,
    pvt_y_pairs: Sequence[Tuple[Any, Any]],
    *,
    expected_pvts: Optional[Sequence] = None,
) -> str:
    """生成 phase 列：单角点带角点名；全 45 覆盖用 _full_45pvt；否则 subset_Npvt。"""
    kind = str(kind or "unknown")
    n = len(pvt_y_pairs)
    if n == 1:
        pvt = str(pvt_y_pairs[0][0])
        return f"{kind}_single_pvt:{pvt}"

    if expected_pvts is None:
        expected_pvts = default_all_pvt_list()
    if check_full_pvt_coverage(pvt_y_pairs, expected_pvts):
        return f"{kind}_full_45pvt"
    return f"{kind}_subset_{n}pvt"


class ProgressRecorder:
    """父进程进度 CSV 写手；线程安全，写后 flush。"""

    def __init__(self, seed: int, csv_path: str):
        self.seed = int(seed)
        self.csv_path = str(csv_path)
        self.best_median_power: Optional[float] = None
        self.best_score: Optional[float] = None
        self._lock = threading.Lock()
        self._row_count = 0
        self._init_csv()

    def _init_csv(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.csv_path)) or ".", exist_ok=True)
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(PROGRESS_CSV_COLUMNS)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass

    def record_evaluation(
        self,
        kind: str,
        pvt_y_pairs: Sequence[Tuple[Any, Any]],
        *,
        expected_pvts: Optional[Sequence] = None,
        phase_label: Optional[str] = None,
    ) -> dict:
        """记录一次评价（单角点或整批多角点仅一行）。"""
        pairs = list(pvt_y_pairs or [])
        label = (
            phase_label
            if phase_label is not None
            else format_phase_label(kind, pairs, expected_pvts=expected_pvts)
        )
        score = compute_progress_score(pairs)
        median_power = compute_median_power(pairs)

        tracker = get_tracker()
        sim_count = int(tracker.total_attempted_calls)
        running_time = float(tracker.elapsed_seconds())

        with self._lock:
            if median_power is not None:
                if self.best_median_power is None or median_power < self.best_median_power:
                    self.best_median_power = float(median_power)

            if self.best_score is None:
                self.best_score = float(score)
            else:
                self.best_score = max(float(self.best_score), float(score))

            row = [
                self.seed,
                sim_count,
                f"{running_time:.6f}",
                label,
                "" if median_power is None else float(median_power),
                "" if self.best_median_power is None else float(self.best_median_power),
                float(score),
                "" if self.best_score is None else float(self.best_score),
            ]
            with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row)
                f.flush()
                try:
                    os.fsync(f.fileno())
                except OSError:
                    pass
            self._row_count += 1

        return {
            "phase": label,
            "Simulation_Count": sim_count,
            "running_time": running_time,
            "median_power": median_power,
            "best_median_power": self.best_median_power,
            "score": score,
            "best_score": self.best_score,
        }


def get_progress_recorder() -> Optional[ProgressRecorder]:
    with _RECORDER_LOCK:
        return _GLOBAL_RECORDER


def reset_progress_recorder(seed: int, csv_path: str) -> ProgressRecorder:
    """创建/重置当前 seed 的进度记录器并写入表头。"""
    global _GLOBAL_RECORDER
    with _RECORDER_LOCK:
        _GLOBAL_RECORDER = ProgressRecorder(seed=seed, csv_path=csv_path)
        return _GLOBAL_RECORDER


def record_progress(
    kind: str,
    pvt_y_pairs: Sequence[Tuple[Any, Any]],
    *,
    expected_pvts: Optional[Sequence] = None,
    phase_label: Optional[str] = None,
) -> Optional[dict]:
    """安全记录：无 recorder 时跳过（子进程 / 未初始化）。"""
    rec = get_progress_recorder()
    if rec is None:
        return None
    return rec.record_evaluation(
        kind,
        pvt_y_pairs,
        expected_pvts=expected_pvts,
        phase_label=phase_label,
    )
