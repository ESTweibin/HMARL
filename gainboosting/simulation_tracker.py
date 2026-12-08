"""
Gainboosting 专用 Spectre 仿真计数器。

计数单位（主列 total_attempted_calls / Simulation_Count）：
  一次「设计参数 × 一个 PVT 角点」的评估尝试 = 1。
  失败尝试也计数；全 45 角点验证通常增加 45。
  不得混用 Bandgap1 的 15-PVT / TC·PSRR / Power=500 常量。

spectre_retry_launches（另列）：
  同一 design×PVT 尝试内，底层额外启动 Spectre 的次数。
  与 total_attempted_calls 口径不同：主列是评估尝试，本列是额外进程启动。

首次可行：仅当同一设计完成完整全 45-PVT 验证且全部合格时，
  才通过 mark_first_feasible() 登记；单角点合格绝不触发。

并行：父进程在成功 submit 后 begin_call，拿到结果后 finish_call；
  子进程 precounted=True，不得指望子进程全局 tracker 自动同步。
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

# 阶段标签（写入 CSV 时按此顺序展开 phase_calls）
KNOWN_PHASES = [
    "prior",
    "initial_lhs",
    "local_search",
    "noise",
    "pvt_clustering",
    "initial_injection",
    "transfer_anchor",
    "stage1",
    "stage2",
    "stage3",
    "full_pvt_validation",
    "verify",
    "unknown",
]

INITIAL_SAMPLING_PHASES = (
    "prior",
    "initial_lhs",
    "local_search",
    "noise",
)

# 与 pvtf / A2C 一致的失败占位
FAIL_Y_EXCEPTION = [0.0, 0.0, 0.0, 5000.0]
FAIL_Y_ZERO = [0.0, 0.0, 0.0, 0.0]

# 正式 Power 上限（uW）；与 A2C_Network_gainboosting.SPECS 一致
POWER_TARGET_UW = 2500.0

# 最终设计约束（单角点 / 全 PVT 可行判定）——来自本电路 SPECS
FINAL_CONSTRAINTS = {
    "gain_min": 80.0,
    "gbw_min": 5.0,
    "pm_min": 60.0,
    "pm_max": 120.0,
    "power_max": POWER_TARGET_UW,
}

EXPECTED_PVT_COUNT = 45  # 5×3×3
TRACKER_SCHEMA_VERSION = "2.0-gainboosting"

_SIMULATOR_OVERRIDE: Optional[Callable] = None

# 同进程内最近一次仿真的 Spectre 启动统计（供父进程读取；子进程需经返回值上报）
_LAST_SPECTRE_LAUNCHES = 0
_LAST_SPECTRE_RETRIES = 0
_LAUNCH_LOCK = threading.Lock()


def set_simulator_override(fn: Optional[Callable]) -> None:
    """设置/清除 mock 仿真器。fn(pvt, x_list) -> y。None 表示恢复真实 Spectre。"""
    global _SIMULATOR_OVERRIDE
    _SIMULATOR_OVERRIDE = fn


def record_spectre_launch_stats(*, launches: int, retries: int = 0) -> None:
    """供 pvtf 在同进程内登记本次调用的 Spectre 启动次数。"""
    global _LAST_SPECTRE_LAUNCHES, _LAST_SPECTRE_RETRIES
    with _LAUNCH_LOCK:
        _LAST_SPECTRE_LAUNCHES = int(launches)
        _LAST_SPECTRE_RETRIES = int(retries)


def get_last_spectre_launch_stats() -> tuple:
    """返回 (launches, retries)。retries = 同一尝试内的额外启动次数。"""
    with _LAUNCH_LOCK:
        return int(_LAST_SPECTRE_LAUNCHES), int(_LAST_SPECTRE_RETRIES)


def is_failed_result(y) -> bool:
    """判定单次仿真结果是否失败（无效 / fatal / 占位失败值）。

    注意：PM>120 等普通指标违约不算失败。
    """
    if y is None:
        return True
    try:
        vals = [float(v) for v in y[:4]]
    except Exception:
        return True
    if len(vals) < 4:
        return True
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        return True
    if all(abs(a - b) <= 1e-12 for a, b in zip(vals, FAIL_Y_EXCEPTION)):
        return True
    if all(abs(a - b) <= 1e-12 for a, b in zip(vals, FAIL_Y_ZERO)):
        return True
    return False


def is_feasible_result(y) -> bool:
    """单角点是否满足正式 SPECS：
    Gain>=80, GBW>=5, 60<=PM<=120, 0<Power<=POWER_TARGET_UW。

    注意：单角点合格不能代表全 PVT 可行。
    """
    if is_failed_result(y):
        return False
    gain, gbw, pm, power = [float(v) for v in y[:4]]
    return (
        gain >= float(FINAL_CONSTRAINTS["gain_min"])
        and gbw >= float(FINAL_CONSTRAINTS["gbw_min"])
        and float(FINAL_CONSTRAINTS["pm_min"]) <= pm <= float(FINAL_CONSTRAINTS["pm_max"])
        and 0.0 < power <= float(FINAL_CONSTRAINTS["power_max"])
    )


def default_all_pvt_list() -> List[str]:
    """与 Coordinator / Initial_sample_violation 一致：5×3×3 = 45。"""
    return [f"{i}{j}{k}" for i in range(5) for j in range(3) for k in range(3)]


def check_full_pvt_coverage(
    pvt_y_pairs: Sequence,
    expected_pvts: Optional[Sequence] = None,
) -> bool:
    """完整性检查：恰好 45 个唯一角点，且集合等于 expected。"""
    if expected_pvts is None:
        expected_pvts = default_all_pvt_list()
    expected = [str(p) for p in expected_pvts]
    if len(pvt_y_pairs) != len(expected):
        return False
    observed = [str(pvt) for pvt, _ in pvt_y_pairs]
    if len(observed) != len(set(observed)):
        return False
    return set(observed) == set(expected)


def check_full_pvt_metrics(pvt_y_pairs: Sequence) -> bool:
    """指标约束检查：每个结果非失败且满足正式 SPECS。"""
    if not pvt_y_pairs:
        return False
    for _, y in pvt_y_pairs:
        if not is_feasible_result(y):
            return False
    return True


def is_full_pvt_feasible(
    pvt_y_pairs: Sequence,
    expected_pvts: Optional[Sequence] = None,
) -> bool:
    """完整全 45-PVT 可行：覆盖完整 + 全部角点满足正式约束。"""
    return check_full_pvt_coverage(pvt_y_pairs, expected_pvts) and check_full_pvt_metrics(
        pvt_y_pairs
    )


def _stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def compute_config_id(
    *,
    bounds: Any = None,
    pvt_list: Optional[Sequence] = None,
    constraints: Optional[Dict] = None,
    initial_sample_count: Any = None,
    seed: Any = None,
    stage_labels: Optional[Sequence] = None,
    extra: Optional[Dict] = None,
    display_len: int = 16,
) -> str:
    """稳定配置指纹（SHA-256 截断）。不使用内置 hash()。"""
    resolved_constraints = (
        dict(constraints) if constraints is not None else dict(FINAL_CONSTRAINTS)
    )
    resolved_constraints["power_max"] = float(
        resolved_constraints.get("power_max", POWER_TARGET_UW)
    )
    resolved_extra = dict(extra or {})
    resolved_extra["POWER_TARGET_UW"] = float(POWER_TARGET_UW)
    payload = {
        "schema": TRACKER_SCHEMA_VERSION,
        "bounds": bounds,
        "pvt_list": [str(p) for p in (pvt_list if pvt_list is not None else default_all_pvt_list())],
        "constraints": resolved_constraints,
        "POWER_TARGET_UW": float(POWER_TARGET_UW),
        "initial_sample_count": initial_sample_count,
        "seed": seed,
        "stage_labels": list(stage_labels) if stage_labels is not None else list(KNOWN_PHASES),
        "extra": resolved_extra,
    }
    digest = hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()
    return digest[: max(12, min(int(display_len), 64))]


CSV_FIELD_ORDER = [
    "seed",
    "config_id",
    "cache_mode",
    "total_attempted_calls",
    "failed_calls",
    "retry_calls",
    "spectre_retry_launches",
    "successful_calls",
    "pending_calls",
    "first_feasible_call",
    "first_feasible_time_seconds",
    "feasible_found",
    "full_pvt_checks_attempted",
    "full_pvt_checks_completed",
    "full_pvt_checks_feasible",
    "total_runtime_seconds",
    "worker_count",
    "pvt_count",
    "termination_reason",
    "final_best_metrics",
    "time_comparable",
    "count_unit_note",
] + [f"phase_{p}" for p in KNOWN_PHASES]

COUNT_UNIT_NOTE = (
    "total_attempted_calls=design×PVT_attempt(fail_included); "
    "spectre_retry_launches=extra_Spectre_starts_within_same_attempt; "
    "full_45_PVT_validation_typically_+45"
)


class SimulationTracker:
    """进程内唯一计数器；并行提交时在父进程 begin_call，完成后 finish_call。"""

    def __init__(self, start_time: Optional[float] = None):
        self._lock = threading.Lock()
        self.reset(start_time=start_time)

    def reset(self, start_time: Optional[float] = None) -> None:
        with self._lock:
            self._reset_unlocked(start_time=start_time)

    def _reset_unlocked(self, start_time: Optional[float] = None) -> None:
        self.total_attempted_calls = 0
        self.successful_calls = 0
        self.failed_calls = 0
        # retry_calls：调用方显式 is_retry=True 的整次评估重试
        self.retry_calls = 0
        # spectre_retry_launches：同一次评估内额外 Spectre 启动
        self.spectre_retry_launches = 0
        self.phase_calls: Dict[str, int] = OrderedDict((p, 0) for p in KNOWN_PHASES)
        self.first_feasible_call: Optional[int] = None
        self.first_feasible_time_seconds: Optional[float] = None
        self.full_pvt_checks_attempted = 0
        self.full_pvt_checks_completed = 0
        self.full_pvt_checks_feasible = 0
        self.start_time = float(start_time) if start_time is not None else time.time()
        self.prefix_runtime_seconds = 0.0
        self.config_id: Optional[str] = None
        self.cache_mode: str = "cold"
        self.worker_count: int = 0
        self.pvt_count: int = EXPECTED_PVT_COUNT
        self.termination_reason: Optional[str] = None
        self.final_best_metrics: Optional[Dict[str, Any]] = None
        self.time_comparable: bool = True
        self._pending: Set[int] = set()
        self._finished: Set[int] = set()
        self._next_call_id = 1

    def _elapsed_unlocked(self) -> float:
        return float(self.prefix_runtime_seconds) + (time.time() - float(self.start_time))

    def elapsed_seconds(self) -> float:
        with self._lock:
            return self._elapsed_unlocked()

    def set_meta(
        self,
        *,
        config_id: Optional[str] = None,
        cache_mode: Optional[str] = None,
        pvt_count: Optional[int] = None,
        time_comparable: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if config_id is not None:
                self.config_id = str(config_id)
            if cache_mode is not None:
                self.cache_mode = str(cache_mode)
            if pvt_count is not None:
                self.pvt_count = int(pvt_count)
            if time_comparable is not None:
                self.time_comparable = bool(time_comparable)

    def note_workers(self, n: int) -> None:
        n = int(n)
        if n <= 0:
            return
        with self._lock:
            if n > self.worker_count:
                self.worker_count = n

    def note_spectre_retries(self, n: int) -> None:
        """登记同一 design×PVT 尝试内的额外 Spectre 启动次数（由父进程汇总）。"""
        n = int(n)
        if n <= 0:
            return
        with self._lock:
            self.spectre_retry_launches += n

    def set_termination_reason(self, reason: str) -> None:
        with self._lock:
            reason = str(reason)
            if reason in ("exception", "keyboard_interrupt"):
                self.termination_reason = reason
                return
            if self.termination_reason == "first_feasible_found" and reason != "first_feasible_found":
                return
            if self.termination_reason is None:
                self.termination_reason = reason
                return
            self.termination_reason = reason

    def set_final_best_metrics(self, metrics: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self.final_best_metrics = dict(metrics) if metrics is not None else None

    def begin_call(self, phase: str, *, is_retry: bool = False) -> int:
        """调用前计数（失败也占一次）。返回唯一 call_id。

        仅在任务成功提交后调用；未成功提交不得预记。
        is_retry=True 时额外累加 retry_calls。
        """
        phase = str(phase or "unknown")
        with self._lock:
            call_id = int(self._next_call_id)
            self._next_call_id += 1
            self.total_attempted_calls += 1
            if phase not in self.phase_calls:
                self.phase_calls[phase] = 0
            self.phase_calls[phase] += 1
            self._pending.add(call_id)
            if is_retry:
                self.retry_calls += 1
            return call_id

    def finish_call(
        self,
        failed: bool,
        y=None,
        call_index: Optional[int] = None,
        call_id: Optional[int] = None,
        spectre_retries: int = 0,
    ) -> None:
        """调用结束后登记成功/失败；可选汇总子进程上报的 spectre_retries。"""
        cid = call_id if call_id is not None else call_index
        with self._lock:
            if cid is None:
                if not self._pending:
                    return
                cid = min(self._pending)
            cid = int(cid)
            if cid in self._finished:
                return
            if cid not in self._pending:
                return
            self._pending.discard(cid)
            self._finished.add(cid)
            if failed:
                self.failed_calls += 1
            else:
                self.successful_calls += 1
            retries = int(spectre_retries or 0)
            if retries > 0:
                self.spectre_retry_launches += retries

    def mark_first_feasible(
        self,
        call_index: Optional[int] = None,
        elapsed_seconds: Optional[float] = None,
    ) -> bool:
        """显式登记首次全 45-PVT 可行事件。仅第一次生效。"""
        with self._lock:
            if self.first_feasible_call is not None:
                return False
            self.first_feasible_call = (
                int(call_index)
                if call_index is not None
                else int(self.total_attempted_calls)
            )
            if elapsed_seconds is not None:
                self.first_feasible_time_seconds = float(elapsed_seconds)
            else:
                self.first_feasible_time_seconds = self._elapsed_unlocked()
            if self.termination_reason is None:
                self.termination_reason = "first_feasible_found"
            return True

    def begin_full_pvt_check(self) -> int:
        """开始一次完整 45-PVT 验证批次。"""
        with self._lock:
            self.full_pvt_checks_attempted += 1
            return int(self.full_pvt_checks_attempted)

    def complete_full_pvt_check(self, *, feasible: bool = False) -> None:
        with self._lock:
            self.full_pvt_checks_completed += 1
            if feasible:
                self.full_pvt_checks_feasible += 1

    def record_full_pvt_feasible(self) -> None:
        with self._lock:
            self.full_pvt_checks_feasible += 1

    def credit_legacy_initial_sampling(self, n: int, phase: str = "initial_lhs") -> None:
        """旧 pkl 仅有初始采样总次数、无 phase 明细时的回退记账。"""
        n = int(n)
        if n <= 0:
            return
        phase = str(phase or "initial_lhs")
        with self._lock:
            self.total_attempted_calls += n
            if phase not in self.phase_calls:
                self.phase_calls[phase] = 0
            self.phase_calls[phase] += n
            self._next_call_id = self.total_attempted_calls + 1

    def phase_sum(self, phases: Iterable[str]) -> int:
        with self._lock:
            return int(sum(self.phase_calls.get(p, 0) for p in phases))

    def initial_sampling_count(self) -> int:
        return self.phase_sum(INITIAL_SAMPLING_PHASES)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "schema_version": TRACKER_SCHEMA_VERSION,
                "total_attempted_calls": int(self.total_attempted_calls),
                "successful_calls": int(self.successful_calls),
                "failed_calls": int(self.failed_calls),
                "retry_calls": int(self.retry_calls),
                "spectre_retry_launches": int(self.spectre_retry_launches),
                "pending_calls": len(self._pending),
                "phase_calls": dict(self.phase_calls),
                "first_feasible_call": self.first_feasible_call,
                "first_feasible_time_seconds": self.first_feasible_time_seconds,
                "full_pvt_checks_attempted": int(self.full_pvt_checks_attempted),
                "full_pvt_checks_completed": int(self.full_pvt_checks_completed),
                "full_pvt_checks_feasible": int(self.full_pvt_checks_feasible),
                "start_time": float(self.start_time),
                "prefix_runtime_seconds": float(self.prefix_runtime_seconds),
                "elapsed_seconds": self._elapsed_unlocked(),
                "config_id": self.config_id,
                "cache_mode": self.cache_mode,
                "worker_count": int(self.worker_count),
                "pvt_count": int(self.pvt_count),
                "termination_reason": self.termination_reason,
                "final_best_metrics": self.final_best_metrics,
                "time_comparable": bool(self.time_comparable),
                "count_unit_note": COUNT_UNIT_NOTE,
            }

    def restore(
        self,
        payload: Optional[Dict[str, Any]],
        *,
        keep_start_time: bool = True,
        restore_runtime: bool = True,
        expected_config_id: Optional[str] = None,
        allow_legacy: bool = False,
    ) -> str:
        """从快照恢复计数。

        返回：ok / legacy / mismatch / empty。
        旧缓存无可信 config_id 时默认拒绝；不得伪造漏掉的聚类/注入次数。
        """
        if not payload:
            return "empty"

        snap_cfg = payload.get("config_id")
        if snap_cfg is None:
            if not allow_legacy:
                print(
                    "[SimulationTracker] 拒绝恢复：旧缓存缺少 config_id（legacy）。"
                    "正式论文统计请使用 cold 模式重跑；调试可用 allow_legacy=True。"
                )
                return "legacy"
            status = "legacy"
        elif expected_config_id is not None and str(snap_cfg) != str(expected_config_id):
            print(
                f"[SimulationTracker] 拒绝恢复：config_id 不匹配 "
                f"(cache={snap_cfg}, current={expected_config_id})"
            )
            return "mismatch"
        else:
            status = "ok"

        with self._lock:
            self.total_attempted_calls = int(payload.get("total_attempted_calls", 0))
            self.successful_calls = int(payload.get("successful_calls", 0))
            self.failed_calls = int(payload.get("failed_calls", 0))
            self.retry_calls = int(payload.get("retry_calls", 0))
            self.spectre_retry_launches = int(payload.get("spectre_retry_launches", 0))
            restored_phases = payload.get("phase_calls") or {}
            self.phase_calls = OrderedDict((p, 0) for p in KNOWN_PHASES)
            for k, v in restored_phases.items():
                if str(k) == "recursive_search":
                    continue
                self.phase_calls[str(k)] = int(v)
            self.first_feasible_call = payload.get("first_feasible_call", None)
            if self.first_feasible_call is not None:
                self.first_feasible_call = int(self.first_feasible_call)
            self.first_feasible_time_seconds = payload.get(
                "first_feasible_time_seconds", None
            )
            if self.first_feasible_time_seconds is not None:
                self.first_feasible_time_seconds = float(
                    self.first_feasible_time_seconds
                )
            self.full_pvt_checks_attempted = int(
                payload.get("full_pvt_checks_attempted", 0)
            )
            self.full_pvt_checks_completed = int(
                payload.get("full_pvt_checks_completed", 0)
            )
            self.full_pvt_checks_feasible = int(
                payload.get("full_pvt_checks_feasible", 0)
            )
            self.config_id = (
                str(snap_cfg) if snap_cfg is not None else self.config_id
            )
            if payload.get("cache_mode"):
                self.cache_mode = str(payload["cache_mode"])
            self.worker_count = int(payload.get("worker_count", self.worker_count) or 0)
            self.pvt_count = int(
                payload.get("pvt_count", self.pvt_count) or EXPECTED_PVT_COUNT
            )
            if payload.get("termination_reason") is not None:
                self.termination_reason = str(payload["termination_reason"])
            if payload.get("final_best_metrics") is not None:
                self.final_best_metrics = payload["final_best_metrics"]

            self._pending = set()
            self._finished = set()
            self._next_call_id = self.total_attempted_calls + 1

            has_runtime = (
                "elapsed_seconds" in payload
                or "prefix_runtime_seconds" in payload
            )
            if restore_runtime and has_runtime:
                prefix = payload.get("prefix_runtime_seconds")
                if prefix is None:
                    prefix = payload.get("elapsed_seconds", 0.0)
                self.prefix_runtime_seconds = float(prefix or 0.0)
                if keep_start_time:
                    self.start_time = time.time()
                elif "start_time" in payload:
                    self.start_time = float(payload["start_time"])
                self.time_comparable = True
            else:
                self.prefix_runtime_seconds = 0.0
                if not keep_start_time and "start_time" in payload:
                    self.start_time = float(payload["start_time"])
                self.time_comparable = False if status == "legacy" or not has_runtime else True
                if not has_runtime:
                    self.time_comparable = False
                    print(
                        "[SimulationTracker] 警告：缓存无历史运行时间，"
                        "total_runtime / first_feasible_time 与调用次数可能不属于同一次完整实验。"
                    )

            if status == "legacy":
                self.cache_mode = "restored_legacy"
            else:
                self.cache_mode = "restored"

        return status

    def save_csv(self, path: str, seed: Optional[int] = None) -> None:
        """原子写入 simulation_count CSV（UTF-8，稳定字段顺序）。"""
        data = self.to_dict()
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

        feasible_found = data["first_feasible_call"] is not None
        metrics = data.get("final_best_metrics")
        if metrics is None:
            metrics_str = ""
        else:
            metrics_str = json.dumps(metrics, ensure_ascii=False, sort_keys=True)

        runtime = data["elapsed_seconds"] if data.get("time_comparable", True) else ""
        first_t = data["first_feasible_time_seconds"]
        if first_t is not None:
            first_t_str = f"{float(first_t):.6f}"
        else:
            first_t_str = ""

        row_map = {
            "seed": "" if seed is None else seed,
            "config_id": data.get("config_id") or "",
            "cache_mode": data.get("cache_mode") or "",
            "total_attempted_calls": data["total_attempted_calls"],
            "failed_calls": data["failed_calls"],
            "retry_calls": data["retry_calls"],
            "spectre_retry_launches": data["spectre_retry_launches"],
            "successful_calls": data["successful_calls"],
            "pending_calls": data["pending_calls"],
            "first_feasible_call": (
                "" if data["first_feasible_call"] is None else data["first_feasible_call"]
            ),
            "first_feasible_time_seconds": first_t_str,
            "feasible_found": str(bool(feasible_found)).lower(),
            "full_pvt_checks_attempted": data["full_pvt_checks_attempted"],
            "full_pvt_checks_completed": data["full_pvt_checks_completed"],
            "full_pvt_checks_feasible": data["full_pvt_checks_feasible"],
            "total_runtime_seconds": (
                f"{float(runtime):.6f}" if runtime != "" else ""
            ),
            "worker_count": data.get("worker_count", ""),
            "pvt_count": data.get("pvt_count", ""),
            "termination_reason": data.get("termination_reason") or "",
            "final_best_metrics": metrics_str,
            "time_comparable": str(bool(data.get("time_comparable", True))).lower(),
            "count_unit_note": COUNT_UNIT_NOTE,
        }
        for p in KNOWN_PHASES:
            row_map[f"phase_{p}"] = data["phase_calls"].get(p, 0)

        extra_phases = [
            k for k in data["phase_calls"] if k not in KNOWN_PHASES
        ]
        header = list(CSV_FIELD_ORDER) + [f"phase_{p}" for p in extra_phases]
        for p in extra_phases:
            row_map[f"phase_{p}"] = data["phase_calls"].get(p, 0)

        row = [row_map.get(h, "") for h in header]

        dir_name = os.path.dirname(os.path.abspath(path)) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".simcount_", suffix=".csv", dir=dir_name)
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

        print(
            f"[SimulationTracker] 已保存 {path} | "
            f"total={data['total_attempted_calls']} failed={data['failed_calls']} | "
            f"spectre_retries={data['spectre_retry_launches']} | "
            f"first_feasible_call={data['first_feasible_call']} | "
            f"cache_mode={data.get('cache_mode')} | "
            f"termination={data.get('termination_reason')}"
        )


_GLOBAL_TRACKER: Optional[SimulationTracker] = None
_TRACKER_LOCK = threading.Lock()


def get_tracker() -> SimulationTracker:
    global _GLOBAL_TRACKER
    with _TRACKER_LOCK:
        if _GLOBAL_TRACKER is None:
            _GLOBAL_TRACKER = SimulationTracker()
        return _GLOBAL_TRACKER


def reset_tracker(start_time: Optional[float] = None) -> SimulationTracker:
    global _GLOBAL_TRACKER
    with _TRACKER_LOCK:
        _GLOBAL_TRACKER = SimulationTracker(start_time=start_time)
        return _GLOBAL_TRACKER


def _mock_default_y(pvt, x_list):
    """GAINBOOSTING_MOCK_SIM=1 时的确定性假结果（不启动 Spectre）。"""
    try:
        tip = sum(int(c) for c in str(pvt) if c.isdigit())
    except Exception:
        tip = 0
    return [85.0 + tip * 0.1, 6.0, 70.0, 2000.0]


def run_spectre_simulation(
    pvt,
    x,
    phase: str = "unknown",
    *,
    precounted: bool = False,
    is_retry: bool = False,
    call_id: Optional[int] = None,
):
    """
    唯一允许触发 Spectre 的包装入口（正式算法路径）。

    - 默认：调用前 begin_call，结束后 finish_call（失败也计 1 次）。
    - precounted=True：ProcessPool 子进程用（父进程已 begin_call），
      子进程内不再改计数；父进程在拿到结果后 finish_call，并通过返回值汇总 retries。
    - is_retry=True：显式声明本次为失败后的整次评估重试。
    """
    tracker = get_tracker()
    local_call_id = call_id
    if not precounted:
        local_call_id = tracker.begin_call(phase, is_retry=is_retry)

    spectre_retries = 0
    try:
        x_list = x.tolist() if hasattr(x, "tolist") else list(x)
        record_spectre_launch_stats(launches=0, retries=0)
        if _SIMULATOR_OVERRIDE is not None:
            y = _SIMULATOR_OVERRIDE(pvt, x_list)
        elif os.environ.get("GAINBOOSTING_MOCK_SIM", "").strip() in (
            "1", "true", "True", "YES", "yes",
        ):
            y = _mock_default_y(pvt, x_list)
        else:
            from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit

            y = pvtf_gainboosting_circuit(pvt, x_list)
            _, spectre_retries = get_last_spectre_launch_stats()
    except Exception as e:
        print(f"[run_spectre_simulation] 仿真异常 phase={phase} pvt={pvt}: {e}")
        y = list(FAIL_Y_EXCEPTION)
        _, spectre_retries = get_last_spectre_launch_stats()

    failed = is_failed_result(y)
    if not precounted:
        tracker.finish_call(
            failed=failed,
            y=y,
            call_id=local_call_id,
            spectre_retries=spectre_retries,
        )
    # precounted 路径：由 _simulate_single_pvt 读取 get_last_spectre_launch_stats
    # 上报父进程后 finish_call。
    return y
