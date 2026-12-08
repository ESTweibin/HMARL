from __future__ import annotations

import os
import sys
import time
import math
import json
import pickle
import random
import atexit
import csv
from datetime import datetime
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Callable, Dict

import numpy as np
import pandas as pd  # still used in TuRBO data handling (ok)

import torch
import torch.nn as nn
import torch.optim as optim

# --- gpytorch / pymoo (TuRBO surrogate + candidate generation) ---
import gpytorch
from gpytorch.constraints import Interval
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.models import ExactGP

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.core.variable import Real


# ============================================================
# 0) USER CONFIG (GAINBOOSTING)
# ============================================================
NUM_TRANSISTORS = 27 # 运放27组晶体管（88维参数）
FINGER_RANGE = [1, 60] # 全局NF安全夹紧范围（与 generate_gainboosting.py 一致：NF [1, 60]）

perf_names = ["Gain", "GBW", "PM", "Power"]  # 运放4个指标
SAVE_DIRECTORY = "/home/wjtemp/Yingbang_test1/Yingbang_test/mymodel/gainboosting/Gainboosting_GLOVA_results_9.15"
RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "Gainboosting_glova_results.csv")

# Cache and output controls
USE_CACHE = False  # False: always run real sim; True: reuse cache when available
NEW_RUN_SUBDIR = False  # False: reuse SAVE_DIRECTORY for all runs
RUN_ID = None  # Optional fixed run id string; None -> auto-increment run_###

# 运放约束（方向：1=≤，-1=≥）
cons_loose = {"Gain": (60.0, -1), "GBW": (3.0, -1), "PM": (45.0, -1), "Power": (5000.0, 1)}
cons_tight = {"Gain": (80.0, -1), "GBW": (5.0, -1), "PM": (60.0, 100.0), "Power": (2500.0, 1)}

CACHE_COMPAT_VERSION = 3  # v3: 88维参数布局（27组晶体管），与 generate_gainboosting.py 同步


def _constraint_signature(constraints: Dict[str, Tuple[float, int]]) -> str:
    serial = {k: [float(v[0]), float(v[1])] for k, v in constraints.items()}
    return json.dumps(serial, sort_keys=True)


CURRENT_CONSTRAINT_SIGNATURE = _constraint_signature(cons_tight)


# PVT maps (45 corners / 45 个角点)
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP   = {0: -40,  1:  27,  2: 125}

TYPICAL_C_STR = "011"  # tt, 3.3V, 27C
ALL_PVT_STRINGS: List[str] = [f"{ci}{vi}{ti}"
                             for ci in CORNER_MAP.keys()
                             for vi in VDD_MAP.keys()
                             for ti in TEMP_MAP.keys()]  # 5*3*3 = 45

# === 纯 PVT（每个角点 1 次），不做 mismatch ===
MODE = "C"
SEEDS = list(range(0, 10))

# --- TuRBO knobs ---
TURBO_N_INIT = 40
TURBO_MAX_EVALS = 120
TURBO_BATCH_SIZE = 1
TURBO_GP_TRAIN_STEPS = 50
TURBO_MAX_CHOLESKY = 2000
TURBO_NSGA_POP = 64
TURBO_NSGA_GEN = 1201

# --- RL knobs ---
RL_MAX_ITER = 8000
RL_REPLAY_CAP = 10000
RL_BATCH_SIZE = 10
RL_ENSEMBLE = 5
RL_BETA1 = -3.0
RL_LR_ACTOR = 1e-4
RL_LR_CRITIC = 1e-3
RL_EXPL_STD = 0.1
RL_TRACE_LOG_EVERY = 50

# mode=C 时每次迭代只仿真 1 次
RL_N_PRIME = 1

# Logging / checkpoints
CKPT_EVERY = 20


# ============================================================
# 1) Robust save dir保存目录校验
# ============================================================
def _next_run_dir(base_dir: str) -> str:
    os.makedirs(base_dir, exist_ok=True)
    max_idx = 0
    for name in os.listdir(base_dir):
        if not name.startswith("run_"):
            continue
        suffix = name[4:]
        if not suffix.isdigit():
            continue
        max_idx = max(max_idx, int(suffix))
    return os.path.join(base_dir, f"run_{max_idx + 1:03d}")


def ensure_save_dir():
    global SAVE_DIRECTORY, RESULT_FILE_CSV, RUN_ID

    base_dir = SAVE_DIRECTORY
    if NEW_RUN_SUBDIR:
        if RUN_ID is None:
            base_dir = _next_run_dir(base_dir)
            RUN_ID = os.path.basename(base_dir)
        else:
            base_dir = os.path.join(base_dir, RUN_ID)

    try:
        os.makedirs(base_dir, exist_ok=True)
    except PermissionError:
        base_dir = os.path.join(os.getcwd(), "save_data")
        os.makedirs(base_dir, exist_ok=True)

    SAVE_DIRECTORY = base_dir
    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "Gainboosting_glova_results.csv")


def rl_trace_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Gainboosting_rl_trace_seed_{seed}.csv")


def verify_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Gainboosting_verify_pvt_seed_{seed}.csv")


def seed_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Gainboosting_seed_{seed}.csv")


# ============================================================
# 2) Bounds for gainboosting xvar (88D): [VDD, 6 caps, (w,l,f)*27]电路参数边界生成
# ============================================================
def generate_initial_bounds_gainboosting():
    """
    生成 Gain Boosting 电路的参数边界 (88维, 数值范围与原47维版本一致).
    总维度: 1 (VDD) + 6 (3组电容 W/L: C_load C1/C2, C_comp_OP2 C3/C4, C_comp_OP1 C5/C6)
           + 27*3 (Transistors w1..w27) = 88 维

    分组结构参考 GLOVA_gainboosting_1.py (与网表 pvtf_gainboosting_opamp.scs 一致,
    按"逐组显式定义", 每组 (W, L, NF)); 数值范围保持本文件原值不变:
      VDD: 固定 3.3
      电容 W/L: [10u, 500u]
      Transistor W: [1u, 150u], L: [180n, 5u], NF: [1, 60]
    """

    bounds = []

    # [0] VDD
    bounds.append([3.3-1e-12, 3.3+1e-12])

    # [1-2] C_load (C1, C2) -> wc1, lc1
    bounds.append([10e-6, 500e-6])
    bounds.append([10e-6, 500e-6])

    # [3-4] C_comp_OP2 (C3, C4) -> wc2, lc2
    bounds.append([10e-6, 500e-6])
    bounds.append([10e-6, 500e-6])

    # [5-6] C_comp_OP1 (C5, C6) -> wc3, lc3
    bounds.append([10e-6, 500e-6])
    bounds.append([10e-6, 500e-6])

    # ---- Transistors: index start = 7 + 3*(grp-1), netlist id = grp ----
    # 数值范围统一为 W:[1e-6, 150e-6], L:[0.18e-6, 5e-6], NF:[1, 60]

    # [7-9] Grp 1 (M13, M14, M17, M18) -> w1  主amp PMOS输入对
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [10-12] Grp 2 (M12, M16) -> w2  主amp输入尾共栅
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [13-15] Grp 3 (M27, M28) -> w3  A2尾电流叠管
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [16-18] Grp 4 (M5, M6) -> w4  偏置 Vb1
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [19-21] Grp 5 (M41, M42, M43, M44) -> w5  A1输入+Vcm1参考
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [22-24] Grp 6 (M57, M60) -> w6  CMFB感知
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [25-27] Grp 7 (M58, M59) -> w7  CMFB参考
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [28-30] Grp 8 (M61, M62, M63, M64) -> w8  CMFB NMOS叠管
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [31-33] Grp 9 (M1, M2, M9) -> w9  偏置 NMOS
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [34-36] Grp 10 (M19, M20) -> w10  主amp上支路(CMFB控)
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [37-39] Grp 11 (M45, M46) -> w11  A1尾电流叠管
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [40-42] Grp 12 (M25, M26) -> w12  主amp折叠电流源
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [43-45] Grp 13 (M55, M56) -> w13  CMFB二极管负载
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [46-48] Grp 14 (M37, M38) -> w14  A2输出共栅
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [49-51] Grp 15 (M11, M15) -> w15  主amp输入尾电流源
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [52-54] Grp 16 (M21, M22) -> w16  主amp PMOS共栅
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [55-57] Grp 17 (M3, M4, M10) -> w17  偏置 Vb4
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [58-60] Grp 18 (M7, M8) -> w18  偏置 PMOS共栅
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [61-63] Grp 19 (M35, M36) -> w19  A2 PMOS共栅负载
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [64-66] Grp 20 (M49, M50) -> w20  A1 PMOS共栅负载
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [67-69] Grp 21 (M53, M54) -> w21  A1底部电流源
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [70-72] Grp 22 (M23, M24) -> w22  主amp NMOS共栅
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [73-75] Grp 23 (M29, M30, M31, M32) -> w23  A2输入+Vcm2参考
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [76-78] Grp 24 (M47, M48) -> w24  A1 PMOS电流源 (由原w2拆出)
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [79-81] Grp 25 (M33, M34) -> w25  A2 Vb1电流源 (由原w4拆出)
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [82-84] Grp 26 (M39, M40) -> w26  A2底部电流源 (由原w8拆出)
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    # [85-87] Grp 27 (M51, M52) -> w27  A1输出NMOS共栅 (由原w9拆出)
    bounds.append([1e-6, 150e-6])
    bounds.append([0.18e-6, 5e-6])
    bounds.append([1, 60])

    return bounds


def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    bounds = generate_initial_bounds_gainboosting()
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)

    # 离散变量（finger/NF）的索引：
    # 前面有7个非晶体管变量（0-6：VDD + 3组电容W/L），每组晶体管的第3个是NF，
    # 所以索引是 7 + 3*i + 2
    disc = [7 + 3 * i + 2 for i in range(NUM_TRANSISTORS)]

    return lb, ub, disc


LB, UB, DISCRETE_IDXS = bounds_xvar()
TOTAL_VAR_DIM = int(LB.shape[0])  # should be 88


def clip_round_discrete(xvar: np.ndarray) -> np.ndarray:
    x = np.asarray(xvar).copy()
    original_ndim = x.ndim

    if x.ndim == 1:
        x = x[None, :]
    for idx in DISCRETE_IDXS:
        x[:, idx] = np.round(x[:, idx])
        x[:, idx] = np.clip(x[:, idx], FINGER_RANGE[0], FINGER_RANGE[1])

    if original_ndim == 1:
        x = x.squeeze(0)
    return x


# ============================================================
# 3) PVT helpers  PVT 角点解码
# ============================================================
def decode_c_str(c_str: str) -> Dict[str, Any]:
    if len(c_str) != 3 or (not c_str.isdigit()):
        raise ValueError(f"c_str must be 3 digits like '011'. Got: {c_str}")
    ci, vi, ti = int(c_str[0]), int(c_str[1]), int(c_str[2])
    return {
        "corner_idx": ci,
        "vdd_idx": vi,
        "temp_idx": ti,
        "corner_lib": CORNER_MAP[ci],
        "vdd": float(VDD_MAP[vi]),
        "temp": float(TEMP_MAP[ti]),
    }


# ============================================================
# 4) REAL simulator import + wrapper (NO VDD CONCAT!)  仿真器封装
# ============================================================
def _try_import_real_sim() -> Optional[Callable[[str, Any], Any]]:
    try:
        sys.path.append("/home/wjfan/PVT_demo/simulator")
        from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit
        return pvtf_gainboosting_circuit
    except Exception as e:
        print("[WARN] Failed to import real simulator:", repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, xvar: np.ndarray) -> np.ndarray:
    """
    Calls REAL gainboosting simulator.  # 调用真实的增益提升运放仿真器
    Returns y array [Gain(dB), GBW(MHz), PM(deg), Power(uW)]  # 返回y数组 [增益(分贝), 单位增益带宽(兆赫兹), 相位裕度(度), 功耗(微瓦)]
    注意: 这里不拼接 VDD, VDD 在 pvtf_gainboosting_circuit 内由PVT角点(c_str)决定。  
    """
    if _REAL_SIM is None:
        raise RuntimeError("仿真器导入失败！请确保 pvtf_gainboosting_opamp.py 和当前文件在同一目录")

    xvar = np.asarray(xvar, dtype=float).reshape(-1)
    xvar = clip_round_discrete(xvar)

    try:
        out = _REAL_SIM(c_str, xvar)
    except TypeError:
        out = _REAL_SIM(c_str, xvar.tolist())

    if isinstance(out, dict):
        try:
            y = np.array([
                out["Gain"],
                out["GBW"],
                out["PM"],
                out["Power"]
            ], dtype=float)
        except KeyError as e:
            raise KeyError(f"仿真器返回字典缺少关键指标！缺失: {e}") from e
    else:
        arr = np.asarray(out, dtype=float).reshape(-1)
        if arr.shape[0] < 4:
            raise ValueError(f"仿真器返回维度错误！需要4维(Gain/GBW/PM/Power)，实际: {arr.shape[0]}")
        y = arr[:4]  # 取前4维
    
    if not np.all(np.isfinite(y)):
        raise ValueError(f"仿真器返回非有限值！c_str={c_str}, y={y}")
    return y


# ============================================================
# 5) Reward (same pattern, now 3 metrics all MINIMIZE)  奖励函数与质量评分
# ============================================================
EPS = 1e-12

def to_upper_bound_form(metric_value: float, target: float, direction: int) -> Tuple[float, float]:
    if direction == 1:  # <=
        return metric_value, target
    return -metric_value, -target  # >= -> -metric <= -target


def _constraint_component(metric_name: str, metric_value: float, constraint: Tuple[float, int]) -> float:
    if metric_name == "PM" and len(constraint) == 2 and not isinstance(constraint[1], (int, np.integer)):
        lower, upper = float(constraint[0]), float(constraint[1])
        if metric_value < lower:
            return (metric_value - lower) / (abs(metric_value) + abs(lower) + EPS)
        if metric_value > upper:
            return (upper - metric_value) / (abs(metric_value) + abs(upper) + EPS)
        return 0.0

    target, direction = constraint
    Fi, ci = to_upper_bound_form(metric_value, float(target), int(direction))
    return (ci - Fi) / (abs(ci) + abs(Fi) + EPS)

def compute_reward_from_y(y: np.ndarray, constraints: Dict[str, Tuple[float, int]]) -> float:
    r_prime = 0.0
    for k, (target, direction) in constraints.items():
        metric_value = float(y[perf_names.index(k)])
        fi = _constraint_component(k, metric_value, (target, direction))
        r_prime += min(float(fi), 0.0)
    return 0.2 if r_prime >= 0.0 else float(r_prime)


# ============================================================
# 5b) Quality score: feasible first; feasible inside prefers lower Power/VOS/Acc
# ============================================================
def quality_score(y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> float:
    """质量评分（越大越好）：优先满足Gain/GBW/PM，其次最小化Power"""
    r = compute_reward_from_y(y, constraints)
    if r < 0.2:  # 不可行解：直接返回奖励值
        return float(r)
    
    # 可行解：微调项（Gain/GBW/PM越大越好，Power越小越好）
    gain, gbw, pm, power = map(float, y[:4])
    gain_target, gbw_target, pm_target, power_target = (
        constraints["Gain"][0],
        constraints["GBW"][0],
        constraints["PM"][0],
        constraints["Power"][0]
    )
    
    bonus = 0.0
    # Gain/GBW/PM：超过目标越多，加分越多
    bonus += (max(gain - gain_target, 0.0) / (gain_target + EPS)) * 1e-3
    bonus += (max(gbw - gbw_target, 0.0) / (gbw_target + EPS)) * 1e-3
    bonus += (max(pm - pm_target, 0.0) / (pm_target + EPS)) * 1e-3
    # Power：低于目标越多，加分越多
    bonus += (max(power_target - power, 0.0) / (power_target + EPS)) * 1e-3
    
    return float(0.2 + bonus)

def best_quality_idx(Y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> int:
    if Y is None or len(Y) == 0:
        return 0
    scores = np.array([quality_score(Y[i], constraints) for i in range(Y.shape[0])], dtype=float)
    return int(np.argmax(scores))


# ============================================================
# 6) CSV logging (buffered + append) CSV 日志
# ============================================================
CSV_COLUMNS = [
    "Seed",
    "stage",
    "PVT",
    "Gain",
    "GBW",
    "PM",
    "Power",
    "FOM",
    "Simulation_Count",
    "Running_Time_seconds",
    "best_median_power",
]

RL_TRACE_COLUMNS = [
    "Seed",
    "stage",
    "RL_Iter",
    "Corner_Index",
    "PVT",
    "Gain",
    "GBW",
    "PM",
    "Power",
    "FOM",
    "Best_FOM",
    "Reward",
    "Simulation_Count",
    "Running_Time_seconds",
]

_CSV_BUFFER: List[Tuple[str, Dict[str, Any]]] = []
_CSV_SNAPSHOTS: Dict[str, Dict[Tuple[str, str, str], Dict[str, Any]]] = {}
CSV_FLUSH_EVERY = 20

_POWER_HISTORY: Dict[int, List[float]] = {}
_BEST_MEDIAN_POWER: Dict[int, float] = {}
_BEST_FOM: Dict[int, float] = {}

def _jsonify(v: Any) -> Any:
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _update_best_median_power(seed: int, power: float) -> float:
    history = _POWER_HISTORY.setdefault(seed, [])
    history.append(float(power))
    median_power = float(np.median(history))
    prev_best = _BEST_MEDIAN_POWER.get(seed)
    best = median_power if prev_best is None else min(prev_best, median_power)
    _BEST_MEDIAN_POWER[seed] = best
    return best


def _reset_best_fom(seed: int) -> None:
    _BEST_FOM[seed] = float("-inf")


def _update_best_fom(seed: int, fom: float) -> float:
    current = float(fom)
    prev = _BEST_FOM.get(seed, float("-inf"))
    if current > prev:
        _BEST_FOM[seed] = current
        return current
    return prev


def calc_paper_score(y: np.ndarray) -> float:
    gain, gbw, pm, power = map(float, np.asarray(y, dtype=float).reshape(-1)[:4])
    t_g = float(np.clip(min(gain, 120.0) / 80.0, 0.0, 1.0))
    t_b = float(np.clip(gbw / 5.0, 0.0, 1.0))
    t_pm = float(np.clip(pm / 60.0, 0.0, 1.0))
    t_p = float(np.exp(-max(0.0, power - 2500.0) / 1600.0))
    paper_score = 0.30 * t_g + 0.25 * t_b + 0.20 * t_pm + 0.25 * t_p
    return float(np.clip(paper_score, 0.0, 1.0))

def flush_csv():
    global _CSV_BUFFER
    if not _CSV_BUFFER:
        return
    # 确保保存目录存在（补充缺失的ensure_save_dir函数实现）
    ensure_save_dir()
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for path, row in _CSV_BUFFER:
        grouped.setdefault(path, []).append(row)

    for path, rows in grouped.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        snapshot = _CSV_SNAPSHOTS.setdefault(path, {})
        for row in rows:
            safe_row = {k: _jsonify(row.get(k, "")) for k in CSV_COLUMNS}
            key = (str(safe_row.get("Seed", "")), str(safe_row.get("stage", "")), str(safe_row.get("PVT", "")))
            snapshot[key] = safe_row

        dedup_rows = list(snapshot.values())
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in dedup_rows:
                writer.writerow(row)

    _CSV_BUFFER = []

atexit.register(flush_csv)

def append_feasible_to_csv(
    seed: int,
    stage: str,
    c_str: str,
    y: np.ndarray,
    xvar: np.ndarray,
    runtime: float,
    simulation_count: int,
    eval_id: int,
):
    # 👇 2. 校验y的维度（避免索引越界）
    if y.shape[0] != 4:
        raise ValueError(f"性能指标维度错误！预期4维(Gain/GBW/PM/Power)，实际{y.shape[0]}维")
    
    best_median_power = _update_best_median_power(seed, float(y[3]))
    paper_score = calc_paper_score(y)
    row = {
        "Seed": int(seed),
        "stage": str(stage),
        "PVT": str(c_str),
        "Gain": float(y[0]),
        "GBW": float(y[1]),
        "PM": float(y[2]),
        "Power": float(y[3]),
        "FOM": float(paper_score),
        "Simulation_Count": int(simulation_count),
        "Running_Time_seconds": float(runtime),
        "best_median_power": float(best_median_power),
    }
    out_path = seed_csv_path(seed)
    _CSV_BUFFER.append((out_path, row))
    if len(_CSV_BUFFER) >= CSV_FLUSH_EVERY:
        flush_csv()
    print(f"[CSV] feasible buffered ({stage}) -> {out_path}")
    print(f"[FOM] seed={seed} stage={stage} PVT={c_str} PaperScore={paper_score:.6f}")


def append_rl_trace_to_csv(
    seed: int,
    stage: str,
    rl_iter: int,
    corner_index: int,
    c_str: str,
    y: np.ndarray,
    reward: float,
    runtime: float,
    simulation_count: int,
):
    if y.shape[0] != 4:
        raise ValueError(f"性能指标维度错误！预期4维(Gain/GBW/PM/Power)，实际{y.shape[0]}维")

    current_fom = float(calc_paper_score(y))
    prev_best = _BEST_FOM.get(seed, float("-inf"))
    best_fom = _update_best_fom(seed, current_fom)
    if best_fom <= prev_best:
        return

    row = {
        "Seed": int(seed),
        "stage": str(stage),
        "RL_Iter": int(rl_iter),
        "Corner_Index": int(corner_index),
        "PVT": str(c_str),
        "Gain": float(y[0]),
        "GBW": float(y[1]),
        "PM": float(y[2]),
        "Power": float(y[3]),
        "FOM": current_fom,
        "Best_FOM": float(best_fom),
        "Reward": float(reward),
        "Simulation_Count": int(simulation_count),
        "Running_Time_seconds": float(runtime),
    }

    path = rl_trace_csv_path(seed)
    file_exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RL_TRACE_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: _jsonify(row.get(k, "")) for k in RL_TRACE_COLUMNS})

    print(
        f"[TRACE] seed={seed} stage={stage} iter={rl_iter} corner={corner_index} "
        f"PVT={c_str} FOM={row['FOM']:.6f} Best_FOM={row['Best_FOM']:.6f}"
    )


def append_cached_verify_to_csv(seed: int, dbx: Dict[str, Any]):
    rl = dbx.get("rl", {}) if isinstance(dbx, dict) else {}
    if not isinstance(rl, dict):
        return
    info = rl.get("info", {})
    if not isinstance(info, dict):
        return
    y_typ = info.get("y_typical")
    if y_typ is None:
        return
    y_arr = np.asarray(y_typ, dtype=float).reshape(-1)
    if y_arr.shape[0] != 4:
        return

    passed_corners = info.get("passed_corners")
    if isinstance(passed_corners, list) and passed_corners:
        for item in passed_corners:
            c_str = str(item.get("c_str", TYPICAL_C_STR))
            corner_y = np.asarray(item.get("y", y_arr), dtype=float).reshape(-1)
            if corner_y.shape[0] != 4:
                continue
            append_feasible_to_csv(
                seed=seed,
                stage="verify_pvt",
                c_str=c_str,
                y=corner_y,
                xvar=np.zeros((TOTAL_VAR_DIM,), dtype=float),
                runtime=float(rl.get("runtime", 0.0)),
                simulation_count=int(rl.get("simulation_count", 0)),
                eval_id=int(item.get("index", rl.get("iter", 0))),
            )
        return

    append_feasible_to_csv(
        seed=seed,
        stage="verify_pvt",
        c_str=TYPICAL_C_STR,
        y=y_arr,
        xvar=np.zeros((TOTAL_VAR_DIM,), dtype=float),
        runtime=float(rl.get("runtime", 0.0)),
        simulation_count=int(rl.get("simulation_count", 0)),
        eval_id=int(rl.get("iter", 0)),
    )


def append_cached_turbo_to_csv(seed: int, dbx: Dict[str, Any]):
    turbo = dbx.get("turbo", {}) if isinstance(dbx, dict) else {}
    if not isinstance(turbo, dict):
        return
    y_best = turbo.get("best_y")
    if y_best is None:
        return
    y_arr = np.asarray(y_best, dtype=float).reshape(-1)
    if y_arr.shape[0] != 4:
        return

    append_feasible_to_csv(
        seed=seed,
        stage="turbo",
        c_str=str(turbo.get("c_str", TYPICAL_C_STR)),
        y=y_arr,
        xvar=np.zeros((TOTAL_VAR_DIM,), dtype=float),
        runtime=0.0,
        simulation_count=int(turbo.get("simulation_count", turbo.get("n_evals", 0))),
        eval_id=int(turbo.get("n_evals", 0)),
    )

# ============================================================
# 7) Cache: save/load per seed  缓存功能
# ============================================================
def cache_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Gainboosting_GLOVA_db_seed_{seed}.pkl")

def load_cache(seed: int) -> Optional[Dict[str, Any]]:
    path = cache_path(seed)
    if os.path.exists(path):
        with open(path, "rb") as f:
            dbx = pickle.load(f)
        meta = dbx.get("_meta", {}) if isinstance(dbx, dict) else {}
        if meta.get("cache_version") != CACHE_COMPAT_VERSION:
            # 维度布局已从 47 维(14组)改为 88 维(27组)，旧缓存形状不兼容，直接丢弃。
            print(f"[Cache] seed {seed}: cache_version 不兼容({meta.get('cache_version')} != {CACHE_COMPAT_VERSION})，忽略旧缓存。")
            return None
        old_sig = meta.get("constraint_signature")
        if isinstance(dbx, dict) and old_sig != CURRENT_CONSTRAINT_SIGNATURE:
            # 约束改变后，旧的 RL 成功状态不再可信；保留 TuRBO 数据以便暖启动。
            dbx.pop("rl", None)
        return dbx
    return None

def save_cache(seed: int, dbx: Dict[str, Any]):
    dbx["_meta"] = {
        "cache_version": CACHE_COMPAT_VERSION,
        "constraint_signature": CURRENT_CONSTRAINT_SIGNATURE,
    }
    path = cache_path(seed)
    with open(path, "wb") as f:
        pickle.dump(dbx, f)


def cleanup_cache(seed: int) -> None:
    path = cache_path(seed)
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def is_cached_verified_success_valid(dbx: Dict[str, Any]) -> bool:
    if not isinstance(dbx, dict):
        return False
    rl = dbx.get("rl")
    if not isinstance(rl, dict) or rl.get("status") != "verified_success":
        return False
    info = rl.get("info", {})
    if not isinstance(info, dict) or info.get("y_typical") is None:
        return False
    if not isinstance(info.get("passed_corners"), list) or not info.get("passed_corners"):
        return False
    y = np.asarray(info.get("y_typical"), dtype=float).reshape(-1)
    if y.shape[0] != 4:
        return False
    return compute_reward_from_y(y, cons_tight) >= 0.2 - 1e-12


# ============================================================
# 8) TuRBO components (LHS + GP + NSGA candidates)  TuRBO 核心模块
# ============================================================
class LatinHypercubeSampler:
    def __init__(self, lb: np.ndarray, ub: np.ndarray, discrete_indices: List[int]):
        assert np.all(lb < ub) and lb.ndim == 1 and ub.ndim == 1
        self.lb = lb.astype(float)
        self.ub = ub.astype(float)
        self.dim = lb.shape[0]
        self.discrete_indices = list(discrete_indices)

    def to_unit_cube(self, x: np.ndarray) -> np.ndarray:
        return (x - self.lb) / (self.ub - self.lb + EPS)

    def from_unit_cube(self, u: np.ndarray) -> np.ndarray:
        return u * (self.ub - self.lb + EPS) + self.lb

    @staticmethod
    def latin_hypercube(n_pts: int, dim: int) -> np.ndarray:
        X = np.zeros((n_pts, dim), dtype=float)
        centers = (1.0 + 2.0 * np.arange(0.0, n_pts)) / float(2 * n_pts)
        for i in range(dim):
            X[:, i] = centers[np.random.permutation(n_pts)]
        pert = np.random.uniform(-1.0, 1.0, (n_pts, dim)) / float(2 * n_pts)
        X += pert
        return X

    def sample(self, n_pts: int) -> np.ndarray:
        unit = self.latin_hypercube(n_pts, self.dim)
        x = self.from_unit_cube(unit)
        x = clip_round_discrete(x)
        return x


class Gaussian_Process(ExactGP):
    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: GaussianLikelihood,
        lengthscale_constraint: Interval,
        outputscale_constraint: Interval,
        ard_dims: Optional[int],
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        base_kernel = MaternKernel(lengthscale_constraint=lengthscale_constraint, ard_num_dims=ard_dims, nu=2.5)
        self.covar_module = ScaleKernel(base_kernel, outputscale_constraint=outputscale_constraint)

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class MultiGaussianProcess(nn.Module):
    """4 independent GPs; forward returns predictive means (N,4)."""
    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor, use_ard: bool):
        super().__init__()
        self.train_x = train_x
        self.train_y = train_y
        self.n_outputs = train_y.shape[1]
        self.gps = nn.ModuleList()
        self.likelihoods = nn.ModuleList()
        ard_dims = train_x.shape[1] if use_ard else None

        lengthscale_constraint = Interval(0.005, 2.0) if use_ard else Interval(0.005, math.sqrt(train_x.shape[1]))
        outputscale_constraint = Interval(0.05, 20.0)

        for i in range(self.n_outputs):
            likelihood = GaussianLikelihood(noise_constraint=Interval(5e-4, 0.2)).to(train_x.device, train_y.dtype)
            gp = Gaussian_Process(
                train_x=train_x,
                train_y=train_y[:, i],
                likelihood=likelihood,
                lengthscale_constraint=lengthscale_constraint,
                outputscale_constraint=outputscale_constraint,
                ard_dims=ard_dims,
            ).to(train_x.device, train_y.dtype)
            self.likelihoods.append(likelihood)
            self.gps.append(gp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        means = []
        for i in range(self.n_outputs):
            pred = self.likelihoods[i](self.gps[i](x))
            means.append(pred.mean)
        return torch.stack(means, dim=-1)


def train_gp(train_x: torch.Tensor, train_y: torch.Tensor, use_ard: bool, steps: int) -> MultiGaussianProcess:
    model = MultiGaussianProcess(train_x, train_y, use_ard=use_ard)

    mlls = [ExactMarginalLogLikelihood(model.likelihoods[i], model.gps[i]) for i in range(model.n_outputs)]
    opt = torch.optim.Adam(model.parameters(), lr=0.1)

    for gp in model.gps: gp.train()
    for lk in model.likelihoods: lk.train()

    with torch.no_grad():
        for gp in model.gps:
            gp.likelihood.noise_covar.raw_noise.fill_(0.005)
            gp.covar_module.raw_outputscale.fill_(1.0)
            gp.covar_module.base_kernel.raw_lengthscale.fill_(0.5)

    for _ in range(steps):
        opt.zero_grad()
        loss = 0.0
        for i in range(model.n_outputs):
            out = model.gps[i](train_x)
            loss = loss + (-mlls[i](out, model.train_y[:, i]))
        loss.backward()
        opt.step()

    for gp in model.gps: gp.eval()
    for lk in model.likelihoods: lk.eval()
    return model


class MyProblem(Problem):
    """自定义多目标优化问题（最大化Gain/GBW/PM，最小化Power）"""
    def __init__(self, model: MultiGaussianProcess, n_var: int, xl: np.ndarray, xu: np.ndarray):
        variables = [Real(bounds=(float(xl[i]), float(xu[i]))) for i in range(n_var)]
        # n_obj=4（对应Gain/GBW/PM/Power）← 修正这里
        super().__init__(n_var=n_var, n_obj=4, n_constr=0, vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        """评估候选解：用GP预测均值作为目标值"""
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().cpu().numpy()  # GP预测4维均值
        # 目标：Gain/GBW/PM最大化（取负转为最小化），Power最小化
        gain_mean, gbw_mean, pm_mean, power_mean = mean[:, 0], mean[:, 1], mean[:, 2], mean[:, 3]
        out["F"] = np.column_stack([-gain_mean, -gbw_mean, -pm_mean, power_mean])  # 4个目标←修正


def create_pf_candidates(model: MultiGaussianProcess, xl: np.ndarray, xu: np.ndarray, pop: int, ngen: int) -> np.ndarray:
    problem = MyProblem(model, n_var=TOTAL_VAR_DIM, xl=xl, xu=xu)
    algorithm = NSGA2(pop_size=pop)
    res = minimize(problem, algorithm, ("n_gen", ngen), seed=1, verbose=False)
    return res.X


@dataclass
class TurboConfig:
    n_init: int
    max_evals: int
    batch_size: int
    use_ard: bool
    gp_steps: int
    max_cholesky_size: int
    nsga_pop: int
    nsga_gen: int


class TurboRunner:
    def __init__(self, seed: int, c_str: str, cfg: TurboConfig):
        self.seed = seed
        self.c_str = c_str
        self.cfg = cfg
        self.length = 0.8
        self.successcount = 0
        self.failcount = 0
        self.n_evals = 0
        self.simulation_count = 0
        self.X = np.zeros((0, TOTAL_VAR_DIM))  # 参数历史（88维）
        self.Y = np.zeros((0, 4))  # 性能历史（4维：Gain/GBW/PM/Power）← 修正这里
        self._X = np.zeros((0, TOTAL_VAR_DIM))
        self._Y = np.zeros((0, 4))  # 临时性能（4维）← 修正这里
        # 固定随机种子
        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def _eval(self, xvar: np.ndarray, runtime: float = 0.0, eval_id: int = 0):
        y = sim_metrics(self.c_str, xvar)
        self.simulation_count += 1
        self.n_evals += 1

        print(f"[TuRBO seed {self.seed}] eval={self.n_evals}/{self.cfg.max_evals} "
              f"y=[Gain={y[0]:.3f},GBW={y[1]:.6f},PM={y[2]:.3f},Power={y[3]:.3f}] "
              f"bestScore={self._best_score():.6f} TR_len={self.length:.4f}")

        if compute_reward_from_y(y, cons_tight) >= 0.2 - 1e-12:
            append_feasible_to_csv(
                seed=self.seed, stage="turbo", c_str=self.c_str, y=y, xvar=xvar,
                runtime=runtime, simulation_count=self.simulation_count, eval_id=eval_id or self.n_evals
            )
        return y

    def _best_score(self) -> float:
        return float(np.max([quality_score(self._Y[i], cons_tight) for i in range(self._Y.shape[0])])) if self._Y.shape[0] else float('-inf')

    def _adjust_length(self, Y_next: np.ndarray):
        cur_best = self._best_score()
        next_best = float(np.max([quality_score(Y_next[i], cons_tight) for i in range(Y_next.shape[0])]))
        tol = 1e-6 * max(1.0, abs(cur_best))
        if next_best > cur_best + tol:
            self.successcount += 1
            self.failcount = 0
        else:
            self.successcount = 0
            self.failcount += 1

        if self.successcount == 3:
            self.length = min(2.0 * self.length, 1.6)
            self.successcount = 0
            print(f"[TuRBO seed {self.seed}] TR length expanded -> {self.length:.4f}")
        elif self.failcount == math.ceil(max(4.0 / self.cfg.batch_size, TOTAL_VAR_DIM / self.cfg.batch_size)):
            self.length /= 2.0
            self.failcount = 0
            print(f"[TuRBO seed {self.seed}] TR length shrunk -> {self.length:.4f}")

    def _create_candidates(self, sampler: LatinHypercubeSampler) -> np.ndarray:
        X_unit = sampler.to_unit_cube(deepcopy(self._X))
        Y = deepcopy(self._Y)

        # standardize Y
        Y_std = Y.copy()
        for i in range(4):
            mu, sig = float(np.mean(Y[:, i])), float(np.std(Y[:, i]))
            sig = max(sig, 1e-6)
            Y_std[:, i] = (Y[:, i] - mu) / sig

        with gpytorch.settings.max_cholesky_size(self.cfg.max_cholesky_size):
            X_t = torch.tensor(X_unit, dtype=torch.float64)
            Y_t = torch.tensor(Y_std, dtype=torch.float64)
            gp = train_gp(X_t, Y_t, use_ard=self.cfg.use_ard, steps=self.cfg.gp_steps)

        scores = np.array([quality_score(Y[i], cons_tight) for i in range(Y.shape[0])], dtype=float)
        x_center = X_unit[int(np.argmax(scores)), :]
        weights = gp.gps[0].covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
        weights = weights / weights.mean()
        weights = weights / np.prod(np.power(weights, 1.0 / len(weights)))

        lb_tr = np.clip(x_center - weights * self.length / 2.0, 0.0, 1.0)
        ub_tr = np.clip(x_center + weights * self.length / 2.0, 0.0, 1.0)

        X_cand = create_pf_candidates(gp, lb_tr, ub_tr, pop=self.cfg.nsga_pop, ngen=self.cfg.nsga_gen)

        # sort candidates by predicted quality
        with torch.no_grad():
            Xc_t = torch.tensor(X_cand, dtype=torch.float64)
            pred_std = gp(Xc_t).detach().cpu().numpy()  # (N,4) in standardized space

        y_mu = np.array([float(np.mean(Y[:, i])) for i in range(4)], dtype=float)
        y_sig = np.array([max(float(np.std(Y[:, i])), 1e-6) for i in range(4)], dtype=float)
        pred = pred_std * y_sig[None, :] + y_mu[None, :]  # back to original units

        cand_scores = np.array([quality_score(pred[i], cons_tight) for i in range(pred.shape[0])], dtype=float)
        order = np.argsort(-cand_scores)
        X_cand = X_cand[order]
        return X_cand

    def run(self) -> Dict[str, Any]:
        sampler = LatinHypercubeSampler(LB, UB, DISCRETE_IDXS)

        X_init = sampler.sample(self.cfg.n_init)
        Y_init = np.array([self._eval(X_init[i]) for i in range(self.cfg.n_init)], dtype=float)
        print(f"初始化采样已采集{len(Y_init)}个样本，接下来进行Turbo优化")

        self._X = deepcopy(X_init)
        self._Y = deepcopy(Y_init)
        self.X = np.vstack([self.X, deepcopy(X_init)])
        self.Y = np.vstack([self.Y, deepcopy(Y_init)])

        while self.n_evals < self.cfg.max_evals and self.length >= 0.5**7:
            X_cand_unit = self._create_candidates(sampler)
            X_next_unit = X_cand_unit[: self.cfg.batch_size]
            X_next = sampler.from_unit_cube(X_next_unit)
            X_next = clip_round_discrete(X_next)

            Y_next = np.array([self._eval(X_next[i]) for i in range(self.cfg.batch_size)], dtype=float)
            self._adjust_length(Y_next)

            self._X = np.vstack([self._X, X_next])
            self._Y = np.vstack([self._Y, Y_next])
            self.X = np.vstack([self.X, deepcopy(X_next)])
            self.Y = np.vstack([self.Y, deepcopy(Y_next)])

        best_idx = best_quality_idx(self.Y, cons_tight)
        return {
            "c_str": self.c_str,
            "X": self.X,  # (n,88)
            "Y": self.Y,  # (n,4)
            "best_idx": best_idx,
            "best_xvar": self.X[best_idx],
            "best_y": self.Y[best_idx],
            "n_evals": int(self.n_evals),
            "simulation_count": int(self.simulation_count),
        }


# ============================================================
# 9) RL (GLOVA-style): Actor/Critic + worst-corner selection + verification  RL 核心模块
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity: int, dim: int, seed: int = 0):
        self.capacity = capacity
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self.u = np.zeros((capacity, dim), dtype=np.float32)
        self.r = np.zeros((capacity,), dtype=np.float32)
        self.size = 0
        self.ptr = 0

    def add(self, u: np.ndarray, r: float):
        self.u[self.ptr] = u.astype(np.float32)
        self.r[self.ptr] = float(r)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int) -> Tuple[np.ndarray, np.ndarray]:
        idx = self.rng.integers(0, self.size, size=(batch,))
        return self.u[idx], self.r[idx]


def mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class Actor(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = mlp(dim, 256, dim)
        self.out = nn.Sigmoid()

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(u))


class CriticBase(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = mlp(dim, 256, 1)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u).squeeze(-1)


class EnsembleCritic(nn.Module):
    def __init__(self, dim: int, k: int, beta1: float):
        super().__init__()
        self.models = nn.ModuleList([CriticBase(dim) for _ in range(k)])
        self.beta1 = beta1

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        preds = torch.stack([m(u) for m in self.models], dim=0)
        mean = preds.mean(dim=0)
        std = preds.std(dim=0, unbiased=False)
        return mean + self.beta1 * std


def u_from_xvar(xvar: np.ndarray) -> np.ndarray:
    u = (xvar - LB) / (UB - LB + EPS)
    return np.clip(u, 0.0, 1.0).astype(np.float32)

def xvar_from_u(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float32).reshape(-1)
    x = u * (UB - LB + EPS) + LB
    x = clip_round_discrete(x)
    return x.astype(np.float32)


def verify_design(
    seed: int, u_design: np.ndarray, pvt_strings: List[str],
    constraints: Dict[str, Tuple[float, int]], last_worst_buffer: Dict[str, float],
    runtime_start: float, simulation_count_ref: List[int], rl_iter: int = 0
) -> Tuple[bool, Dict[str, Any]]:
    """验证设计是否满足所有PVT角点约束：记录所有失败角点，再返回"""
    xvar = xvar_from_u(u_design).reshape(-1)
    ordered = sorted(pvt_strings, key=lambda cs: last_worst_buffer.get(cs, 0.2))
    
    y_typ = None
    worst_cs = None
    worst_r = float("inf")
    worst_y = None
    # 新增：记录所有失败角点
    failed_corners = []
    passed_corners = []
    
    for i, cs in enumerate(ordered, 1):
        y = sim_metrics(cs, xvar)
        simulation_count_ref[0] += 1
        
        r = compute_reward_from_y(y, constraints)
        append_rl_trace_to_csv(
            seed=seed,
            stage="rl_verify",
            rl_iter=int(rl_iter),
            corner_index=int(i),
            c_str=cs,
            y=y,
            reward=r,
            runtime=time.time() - runtime_start,
            simulation_count=simulation_count_ref[0],
        )
        last_worst_buffer[cs] = float(r)
        
        if r < worst_r:
            worst_r, worst_cs, worst_y = float(r), cs, y
        
        if cs == TYPICAL_C_STR:
            y_typ = y

        if r >= 0.2 - 1e-12:
            passed_corners.append({
                "c_str": cs,
                "y": y.tolist(),
                "index": i,
            })
        
        # 记录失败角点
        if r < 0.2 - 1e-12:
            fail_info = {
                "c_str": cs,
                "r": float(r),
                "y": y.tolist(),
                "index": i
            }
            failed_corners.append(fail_info)
            print(f"[VERIFY FAIL][PVT] {i}/{len(ordered)} 角点失败: {cs}, r={r:.6f}, y={y.tolist()}")
    
    # 有失败角点：返回所有失败信息
    if failed_corners:
        return False, {
            "reason": "pvt_failed",
            "failed_corners": failed_corners,  # 所有失败角点
            "worst_corner": {"c_str": worst_cs, "r": worst_r, "y": worst_y.tolist() if worst_y is not None else None},
            "total_failed": len(failed_corners)
        }
    
    # 无失败角点：正常返回
    runtime = time.time() - runtime_start
    if y_typ is None:
        y_typ = sim_metrics(TYPICAL_C_STR, xvar)
        simulation_count_ref[0] += 1

    for item in passed_corners:
        c_str = str(item.get("c_str", TYPICAL_C_STR))
        corner_y = np.asarray(item.get("y", y_typ), dtype=float).reshape(-1)
        if corner_y.shape[0] != 4:
            continue
        append_feasible_to_csv(
            seed=seed,
            stage="verify_pvt",
            c_str=c_str,
            y=corner_y,
            xvar=xvar,
            runtime=runtime,
            simulation_count=simulation_count_ref[0],
            eval_id=int(item.get("index", simulation_count_ref[0])),
        )
    print(f"[VERIFY PASS][PVT] {len(pvt_strings)}/{len(pvt_strings)} 角点全部满足约束！")
    return True, {"reason": "verified_pvt", "y_typical": y_typ.tolist(), "passed_corners": passed_corners}


class GlovaRL:
    def __init__(
        self,
        seed: int,
        init_X_xvar: np.ndarray,
        init_Y: np.ndarray,
        runtime_start: float,
        constraints: Dict[str, Tuple[float, int]] = cons_tight,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.seed = seed
        self.constraints = constraints
        self.device = torch.device(device)

        self.runtime_start = runtime_start
        self.simulation_count = 0

        _reset_best_fom(self.seed)

        # Actor/Critic
        self.actor = Actor(TOTAL_VAR_DIM).to(self.device)
        self.critic = EnsembleCritic(TOTAL_VAR_DIM, RL_ENSEMBLE, RL_BETA1).to(self.device)
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=RL_LR_ACTOR)
        self.opt_critics = [optim.Adam(m.parameters(), lr=RL_LR_CRITIC) for m in self.critic.models]

        self.replay = ReplayBuffer(RL_REPLAY_CAP, TOTAL_VAR_DIM, seed=seed)
        self.last_worst_buffer: Dict[str, float] = {cs: 0.2 for cs in ALL_PVT_STRINGS}

        self._init_from_turbo(init_X_xvar, init_Y)

        self.best_u = self.init_best_u.copy()
        self.best_r = float(self.init_best_r)

    def _init_from_turbo(self, X_xvar: np.ndarray, Y: np.ndarray):
        best_idx = best_quality_idx(Y, self.constraints)
        self.init_best_xvar = X_xvar[best_idx]
        self.init_best_y = Y[best_idx]
        self.init_best_u = u_from_xvar(self.init_best_xvar)
        self.init_best_r = compute_reward_from_y(self.init_best_y, self.constraints)

        for i in range(X_xvar.shape[0]):
            u = u_from_xvar(X_xvar[i])
            r = compute_reward_from_y(Y[i], self.constraints)
            self.replay.add(u, r)

        # initialize last_worst_buffer by checking best sample across all corners once
        xvar = self.init_best_xvar
        for i, cs in enumerate(ALL_PVT_STRINGS, 1):
            y = sim_metrics(cs, xvar)
            self.simulation_count += 1
            r = compute_reward_from_y(y, self.constraints)
            self.last_worst_buffer[cs] = r
            append_rl_trace_to_csv(
                seed=self.seed,
                stage="rl_init",
                rl_iter=0,
                corner_index=int(i),
                c_str=cs,
                y=y,
                reward=r,
                runtime=time.time() - self.runtime_start,
                simulation_count=self.simulation_count,
            )
            print(f"last_worst_buffer init {cs}: r={r:.6f}")

        print(f"[RL seed {self.seed}] init replay={self.replay.size} init_best_r={self.init_best_r:.6f} init_best_y={self.init_best_y}")

    def _select_worst_corner(self) -> str:
        return min(ALL_PVT_STRINGS, key=lambda cs: self.last_worst_buffer.get(cs, 0.2))

    def _train_critics(self):
        if self.replay.size < RL_BATCH_SIZE:
            return
        for model, opt in zip(self.critic.models, self.opt_critics):
            ub, rb = self.replay.sample(RL_BATCH_SIZE)
            u = torch.tensor(ub, device=self.device)
            r = torch.tensor(rb, device=self.device)
            pred = model(u)
            loss = ((pred - r) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def _train_actor(self):
        if self.replay.size < RL_BATCH_SIZE:
            return
        ub, _ = self.replay.sample(RL_BATCH_SIZE)
        u = torch.tensor(ub, device=self.device)
        u_new = self.actor(u)
        q = self.critic(u_new)
        target = torch.full_like(q, 0.2)
        loss = ((q - target) ** 2).mean()
        self.opt_actor.zero_grad()
        loss.backward()
        self.opt_actor.step()

    def _evaluate_worst(self, u: np.ndarray, c_str: str, rl_iter: int) -> Tuple[float, np.ndarray]:
        xvar = xvar_from_u(u)
        y = sim_metrics(c_str, xvar)
        self.simulation_count += 1
        r = compute_reward_from_y(y, self.constraints)
        append_rl_trace_to_csv(
            seed=self.seed,
            stage="rl_step",
            rl_iter=int(rl_iter),
            corner_index=1,
            c_str=c_str,
            y=y,
            reward=r,
            runtime=time.time() - self.runtime_start,
            simulation_count=self.simulation_count,
        )
        return r, y

    def run(self) -> Dict[str, Any]:
        u_last = self.init_best_u.copy()

        print("开始使用RL优化")
        for it in range(1, RL_MAX_ITER + 1):
            for _ in range(10):
                self._train_critics()
            for _ in range(5):
                self._train_actor()

            with torch.no_grad():
                u_new = self.actor(torch.tensor(u_last[None, :], device=self.device)).cpu().numpy().squeeze(0)

            # exploration
            u_new = np.clip(
                u_new + np.random.normal(0.0, RL_EXPL_STD, size=u_new.shape).astype(np.float32),
                0.0, 1.0
            )

            c_worst = self._select_worst_corner()
            r_worst, y_worst = self._evaluate_worst(u_new, c_worst, it)

            self.replay.add(u_new, r_worst)
            self.last_worst_buffer[c_worst] = float(r_worst)
            u_last = u_new

            if r_worst > self.best_r:
                self.best_r = float(r_worst)
                self.best_u = u_new.copy()

            runtime = time.time() - self.runtime_start
            print(
                f"[RL seed {self.seed}] iter={it}/{RL_MAX_ITER} corner={c_worst} "
                f"r_worst={r_worst:.6f} y=[Gain={y_worst[0]:.3f},GBW={y_worst[1]:.6f},PM={y_worst[2]:.3f},Power={y_worst[3]:.3f}] "
                f"best_r={self.best_r:.6f} sim_count={self.simulation_count} runtime={runtime:.1f}s"
            )

            if it % CKPT_EVERY == 0:
                flush_csv()

            # verification trigger: r reaches feasible => full 45-corner verification
            if r_worst >= 0.2 - 1e-9:
                print(f"触发全PVT仿真（{len(ALL_PVT_STRINGS)}角点×1次）")
                sim_count_ref = [self.simulation_count]
                ok, info = verify_design(
                    seed=self.seed,
                    u_design=u_new,
                    pvt_strings=ALL_PVT_STRINGS,
                    constraints=self.constraints,
                    last_worst_buffer=self.last_worst_buffer,
                    runtime_start=self.runtime_start,
                    simulation_count_ref=sim_count_ref,
                    rl_iter=it,
                )
                self.simulation_count = sim_count_ref[0]
                if ok:
                    print("!!!!!!!!!!!!在全部PVT条件下满足,提前返回!!!!!!!!!!!!!!!")
                    flush_csv()
                    return {
                        "status": "verified_success",
                        "iter": it,
                        "best_r": float(self.best_r),
                        "simulation_count": int(self.simulation_count),
                        "runtime": float(time.time() - self.runtime_start),
                        "info": info,
                    }

        flush_csv()
        return {
            "status": "max_iter_reached",
            "iter": RL_MAX_ITER,
            "best_r": float(self.best_r),
            "simulation_count": int(self.simulation_count),
            "runtime": float(time.time() - self.runtime_start),
        }


# ============================================================
# 10) MAIN pipeline per seed: TuRBO -> RL -> cache  主函数
# ============================================================
def main():
    ensure_save_dir()
    print("SAVE_DIRECTORY:", SAVE_DIRECTORY)
    print("RESULT_FILE_CSV:", RESULT_FILE_CSV)
    print("TYPICAL_C_STR:", TYPICAL_C_STR, "decoded:", decode_c_str(TYPICAL_C_STR))
    print("MODE:", MODE, "PVT_COUNT:", len(ALL_PVT_STRINGS))
    print("TOTAL_VAR_DIM:", TOTAL_VAR_DIM)

    turbo_cfg = TurboConfig(
        n_init=TURBO_N_INIT,
        max_evals=TURBO_MAX_EVALS,
        batch_size=TURBO_BATCH_SIZE,
        use_ard=True,
        gp_steps=TURBO_GP_TRAIN_STEPS,
        max_cholesky_size=TURBO_MAX_CHOLESKY,
        nsga_pop=TURBO_NSGA_POP,
        nsga_gen=TURBO_NSGA_GEN,
    )

    for seed in SEEDS:
        print(f"\n==================== SEED {seed} ====================")
        if USE_CACHE:
            dbx = load_cache(seed) or {}
        else:
            dbx = {}

        # ---- TuRBO stage (cached) ----
        if USE_CACHE and "turbo" in dbx and isinstance(dbx["turbo"], dict) and "X" in dbx["turbo"] and "Y" in dbx["turbo"]:
            print(f"[seed {seed}] TuRBO cache found -> skip TuRBO.")
            turbo_out = dbx["turbo"]
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            append_cached_turbo_to_csv(seed, dbx)
        else:
            print(f"[seed {seed}] Running TuRBO (real sim) ...")
            turbo_retry = int(dbx.get("turbo_retry", 0))
            turbo_seed = int(seed + 1000 * turbo_retry)
            print(f"[seed {seed}] TuRBO run seed={turbo_seed} (retry={turbo_retry})")
            turbo_runner = TurboRunner(seed=turbo_seed, c_str=TYPICAL_C_STR, cfg=turbo_cfg)
            turbo_out = turbo_runner.run()
            turbo_out["runner_seed"] = turbo_seed
            dbx["turbo"] = turbo_out
            if USE_CACHE:
                save_cache(seed, dbx)
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            print(f"[seed {seed}] TuRBO done. total_evals={turbo_out['n_evals']} bestY={turbo_out['best_y']}")

        # ---- runtime starts AFTER TuRBO finished ----
        runtime_start = time.time()

        # ---- RL stage ----
        if USE_CACHE and is_cached_verified_success_valid(dbx):
            print(f"[seed {seed}] RL already verified in cache -> skip RL.")
            append_cached_verify_to_csv(seed, dbx)
            flush_csv()
            continue

        rl = GlovaRL(
            seed=seed,
            init_X_xvar=X_turbo,
            init_Y=Y_turbo,
            runtime_start=runtime_start,
            constraints=cons_tight,
        )
        print("GlovaRL配置完毕")
        rl_out = rl.run()
        dbx["rl"] = rl_out

        if rl_out.get("status") == "verified_success":
            dbx["turbo_retry"] = 0
        else:
            # 若 RL 未成功，下次强制重跑 TuRBO 且换随机种子，避免长期困在同一初始化样本上。
            dbx["turbo_retry"] = int(dbx.get("turbo_retry", 0)) + 1
            dbx.pop("turbo", None)

        if USE_CACHE:
            save_cache(seed, dbx)
        print(f"[seed {seed}] RL finished: {rl_out}")

        flush_csv()
        cleanup_cache(seed)

    flush_csv()


if __name__ == "__main__":
    main()
