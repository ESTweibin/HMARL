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
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Callable

import numpy as np
import pandas as pd  # optional (kept)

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
# 0) USER CONFIG (Bandgap)
# ============================================================

NUM_TRANSISTORS = 14
FINGER_RANGE = [1, 30]

# xvar excludes placeholder VDD, which is injected from PVT into x_full[0]
# xvar = [R, K, (w0,l0,f0), ... , (w13,l13,f13)]
TOTAL_VAR_DIM = 2 + 3 * NUM_TRANSISTORS  # 44
perf_names = ["TC", "PM", "PSRR", "Power"]


SAVE_DIRECTORY = "/home/wjtemp/Yingbang_test1/Yingbang_test/mymodel/bandgap/Bandgap_GLOVA_results_9.15"
RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "bandgap_glova_results.csv")


# Constraints (target, direction): direction 0 => >= target, 1 => <= target
# TC & Power minimized => <= constraints
cons_tight = {"TC": (40, 1), "PM": (55, 0), "PSRR": (60, 0), "Power": (500, 1)}
cons_loose = {"TC": (40, 1), "PM": (55, 0), "PSRR": (60, 0), "Power": (500, 1)}

# PVT maps: 15 corners = 5 corners * 3 VDD * 1 temp (27C only)
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP   = {1: 27}

TYPICAL_C_STR = "011"  # tt + 3.3V + 27C
ALL_PVT_STRINGS: List[str] = [f"{ci}{vi}{ti}" for ci in CORNER_MAP for vi in VDD_MAP for ti in TEMP_MAP]

# Pure PVT only
MODE = "C"

SEEDS = list(range(0, 10))

# --- TuRBO knobs ---
TURBO_N_INIT = 20
TURBO_MAX_EVALS = 100
TURBO_BATCH_SIZE = 1
TURBO_GP_TRAIN_STEPS = 50
TURBO_MAX_CHOLESKY = 2000
TURBO_NSGA_POP = 64
TURBO_NSGA_GEN = 120

# --- RL knobs ---
RL_MAX_ITER = 3500
RL_REPLAY_CAP = 10000
RL_BATCH_SIZE = 10
RL_ENSEMBLE = 5
RL_BETA1 = -3.0
RL_LR_ACTOR = 1e-4
RL_LR_CRITIC = 1e-3
RL_EXPL_STD = 0.1

# mode=C: each iteration simulates one PVT point
RL_N_PRIME = 1

# keep interface compatibility
RL_VERIFY_N_FULL = 1
RL_VERIFY_N_PRIME = 1
RL_BETA2 = 0.0

# Logging / checkpoints
CKPT_EVERY = 20


# ============================================================
# 1) Robust save dir
# ============================================================
def ensure_save_dir():
    global SAVE_DIRECTORY, RESULT_FILE_CSV
    try:
        os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    except PermissionError:
        SAVE_DIRECTORY = os.path.join(os.getcwd(), "save_data")
        os.makedirs(SAVE_DIRECTORY, exist_ok=True)

    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "glova_bandgap_feasible_results.csv")


def feasible_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"glova_bandgap_feasible_results_seed_{seed}.csv")


def best_fom_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"seed{seed}.csv")


# ============================================================
# 2) Bounds for xvar (44D): [R, K, (W,L,f)*14]
# ============================================================
def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    lb: List[float] = []
    ub: List[float] = []

    # R, K
    lb += [1e2, 1.0]
    ub += [5e3, 20.0]

    # transistor (w,l,f) for 14 devices
    for _ in range(NUM_TRANSISTORS):
        lb += [0.2e-6, 0.2e-6, float(FINGER_RANGE[0])]
        ub += [2e-5,   2e-5,   float(FINGER_RANGE[1])]

    lb_arr = np.array(lb, dtype=float)
    ub_arr = np.array(ub, dtype=float)

    # discrete indices in xvar: finger positions
    # xvar: [R(0), K(1), w0(2), l0(3), f0(4), w1(5), l1(6), f1(7), ...]
    disc = [4 + 3 * i for i in range(NUM_TRANSISTORS)]

    assert lb_arr.shape[0] == ub_arr.shape[0] == TOTAL_VAR_DIM
    return lb_arr, ub_arr, disc


LB, UB, DISCRETE_IDXS = bounds_xvar()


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
# 3) PVT helpers
# ============================================================
def decode_c_str(c_str: str) -> Dict[str, Any]:
    if len(c_str) != 3 or (not c_str.isdigit()):
        raise ValueError(f"c_str must be 3 digits like '011'. Got: {c_str}")
    ci, vi, ti = int(c_str[0]), int(c_str[1]), int(c_str[2])
    if ci not in CORNER_MAP or vi not in VDD_MAP or ti not in TEMP_MAP:
        raise KeyError(
            f"Invalid c_str={c_str}. Allowed ci={list(CORNER_MAP)}, vi={list(VDD_MAP)}, ti={list(TEMP_MAP)}"
        )
    return {
        "corner_idx": ci,
        "vdd_idx": vi,
        "temp_idx": ti,
        "corner_lib": CORNER_MAP[ci],
        "vdd": float(VDD_MAP[vi]),
        "temp": float(TEMP_MAP[ti]),
    }


def build_x_full(c_str: str, xvar: np.ndarray) -> np.ndarray:
    """
    bandgap simulator 的 wlf_values 输入：
      x_full[0]  = placeholder VDD (取自 PVT 的 v)
      x_full[1]  = R
      x_full[2]  = K
      x_full[3:] = (w0,l0,f0,...)
    len(x_full) = 1 + 44 = 45
    """
    vdd = decode_c_str(c_str)["vdd"]
    x = np.asarray(xvar, dtype=np.float32).reshape(-1)
    return np.concatenate([[float(vdd)], x.astype(np.float32)], axis=0)


# ============================================================
# 4) REAL simulator import + wrapper
# ============================================================
def _try_import_real_sim() -> Optional[Callable[[str, Any], Any]]:
    """
    优先导入与本脚本同目录下的 pvtf_bandgap_final.py。
    兼容常见的函数名：pvtf_bandgap_circuit / pvtf_bandgap_final_circuit / bandgap_circuit。
    """
    try:
        module_dir = os.path.dirname(os.path.abspath(__file__))
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)

        try:
            import pvtf_bandgap_final as sim_mod  # type: ignore
        except Exception as e:
            print("[WARN] Failed to import local pvtf_bandgap_final.py:", repr(e))
            return None

        for fn_name in ("pvtf_bandgap_circuit", "pvtf_bandgap_final_circuit", "bandgap_circuit"):
            fn = getattr(sim_mod, fn_name, None)
            if callable(fn):
                return fn

        candidates = [name for name in dir(sim_mod) if callable(getattr(sim_mod, name, None)) and not name.startswith("_")]
        print("[WARN] pvtf_bandgap_final.py imported, but no supported function found. Candidates:", candidates)
        return None
    except Exception as e:
        print("[WARN] Failed to import real simulator:", repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, x_full: np.ndarray) -> np.ndarray:
    """
    调用真实 bandgap 仿真器。
    返回: [TC(ppm), PM(deg), PSRR(dB), Power(uW)]
    """
    if _REAL_SIM is None:
        raise RuntimeError(
            "Real simulator import failed (_REAL_SIM is None). "
            "请检查同目录下的 pvtf_bandgap_final.py 及其函数名。"
        )

    try:
        out = _REAL_SIM(c_str, x_full)
    except TypeError:
        out = _REAL_SIM(c_str, x_full.tolist())

    if isinstance(out, dict):
        def _get(*keys: str) -> float:
            for k in keys:
                if k in out:
                    return float(out[k])
            raise KeyError(f"Simulator dict missing keys {keys}. Got keys={list(out.keys())}")

        y = np.array([
            _get("TC", "tc", "TC(ppm)"),
            _get("PM", "pm", "PM(deg)"),
            _get("PSRR", "psrr", "PSRR(dB)"),
            _get("Power", "power", "Power(uW)"),
        ], dtype=float)
    else:
        arr = np.asarray(out, dtype=float).reshape(-1)
        if arr.shape[0] < 4:
            raise ValueError(f"Simulator returned <4 values: {out}")
        y = arr[:4]

    if not np.all(np.isfinite(y)):
        raise ValueError(f"Non-finite y from simulator. c_str={c_str}, y={y}")
    return y


def is_feasible(y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> bool:
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.size < 4:
        return False

    for k, (target, direction) in constraints.items():
        idx = perf_names.index(k)
        val = float(y[idx])
        if int(direction) == 0:  # >= target
            if val < float(target):
                return False
        else:  # <= target
            if val > float(target):
                return False

    # PM upper bound
    if float(y[perf_names.index("PM")]) > 120.0:
        return False
    return True


# ============================================================
# 5) Reward (Eq.(4)(5)-style)
# ============================================================
EPS = 1e-12


def to_upper_bound_form(metric_value: float, target: float, direction: int) -> Tuple[float, float]:
    # Convert constraint to Fi <= ci
    if direction == 1:  # <= target
        return metric_value, target
    return -metric_value, -target  # >= target -> -metric <= -target


def compute_reward_from_y(y: np.ndarray, constraints: Dict[str, Tuple[float, int]]) -> float:
    """
    return 0.2 if all constraints satisfied (incl. PM<=120),
    else negative penalty (sum of violated normalized margins).
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    r_prime = 0.0

    for k, (target, direction) in constraints.items():
        metric_value = float(y[perf_names.index(k)])
        Fi, ci = to_upper_bound_form(metric_value, float(target), int(direction))
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        r_prime += min(float(fi), 0.0)

    # extra PM upper bound
    pm = float(y[perf_names.index("PM")])
    Fi, ci = to_upper_bound_form(pm, 120.0, 1)
    fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
    r_prime += min(float(fi), 0.0)

    return 0.2 if r_prime >= 0.0 else float(r_prime)


def quality_score(y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> float:
    """
    越大越好：
    - 不可行: reward 为负
    - 可行: 0.2 + slack_bonus（更小 TC/Power、更大 PM/PSRR 会更优）
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    r = compute_reward_from_y(y, constraints)
    if r < 0.2 - 1e-12:
        return float(r)

    slack_sum = 0.0
    for k, (target, direction) in constraints.items():
        metric_value = float(y[perf_names.index(k)])
        Fi, ci = to_upper_bound_form(metric_value, float(target), int(direction))
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        slack_sum += max(float(fi), 0.0)

    pm = float(y[perf_names.index("PM")])
    Fi, ci = to_upper_bound_form(pm, 120.0, 1)
    fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
    slack_sum += max(float(fi), 0.0)

    return float(0.2 + 0.05 * slack_sum)


def best_quality_idx(Y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> int:
    if Y is None or len(Y) == 0:
        return 0
    scores = np.array([quality_score(Y[i], constraints) for i in range(Y.shape[0])], dtype=float)
    return int(np.argmax(scores))


def compute_fom(y: np.ndarray) -> float:
    """Paper score for a single PVT point."""
    y = np.asarray(y, dtype=float).reshape(-1)
    tc, pm, psrr, power = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    phi_tc = math.exp(-max(0.0, tc - 30.0) / 80.0)
    phi_pm = float(np.clip(pm / 55.0, 0.0, 1.0))
    phi_psrr = float(np.clip(psrr / 60.0, 0.0, 1.0))
    phi_pw = math.exp(-max(0.0, power - 500.0) / 700.0)
    return 0.35 * phi_tc + 0.20 * phi_pm + 0.25 * phi_psrr + 0.20 * phi_pw


# ============================================================
# 6) CSV logging (buffered)
# ============================================================
CSV_COLUMNS = [
    "seed", "stage", "c_str", "eval_id",
    "best_y_row", "TC", "PM", "PSRR", "Power",
    "reward", "feasible",
    "runtime", "simulation_count", "x_full",
    "xvar_json", "x_full_json",
]

BEST_FOM_COLUMNS = [
    "seed", "stage", "c_str", "eval_id", "simulation_count",
    "TC", "PM", "PSRR", "Power", "FOM", "best_FOM",
    "xvar_json", "x_full_json",
]

_CSV_BUFFER: List[Dict[str, Any]] = []
CSV_FLUSH_EVERY = 20


def _jsonify(v: Any) -> Any:
    if isinstance(v, (list, dict, tuple, np.ndarray)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _migrate_csv_header_if_needed(path: str, desired: List[str]):
    """旧 CSV 缺新列时自动迁移：读出旧行，按新表头重写，缺失填空。"""
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_header = reader.fieldnames
            if old_header == desired:
                return
            old_rows = list(reader) if old_header else []
    except Exception:
        return
    if not old_header:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=desired)
        writer.writeheader()
        for r in old_rows:
            writer.writerow({k: r.get(k, "") for k in desired})
    print(f"[CSV] header migrated: {path} {old_header} -> {desired}")


def flush_csv():
    global _CSV_BUFFER
    if not _CSV_BUFFER:
        return
    ensure_save_dir()
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for row in _CSV_BUFFER:
        seed = int(row.get("seed", -1))
        grouped.setdefault(seed, []).append(row)

    for seed, rows in grouped.items():
        file_path = feasible_csv_path(seed)
        file_exists = os.path.exists(file_path)
        if file_exists:
            _migrate_csv_header_if_needed(file_path, CSV_COLUMNS)
            file_exists = os.path.exists(file_path)
        with open(file_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if not file_exists:
                writer.writeheader()
            for row in rows:
                safe = {k: _jsonify(row.get(k, "")) for k in CSV_COLUMNS}
                writer.writerow(safe)

    _CSV_BUFFER = []


atexit.register(flush_csv)


def append_feasible_to_csv(
    seed: int,
    stage: str,
    c_str: str,
    y: np.ndarray,
    x_full: np.ndarray,
    runtime: float,
    simulation_count: int,
    eval_id: int,
):
    y = np.asarray(y, dtype=float).reshape(-1)
    x_full_arr = np.asarray(x_full, dtype=float).reshape(-1)
    # build_x_full 拼接的是 [vdd] + xvar(44D)，此处把 xvar 拆出来单独存，方便以后重放
    xvar_arr = x_full_arr[1:] if x_full_arr.shape[0] == TOTAL_VAR_DIM + 1 else x_full_arr
    row = {
        "seed": int(seed),
        "stage": str(stage),
        "c_str": str(c_str),
        "eval_id": int(eval_id),
        "best_y_row": y.tolist(),
        "TC": float(y[0]),
        "PM": float(y[1]),
        "PSRR": float(y[2]),
        "Power": float(y[3]),
        "reward": float(compute_reward_from_y(y, cons_tight)),
        "feasible": bool(is_feasible(y, cons_tight)),
        "runtime": float(runtime),
        "simulation_count": int(simulation_count),
        "x_full": x_full_arr.tolist(),
        "xvar_json": json.dumps(xvar_arr.tolist()),
        "x_full_json": json.dumps(x_full_arr.tolist()),
    }
    _CSV_BUFFER.append(row)
    if len(_CSV_BUFFER) >= CSV_FLUSH_EVERY:
        flush_csv()
    print(f"[CSV] feasible buffered ({stage} {c_str}) -> {feasible_csv_path(seed)}")


def _migrate_best_fom_header_if_needed(path: str):
    if not os.path.exists(path):
        return
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_header = reader.fieldnames
            if old_header == BEST_FOM_COLUMNS:
                return
            old_rows = list(reader) if old_header else []
    except Exception:
        return
    if not old_header:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
        writer.writeheader()
        for r in old_rows:
            writer.writerow({k: r.get(k, "") for k in BEST_FOM_COLUMNS})
    print(f"[CSV] best-FOM header migrated: {path} {old_header} -> {BEST_FOM_COLUMNS}")


def append_best_fom(
    seed: int,
    stage: str,
    c_str: str,
    y: np.ndarray,
    simulation_count: int,
    eval_id: int,
    best_fom: float,
    x_full: Optional[np.ndarray] = None,
):
    y = np.asarray(y, dtype=float).reshape(-1)
    if x_full is None:
        xvar_json, x_full_json = "", ""
    else:
        x_full_arr = np.asarray(x_full, dtype=float).reshape(-1)
        xvar_arr = x_full_arr[1:] if x_full_arr.shape[0] == TOTAL_VAR_DIM + 1 else x_full_arr
        xvar_json = json.dumps(xvar_arr.tolist())
        x_full_json = json.dumps(x_full_arr.tolist())
    row = {
        "seed": int(seed),
        "stage": str(stage),
        "c_str": str(c_str),
        "eval_id": int(eval_id),
        "simulation_count": int(simulation_count),
        "TC": float(y[0]),
        "PM": float(y[1]),
        "PSRR": float(y[2]),
        "Power": float(y[3]),
        "FOM": float(compute_fom(y)),
        "best_FOM": float(best_fom),
        "xvar_json": xvar_json,
        "x_full_json": x_full_json,
    }

    file_path = best_fom_csv_path(seed)
    file_exists = os.path.exists(file_path)
    if file_exists:
        _migrate_best_fom_header_if_needed(file_path)
        file_exists = os.path.exists(file_path)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ============================================================
# 7) Cache: save/load per seed
# ============================================================
def cache_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"GLOVA_Bandgap_dbx_seed_{seed}.pkl")


def load_cache(seed: int) -> Optional[Dict[str, Any]]:
    path = cache_path(seed)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def save_cache(seed: int, dbx: Dict[str, Any]):
    path = cache_path(seed)
    with open(path, "wb") as f:
        pickle.dump(dbx, f)


# ============================================================
# 8) TuRBO components (LHS + GP + NSGA candidates)
# ============================================================
class LatinHypercubeSampler:
    def __init__(self, lb: np.ndarray, ub: np.ndarray, discrete_indices: List[int]):
        assert np.all(lb < ub) and lb.ndim == 1 and ub.ndim == 1
        self.lb = lb.astype(float)
        self.ub = ub.astype(float)
        self.dim = lb.shape[0]
        self.discrete_indices = list(discrete_indices)

    def to_unit_cube(self, x: np.ndarray) -> np.ndarray:
        return (x - self.lb) / (self.ub - self.lb)

    def from_unit_cube(self, u: np.ndarray) -> np.ndarray:
        return u * (self.ub - self.lb) + self.lb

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
        # print(f"x:{x}")    不输出初始候选点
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

    for gp in model.gps:
        gp.train()
    for lk in model.likelihoods:
        lk.train()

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

    for gp in model.gps:
        gp.eval()
    for lk in model.likelihoods:
        lk.eval()
    return model


class MyProblem(Problem):
    """
    NSGA-II in unit cube.
    Objectives (minimize):
      1) TC
      2) -PM (clamped to <=120)
      3) -PSRR
      4) Power
    """
    def __init__(self, model: MultiGaussianProcess, n_var: int, xl: np.ndarray, xu: np.ndarray):
        variables = [Real(bounds=(float(xl[i]), float(xu[i]))) for i in range(n_var)]
        super().__init__(n_var=n_var, n_obj=4, n_constr=0, vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).to(dtype=torch.float64)
        mean = self.model(x_torch).detach().cpu().numpy()  # [TC, PM, PSRR, Power]
        tc_mean, pm_mean, psrr_mean, power_mean = mean[:, 0], mean[:, 1], mean[:, 2], mean[:, 3]
        pm_eff = np.minimum(pm_mean, 120.0)
        out["F"] = np.column_stack([tc_mean, -pm_eff, -psrr_mean, power_mean])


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

        self.X = np.zeros((0, TOTAL_VAR_DIM))
        self.Y = np.zeros((0, 4))
        self._X = np.zeros((0, TOTAL_VAR_DIM))
        self._Y = np.zeros((0, 4))

        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def _best_score(self) -> float:
        if self._Y.shape[0] == 0:
            return float("-inf")
        return float(np.max([quality_score(self._Y[i], cons_tight) for i in range(self._Y.shape[0])]))

    def _eval(self, xvar: np.ndarray, runtime: float = 0.0, eval_id: int = 0) -> np.ndarray:
        x_full = build_x_full(self.c_str, xvar)
        y = sim_metrics(self.c_str, x_full)
        self.simulation_count += 1
        self.n_evals += 1

        print(
            f"[TuRBO seed {self.seed}] eval={self.n_evals}/{self.cfg.max_evals} "
            f"y=[TC={y[0]:.3f}, PM={y[1]:.3f}, PSRR={y[2]:.3f}, P={y[3]:.3f}] "
            f"bestScore={self._best_score():.3f} TR_len={self.length:.4f}"
        )

        if is_feasible(y, cons_tight):
            append_feasible_to_csv(
                seed=self.seed, stage="turbo", c_str=self.c_str, y=y, x_full=x_full,
                runtime=runtime, simulation_count=self.simulation_count, eval_id=eval_id or self.n_evals
            )
        return y

    def _adjust_length(self, Y_next: np.ndarray):
        cur_best = self._best_score()
        next_best = float(np.max([quality_score(Y_next[i], cons_tight) for i in range(Y_next.shape[0])]))
        tol = 1e-3 * max(1.0, abs(cur_best))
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
            pred_std = gp(Xc_t).detach().cpu().numpy()

        y_mu = np.array([float(np.mean(Y[:, i])) for i in range(4)], dtype=float)
        y_sig = np.array([max(float(np.std(Y[:, i])), 1e-6) for i in range(4)], dtype=float)
        pred = pred_std * y_sig[None, :] + y_mu[None, :]

        cand_scores = np.array([quality_score(pred[i], cons_tight) for i in range(pred.shape[0])], dtype=float)
        X_cand = X_cand[np.argsort(-cand_scores)]
        return X_cand

    def run(self) -> Dict[str, Any]:
        sampler = LatinHypercubeSampler(LB, UB, DISCRETE_IDXS)

        # init sampling at typical corner
        X_init = sampler.sample(self.cfg.n_init)
        Y_init = np.array([self._eval(X_init[i]) for i in range(self.cfg.n_init)], dtype=float)
        print(f"初始化采样(典型角点 {self.c_str})已采集 {len(Y_init)} 个样本，接下来进行 TuRBO 优化")

        self._X = deepcopy(X_init)
        self._Y = deepcopy(Y_init)
        self.X = np.vstack([self.X, deepcopy(X_init)])
        self.Y = np.vstack([self.Y, deepcopy(Y_init)])

        # iterative
        while self.n_evals < self.cfg.max_evals and self.length >= 0.5 ** 7:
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
            "X": self.X,
            "Y": self.Y,
            "best_idx": best_idx,
            "best_xvar": self.X[best_idx],
            "best_x_full": build_x_full(self.c_str, self.X[best_idx]),
            "best_y": self.Y[best_idx],
            "n_evals": int(self.n_evals),
            "simulation_count": int(self.simulation_count),
        }


# ============================================================
# 9) RL (GLOVA-style)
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
    u = (xvar - LB) / (UB - LB)
    return np.clip(u, 0.0, 1.0).astype(np.float32)


def xvar_from_u(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float32).reshape(-1)
    x = u * (UB - LB) + LB
    x = clip_round_discrete(x)
    return x.astype(np.float32)


def verify_design(
    seed: int,
    u_design: np.ndarray,
    pvt_strings: List[str],
    mismatch_sampler: Any,  # kept for compatibility
    constraints: Dict[str, Tuple[float, int]],
    mode: str,
    last_worst_buffer: Dict[str, float],
    runtime_start: float,
    simulation_count_ref: List[int],
    N_full: int,
    N_prime: int,
    beta2: float,
    fom_cb: Optional[Callable[[str, str, np.ndarray, int], None]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Pure PVT full verification:
    same xvar, simulate all PVT corners once (15 corners).
    Early stop on first failure; on full pass, record EVERY corner
    (one row per corner, with xvar/x_full) instead of only typical.
    """
    xvar = xvar_from_u(u_design).astype(np.float32).reshape(-1)

    # prioritize corners that were historically worse (smaller reward)
    ordered = sorted(pvt_strings, key=lambda cs: last_worst_buffer.get(cs, 0.2))

    y_typ = None
    worst_cs = None
    worst_r = float("inf")
    worst_y = None
    passed: List[Tuple[str, np.ndarray]] = []  # 暂存已通过的 (c_str, y)，全过后再逐个落盘

    for i, cs in enumerate(ordered, 1):
        x_full_cs = build_x_full(cs, xvar)
        y = sim_metrics(cs, x_full_cs)
        simulation_count_ref[0] += 1
        if fom_cb is not None:
            fom_cb("verify_pvt", cs, y, simulation_count_ref[0], x_full_cs)

        r = compute_reward_from_y(y, constraints)
        last_worst_buffer[cs] = float(r)

        if r < worst_r:
            worst_r, worst_cs, worst_y = float(r), cs, y

        if cs == TYPICAL_C_STR:
            y_typ = y

        if r != 0.2:
            print(f"[VERIFY FAIL][PVT] {i}/{len(ordered)} 角点失败: {cs}, r={r:.4f}, y={y.tolist()}")
            return False, {
                "reason": "pvt_failed",
                "c_str": cs,
                "r": float(r),
                "y": y.tolist(),
                "worst_so_far": {"c_str": worst_cs, "r": worst_r, "y": None if worst_y is None else worst_y.tolist()},
            }

        passed.append((cs, np.asarray(y, dtype=float).copy()))

    runtime = time.time() - runtime_start

    if y_typ is None:
        x_full_typ = build_x_full(TYPICAL_C_STR, xvar)
        y_typ = sim_metrics(TYPICAL_C_STR, x_full_typ)
        simulation_count_ref[0] += 1
        if fom_cb is not None:
            fom_cb("verify_pvt", TYPICAL_C_STR, y_typ, simulation_count_ref[0], x_full_typ)
        passed.append((TYPICAL_C_STR, np.asarray(y_typ, dtype=float).copy()))

    # 全部通过：把每个角点的结果逐个写入 CSV（每角点一行，含 x）
    for cs, y in passed:
        append_feasible_to_csv(
            seed=seed,
            stage="verify_pvt",
            c_str=cs,
            y=y,
            x_full=build_x_full(cs, xvar),
            runtime=runtime,
            simulation_count=simulation_count_ref[0],
            eval_id=simulation_count_ref[0],
        )
    flush_csv()
    print(f"[VERIFY PASS][PVT] {len(passed)}/{len(ordered)} 角点全部满足约束，已记录 {len(passed)} 行！")
    return True, {"reason": "verified_pvt", "y_typical": np.asarray(y_typ, dtype=float).tolist()}


class GlovaRL:
    def __init__(
        self,
        seed: int,
        init_X_xvar: np.ndarray,
        init_Y: np.ndarray,
        runtime_start: float,
        mode: str = MODE,
        constraints: Dict[str, Tuple[float, int]] = cons_tight,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.seed = seed
        self.constraints = constraints
        self.mode = mode
        self.device = torch.device(device)

        self.runtime_start = runtime_start
        self.simulation_count = 0
        self.best_fom = float("-inf")
        self.fom_eval_id = 0

        # Actor/Critic
        self.actor = Actor(TOTAL_VAR_DIM).to(self.device)
        self.critic = EnsembleCritic(TOTAL_VAR_DIM, RL_ENSEMBLE, RL_BETA1).to(self.device)
        self.opt_actor = optim.Adam(self.actor.parameters(), lr=RL_LR_ACTOR)
        self.opt_critics = [optim.Adam(m.parameters(), lr=RL_LR_CRITIC) for m in self.critic.models]

        self.replay = ReplayBuffer(RL_REPLAY_CAP, TOTAL_VAR_DIM, seed=seed)

        # last reward per corner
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

        # fill replay with turbo samples
        for i in range(X_xvar.shape[0]):
            u = u_from_xvar(X_xvar[i])
            r = compute_reward_from_y(Y[i], self.constraints)
            self.replay.add(u, r)

        # initialize last_worst_buffer by evaluating init best across all corners once
        xvar = self.init_best_xvar
        for cs in ALL_PVT_STRINGS:
            x_full_cs = build_x_full(cs, xvar)
            y = sim_metrics(cs, x_full_cs)
            self.simulation_count += 1
            self._record_fom("rl_init", cs, y, x_full=x_full_cs)
            r = compute_reward_from_y(y, self.constraints)
            self.last_worst_buffer[cs] = r
            if is_feasible(y, self.constraints):
                append_feasible_to_csv(
                    seed=self.seed, stage="rl_init", c_str=cs, y=y,
                    x_full=x_full_cs,
                    runtime=time.time() - self.runtime_start,
                    simulation_count=self.simulation_count,
                    eval_id=self.simulation_count,
                )
            print(f"last_worst_buffer {cs} 初始化, r={r:.4f}")

        print(
            f"[RL seed {self.seed}] init replay={self.replay.size} "
            f"init_best_r={self.init_best_r:.4f} init_best_y={self.init_best_y}"
        )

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

    def _evaluate_worst(self, u: np.ndarray, c_str: str, N: int) -> Tuple[float, np.ndarray]:
        xvar = xvar_from_u(u)
        x_full = build_x_full(c_str, xvar)
        y = sim_metrics(c_str, x_full)
        self.simulation_count += 1
        self._record_fom("rl_worst", c_str, y, x_full=x_full)
        if is_feasible(y, self.constraints):
            append_feasible_to_csv(
                seed=self.seed, stage="rl_worst", c_str=c_str, y=y,
                x_full=x_full,
                runtime=time.time() - self.runtime_start,
                simulation_count=self.simulation_count,
                eval_id=self.simulation_count,
            )
        r = compute_reward_from_y(y, self.constraints)
        return r, y

    def _record_fom(self, stage: str, c_str: str, y: np.ndarray, simulation_count: Optional[int] = None,
                    x_full: Optional[np.ndarray] = None):
        self.fom_eval_id += 1
        fom = compute_fom(y)
        sim_count = int(self.simulation_count if simulation_count is None else simulation_count)
        if fom > self.best_fom:
            self.best_fom = float(fom)
            append_best_fom(
                seed=self.seed,
                stage=stage,
                c_str=c_str,
                y=y,
                simulation_count=sim_count,
                eval_id=self.fom_eval_id,
                best_fom=self.best_fom,
                x_full=x_full,
            )

    def run(self) -> Dict[str, Any]:
        u_last = self.init_best_u.copy()

        print("开始使用 RL 优化")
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
            r_worst, y_worst = self._evaluate_worst(u_new, c_worst, N=RL_N_PRIME)

            # update buffers
            self.replay.add(u_new, r_worst)
            self.last_worst_buffer[c_worst] = float(r_worst)
            u_last = u_new

            if r_worst > self.best_r:
                self.best_r = float(r_worst)
                self.best_u = u_new.copy()

            runtime = time.time() - self.runtime_start
            print(
                f"[RL seed {self.seed}] iter={it}/{RL_MAX_ITER} corner={c_worst} "
                f"r_worst={r_worst:.4f} y_worst=[TC={y_worst[0]:.3f}, PM={y_worst[1]:.3f}, "
                f"PSRR={y_worst[2]:.3f}, P={y_worst[3]:.3f}] "
                f"best_r={self.best_r:.4f} sim_count={self.simulation_count} runtime={runtime:.1f}s"
            )

            if it % CKPT_EVERY == 0:
                flush_csv()

            # verification trigger: once current corner feasible, verify all corners
            if r_worst >= 0.2 - 1e-9:
                print(f"触发全 PVT 仿真（{len(ALL_PVT_STRINGS)} 角点×1次）")
                sim_count_ref = [self.simulation_count]
                ok, info = verify_design(
                    seed=self.seed,
                    u_design=u_new,
                    pvt_strings=ALL_PVT_STRINGS,
                    mismatch_sampler=None,
                    constraints=self.constraints,
                    mode=self.mode,
                    last_worst_buffer=self.last_worst_buffer,
                    runtime_start=self.runtime_start,
                    simulation_count_ref=sim_count_ref,
                    N_full=RL_VERIFY_N_FULL,
                    N_prime=RL_VERIFY_N_PRIME,
                    beta2=RL_BETA2,
                    fom_cb=self._record_fom,
                )
                self.simulation_count = sim_count_ref[0]
                if ok:
                    print("!!!!!!!!!!!!在全部 PVT 条件下满足,提前返回!!!!!!!!!!!!!!!")
                    xvar_ok = np.asarray(xvar_from_u(u_new), dtype=float).reshape(-1)
                    x_full_ok = build_x_full(TYPICAL_C_STR, xvar_ok)
                    info = dict(info)
                    info["best_u"] = np.asarray(u_new, dtype=float).reshape(-1).tolist()
                    info["best_xvar"] = xvar_ok.tolist()
                    info["best_x_full"] = x_full_ok.tolist()
                    info["c_str"] = TYPICAL_C_STR
                    info["y_worst"] = np.asarray(y_worst, dtype=float).reshape(-1).tolist()
                    flush_csv()
                    return {
                        "status": "verified_success", "iter": it,
                        "best_r": float(self.best_r), "info": info,
                        "best_u": info["best_u"],
                        "best_xvar": info["best_xvar"],
                        "best_x_full": info["best_x_full"],
                    }

        flush_csv()
        return {"status": "max_iter_reached", "iter": RL_MAX_ITER, "best_r": float(self.best_r)}


# ============================================================
# 10) MAIN pipeline per seed: TuRBO -> RL -> cache
# ============================================================
def main():
    ensure_save_dir()
    print("SAVE_DIRECTORY:", SAVE_DIRECTORY)
    print("RESULT_FILE_CSV:", RESULT_FILE_CSV)
    print("TYPICAL_C_STR:", TYPICAL_C_STR, "decoded:", decode_c_str(TYPICAL_C_STR))
    print("MODE:", MODE, "PVT_COUNT:", len(ALL_PVT_STRINGS), "PVT_LIST:", ALL_PVT_STRINGS)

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
        dbx = load_cache(seed) or {}

        # ---- TuRBO stage (cached) ----
        if "turbo" in dbx and isinstance(dbx["turbo"], dict) and "X" in dbx["turbo"] and "Y" in dbx["turbo"]:
            print(f"[seed {seed}] TuRBO cache found -> skip TuRBO.")
            turbo_out = dbx["turbo"]
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
        else:
            print(f"[seed {seed}] Running TuRBO (real sim @ typical {TYPICAL_C_STR}) ...")
            turbo_runner = TurboRunner(seed=seed, c_str=TYPICAL_C_STR, cfg=turbo_cfg)
            turbo_out = turbo_runner.run()
            dbx["turbo"] = turbo_out
            save_cache(seed, dbx)
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            print(f"[seed {seed}] TuRBO done. total_evals={turbo_out['n_evals']} best={turbo_out['best_y']}")

        # runtime starts AFTER sampling finished
        runtime_start = time.time()

        # ---- RL stage ----
        if "rl" in dbx and isinstance(dbx["rl"], dict) and dbx["rl"].get("status") == "verified_success":
            print(f"[seed {seed}] RL already verified in cache -> skip RL.")
            continue

        rl = GlovaRL(
            seed=seed,
            init_X_xvar=X_turbo,
            init_Y=Y_turbo,
            runtime_start=runtime_start,
            mode=MODE,
            constraints=cons_tight,
        )
        print("GlovaRL 配置完毕")
        rl_out = rl.run()
        dbx["rl"] = rl_out
        save_cache(seed, dbx)
        print(f"[seed {seed}] RL finished: {rl_out}")

        flush_csv()

    flush_csv()


if __name__ == "__main__":
    main()
