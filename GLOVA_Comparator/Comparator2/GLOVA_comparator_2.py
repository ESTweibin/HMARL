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
# 0) USER CONFIG (COMPARATOR)
# ============================================================
NUM_TRANSISTORS = 8
FINGER_RANGE = [1, 20]

perf_names = ["Input_Noise", "Offset", "Power"]  # all MINIMIZE

SAVE_DIRECTORY = "/home/wjtemp/Yingbang_test1/Yingbang_test/mymodel/comparator/Comparator_GLOVA_results_11.6"
RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "comparator_glova_results.csv")

# Constraints (target, direction): direction 1 => <= target (MINIMIZE)
# 约束设置：
# - 紧约束（最新）: Input noise <= 25uV, Offset <= 650uV, Power <= 40uW
# - 宽约束（保留）: Input noise <= 35uV, Offset <= 750uV, Power <= 60uW
cons_loose = {"Input_Noise": (35.0, 1), "Offset": (750.0, 1), "Power": (60.0, 1)}
cons_tight = {"Input_Noise": (25.0, 1), "Offset": (650.0, 1), "Power": (40.0, 1)}

# PVT maps (45 corners)
CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.1, 1: 3.3, 2: 3.5}
TEMP_MAP   = {0: -40, 1: 27, 2: 125}

TYPICAL_C_STR = "011"  # tt, 3.3V, 27C
ALL_PVT_STRINGS: List[str] = [f"{ci}{vi}{ti}"
                             for ci in CORNER_MAP.keys()
                             for vi in VDD_MAP.keys()
                             for ti in TEMP_MAP.keys()]  # 5*3*3 = 45

# === 纯 PVT（每角点1次），不做 mismatch ===
MODE = "C"
SEEDS = list(range(0, 10))

# --- TuRBO knobs ---
TURBO_N_INIT = 40
TURBO_MAX_EVALS = 300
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

# mode=C 时每次迭代只仿真 1 次
RL_N_PRIME = 1

# Logging / checkpoints
CKPT_EVERY = 20
CACHE_SCHEMA_VERSION = 3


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

    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, "comparator_glova_results.csv")


def result_file_csv_by_seed(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"comparator_glova_results_seed_{int(seed)}.csv")


def best_fom_csv_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Comparator_best_fom_seed_{int(seed)}.csv")


# ============================================================
# 2) Bounds for comparator xvar (26D): [VDD, (w,l,f)*8, c0]
# ============================================================
def generate_initial_bounds_comparator():
    """
    对齐 generate_comparator.py:
    第0维固定为3.3V，后面为8组晶体管参数[W, L, NF]，最后是c0。
    """
    bounds = []
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])  # 3.3V fixed placeholder
    for _ in range(NUM_TRANSISTORS):
        bounds.append([0.2e-6, 4.0e-6])   # W
        bounds.append([60e-9, 200e-9])    # L
        bounds.append([1, 20])            # F
    bounds.append([10e-15, 100e-15])      # c0
    return bounds


def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    bounds = generate_initial_bounds_comparator()
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    # discrete indices for finger: f1 at idx=3, then every +3
    disc = [3 + 3 * i for i in range(NUM_TRANSISTORS)]
    return lb, ub, disc


LB, UB, DISCRETE_IDXS = bounds_xvar()
TOTAL_VAR_DIM = int(LB.shape[0])  # should be 26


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
    return {
        "corner_idx": ci,
        "vdd_idx": vi,
        "temp_idx": ti,
        "corner_lib": CORNER_MAP[ci],
        "vdd": float(VDD_MAP[vi]),
        "temp": float(TEMP_MAP[ti]),
    }


# ============================================================
# 4) REAL simulator import + wrapper (NO VDD CONCAT!)
# ============================================================
def _try_import_real_sim() -> Optional[Callable[[str, Any], Any]]:
    this_dir = os.path.dirname(os.path.abspath(__file__))

    # 关键：优先从当前文件所在目录加载，保证与 pvtf_comparator.py 同目录即可运行。
    if this_dir not in sys.path:
        sys.path.insert(0, this_dir)

    try:
        from pvtf_comparator import pvtf_comparator_circuit  # type: ignore
        return pvtf_comparator_circuit
    except Exception as e:
        print("[WARN] Failed to import real simulator from current directory:", this_dir, repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, xvar: np.ndarray) -> np.ndarray:
    """
    Calls REAL comparator simulator.
    Returns y array [Input_Noise(uV), Offset(uV), Power(uW)]
    注意：这里不拼接 VDD，VDD 在 pvtf_comparator_circuit 内部根据 xyz 决定。
    """
    if _REAL_SIM is None:
        raise RuntimeError("Real simulator import failed (_REAL_SIM is None). 请检查 /home/wjfan/PVT_demo/simulator 路径与模块。")

    xvar = np.asarray(xvar, dtype=float).reshape(-1)
    if xvar.shape[0] != TOTAL_VAR_DIM:
        raise ValueError(
            f"xvar dim mismatch: expected {TOTAL_VAR_DIM}, got {xvar.shape[0]}. "
            "请清理旧缓存后重跑，确保全流程使用26维数据。"
        )
    xvar = clip_round_discrete(xvar)
    # 当前优化变量为26维，真实仿真参数映射不需要第0维固定VDD。
    sim_xvar = xvar[1:]

    try:
        out = _REAL_SIM(c_str, sim_xvar)
    except TypeError:
        out = _REAL_SIM(c_str, sim_xvar.tolist())

    if isinstance(out, dict):
        def _pick(d: Dict[str, Any], keys: List[str]) -> float:
            for k in keys:
                if k in d:
                    return float(d[k])
            raise KeyError(f"Missing keys {keys} in simulator dict output: {list(d.keys())}")

        y = np.array([
            _pick(out, ["Input_Noise", "Input_Noise(uV)", "Input noise", "Noise"]),
            _pick(out, ["Offset", "Offset(uV)", "VOS"]),
            _pick(out, ["Power", "Power(uW)"]),
        ], dtype=float)
    else:
        arr = np.asarray(out, dtype=float).reshape(-1)
        if arr.shape[0] < 3:
            raise ValueError(f"Simulator returned <3 values: {out}")
        # pvtf_comparator 默认返回顺序为 [Offset, Power, Input_Noise]
        y = np.array([arr[2], arr[0], arr[1]], dtype=float)

    if not np.all(np.isfinite(y)):
        raise ValueError(f"Non-finite y from simulator. c_str={c_str}, y={y}")
    return y


# ============================================================
# 5) Reward (same pattern, now 3 metrics all MINIMIZE)
# ============================================================
EPS = 1e-12

def to_upper_bound_form(metric_value: float, target: float, direction: int) -> Tuple[float, float]:
    if direction == 1:  # <=
        return metric_value, target
    return -metric_value, -target  # >= -> -metric <= -target

def compute_reward_from_y(y: np.ndarray, constraints: Dict[str, Tuple[float, int]]) -> float:
    r_prime = 0.0
    for k, (target, direction) in constraints.items():
        metric_value = float(y[perf_names.index(k)])
        Fi, ci = to_upper_bound_form(metric_value, float(target), int(direction))
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        r_prime += min(float(fi), 0.0)
    return 0.2 if r_prime >= 0.0 else float(r_prime)


# ============================================================
# 5b) Quality score: feasible first; feasible inside prefers lower Power/Noise/Offset
# ============================================================
def quality_score(y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> float:
    """
    越大越好。
    - 不可行：score = reward (<=0)
    - 可行：score = 0.2 + very small tie-break (prefer lower Power/Noise/Offset)
    """
    r = compute_reward_from_y(y, constraints)
    if r < 0.2:
        return float(r)

    # feasible tie-break (smaller is better)
    noise, offset, pwr = map(float, y[:3])
    bn, bo, bp = constraints["Input_Noise"][0], constraints["Offset"][0], constraints["Power"][0]
    # normalized "how much margin" (0..1-ish), add tiny bonus
    bonus = 0.0
    bonus += (max(bn - noise, 0.0) / (bn + EPS)) * 1e-3
    bonus += (max(bo - offset, 0.0) / (bo + EPS)) * 1e-3
    bonus += (max(bp - pwr, 0.0) / (bp + EPS)) * 1e-3
    return float(0.2 + bonus)

def best_quality_idx(Y: np.ndarray, constraints: Dict[str, Tuple[float, int]] = cons_tight) -> int:
    if Y is None or len(Y) == 0:
        return 0
    scores = np.array([quality_score(Y[i], constraints) for i in range(Y.shape[0])], dtype=float)
    return int(np.argmax(scores))


# ============================================================
# 6) CSV logging (buffered + append)
# ============================================================
CSV_COLUMNS = [
    "Seed", "stage", "PVT", "Input Noise", "Offset", "Power",
    "Simulation_Count", "Running_Time_seconds", "best_median_power"
]

BEST_FOM_COLUMNS = [
    "Seed", "stage", "RL_Iter", "Corner_Index", "PVT",
    "Input Noise", "Offset", "Power", "FOM", "Best_FOM",
    "Simulation_Count", "Running_Time_seconds",
]

_CSV_BUFFER_BY_SEED: Dict[int, List[Dict[str, Any]]] = {}
CSV_FLUSH_EVERY = 20
_BEST_FOM: Dict[int, float] = {}

_FOM_TARGETS = {"Input_Noise": 200.0, "Offset": 650.0, "Power": 40.0}
_FOM_WEIGHTS = {"Offset": 0.40, "Power": 0.30, "Input_Noise": 0.30}

def _jsonify(v: Any) -> Any:
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _reset_best_fom(seed: int) -> None:
    _BEST_FOM[int(seed)] = float("-inf")


def _update_best_fom(seed: int, fom: float) -> float:
    key = int(seed)
    current = float(fom)
    prev = _BEST_FOM.get(key, float("-inf"))
    if current > prev:
        _BEST_FOM[key] = current
        return current
    return prev


def _exp_penalty(value: float, target: float, scale: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(np.exp(-max(0.0, value - target) / max(scale, EPS)))


def calc_fom(y: np.ndarray) -> float:
    noise, offset, power = map(float, np.asarray(y, dtype=float).reshape(-1)[:3])
    t_offset = _exp_penalty(offset, _FOM_TARGETS["Offset"], _FOM_TARGETS["Offset"])
    t_power = _exp_penalty(power, _FOM_TARGETS["Power"], _FOM_TARGETS["Power"])
    t_noise = _exp_penalty(noise, _FOM_TARGETS["Input_Noise"], _FOM_TARGETS["Input_Noise"])
    score = (
        _FOM_WEIGHTS["Offset"] * t_offset
        + _FOM_WEIGHTS["Power"] * t_power
        + _FOM_WEIGHTS["Input_Noise"] * t_noise
    )
    return float(np.clip(score, 0.0, 1.0))

def _flush_csv_for_seed(seed: int):
    rows = _CSV_BUFFER_BY_SEED.get(int(seed), [])
    if not rows:
        return

    file_path = result_file_csv_by_seed(int(seed))
    file_exists = os.path.exists(file_path)

    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            safe = {k: _jsonify(row.get(k, "")) for k in CSV_COLUMNS}
            writer.writerow(safe)

    _CSV_BUFFER_BY_SEED[int(seed)] = []


def flush_csv(seed: Optional[int] = None):
    if seed is not None:
        _flush_csv_for_seed(int(seed))
        return
    for s in list(_CSV_BUFFER_BY_SEED.keys()):
        _flush_csv_for_seed(int(s))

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
    best_median_power: float = float("nan"),
):
    row = {
        "Seed": int(seed),
        "stage": str(stage),
        "PVT": str(c_str),
        "Input Noise": float(y[0]),
        "Offset": float(y[1]),
        "Power": float(y[2]),
        "Simulation_Count": int(simulation_count),
        "Running_Time_seconds": float(runtime),
        "best_median_power": float(best_median_power),
    }
    seed_key = int(seed)
    if seed_key not in _CSV_BUFFER_BY_SEED:
        _CSV_BUFFER_BY_SEED[seed_key] = []
    _CSV_BUFFER_BY_SEED[seed_key].append(row)

    if len(_CSV_BUFFER_BY_SEED[seed_key]) >= CSV_FLUSH_EVERY:
        flush_csv(seed=seed_key)

    print(f"[CSV] buffered feasible row ({stage}) -> {result_file_csv_by_seed(seed_key)}")


def append_best_fom_to_csv(
    seed: int,
    stage: str,
    rl_iter: int,
    corner_index: int,
    c_str: str,
    y: np.ndarray,
    runtime: float,
    simulation_count: int,
):
    if y.shape[0] < 3:
        raise ValueError(f"性能指标维度错误！预期3维(Noise/Offset/Power)，实际{y.shape[0]}维")

    current_fom = calc_fom(y)
    prev_best = _BEST_FOM.get(int(seed), float("-inf"))
    best_fom = _update_best_fom(seed, current_fom)
    if best_fom <= prev_best:
        return

    row = {
        "Seed": int(seed),
        "stage": str(stage),
        "RL_Iter": int(rl_iter),
        "Corner_Index": int(corner_index),
        "PVT": str(c_str),
        "Input Noise": float(y[0]),
        "Offset": float(y[1]),
        "Power": float(y[2]),
        "FOM": float(current_fom),
        "Best_FOM": float(best_fom),
        "Simulation_Count": int(simulation_count),
        "Running_Time_seconds": float(runtime),
    }

    path = best_fom_csv_path(seed)
    file_exists = os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: _jsonify(row.get(k, "")) for k in BEST_FOM_COLUMNS})

    print(
        f"[BEST_FOM] seed={seed} stage={stage} iter={rl_iter} corner={corner_index} "
        f"PVT={c_str} FOM={current_fom:.6f} Best_FOM={best_fom:.6f}"
    )


# ============================================================
# 7) Cache: save/load per seed
# ============================================================
def cache_path(seed: int) -> str:
    ensure_save_dir()
    return os.path.join(SAVE_DIRECTORY, f"Comparator_GLOVA_db_seed_{seed}.pkl")

def load_cache(seed: int) -> Optional[Dict[str, Any]]:
    path = cache_path(seed)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def _mark_cache_meta(dbx: Dict[str, Any]) -> Dict[str, Any]:
    dbx["cache_schema_version"] = int(CACHE_SCHEMA_VERSION)
    dbx["total_var_dim"] = int(TOTAL_VAR_DIM)
    dbx["perf_names"] = list(perf_names)
    return dbx


def _is_cache_compatible(dbx: Dict[str, Any]) -> bool:
    if not isinstance(dbx, dict):
        return False
    if int(dbx.get("cache_schema_version", -1)) != int(CACHE_SCHEMA_VERSION):
        return False
    if int(dbx.get("total_var_dim", -1)) != int(TOTAL_VAR_DIM):
        return False
    if list(dbx.get("perf_names", [])) != list(perf_names):
        return False
    return True

def save_cache(seed: int, dbx: Dict[str, Any]):
    path = cache_path(seed)
    dbx = _mark_cache_meta(dbx)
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
    """3 independent GPs; forward returns predictive means (N,3)."""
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
    """
    comparator: 3 objectives, all MINIMIZE => [Input_Noise, Offset, Power]
    """
    def __init__(self, model: MultiGaussianProcess, n_var: int, xl: np.ndarray, xu: np.ndarray):
        variables = [Real(bounds=(float(xl[i]), float(xu[i]))) for i in range(n_var)]
        super().__init__(n_var=n_var, n_obj=3, n_constr=0, vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().cpu().numpy()  # (N,3)
        noise_mean, offset_mean, pwr_mean = mean[:, 0], mean[:, 1], mean[:, 2]
        out["F"] = np.column_stack([noise_mean, offset_mean, pwr_mean])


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

        self.X = np.zeros((0, TOTAL_VAR_DIM))  # xvar
        self.Y = np.zeros((0, 3))              # [Input_Noise, Offset, Power]

        self._X = np.zeros((0, TOTAL_VAR_DIM))
        self._Y = np.zeros((0, 3))

        np.random.seed(seed)
        random.seed(seed)
        torch.manual_seed(seed)

    def _eval(self, xvar: np.ndarray):
        y = sim_metrics(self.c_str, xvar)
        self.simulation_count += 1
        self.n_evals += 1

        print(f"[TuRBO seed {self.seed}] eval={self.n_evals}/{self.cfg.max_evals} "
              f"y=[Noise={y[0]:.3f},Offset={y[1]:.3f},Pwr={y[2]:.3f}] "
              f"bestScore={self._best_score():.6f} TR_len={self.length:.4f}")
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
        for i in range(3):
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
            pred_std = gp(Xc_t).detach().cpu().numpy()  # (N,3) in standardized space

        y_mu = np.array([float(np.mean(Y[:, i])) for i in range(3)], dtype=float)
        y_sig = np.array([max(float(np.std(Y[:, i])), 1e-6) for i in range(3)], dtype=float)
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
            "X": self.X,  # (n,26)
            "Y": self.Y,  # (n,3)
            "best_idx": best_idx,
            "best_xvar": self.X[best_idx],
            "best_y": self.Y[best_idx],
            "n_evals": int(self.n_evals),
            "simulation_count": int(self.simulation_count),
        }


# ============================================================
# 9) RL (GLOVA-style): Actor/Critic + worst-corner selection + verification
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
    seed: int,
    u_design: np.ndarray,
    pvt_strings: List[str],
    constraints: Dict[str, Tuple[float, int]],
    last_worst_buffer: Dict[str, float],
    runtime_start: float,
    simulation_count_ref: List[int],
    rl_iter: int = 0,
) -> Tuple[bool, Dict[str, Any]]:
    """
    纯 PVT 全验证：45角点各仿真1次，任一失败早停；全过则记录一次 verify_pvt。
    """
    xvar = xvar_from_u(u_design).reshape(-1)

    ordered = sorted(pvt_strings, key=lambda cs: last_worst_buffer.get(cs, 0.2))

    y_typ = None
    worst_cs = None
    worst_r = float("inf")
    worst_y = None

    pwr_all_pvt: List[float] = []
    # 收集本次验证的全部角点结果，验证成功后全部写入 results csv。
    corner_records: List[Dict[str, Any]] = []

    for i, cs in enumerate(ordered, 1):
        y = sim_metrics(cs, xvar)
        simulation_count_ref[0] += 1
        pwr_all_pvt.append(float(y[2]))

        corner_records.append({
            "corner_index": int(i),
            "c_str": cs,
            "y": np.asarray(y, dtype=float),
            "runtime": time.time() - runtime_start,
            "simulation_count": simulation_count_ref[0],
        })

        append_best_fom_to_csv(
            seed=seed,
            stage="verify_pvt",
            rl_iter=int(rl_iter),
            corner_index=int(i),
            c_str=cs,
            y=y,
            runtime=time.time() - runtime_start,
            simulation_count=simulation_count_ref[0],
        )

        r = compute_reward_from_y(y, constraints)
        last_worst_buffer[cs] = float(r)

        if r < worst_r:
            worst_r, worst_cs, worst_y = float(r), cs, y

        if cs == TYPICAL_C_STR:
            y_typ = y

        if r < 0.2 - 1e-12:
            print(f"[VERIFY FAIL][PVT] {i}/{len(ordered)} 角点失败: {cs}, r={r:.6f}, y={y.tolist()}")
            return False, {
                "reason": "pvt_failed",
                "c_str": cs,
                "r": float(r),
                "y": y.tolist(),
                "worst_so_far": {"c_str": worst_cs, "r": worst_r, "y": None if worst_y is None else worst_y.tolist()},
            }

    runtime = time.time() - runtime_start

    if y_typ is None:
        y_typ = sim_metrics(TYPICAL_C_STR, xvar)
        simulation_count_ref[0] += 1
        append_best_fom_to_csv(
            seed=seed,
            stage="verify_pvt",
            rl_iter=int(rl_iter),
            corner_index=int(len(ordered) + 1),
            c_str=TYPICAL_C_STR,
            y=y_typ,
            runtime=time.time() - runtime_start,
            simulation_count=simulation_count_ref[0],
        )

    best_median_power = float(np.median(np.asarray(pwr_all_pvt, dtype=float))) if pwr_all_pvt else float("nan")

    # 验证成功：把本次全部角点写入 results csv（而非只记录典型角点）。
    for rec in corner_records:
        append_feasible_to_csv(
            seed=seed,
            stage="verify_pvt",
            c_str=rec["c_str"],
            y=rec["y"],
            xvar=xvar,
            runtime=rec["runtime"],
            simulation_count=rec["simulation_count"],
            eval_id=rec["simulation_count"],
            best_median_power=best_median_power,
        )

    print(f"[VERIFY PASS][PVT] {len(pvt_strings)}/{len(pvt_strings)} 角点全部满足约束！")
    return True, {"reason": "verified_pvt", "y_typical": y_typ.tolist(), "best_median_power": best_median_power}


class GlovaRL:
    def __init__(
        self,
        seed: int,
        init_X_xvar: np.ndarray,
        init_Y: np.ndarray,
        runtime_start: float,
        constraints: Dict[str, Tuple[float, int]] = cons_tight,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        initial_simulation_count: int = 0,
    ):
        self.seed = seed
        self.constraints = constraints
        self.device = torch.device(device)

        self.runtime_start = runtime_start
        self.simulation_count = int(initial_simulation_count)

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
            append_best_fom_to_csv(
                seed=self.seed,
                stage="rl_init",
                rl_iter=0,
                corner_index=int(i),
                c_str=cs,
                y=y,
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
        corner_index = int(ALL_PVT_STRINGS.index(c_str) + 1) if c_str in ALL_PVT_STRINGS else 0
        append_best_fom_to_csv(
            seed=self.seed,
            stage="rl_step",
            rl_iter=int(rl_iter),
            corner_index=corner_index,
            c_str=c_str,
            y=y,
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
                f"r_worst={r_worst:.6f} y=[Noise={y_worst[0]:.3f},Offset={y_worst[1]:.3f},Pwr={y_worst[2]:.3f}] "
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
                    return {"status": "verified_success", "iter": it, "best_r": float(self.best_r), "info": info}

        flush_csv()
        return {"status": "max_iter_reached", "iter": RL_MAX_ITER, "best_r": float(self.best_r)}


# ============================================================
# 10) MAIN pipeline per seed: TuRBO -> RL -> cache
# ============================================================
def main():
    ensure_save_dir()
    print("SAVE_DIRECTORY:", SAVE_DIRECTORY)
    print("RESULT_FILE_CSV_PATTERN:", os.path.join(SAVE_DIRECTORY, "comparator_glova_results_seed_<seed>.csv"))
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
        dbx = load_cache(seed) or {}
        if dbx and (not _is_cache_compatible(dbx)):
            print(f"[seed {seed}] cache incompatible with current 26D schema -> ignore old cache and rerun.")
            dbx = {}

        # ---- runtime starts BEFORE TuRBO (so turbo time/count are included) ----
        runtime_start = time.time()

        # ---- TuRBO stage (cached) ----
        if "turbo" in dbx and isinstance(dbx["turbo"], dict) and "X" in dbx["turbo"] and "Y" in dbx["turbo"]:
            turbo_out = dbx["turbo"]
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            if X_turbo.ndim != 2 or X_turbo.shape[1] != TOTAL_VAR_DIM or Y_turbo.ndim != 2 or Y_turbo.shape[1] != 3:
                print(f"[seed {seed}] TuRBO cache shape invalid (expect X:(n,{TOTAL_VAR_DIM}), Y:(n,3)) -> rerun TuRBO.")
                turbo_runner = TurboRunner(seed=seed, c_str=TYPICAL_C_STR, cfg=turbo_cfg)
                turbo_out = turbo_runner.run()
                dbx["turbo"] = turbo_out
                save_cache(seed, dbx)
                X_turbo = np.asarray(turbo_out["X"], dtype=float)
                Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            else:
                print(f"[seed {seed}] TuRBO cache found -> skip TuRBO.")
        else:
            print(f"[seed {seed}] Running TuRBO (real sim) ...")
            turbo_runner = TurboRunner(seed=seed, c_str=TYPICAL_C_STR, cfg=turbo_cfg)
            turbo_out = turbo_runner.run()
            dbx["turbo"] = turbo_out
            save_cache(seed, dbx)
            X_turbo = np.asarray(turbo_out["X"], dtype=float)
            Y_turbo = np.asarray(turbo_out["Y"], dtype=float)
            print(f"[seed {seed}] TuRBO done. total_evals={turbo_out['n_evals']} bestY={turbo_out['best_y']}")

        turbo_sim_count = int(turbo_out.get("simulation_count", 0)) if isinstance(turbo_out, dict) else 0
        print(f"[seed {seed}] TuRBO sim_count={turbo_sim_count}")

        # ---- RL stage ----
        if "rl" in dbx and isinstance(dbx["rl"], dict) and dbx["rl"].get("status") == "verified_success":
            print(f"[seed {seed}] RL already verified in cache -> skip RL.")
            continue

        rl = GlovaRL(
            seed=seed,
            init_X_xvar=X_turbo,
            init_Y=Y_turbo,
            runtime_start=runtime_start,
            constraints=cons_tight,
            initial_simulation_count=turbo_sim_count,
        )
        print("GlovaRL配置完毕")
        rl_out = rl.run()
        dbx["rl"] = rl_out
        save_cache(seed, dbx)
        print(f"[seed {seed}] RL finished: {rl_out}")

        flush_csv()

    flush_csv()


if __name__ == "__main__":
    main()
