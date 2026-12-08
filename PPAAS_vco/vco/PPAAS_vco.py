from __future__ import annotations

import atexit
import csv
import glob
import json
import math
import os
import pickle
import random
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    import gpytorch
    from gpytorch.constraints import Interval
    from gpytorch.distributions import MultivariateNormal
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.means import ConstantMean
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from gpytorch.models import ExactGP
except ImportError as exc:  # pragma: no cover
    raise ImportError("PPAAS_vco.py requires gpytorch for the TuRBO stage.") from exc

try:
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    from pymoo.core.variable import Real
except ImportError as exc:  # pragma: no cover
    raise ImportError("PPAAS_vco.py requires pymoo for the TuRBO stage.") from exc


# ============================================================
# 0) USER CONFIG (VCO)
# ============================================================
NUM_TRANSISTORS = 13
TOTAL_VAR_DIM = 39  # (W, L, NF) * 13
perf_names = ["Phase_Noise", "Output_Swing", "Power"]

SAVE_DIRECTORY = "/home/wjtemp/Yingbang_test1/Yingbang_test/mymodel/vco/PPAAS_results_8.20"
RESULT_FILE_CSV = ""
RESULT_FILE_CSV_FULLPVT_PASS = ""
BEST_FOM_FILE_CSV = ""
CKPT_FILE = ""
SUMMARY_FILE_CSV = ""
_BEST_FOM: Optional[float] = None
_BEST_POWER: Optional[float] = None

# constraints: direction 1 => <= target, 0 => >= target
cons_tight = {
    "Phase_Noise": (-90.0, 1),
    "Power": (3.0, 1),
    "Output_Swing": (2.5, 0),
}

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 1.6, 1: 1.8, 2: 2.0}
TEMP_MAP = {0: -40, 1: 27}
ALL_PVT_STRINGS = [f"{ci}{vi}{ti}" for ci in CORNER_MAP for vi in VDD_MAP for ti in TEMP_MAP]  # 30 corners
TYPICAL_C_STR = "011"

SEED = 0
SEED_LIST = list(range(10))
MAX_STEPS = 4000
BATCH_SIZE = 96
REPLAY_CAP = 120000
GAMMA = 0.99
TAU = 0.005
LR = 2e-4
WARMUP_STEPS = 200
VERIFY_EVERY = 50
LOG_EVERY = 10
DELTA_SCALE = 0.03

GOAL_POOL_MAX = 6000
CHER_K = 4
SKIP_FAIL_POWER_MARGIN = 1.2

# Failed simulations are excluded in normalized design space. A small radius avoids
# repeatedly probing the same unstable region after the first simulator failure.
EXCLUSION_RADIUS = 0.02
EXCLUSION_MAX_RESAMPLES = 100
FAILED_POWER_SENTINEL = 1e8

# TuRBO stage settings
ENABLE_TURBO_STAGE = True
TURBO_N_INIT = 40
TURBO_MAX_EVALS = 150
TURBO_BATCH_SIZE = 1
TURBO_GP_TRAIN_STEPS = 50
TURBO_MAX_CHOLESKY = 2000
TURBO_NSGA_POP = 64
TURBO_NSGA_GEN = 120
TURBO_LENGTH_INIT = 0.8
TURBO_LENGTH_MIN = 0.5 ** 7
TURBO_LENGTH_MAX = 1.6

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-12

# VCO xvar bounds from GLOVA_vco1.py
# [0-2] Grp 1 (MM13, INUHDV3, pch)
# [3-5] Grp 2 (MM12, INUHDV3, nch)
# [6-17] Grp 3-6 (Tune, nch)
# [18-26] Grp 7-9 (Tune, pch)
# [27-32] Grp 10-11 (CLKNAND2UHDV2, pch)
# [33-38] Grp 12-13 (CLKNAND2UHDV2, nch)

def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    lb: List[float] = []
    ub: List[float] = []
    discrete: List[int] = []

    def add_group(w_min: float, w_max: float, l_min: float, l_max: float, nf_min: float, nf_max: float) -> None:
        lb.extend([w_min, l_min, nf_min])
        ub.extend([w_max, l_max, nf_max])
        discrete.append(len(lb) - 1)

    add_group(2.0e-6, 5.0e-6, 150e-9, 250e-9, 1.0, 4.0)
    add_group(2.0e-6, 5.0e-6, 150e-9, 250e-9, 1.0, 4.0)
    for _ in range(4):
        add_group(4.0e-6, 8.0e-6, 150e-9, 250e-9, 8.0, 15.0)
    for _ in range(3):
        add_group(5.0e-6, 15.0e-6, 150e-9, 250e-9, 10.0, 20.0)
    for _ in range(2):
        add_group(1.0e-6, 5.0e-6, 150e-9, 250e-9, 1.0, 5.0)
    # MM5 is an nch device with effective width roughly w13/nf13 in the netlist.
    # Keep the *drawn* width high enough so the per-finger width stays inside model range.
    for _ in range(2):
        add_group(2.5e-6, 3.5e-6, 200e-9, 250e-9, 1.0, 4.0)

    lb_arr = np.array(lb, dtype=float)
    ub_arr = np.array(ub, dtype=float)
    assert lb_arr.shape[0] == ub_arr.shape[0] == TOTAL_VAR_DIM
    return lb_arr, ub_arr, discrete


LB, UB, DISCRETE_IDXS = bounds_xvar()


def clip_round_discrete(xvar: np.ndarray) -> np.ndarray:
    x = np.asarray(xvar, dtype=np.float64).copy()
    was_1d = x.ndim == 1
    if was_1d:
        x = x.reshape(1, -1)
    x = np.clip(x, LB, UB)
    for idx in DISCRETE_IDXS:
        x[:, idx] = np.round(x[:, idx])
        x[:, idx] = np.clip(x[:, idx], LB[idx], UB[idx])
    return x.squeeze(0) if was_1d else x


def u_from_xvar(xvar: np.ndarray) -> np.ndarray:
    u = (np.asarray(xvar, dtype=np.float64) - LB) / (UB - LB)
    return np.clip(u, 0.0, 1.0).astype(np.float32)


def xvar_from_u(u: np.ndarray) -> np.ndarray:
    x = np.asarray(u, dtype=np.float32).reshape(-1) * (UB - LB) + LB
    x = clip_round_discrete(x)
    return x.astype(np.float32)


# ============================================================
# 1) PVT + simulator
# ============================================================
def decode_c_str(c_str: str) -> Dict[str, Any]:
    if len(c_str) != 3 or not c_str.isdigit():
        raise ValueError(f"c_str must be 3 digits like '011'. Got: {c_str}")
    ci, vi, ti = int(c_str[0]), int(c_str[1]), int(c_str[2])
    if ci not in CORNER_MAP or vi not in VDD_MAP or ti not in TEMP_MAP:
        raise KeyError(f"Invalid c_str={c_str}")
    return {
        "corner_lib": CORNER_MAP[ci],
        "vdd": float(VDD_MAP[vi]),
        "temp": float(TEMP_MAP[ti]),
    }


def build_x_full(c_str: str, xvar: np.ndarray) -> np.ndarray:
    _ = decode_c_str(c_str)
    return np.asarray(xvar, dtype=np.float32).reshape(-1)


# comparator-style VCO bounds, scaled to unit-cube for TuRBO
TURBO_DISCRETE_IDXS = DISCRETE_IDXS


def normalize_x(xvar: np.ndarray) -> np.ndarray:
    return u_from_xvar(xvar)


def denormalize_x(u: np.ndarray) -> np.ndarray:
    return xvar_from_u(u)


def quality_score(y: np.ndarray, goal: Optional[Dict[str, Tuple[float, int]]] = None) -> float:
    return compute_fom_from_y(y)


def best_quality_idx(Y: np.ndarray) -> int:
    if Y is None or len(Y) == 0:
        return 0
    scores = np.array([quality_score(Y[i]) for i in range(Y.shape[0])], dtype=float)
    return int(np.argmax(scores))


def _try_import_real_sim():
    try:
        module_dir = os.path.dirname(os.path.abspath(__file__))
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        import pvtf_vco_2 as sim_mod  # type: ignore
        fn = getattr(sim_mod, "pvtf_vco_circuit", None)
        if callable(fn):
            return fn
        print("[WARN] pvtf_vco_1 imported, but pvtf_vco_circuit not found.")
        return None
    except Exception as e:
        print("[WARN] real sim import failed:", repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, x_full: np.ndarray) -> np.ndarray:
    if _REAL_SIM is None:
        raise RuntimeError("_REAL_SIM is None. Please check pvtf_vco_1.py and pvtf_vco_circuit.")
    try:
        try:
            out = _REAL_SIM(c_str, x_full)
        except TypeError:
            out = _REAL_SIM(c_str, x_full.tolist())

        if isinstance(out, dict):
            y = np.array([out["Phase_Noise"], out["Output_Swing"], out["Power"]], dtype=float)
        else:
            arr = np.asarray(out, dtype=float).reshape(-1)
            if arr.shape[0] < 3:
                raise ValueError(f"Simulator returned <3 values: {out}")
            y = arr[:3]
        if not np.all(np.isfinite(y)):
            raise ValueError(f"non-finite y: {y}")
        return y
    except Exception as e:
        print(f"[WARN] sim_metrics failed on c_str={c_str}: {repr(e)}")
        return np.array([0.0, 0.0, FAILED_POWER_SENTINEL], dtype=float)


def is_failed_simulation(y: np.ndarray) -> bool:
    y = np.asarray(y, dtype=float).reshape(-1)
    return y.shape[0] < 3 or not np.all(np.isfinite(y[:3])) or (
        y[0] == 0.0 and y[1] == 0.0 and y[2] >= FAILED_POWER_SENTINEL
    )




# ============================================================
# 2) reward, feasibility, FOM
# ============================================================
def _to_upper(metric_value: float, target: float, direction: int) -> Tuple[float, float]:
    if direction == 1:
        return metric_value, target
    return -metric_value, -target


def reward_given_goal(y: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> float:
    r_prime = 0.0
    for k, (target, direction) in goal.items():
        Fi, ci = _to_upper(float(y[perf_names.index(k)]), float(target), int(direction))
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        r_prime += min(float(fi), 0.0)
    return 0.2 if r_prime >= 0.0 else float(r_prime)


def is_feasible(y: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> bool:
    return reward_given_goal(y, goal) >= 0.2 - 1e-12


def compute_fom_from_y(y: np.ndarray) -> float:
    phase_noise, output_swing, power = map(float, np.asarray(y, dtype=float).reshape(-1)[:3])
    s_pn = math.exp(-max(0.0, phase_noise - float(cons_tight["Phase_Noise"][0])) / 10.0)
    s_power = math.exp(-max(0.0, power - float(cons_tight["Power"][0])) / 1.0)
    s_swing = float(np.clip(output_swing / max(float(cons_tight["Output_Swing"][0]), 1e-12), 0.0, 1.0))
    return 0.45 * s_pn + 0.30 * s_power + 0.25 * s_swing


def goal_vector(goal: Dict[str, Tuple[float, int]]) -> np.ndarray:
    return np.array([goal["Phase_Noise"][0], goal["Output_Swing"][0], goal["Power"][0]], dtype=np.float32)


def sample_random_goal() -> Dict[str, Tuple[float, int]]:
    # VCO goal curriculum: keep around the engineering target but add mild stochasticity.
    return {
        "Phase_Noise": (float(np.random.uniform(-95.0, -85.0)), 1),
        "Output_Swing": (float(np.random.uniform(2.3, 3.0)), 0),
        "Power": (float(np.random.uniform(2.0, 3.5)), 1),
    }


def compute_fom(y: np.ndarray) -> float:
    return compute_fom_from_y(y)


def record_fom(seed: int, y: np.ndarray):
    global _BEST_FOM, _BEST_POWER
    fom = compute_fom(y)
    power = float(y[2])
    if _BEST_POWER is None or power < _BEST_POWER:
        _BEST_POWER = power
    if _BEST_FOM is None or fom > _BEST_FOM:
        _BEST_FOM = float(fom)
    row = {
        "seed": int(seed),
        "simulation_count": int(0),
        "fom": float(fom),
        "best_fom": float(_BEST_FOM),
    }
    return row


def simulate_and_metrics(c_str: str, xvar: np.ndarray) -> np.ndarray:
    x_full = build_x_full(c_str, xvar)
    return sim_metrics(c_str, x_full)


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    # objectives: minimize PN/Power, maximize Swing
    va = np.array([-a[0], a[1], -a[2]], dtype=float)
    vb = np.array([-b[0], b[1], -b[2]], dtype=float)
    return np.all(va >= vb) and np.any(va > vb)


def pareto_front(Y: np.ndarray) -> np.ndarray:
    n = Y.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j or not keep[j]:
                continue
            if dominates(Y[j], Y[i]):
                keep[i] = False
                break
    return Y[keep]


def goal_from_pareto(y_pf: np.ndarray) -> Dict[str, Tuple[float, int]]:
    pn = float(np.clip(y_pf[0] * np.random.uniform(0.97, 0.995), -120.0, -75.0))
    swing = float(np.clip(y_pf[1] * np.random.uniform(1.005, 1.03), 1.5, 3.5))
    power = float(np.clip(y_pf[2] * np.random.uniform(0.97, 0.995), 0.5, 5.0))
    return {"Phase_Noise": (pn, 1), "Output_Swing": (swing, 0), "Power": (power, 1)}


def turbo_objective_from_goal(y: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> float:
    # Higher is better. Used only during warm start to seed a good region.
    return reward_given_goal(y, goal) + 0.15 * compute_fom_from_y(y)


# ============================================================
# 3) logging
# ============================================================
CSV_COLUMNS = [
    "step", "stage", "goal_pn", "goal_swing", "goal_power",
    "corner", "Phase_Noise", "Output_Swing", "Power",
    "reward", "feasible", "sim_count", "runtime",
]

FULLPVT_PASS_COLUMNS = [
    "verify_step", "goal_pn", "goal_swing", "goal_power",
    "corner", "Phase_Noise", "Output_Swing", "Power",
    "reward", "feasible", "sim_count", "runtime",
]

BEST_FOM_COLUMNS = [
    "seed", "stage", "step", "corner",
    "Phase_Noise", "Output_Swing", "Power",
    "FOM", "best_FOM", "best_power",
    "sim_count", "runtime",
]

_ROWS: List[Dict[str, Any]] = []
_FULLPVT_PASS_ROWS: List[Dict[str, Any]] = []


def _jsonify(v: Any) -> Any:
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def ensure_paths():
    global RESULT_FILE_CSV, RESULT_FILE_CSV_FULLPVT_PASS, BEST_FOM_FILE_CSV, CKPT_FILE, SUMMARY_FILE_CSV
    os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_vco_seed_{SEED}.csv")
    RESULT_FILE_CSV_FULLPVT_PASS = os.path.join(SAVE_DIRECTORY, f"PPAAS_vco_seed_{SEED}_fullpvt_pass.csv")
    BEST_FOM_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_vco_best_FOM_seed_{SEED}.csv")
    CKPT_FILE = os.path.join(SAVE_DIRECTORY, f"PPAAS_vco_ckpt_seed_{SEED}.pkl")
    SUMMARY_FILE_CSV = os.path.join(SAVE_DIRECTORY, "PPAAS_vco_summary_10seeds.csv")


def append_best_fom_to_csv(row: Dict[str, Any]):
    if not BEST_FOM_FILE_CSV:
        raise RuntimeError("BEST_FOM_FILE_CSV is not set. Call ensure_paths() before logging.")
    file_exists = os.path.exists(BEST_FOM_FILE_CSV)
    with open(BEST_FOM_FILE_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: _jsonify(row.get(k, "")) for k in BEST_FOM_COLUMNS})


def update_best_fom(stage: str, corner: str, y: np.ndarray, step: int, sim_count: int, runtime: float) -> float:
    global _BEST_FOM, _BEST_POWER
    fom = compute_fom_from_y(y)
    power = float(y[2])
    if _BEST_POWER is None or power < _BEST_POWER:
        _BEST_POWER = power
    if _BEST_FOM is None or fom > _BEST_FOM:
        _BEST_FOM = float(fom)
        append_best_fom_to_csv({
            "seed": int(SEED),
            "stage": str(stage),
            "step": int(step),
            "corner": str(corner),
            "Phase_Noise": float(y[0]),
            "Output_Swing": float(y[1]),
            "Power": float(y[2]),
            "FOM": float(fom),
            "best_FOM": float(_BEST_FOM),
            "best_power": float(_BEST_POWER),
            "sim_count": int(sim_count),
            "runtime": float(runtime),
        })
    return float(fom)


def aggregate_seed_csvs(file_pattern: str, output_file: str):
    os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    files = sorted(glob.glob(file_pattern))
    if not files:
        return
    header = None
    with open(output_file, "w", newline="") as out_f:
        writer = None
        for path in files:
            with open(path, "r", newline="") as in_f:
                reader = csv.DictReader(in_f)
                if reader.fieldnames is None:
                    continue
                if header is None:
                    header = reader.fieldnames
                    writer = csv.DictWriter(out_f, fieldnames=header)
                    writer.writeheader()
                for row in reader:
                    writer.writerow(row)


def flush_csv():
    if _ROWS:
        exists = os.path.exists(RESULT_FILE_CSV)
        with open(RESULT_FILE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if not exists:
                w.writeheader()
            for r in _ROWS:
                w.writerow(r)
        _ROWS.clear()

    if _FULLPVT_PASS_ROWS:
        exists = os.path.exists(RESULT_FILE_CSV_FULLPVT_PASS)
        with open(RESULT_FILE_CSV_FULLPVT_PASS, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FULLPVT_PASS_COLUMNS)
            if not exists:
                w.writeheader()
            for r in _FULLPVT_PASS_ROWS:
                w.writerow(r)
        _FULLPVT_PASS_ROWS.clear()


atexit.register(flush_csv)


# ============================================================
# 4) SAC-like goal-conditioned RL
# ============================================================
class ReplayBuffer:
    def __init__(self, cap: int, s_dim: int, a_dim: int, g_dim: int):
        self.cap = cap
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((cap, s_dim), np.float32)
        self.a = np.zeros((cap, a_dim), np.float32)
        self.r = np.zeros((cap, 1), np.float32)
        self.s2 = np.zeros((cap, s_dim), np.float32)
        self.d = np.zeros((cap, 1), np.float32)
        self.g = np.zeros((cap, g_dim), np.float32)

    def add(self, s, a, r, s2, d, g):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i], self.g[i] = s, a, r, s2, d, g
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n: int):
        idx = np.random.randint(0, self.size, size=n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.g[idx]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class Policy(nn.Module):
    def __init__(self, in_dim: int, a_dim: int):
        super().__init__()
        self.body = MLP(in_dim, 256)
        self.mu = nn.Linear(256, a_dim)
        self.log_std = nn.Linear(256, a_dim)

    def forward(self, x):
        h = self.body(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5, 1)
        std = torch.exp(log_std)
        return mu, std

    def sample(self, x):
        mu, std = self.forward(x)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.sigmoid(z)
        logp = dist.log_prob(z) - torch.log(a * (1 - a) + 1e-6)
        return a, logp.sum(dim=-1, keepdim=True)


class QNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.q = MLP(in_dim, 1)

    def forward(self, x):
        return self.q(x)


@dataclass
class StepResult:
    y: np.ndarray
    r: float
    worst_corner: str
    sim_added: int


# ============================================================
# 4) TuRBO components (VCO version, comparator-style)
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
        return clip_round_discrete(x)


class Gaussian_Process(ExactGP):
    def __init__(self, train_x, train_y, likelihood, lengthscale_constraint, outputscale_constraint, ard_dims):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        base_kernel = MaternKernel(lengthscale_constraint=lengthscale_constraint, ard_num_dims=ard_dims, nu=2.5)
        self.covar_module = ScaleKernel(base_kernel, outputscale_constraint=outputscale_constraint)

    def forward(self, x):
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))


class MultiGaussianProcess(nn.Module):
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
            gp = Gaussian_Process(train_x, train_y[:, i], likelihood, lengthscale_constraint, outputscale_constraint, ard_dims).to(train_x.device, train_y.dtype)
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
        opt.zero_grad(); loss = 0.0
        for i in range(model.n_outputs):
            out = model.gps[i](train_x)
            loss = loss + (-mlls[i](out, model.train_y[:, i]))
        loss.backward(); opt.step()
    for gp in model.gps: gp.eval()
    for lk in model.likelihoods: lk.eval()
    return model


class MyProblem(Problem):
    def __init__(self, model: MultiGaussianProcess, n_var: int, xl: np.ndarray, xu: np.ndarray):
        variables = [Real(bounds=(float(xl[i]), float(xu[i]))) for i in range(n_var)]
        super().__init__(n_var=n_var, n_obj=3, n_constr=0, vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().cpu().numpy()
        out["F"] = np.column_stack([mean[:, 0], mean[:, 1], mean[:, 2]])


def create_pf_candidates(model: MultiGaussianProcess, xl: np.ndarray, xu: np.ndarray, pop: int, ngen: int) -> np.ndarray:
    problem = MyProblem(model, n_var=TOTAL_VAR_DIM, xl=xl, xu=xu)
    algorithm = NSGA2(pop_size=pop)
    res = minimize(problem, algorithm, ("n_gen", ngen), seed=1, verbose=False)
    return np.asarray(res.X, dtype=float)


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
    def __init__(self, seed: int, cfg: TurboConfig):
        self.seed = seed
        self.cfg = cfg
        self.length = TURBO_LENGTH_INIT
        self.successcount = 0
        self.failcount = 0
        self.n_evals = 0
        self.simulation_count = 0
        self.X = np.zeros((0, TOTAL_VAR_DIM))
        self.Y = np.zeros((0, 3))
        self._X = np.zeros((0, TOTAL_VAR_DIM))
        self._Y = np.zeros((0, 3))
        self.exclusion_mask = ExclusionMask()
        np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)

    def _best_score(self) -> float:
        return float(np.max([quality_score(self._Y[i]) for i in range(self._Y.shape[0])])) if self._Y.shape[0] else float("-inf")

    def _eval(self, xvar: np.ndarray):
        x_full = build_x_full(TYPICAL_C_STR, xvar)
        y = sim_metrics(TYPICAL_C_STR, x_full)
        self.simulation_count += 1; self.n_evals += 1
        if is_failed_simulation(y):
            self.exclusion_mask.add(u_from_xvar(xvar))
        else:
            record_fom(seed=self.seed, y=y)
        return y

    def _adjust_length(self, Y_next: np.ndarray):
        cur_best = self._best_score()
        next_best = float(np.max([quality_score(Y_next[i]) for i in range(Y_next.shape[0])]))
        tol = 1e-3 * max(1.0, abs(cur_best))
        if next_best > cur_best + tol:
            self.successcount += 1; self.failcount = 0
        else:
            self.successcount = 0; self.failcount += 1
        if self.successcount == 3:
            self.length = min(2.0 * self.length, TURBO_LENGTH_MAX); self.successcount = 0
        elif self.failcount == math.ceil(max(4.0 / self.cfg.batch_size, TOTAL_VAR_DIM / self.cfg.batch_size)):
            self.length /= 2.0; self.failcount = 0

    def _create_candidates(self, sampler: LatinHypercubeSampler) -> np.ndarray:
        X_unit = sampler.to_unit_cube(deepcopy(self._X))
        Y = deepcopy(self._Y)
        Y_std = Y.copy()
        for i in range(3):
            mu, sig = float(np.mean(Y[:, i])), float(np.std(Y[:, i])); sig = max(sig, 1e-6)
            Y_std[:, i] = (Y[:, i] - mu) / sig
        with gpytorch.settings.max_cholesky_size(TURBO_MAX_CHOLESKY):
            X_t = torch.tensor(X_unit, dtype=torch.float64)
            Y_t = torch.tensor(Y_std, dtype=torch.float64)
            gp = train_gp(X_t, Y_t, use_ard=self.cfg.use_ard, steps=self.cfg.gp_steps)
        scores = np.array([quality_score(Y[i]) for i in range(Y.shape[0])], dtype=float)
        x_center = X_unit[int(np.argmax(scores)), :]
        weights = gp.gps[0].covar_module.base_kernel.lengthscale.detach().cpu().numpy().ravel()
        weights = weights / weights.mean()
        weights = weights / np.prod(np.power(weights, 1.0 / len(weights)))
        lb_tr = np.clip(x_center - weights * self.length / 2.0, 0.0, 1.0)
        ub_tr = np.clip(x_center + weights * self.length / 2.0, 0.0, 1.0)
        X_cand = create_pf_candidates(gp, lb_tr, ub_tr, pop=self.cfg.nsga_pop, ngen=self.cfg.nsga_gen)
        with torch.no_grad():
            pred = gp(torch.tensor(X_cand, dtype=torch.float64)).detach().cpu().numpy()
        cand_scores = np.array([quality_score(pred[i]) for i in range(pred.shape[0])], dtype=float)
        return X_cand[np.argsort(-cand_scores)]

    def run(self) -> Dict[str, Any]:
        sampler = LatinHypercubeSampler(LB, UB, DISCRETE_IDXS)
        X_init = self._sample_initial(sampler, self.cfg.n_init)
        Y_init = np.array([self._eval(X_init[i]) for i in range(X_init.shape[0])], dtype=float)
        keep = np.array([not is_failed_simulation(Y_init[i]) for i in range(Y_init.shape[0])], dtype=bool)
        if not np.any(keep):
            print("[WARN] init samples failed; fallback")
            X_valid, Y_valid = X_init, Y_init
        else:
            X_valid, Y_valid = X_init[keep], Y_init[keep]
        self._X = deepcopy(X_valid); self._Y = deepcopy(Y_valid)
        self.X = np.vstack([self.X, deepcopy(X_valid)]); self.Y = np.vstack([self.Y, deepcopy(Y_valid)])
        while self.n_evals < self.cfg.max_evals and self.length >= TURBO_LENGTH_MIN:
            X_cand_unit = self._create_candidates(sampler)
            X_next = clip_round_discrete(sampler.from_unit_cube(X_cand_unit[: self.cfg.batch_size]))
            Y_next = np.array([self._eval(X_next[i]) for i in range(X_next.shape[0])], dtype=float)
            self._adjust_length(Y_next)
            ok = np.array([not is_failed_simulation(Y_next[i]) for i in range(Y_next.shape[0])], dtype=bool)
            if np.any(ok):
                self._X = np.vstack([self._X, X_next[ok]]); self._Y = np.vstack([self._Y, Y_next[ok]])
            self.X = np.vstack([self.X, deepcopy(X_next)]); self.Y = np.vstack([self.Y, deepcopy(Y_next)])
        best_idx = best_quality_idx(self.Y)
        return {"X": self.X, "Y": self.Y, "best_idx": best_idx, "best_xvar": self.X[best_idx], "best_y": self.Y[best_idx], "n_evals": int(self.n_evals), "simulation_count": int(self.simulation_count)}

    def _sample_initial(self, sampler: LatinHypercubeSampler, n_init: int) -> np.ndarray:
        n_init_eff = max(n_init, 2 * self.cfg.batch_size)
        while True:
            X_unit = self.exclusion_mask.sample_valid(sampler, n_init_eff)
            X = clip_round_discrete(sampler.from_unit_cube(X_unit))
            if X.shape[0] >= n_init:
                return X[:n_init]
            n_init_eff += self.cfg.batch_size


class ExclusionMask:
    def __init__(self, radius: float = EXCLUSION_RADIUS):
        self.radius = float(radius)
        self.failed_u: List[np.ndarray] = []

    def add(self, u: np.ndarray) -> None:
        u_arr = np.asarray(u, dtype=np.float32).reshape(-1).copy()
        if not self.contains(u_arr):
            self.failed_u.append(u_arr)

    def contains(self, u: np.ndarray) -> bool:
        if not self.failed_u:
            return False
        u_arr = np.asarray(u, dtype=np.float32).reshape(-1)
        return any(float(np.linalg.norm(u_arr - bad_u)) <= self.radius for bad_u in self.failed_u)

    def filter(self, candidates: np.ndarray) -> np.ndarray:
        candidates = np.asarray(candidates, dtype=float)
        if candidates.ndim == 1:
            candidates = candidates.reshape(1, -1)
        if not self.failed_u:
            return candidates
        keep = np.array([not self.contains(candidate) for candidate in candidates], dtype=bool)
        return candidates[keep]

    def sample_valid(self, sampler: LatinHypercubeSampler, n_pts: int) -> np.ndarray:
        valid: List[np.ndarray] = []
        for _ in range(EXCLUSION_MAX_RESAMPLES):
            if len(valid) >= n_pts:
                break
            trial = sampler.sample(max(n_pts - len(valid), 1))
            trial = self.filter(trial)
            valid.extend(trial[: n_pts - len(valid)])
        if len(valid) < n_pts:
            raise RuntimeError(
                f"Unable to draw {n_pts} valid initial samples after excluding "
                f"{len(self.failed_u)} failed regions. Increase bounds or reduce EXCLUSION_RADIUS."
            )
        return np.asarray(valid[:n_pts], dtype=float)


@dataclass
class TurboState:
    center_u: np.ndarray
    length: float = TURBO_LENGTH_INIT
    success_ctr: int = 0
    failure_ctr: int = 0
    best_score: float = -1e18
    best_u: Optional[np.ndarray] = None


class PPAASAgent:
    def __init__(self):
        self.s_dim = TOTAL_VAR_DIM
        self.a_dim = TOTAL_VAR_DIM
        self.g_dim = 3

        in_pg = self.s_dim + self.g_dim
        in_q = self.s_dim + self.a_dim + self.g_dim

        self.pi = Policy(in_pg, self.a_dim).to(DEVICE)
        self.q1 = QNet(in_q).to(DEVICE)
        self.q2 = QNet(in_q).to(DEVICE)
        self.tq1 = QNet(in_q).to(DEVICE)
        self.tq2 = QNet(in_q).to(DEVICE)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())

        self.opt_pi = optim.Adam(self.pi.parameters(), lr=LR)
        self.opt_q1 = optim.Adam(self.q1.parameters(), lr=LR)
        self.opt_q2 = optim.Adam(self.q2.parameters(), lr=LR)

        self.alpha = 0.2
        self.replay = ReplayBuffer(REPLAY_CAP, self.s_dim, self.a_dim, self.g_dim)
        self.goal_pool: List[np.ndarray] = []

        self.last_corner_r = {cs: 0.2 for cs in ALL_PVT_STRINGS}
        self.turbo_state: Optional[TurboState] = None
        self.turbo_archive: List[Tuple[np.ndarray, float]] = []
        self.turbo_active = bool(ENABLE_TURBO_STAGE)
        self.skip_fail_cache: Dict[str, bool] = {}
        self.skip_fail_ttl: Dict[str, int] = {}
        self.exclusion_mask = ExclusionMask()

        self.sim_count = 0
        self.t0 = time.time()
        self.train_success_hist: List[int] = []
        self.pareto_sample_ratio = 0.6

        x0 = (LB + UB) / 2.0
        self.u = u_from_xvar(x0)

    def _current_success_rate(self, window: int = 100) -> float:
        if not self.train_success_hist:
            return 0.0
        arr = self.train_success_hist[-window:]
        return float(sum(arr) / max(1, len(arr)))

    def _update_pdgs_schedule(self):
        sr = self._current_success_rate(window=100)
        self.pareto_sample_ratio = float(np.clip(0.20 + 0.70 * sr, 0.20, 0.90))

    def _select_goal(self) -> Dict[str, Tuple[float, int]]:
        self._update_pdgs_schedule()
        if len(self.goal_pool) > 20 and np.random.rand() < self.pareto_sample_ratio:
            Y = np.array(self.goal_pool, dtype=float)
            valid = (
                np.isfinite(Y).all(axis=1)
                & (Y[:, 0] < -60.0)
                & (Y[:, 1] > 1.2)
                & (Y[:, 2] > 0.3)
            )
            Yv = Y[valid] if np.any(valid) else Y
            pf = pareto_front(Yv)
            pick = pf[np.random.randint(len(pf))]
            return goal_from_pareto(pick)
        return sample_random_goal()

    def _init_turbo(self):
        if not self.turbo_active:
            return
        center = self.u.copy()
        self.turbo_state = TurboState(center_u=center, best_u=center.copy())
        print(f"[PPAAS] TuRBO start n_init={TURBO_N_INIT} max={TURBO_MAX_EVALS}")

    def _turbo_sample_batch(self) -> List[np.ndarray]:
        assert self.turbo_state is not None
        state = self.turbo_state
        half = max(state.length / 2.0, TURBO_LENGTH_MIN)
        batch: List[np.ndarray] = []
        for _ in range(TURBO_BATCH_SIZE):
            delta = np.random.uniform(-half, half, size=self.s_dim)
            cand = np.clip(state.center_u + delta, 0.0, 1.0)
            batch.append(cand)
        return batch

    def _update_turbo_state(self, u_new: np.ndarray, score: float):
        assert self.turbo_state is not None
        state = self.turbo_state
        self.turbo_archive.append((u_new.copy(), float(score)))
        if score > state.best_score:
            state.best_score = float(score)
            state.best_u = u_new.copy()
            state.center_u = u_new.copy()
            state.success_ctr += 1
            state.failure_ctr = 0
        else:
            state.failure_ctr += 1
            state.success_ctr = 0

        if state.success_ctr >= TURBO_SUCCESS_TOL:
            state.length = min(state.length * 1.5, TURBO_LENGTH_MAX)
            state.success_ctr = 0
        elif state.failure_ctr >= TURBO_FAILURE_TOL:
            state.length = max(state.length * 0.5, TURBO_LENGTH_MIN)
            state.failure_ctr = 0

    def _maybe_run_turbo_stage(self):
        if not ENABLE_TURBO_STAGE:
            return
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
        turbo_runner = TurboRunner(seed=SEED, cfg=turbo_cfg)
        turbo_out = turbo_runner.run()
        best_xvar = np.asarray(turbo_out["best_xvar"], dtype=float)
        best_y = np.asarray(turbo_out["best_y"], dtype=float)
        self.u = u_from_xvar(best_xvar)
        self.goal_pool.append(best_y.astype(float))
        zero_action = np.zeros(self.a_dim, dtype=np.float32)
        self.replay.add(best_xvar.astype(np.float32), zero_action, np.array([quality_score(best_y)], dtype=np.float32), best_xvar.astype(np.float32), np.array([1.0], dtype=np.float32), best_y.astype(np.float32))
        print(f"[PPAAS] TuRBO done n={turbo_out['n_evals']} best={best_y.tolist()}")

    def _maybe_run_turbo_warmstart(self):
        return self._maybe_run_turbo_stage()

    def _pick_worst_corner(self) -> str:
        return min(ALL_PVT_STRINGS, key=lambda c: self.last_corner_r[c])

    def _evaluate_with_skip(self, u_new: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> StepResult:
        xvar = xvar_from_u(u_new)
        for c in list(self.skip_fail_ttl.keys()):
            self.skip_fail_ttl[c] -= 1
            if self.skip_fail_ttl[c] <= 0:
                self.skip_fail_ttl.pop(c, None)
                self.skip_fail_cache[c] = False

        corners = sorted(ALL_PVT_STRINGS, key=lambda c: self.last_corner_r[c])
        worst_r = 0.2
        worst_y = None
        worst_c = corners[0]
        sim_added = 0

        for c in corners:
            if self.skip_fail_cache.get(c, False):
                continue
            x_full = build_x_full(c, xvar)
            y = sim_metrics(c, x_full)
            sim_added += 1
            self.sim_count += 1
            if is_failed_simulation(y):
                self.skip_fail_cache[c] = True
                self.skip_fail_ttl[c] = 24
                self.exclusion_mask.add(u_new)
                continue

            r = reward_given_goal(y, goal)
            self.last_corner_r[c] = r
            update_best_fom(
                stage="train",
                corner=c,
                y=y,
                step=getattr(self, "_current_step", 0),
                sim_count=self.sim_count,
                runtime=float(time.time() - self.t0),
            )
            if r < worst_r:
                worst_r, worst_y, worst_c = r, y, c
            if r < 0.2 - 1e-12:
                if y[2] > goal["Power"][0] * SKIP_FAIL_POWER_MARGIN or y[0] > goal["Phase_Noise"][0] + 5.0 or y[1] < goal["Output_Swing"][0] * 0.95:
                    self.skip_fail_cache[c] = True
                    self.skip_fail_ttl[c] = 24
                    self.exclusion_mask.add(u_new)
                break
            else:
                self.skip_fail_cache[c] = False
                self.skip_fail_ttl.pop(c, None)

        if worst_y is None:
            c = self._pick_worst_corner()
            x_full = build_x_full(c, xvar)
            y = sim_metrics(c, x_full)
            sim_added += 1
            self.sim_count += 1
            if is_failed_simulation(y):
                self.skip_fail_cache[c] = True
                self.skip_fail_ttl[c] = 24
                self.exclusion_mask.add(u_new)
            worst_y = y
            worst_r = reward_given_goal(y, goal)
            worst_c = c
            update_best_fom(
                stage="train",
                corner=c,
                y=y,
                step=getattr(self, "_current_step", 0),
                sim_count=self.sim_count,
                runtime=float(time.time() - self.t0),
            )

        if not is_failed_simulation(worst_y):
            self.goal_pool.append(worst_y.copy())
            if len(self.goal_pool) > GOAL_POOL_MAX:
                self.goal_pool = self.goal_pool[-GOAL_POOL_MAX:]

        return StepResult(y=worst_y, r=float(worst_r), worst_corner=worst_c, sim_added=sim_added)

    def _evaluate_step_candidate(self, u_new: np.ndarray, goal: Dict[str, Tuple[float, int]], step: int) -> Dict[str, Any]:
        res = self._evaluate_with_skip(u_new, goal)
        return {
            "u_new": u_new,
            "result": res,
            "step": step,
            "goal": goal,
            "failed": bool(is_failed_simulation(res.y)),
        }

    def _log(self, step: int, stage: str, goal: Dict[str, Tuple[float, int]], corner: str, y: np.ndarray, r: float):
        _ROWS.append({
            "step": step,
            "stage": stage,
            "goal_pn": goal["Phase_Noise"][0],
            "goal_swing": goal["Output_Swing"][0],
            "goal_power": goal["Power"][0],
            "corner": corner,
            "Phase_Noise": float(y[0]),
            "Output_Swing": float(y[1]),
            "Power": float(y[2]),
            "reward": float(r),
            "feasible": int(is_feasible(y, goal)),
            "sim_count": int(self.sim_count),
            "runtime": float(time.time() - self.t0),
        })
        if len(_ROWS) >= 25:
            flush_csv()

    def _sample_nonexcluded_u(self) -> np.ndarray:
        for _ in range(EXCLUSION_MAX_RESAMPLES):
            candidate = np.random.uniform(0.0, 1.0, size=self.s_dim).astype(np.float32)
            if not self.exclusion_mask.contains(candidate):
                return candidate
        return np.clip(self.u + np.random.normal(0, 0.05, size=self.s_dim), 0.0, 1.0).astype(np.float32)

    def _update(self):
        if self.replay.size < BATCH_SIZE:
            return
        s, a, r, s2, d, g = self.replay.sample(BATCH_SIZE)
        s = torch.tensor(s, device=DEVICE)
        a = torch.tensor(a, device=DEVICE)
        r = torch.tensor(r, device=DEVICE)
        s2 = torch.tensor(s2, device=DEVICE)
        d = torch.tensor(d, device=DEVICE)
        g = torch.tensor(g, device=DEVICE)

        with torch.no_grad():
            a2, logp2 = self.pi.sample(torch.cat([s2, g], dim=-1))
            q1_t = self.tq1(torch.cat([s2, a2, g], dim=-1))
            q2_t = self.tq2(torch.cat([s2, a2, g], dim=-1))
            q_t = torch.min(q1_t, q2_t) - self.alpha * logp2
            y = r + (1 - d) * GAMMA * q_t

        q1 = self.q1(torch.cat([s, a, g], dim=-1))
        q2 = self.q2(torch.cat([s, a, g], dim=-1))
        lq1 = ((q1 - y) ** 2).mean()
        lq2 = ((q2 - y) ** 2).mean()
        self.opt_q1.zero_grad(); lq1.backward(); self.opt_q1.step()
        self.opt_q2.zero_grad(); lq2.backward(); self.opt_q2.step()

        a_pi, logp = self.pi.sample(torch.cat([s, g], dim=-1))
        q_pi = torch.min(
            self.q1(torch.cat([s, a_pi, g], dim=-1)),
            self.q2(torch.cat([s, a_pi, g], dim=-1)),
        )
        lpi = (self.alpha * logp - q_pi).mean()
        self.opt_pi.zero_grad(); lpi.backward(); self.opt_pi.step()

        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.tq1.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)
            for p, tp in zip(self.q2.parameters(), self.tq2.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)

    def verify_full_pvt(self, verify_step: int, u_design: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> bool:
        xvar = xvar_from_u(u_design)
        pass_rows: List[Dict[str, Any]] = []
        for c in ALL_PVT_STRINGS:
            try:
                x_full = build_x_full(c, xvar)
                y = sim_metrics(c, x_full)
                self.sim_count += 1
                r = reward_given_goal(y, goal)
                self.last_corner_r[c] = r
                update_best_fom(
                    stage="verify",
                    corner=c,
                    y=y,
                    step=verify_step,
                    sim_count=self.sim_count,
                    runtime=float(time.time() - self.t0),
                )
                self._log(-1, "verify", goal, c, y, r)
                pass_rows.append({
                    "verify_step": int(verify_step),
                    "goal_pn": goal["Phase_Noise"][0],
                    "goal_swing": goal["Output_Swing"][0],
                    "goal_power": goal["Power"][0],
                    "corner": c,
                    "Phase_Noise": float(y[0]),
                    "Output_Swing": float(y[1]),
                    "Power": float(y[2]),
                    "reward": float(r),
                    "feasible": int(is_feasible(y, goal)),
                    "sim_count": int(self.sim_count),
                    "runtime": float(time.time() - self.t0),
                })
                if r < 0.2 - 1e-12:
                    return False
            except Exception as e:
                print(f"[WARN] verify_full_pvt failed on corner={c}: {repr(e)}")
                y = np.array([0.0, 0.0, 1e9], dtype=float)
                r = reward_given_goal(y, goal)
                self.last_corner_r[c] = r
                self._log(-1, "verify_fail", goal, c, y, r)
                pass_rows.append({
                    "verify_step": int(verify_step),
                    "goal_pn": goal["Phase_Noise"][0],
                    "goal_swing": goal["Output_Swing"][0],
                    "goal_power": goal["Power"][0],
                    "corner": c,
                    "Phase_Noise": float(y[0]),
                    "Output_Swing": float(y[1]),
                    "Power": float(y[2]),
                    "reward": float(r),
                    "feasible": 0,
                    "sim_count": int(self.sim_count),
                    "runtime": float(time.time() - self.t0),
                })
                return False
        _FULLPVT_PASS_ROWS.extend(pass_rows)
        return True

    def run(self):
        best_r = -1e9
        best_u = self.u.copy()

        self._maybe_run_turbo_warmstart()

        for step in range(1, MAX_STEPS + 1):
            self._current_step = step
            goal = self._select_goal()
            g_vec = goal_vector(goal)

            batch_size = 10
            candidates = []
            for _ in range(batch_size):
                s = self.u.copy()
                s_t = torch.tensor(np.concatenate([s, g_vec])[None, :], device=DEVICE, dtype=torch.float32)
                with torch.no_grad():
                    action, _ = self.pi.sample(s_t)
                action = action.cpu().numpy().reshape(-1)
                action = np.clip(action + np.random.normal(0, 0.03, size=action.shape), 0.0, 1.0)
                action = action * 2.0 - 1.0
                u_new = np.clip(s + DELTA_SCALE * action, 0.0, 1.0)
                if self.exclusion_mask.contains(u_new):
                    continue
                candidates.append((s, u_new))

            if not candidates:
                candidates = [(self.u.copy(), self._sample_nonexcluded_u())]

            results = [self._evaluate_step_candidate(u_new, goal, step) for _, u_new in candidates]
            results = [item for item in results if not item["failed"]] or results

            best_idx = int(np.argmax([float(item["result"].r) for item in results]))
            chosen = results[best_idx]
            chosen_s, chosen_u = candidates[best_idx]
            res = chosen["result"]

            self._log(step, "train", goal, res.worst_corner, res.y, res.r)

            d = 1.0 if (res.r >= 0.2 - 1e-12 and not is_failed_simulation(res.y)) else 0.0
            self.train_success_hist.append(int(d > 0.5))
            if not is_failed_simulation(res.y):
                self.replay.add(chosen_s, chosen_u, np.array([res.r], dtype=np.float32), chosen_u, np.array([d], dtype=np.float32), g_vec)

            future_goal_candidates: List[np.ndarray] = []
            if len(self.goal_pool) > 0:
                recent = self.goal_pool[-min(50, len(self.goal_pool)):]
                for yy in recent:
                    if isinstance(yy, np.ndarray) and yy.shape[0] >= 3 and np.all(np.isfinite(yy[:3])):
                        if yy[0] < -60.0 and yy[1] > 1.2 and yy[2] > 0.3:
                            future_goal_candidates.append(np.asarray(yy[:3], dtype=float))

            if future_goal_candidates and not is_failed_simulation(res.y):
                for _ in range(CHER_K):
                    y_future = future_goal_candidates[np.random.randint(len(future_goal_candidates))]
                    hg = {
                        "Phase_Noise": (float(np.clip(y_future[0] * np.random.uniform(0.97, 0.995), -120.0, -75.0)), 1),
                        "Output_Swing": (float(np.clip(y_future[1] * np.random.uniform(1.005, 1.03), 1.5, 3.5)), 0),
                        "Power": (float(np.clip(y_future[2] * np.random.uniform(0.97, 0.995), 0.5, 5.0)), 1),
                    }
                    hr = reward_given_goal(res.y, hg)
                    self.replay.add(
                        chosen_s,
                        chosen_u,
                        np.array([hr], dtype=np.float32),
                        chosen_u,
                        np.array([1.0 if hr >= 0.2 - 1e-12 else 0.0], dtype=np.float32),
                        goal_vector(hg),
                    )

            if step > WARMUP_STEPS:
                self._update()

            self.u = chosen_u
            if res.r > best_r:
                best_r = res.r
                best_u = chosen_u.copy()

            if step % LOG_EVERY == 0:
                print(f"[PPAAS] step={step}/{MAX_STEPS} r={res.r:.4f} best_r={best_r:.4f} sim={self.sim_count} elapsed={time.time() - self.t0:.1f}s")
                flush_csv()

            if step % VERIFY_EVERY == 0 and best_r >= 0.2 - 1e-12:
                ok = self.verify_full_pvt(step, best_u, cons_tight)
                print(f"[PPAAS] verify step={step} ok={ok}")
                if ok:
                    print(f"[PPAAS] success all {len(ALL_PVT_STRINGS)} corners")
                    flush_csv()
                    self.save_ckpt(step, best_u, best_r, done=True)
                    return

            if step % 100 == 0:
                self.save_ckpt(step, best_u, best_r, done=False)

        flush_csv()
        self.save_ckpt(MAX_STEPS, best_u, best_r, done=False)

    def save_ckpt(self, step: int, best_u: np.ndarray, best_r: float, done: bool):
        payload = {
            "step": step,
            "best_u": best_u,
            "best_r": best_r,
            "sim_count": self.sim_count,
            "done": done,
        }
        with open(CKPT_FILE, "wb") as f:
            pickle.dump(payload, f)


# ============================================================
# 5) per-seed and main
# ============================================================
def run_one_seed(seed: int) -> Dict[str, Any]:
    global SEED
    global _ROWS, _FULLPVT_PASS_ROWS, _BEST_FOM, _BEST_POWER

    SEED = int(seed)
    _ROWS.clear()
    _FULLPVT_PASS_ROWS.clear()
    _BEST_FOM = None
    _BEST_POWER = None

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    ensure_paths()

    print(f"[PPAAS] start seed={SEED}")
    print(f"[PPAAS] save={SAVE_DIRECTORY}")
    print(f"[PPAAS] best_fom={BEST_FOM_FILE_CSV}")
    print(f"[PPAAS] device={DEVICE} corners={len(ALL_PVT_STRINGS)}")

    t0 = time.time()
    agent = PPAASAgent()
    agent._maybe_run_turbo_stage()
    agent.run()
    flush_csv()

    runtime = float(time.time() - t0)
    best_r = None
    best_train_feasible = 0
    try:
        with open(RESULT_FILE_CSV, "r", newline="") as f:
            rows = list(csv.DictReader(f))
            train_rows = [r for r in rows if r.get("stage") == "train"]
            if train_rows:
                best_r = max(float(r["reward"]) for r in train_rows)
                best_train_feasible = max(int(r["feasible"]) for r in train_rows)
    except Exception:
        pass

    fullpvt_pass = os.path.exists(RESULT_FILE_CSV_FULLPVT_PASS) and os.path.getsize(RESULT_FILE_CSV_FULLPVT_PASS) > 0

    out = {
        "seed": SEED,
        "runtime_sec": runtime,
        "sim_count": int(agent.sim_count),
        "best_train_reward": float(best_r) if best_r is not None else "",
        "best_FOM": float(_BEST_FOM) if _BEST_FOM is not None else "",
        "best_power": float(_BEST_POWER) if _BEST_POWER is not None else "",
        "has_train_feasible": int(best_train_feasible),
        "fullpvt_pass": int(fullpvt_pass),
        "train_csv": RESULT_FILE_CSV,
        "fullpvt_pass_csv": RESULT_FILE_CSV_FULLPVT_PASS,
        "best_fom_csv": BEST_FOM_FILE_CSV,
        "ckpt": CKPT_FILE,
    }
    print(f"[PPAAS] done seed={SEED} sim={out['sim_count']} best_r={out['best_train_reward']} FOM={out['best_FOM']} pass={out['fullpvt_pass']}")
    return out


def write_summary(summary_rows: List[Dict[str, Any]]):
    if not summary_rows:
        return
    ensure_paths()
    cols = [
        "seed", "runtime_sec", "sim_count", "best_train_reward",
        "best_FOM", "best_power",
        "has_train_feasible", "fullpvt_pass",
        "train_csv", "fullpvt_pass_csv", "best_fom_csv", "ckpt",
    ]
    with open(SUMMARY_FILE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)


def main():
    ensure_paths()
    print("[PPAAS] seeds:", SEED_LIST)

    summary_rows: List[Dict[str, Any]] = []
    for s in SEED_LIST:
        summary_rows.append(run_one_seed(int(s)))

    write_summary(summary_rows)

    aggregate_seed_csvs(os.path.join(SAVE_DIRECTORY, "PPAAS_vco_best_FOM_seed_*.csv"), os.path.join(SAVE_DIRECTORY, "PPAAS_vco_best_FOM_all_seeds.csv"))

    n = len(summary_rows)
    n_pass = sum(int(r["fullpvt_pass"]) for r in summary_rows)
    n_train_feas = sum(int(r["has_train_feasible"]) for r in summary_rows)
    print(f"[PPAAS] batch done {n} seeds")
    print(f"[PPAAS] train-feasible {n_train_feas}/{n}")
    print(f"[PPAAS] full-pass {n_pass}/{n}")
    print("[PPAAS] summary:", SUMMARY_FILE_CSV)


if __name__ == "__main__":
    main()
