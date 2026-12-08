from __future__ import annotations

import os
import sys
import glob
import time
import math
import json
import csv
import random
import pickle
import atexit
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 0) USER CONFIG (Bandgap)
# ============================================================
NUM_TRANSISTORS = 14
FINGER_RANGE = [1, 30]
TOTAL_VAR_DIM = 2 + 3 * NUM_TRANSISTORS  # 44: [R, K, (W,L,f)*14]
perf_names = ["TC", "PM", "PSRR", "Power"]

SAVE_DIRECTORY = "/home/wjfan/Yingbang_test/mymodel/bandgap/PPAAS_results_5.26"
RESULT_FILE_CSV = ""
RESULT_FILE_CSV_FULLPVT_PASS = ""
BEST_FOM_FILE_CSV = ""
CKPT_FILE = ""
SUMMARY_FILE_CSV = ""
_BEST_FOM: Optional[float] = None
_BEST_POWER: Optional[float] = None

cons_tight = {"TC": (40, 1), "PM": (5, 0), "PSRR": (55, 0), "Power": (1000, 1)}

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 2.8, 1: 3.0, 2: 3.2}
TEMP_MAP = {1: 27}
ALL_PVT_STRINGS = [f"{ci}{vi}{ti}" for ci in CORNER_MAP for vi in VDD_MAP for ti in TEMP_MAP]  # 15 corners
TYPICAL_C_STR = "011"

SEED = 0
SEED_LIST = list(range(10))  # 批量运行 10 个 seed: 0~9
MAX_STEPS = 4000
BATCH_SIZE = 128
REPLAY_CAP = 200000
GAMMA = 0.99
TAU = 0.005
LR = 2e-4
WARMUP_STEPS = 300
VERIFY_EVERY = 50
LOG_EVERY = 10
DELTA_SCALE = 0.08

# Pareto-goal / CHER / Skip-on-Fail
GOAL_POOL_MAX = 8000
PARETO_SAMPLE_RATIO = 0.6
CHER_K = 4
SKIP_FAIL_POWER_MARGIN = 1.25

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-12

# T65 nch_25 / pch_25：沟道宽 W = w/f；l 为网表直接沟道长度（global_wlf 中 2u/280n）
PDK_W_MIN = 5.0e-7   # 略高于 400nm，避免 bin 边界
PDK_W_MAX = 9.0e-4
PDK_L_MIN = 3.0e-7   # 略高于 280nm
PDK_L_MAX = 9.0e-4

# 参考设计 (w, l, f)，与 pvtf_bandgap_final.global_wlf 一致
_BANDGAP_REF_WLF: List[Tuple[float, float, int]] = [
    (2e-6, 2e-6, 5),
    (8e-6, 2e-6, 20),
    (1.2e-6, 2e-6, 3),
    (16e-6, 2e-6, 30),
    (32e-6, 2e-6, 32),
    (400e-9, 2e-6, 1),
    (4e-6, 2e-6, 10),
    (2.4e-6, 2e-6, 6),
    (8e-6, 2e-6, 20),
    (400e-9, 2e-6, 1),
    (400e-9, 280e-9, 1),
    (400e-9, 280e-9, 1),
    (8e-6, 2e-6, 20),
    (400e-9, 2e-6, 2),
]
_REF_WLF_SCALE = (0.75, 1.25)


def reference_xvar() -> np.ndarray:
    """global_wlf 对应的 xvar 数值向量 [R,K,(w,l,f)*14]。"""
    vals: List[float] = [1e3, 7.63]
    for w, l, f in _BANDGAP_REF_WLF:
        vals.extend([w, l, float(f)])
    return np.asarray(vals, dtype=np.float64)


def _pdk_w_param_bounds(f: float) -> Tuple[float, float]:
    f = float(f)
    return PDK_W_MIN * f, PDK_W_MAX * f


def clip_pdk_mos(xvar: np.ndarray) -> np.ndarray:
    """W=w/f 满足 PDK；短沟道管 (l<=1um) 再对 l 做 PDK 裁剪。"""
    x = np.asarray(xvar, dtype=np.float64).copy()
    was_1d = x.ndim == 1
    if was_1d:
        x = x.reshape(1, -1)
    for i in range(NUM_TRANSISTORS):
        wi, li, fi = 2 + 3 * i, 3 + 3 * i, 4 + 3 * i
        _, l_ref, _ = _BANDGAP_REF_WLF[i]
        f = float(np.clip(np.round(x[0, fi]), FINGER_RANGE[0], FINGER_RANGE[1]))
        x[0, fi] = f
        w_lo, w_hi = _pdk_w_param_bounds(f)
        x[0, wi] = np.clip(x[0, wi], w_lo, w_hi)
        if l_ref <= 1.0e-6:
            x[0, li] = np.clip(x[0, li], PDK_L_MIN, PDK_L_MAX)
    return x.squeeze(0) if was_1d else x


# ============================================================
# 1) bounds：以 global_wlf 参考设计为中心，逐管 ±25%
# xvar = [R, K, (w,l,f)*14]
# ============================================================
def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    lb: List[float] = []
    ub: List[float] = []

    lb += [1e2, 1.0]
    ub += [5e3, 20.0]

    if len(_BANDGAP_REF_WLF) != NUM_TRANSISTORS:
        raise ValueError(f"_BANDGAP_REF_WLF 长度与 NUM_TRANSISTORS 不一致")

    for w_ref, l_ref, f_ref in _BANDGAP_REF_WLF:
        w_lo = w_ref * _REF_WLF_SCALE[0]
        w_hi = w_ref * _REF_WLF_SCALE[1]
        l_lo = l_ref * _REF_WLF_SCALE[0]
        l_hi = l_ref * _REF_WLF_SCALE[1]
        f_lo = max(FINGER_RANGE[0], int(math.floor(f_ref * _REF_WLF_SCALE[0])))
        f_hi = min(FINGER_RANGE[1], int(math.ceil(f_ref * _REF_WLF_SCALE[1])))
        if f_lo > f_hi:
            f_lo = f_hi = int(f_ref)
        lb += [w_lo, l_lo, float(f_lo)]
        ub += [w_hi, l_hi, float(f_hi)]

    lb_arr = np.array(lb, dtype=float)
    ub_arr = np.array(ub, dtype=float)
    disc = [4 + 3 * i for i in range(NUM_TRANSISTORS)]
    assert lb_arr.shape[0] == ub_arr.shape[0] == TOTAL_VAR_DIM
    return lb_arr, ub_arr, disc


LB, UB, DISCRETE_IDXS = bounds_xvar()


def clip_round_discrete(xvar: np.ndarray) -> np.ndarray:
    x = np.asarray(xvar, dtype=np.float64).copy()
    was_1d = x.ndim == 1
    if was_1d:
        x = x.reshape(1, -1)
    x = np.clip(x, LB, UB)
    for idx in DISCRETE_IDXS:
        x[:, idx] = np.round(x[:, idx])
        x[:, idx] = np.clip(x[:, idx], FINGER_RANGE[0], FINGER_RANGE[1])
    x = clip_pdk_mos(x.squeeze(0) if was_1d else x)
    if was_1d and x.ndim == 1:
        return x
    if was_1d:
        return x.reshape(-1)
    return x


def u_from_xvar(xvar: np.ndarray) -> np.ndarray:
    u = (xvar - LB) / (UB - LB)
    return np.clip(u, 0.0, 1.0).astype(np.float32)


def xvar_from_u(u: np.ndarray) -> np.ndarray:
    x = np.asarray(u, dtype=np.float32) * (UB - LB) + LB
    x = clip_round_discrete(x)
    return x.astype(np.float32)


# ============================================================
# 2) PVT + simulator
# ============================================================
def decode_c_str(c_str: str) -> Dict[str, Any]:
    if len(c_str) != 3 or not c_str.isdigit():
        raise ValueError(f"c_str must be 3 digits like '011'. Got: {c_str}")
    ci, vi, ti = int(c_str[0]), int(c_str[1]), int(c_str[2])
    if ci not in CORNER_MAP or vi not in VDD_MAP or ti not in TEMP_MAP:
        raise KeyError(
            f"Invalid c_str={c_str}. Allowed ci={list(CORNER_MAP)}, vi={list(VDD_MAP)}, ti={list(TEMP_MAP)}"
        )
    return {
        "corner_lib": CORNER_MAP[ci],
        "vdd": float(VDD_MAP[vi]),
        "temp": float(TEMP_MAP[ti]),
    }


def build_x_full(c_str: str, xvar: np.ndarray) -> np.ndarray:
    """x_full[0]=VDD, x_full[1:]=xvar [R,K,(w,l,f)*14], len=45"""
    vdd = decode_c_str(c_str)["vdd"]
    x = np.asarray(xvar, dtype=np.float32).reshape(-1)
    return np.concatenate([[float(vdd)], x.astype(np.float32)], axis=0)


def _try_import_real_sim():
    try:
        module_dir = os.path.dirname(os.path.abspath(__file__))
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        import pvtf_bandgap_final as sim_mod  # type: ignore
        for fn_name in ("pvtf_bandgap_circuit", "pvtf_bandgap_final_circuit", "bandgap_circuit"):
            fn = getattr(sim_mod, fn_name, None)
            if callable(fn):
                return fn
        print("[WARN] pvtf_bandgap_final.py imported, but no supported circuit function found.")
        return None
    except Exception as e:
        print("[WARN] real sim import failed:", repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, x_full: np.ndarray) -> np.ndarray:
    """返回 [TC(ppm), PM(deg), PSRR(dB), Power(uW)]"""
    if _REAL_SIM is None:
        raise RuntimeError(
            "_REAL_SIM is None。请检查同目录下的 pvtf_bandgap_final.py 及其函数名。"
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
        raise ValueError(f"non-finite y: {y}")
    return y


# ============================================================
# 3) reward & goal utilities (PPAAS-style goal-conditioned)
# ============================================================
def _to_upper(metric_value: float, target: float, direction: int) -> Tuple[float, float]:
    if direction == 1:
        return metric_value, target
    return -metric_value, -target


def reward_given_goal(y: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> float:
    # PPAAS 风格奖励：
    # - 每个指标按约束方向转换成“统一上界形式”
    # - 计算归一化裕量 fi
    # - 仅累积负裕量（违反约束部分）
    # - 全部满足时返回 0.2（与现有工程口径保持一致）
    r_prime = 0.0
    for k, (target, direction) in goal.items():
        Fi, ci = _to_upper(float(y[perf_names.index(k)]), float(target), int(direction))
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        r_prime += min(float(fi), 0.0)
    pm = float(y[perf_names.index("PM")])
    Fi, ci = _to_upper(pm, 120.0, 1)
    r_prime += min((ci - Fi) / (abs(ci) + abs(Fi) + EPS), 0.0)
    return 0.2 if r_prime >= 0.0 else float(r_prime)


def is_feasible(y: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> bool:
    return reward_given_goal(y, goal) >= 0.2 - 1e-12


def compute_fom_from_y(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).reshape(-1)
    tc, pm, psrr, power = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    phi_tc = math.exp(-max(0.0, tc - 30.0) / 80.0)
    phi_pm = float(np.clip(pm / 55.0, 0.0, 1.0))
    phi_psrr = float(np.clip(psrr / 60.0, 0.0, 1.0))
    phi_pw = math.exp(-max(0.0, power - 1000.0) / 700.0)
    return 0.35 * phi_tc + 0.20 * phi_pm + 0.25 * phi_psrr + 0.20 * phi_pw


def goal_vector(goal: Dict[str, Tuple[float, int]]) -> np.ndarray:
    return np.array(
        [goal["TC"][0], goal["PM"][0], goal["PSRR"][0], goal["Power"][0]],
        dtype=np.float32,
    )


def sample_random_goal() -> Dict[str, Tuple[float, int]]:
    g = {
        "TC": (float(np.random.uniform(15, 40)), 1),
        "PM": (float(np.random.uniform(4.0, 8.0)), 0),
        "PSRR": (float(np.random.uniform(45, 70)), 0),
        "Power": (float(np.random.uniform(400, 900)), 1),
    }
    return g


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    # objectives: minimize TC/Power, maximize PM/PSRR
    va = np.array([-a[0], a[1], a[2], -a[3]])
    vb = np.array([-b[0], b[1], b[2], -b[3]])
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
    tc_base = max(1.0, float(y_pf[0]))
    tc = float(np.clip(tc_base * np.random.uniform(0.92, 0.99), 5.0, 80.0))
    pm_base = max(1.0, float(y_pf[1]))
    pm = float(np.clip(pm_base * np.random.uniform(1.01, 1.06), 3.0, 90.0))
    psrr_base = max(1.0, float(y_pf[2]))
    psrr = float(np.clip(psrr_base * np.random.uniform(1.01, 1.06), 20.0, 100.0))
    p_base = max(50.0, float(y_pf[3]))
    power = float(np.clip(p_base * np.random.uniform(0.92, 0.99), 200.0, 2500.0))
    return {"TC": (tc, 1), "PM": (pm, 0), "PSRR": (psrr, 0), "Power": (power, 1)}


# ============================================================
# 4) logging
# ============================================================
CSV_COLUMNS = [
    "step", "stage", "goal_tc", "goal_pm", "goal_psrr", "goal_power",
    "corner", "TC", "PM", "PSRR", "Power", "reward", "feasible", "sim_count", "runtime",
]

FULLPVT_PASS_COLUMNS = [
    "verify_step", "goal_tc", "goal_pm", "goal_psrr", "goal_power",
    "corner", "TC", "PM", "PSRR", "Power", "reward", "feasible", "sim_count", "runtime",
]

_ROWS: List[Dict[str, Any]] = []
_FULLPVT_PASS_ROWS: List[Dict[str, Any]] = []

BEST_FOM_COLUMNS = [
    "seed", "stage", "step", "corner",
    "TC", "PM", "PSRR", "Power",
    "FOM", "best_FOM", "best_power",
    "sim_count", "runtime",
]


def _jsonify(v: Any) -> Any:
    if isinstance(v, (list, dict, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def ensure_paths():
    global RESULT_FILE_CSV, RESULT_FILE_CSV_FULLPVT_PASS, BEST_FOM_FILE_CSV, CKPT_FILE, SUMMARY_FILE_CSV
    os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_bandgap_seed_{SEED}.csv")
    RESULT_FILE_CSV_FULLPVT_PASS = os.path.join(SAVE_DIRECTORY, f"PPAAS_bandgap_seed_{SEED}_fullpvt_pass.csv")
    BEST_FOM_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_bandgap_best_FOM_seed_{SEED}.csv")
    CKPT_FILE = os.path.join(SAVE_DIRECTORY, f"PPAAS_bandgap_ckpt_seed_{SEED}.pkl")
    SUMMARY_FILE_CSV = os.path.join(SAVE_DIRECTORY, "PPAAS_bandgap_summary_10seeds.csv")


def append_best_fom_to_csv(row: Dict[str, Any]):
    if not BEST_FOM_FILE_CSV:
        raise RuntimeError("BEST_FOM_FILE_CSV is not set. Call ensure_paths() before logging.")
    file_exists = os.path.exists(BEST_FOM_FILE_CSV)
    with open(BEST_FOM_FILE_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
        if not file_exists:
            writer.writeheader()
        safe = {k: _jsonify(row.get(k, "")) for k in BEST_FOM_COLUMNS}
        writer.writerow(safe)


def update_best_fom(
    stage: str,
    corner: str,
    y: np.ndarray,
    step: int,
    sim_count: int,
    runtime: float,
) -> float:
    global _BEST_FOM, _BEST_POWER
    fom = compute_fom_from_y(y)
    power = float(y[3])
    if _BEST_POWER is None or power < _BEST_POWER:
        _BEST_POWER = power
    if _BEST_FOM is None or fom > _BEST_FOM:
        _BEST_FOM = float(fom)
        row = {
            "seed": int(SEED),
            "stage": str(stage),
            "step": int(step),
            "corner": str(corner),
            "TC": float(y[0]),
            "PM": float(y[1]),
            "PSRR": float(y[2]),
            "Power": float(y[3]),
            "FOM": float(fom),
            "best_FOM": float(_BEST_FOM),
            "best_power": float(_BEST_POWER),
            "sim_count": int(sim_count),
            "runtime": float(runtime),
        }
        append_best_fom_to_csv(row)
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
        exists_pass = os.path.exists(RESULT_FILE_CSV_FULLPVT_PASS)
        with open(RESULT_FILE_CSV_FULLPVT_PASS, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FULLPVT_PASS_COLUMNS)
            if not exists_pass:
                w.writeheader()
            for r in _FULLPVT_PASS_ROWS:
                w.writerow(r)
        _FULLPVT_PASS_ROWS.clear()


atexit.register(flush_csv)


# ============================================================
# 5) SAC-like goal-conditioned RL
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
        return (self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.g[idx])


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, out_dim)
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
        a = torch.sigmoid(z)  # map to [0,1]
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


class PPAASAgent:
    def __init__(self):
        self.s_dim = TOTAL_VAR_DIM
        self.a_dim = TOTAL_VAR_DIM
        self.g_dim = 4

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
        self.skip_fail_cache: Dict[str, bool] = {}
        self.skip_fail_ttl: Dict[str, int] = {}

        self.sim_count = 0
        self.t0 = time.time()
        self.train_success_hist: List[int] = []
        self.pareto_sample_ratio = PARETO_SAMPLE_RATIO

        # init from global_wlf reference design
        x0 = clip_round_discrete(reference_xvar())
        self.u = u_from_xvar(x0)

    def _current_success_rate(self, window: int = 100) -> float:
        if not self.train_success_hist:
            return 0.0
        arr = self.train_success_hist[-window:]
        return float(sum(arr) / max(1, len(arr)))

    def _update_pdgs_schedule(self):
        # 成功率驱动：成功率低时更多随机探索，成功率高时更多Pareto课程目标
        sr = self._current_success_rate(window=100)
        # 0.0 -> 0.20, 1.0 -> 0.90
        self.pareto_sample_ratio = float(np.clip(0.20 + 0.70 * sr, 0.20, 0.90))

    def _select_goal(self) -> Dict[str, Tuple[float, int]]:
        # 成功率驱动 PDGS：动态调节 Pareto 目标采样比例
        self._update_pdgs_schedule()
        if len(self.goal_pool) > 20 and np.random.rand() < self.pareto_sample_ratio:
            Y = np.array(self.goal_pool, dtype=float)
            # 过滤明显无效点（避免 PM/PSRR≈0 把课程目标带偏）
            valid = (Y[:, 0] > 0.0) & (Y[:, 1] > 0.1) & (Y[:, 2] > 1.0) & (Y[:, 3] > 10.0)
            Yv = Y[valid] if np.any(valid) else Y
            pf = pareto_front(Yv)
            pick = pf[np.random.randint(len(pf))]
            return goal_from_pareto(pick)
        return sample_random_goal()

    def _pick_worst_corner(self) -> str:
        return min(ALL_PVT_STRINGS, key=lambda c: self.last_corner_r[c])

    def _evaluate_with_skip(self, u_new: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> StepResult:
        # Skip-on-Fail + fail-fast：
        # - 先测“近期最差角点”（按 last_corner_r 排序）
        # - 某角点一旦失败可提前停止本轮，减少无效仿真开销
        # - 对严重超功耗角点做短期 skip 标记（TTL 防止长期角点塌缩）
        xvar = xvar_from_u(u_new)

        # TTL 递减，过期后恢复该角点评估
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
            # Skip-on-Fail heuristic: 仅短期跳过，避免采样角点长期塌缩
            if self.skip_fail_cache.get(c, False):
                continue

            y = sim_metrics(c, build_x_full(c, xvar))
            sim_added += 1
            self.sim_count += 1
            update_best_fom(
                stage="train",
                corner=c,
                y=y,
                step=getattr(self, "_current_step", 0),
                sim_count=self.sim_count,
                runtime=float(time.time() - self.t0),
            )
            r = reward_given_goal(y, goal)
            self.last_corner_r[c] = r

            if r < worst_r:
                worst_r, worst_y, worst_c = r, y, c

            # fail-fast
            if r < 0.2 - 1e-12:
                # 若功耗远超目标，标记短期可跳过（例如 12 个训练 step）
                if y[3] > goal["Power"][0] * SKIP_FAIL_POWER_MARGIN:
                    self.skip_fail_cache[c] = True
                    self.skip_fail_ttl[c] = 12
                break
            else:
                self.skip_fail_cache[c] = False
                self.skip_fail_ttl.pop(c, None)

        if worst_y is None:
            c = self._pick_worst_corner()
            y = sim_metrics(c, build_x_full(c, xvar))
            sim_added += 1
            self.sim_count += 1
            update_best_fom(
                stage="train",
                corner=c,
                y=y,
                step=getattr(self, "_current_step", 0),
                sim_count=self.sim_count,
                runtime=float(time.time() - self.t0),
            )
            worst_y, worst_r, worst_c = y, reward_given_goal(y, goal), c

        self.goal_pool.append(worst_y.copy())
        if len(self.goal_pool) > GOAL_POOL_MAX:
            self.goal_pool = self.goal_pool[-GOAL_POOL_MAX:]

        return StepResult(y=worst_y, r=float(worst_r), worst_corner=worst_c, sim_added=sim_added)

    def _log(self, step: int, stage: str, goal: Dict[str, Tuple[float, int]], corner: str, y: np.ndarray, r: float):
        _ROWS.append({
            "step": step,
            "stage": stage,
            "goal_tc": goal["TC"][0],
            "goal_pm": goal["PM"][0],
            "goal_psrr": goal["PSRR"][0],
            "goal_power": goal["Power"][0],
            "corner": corner,
            "TC": float(y[0]), "PM": float(y[1]), "PSRR": float(y[2]), "Power": float(y[3]),
            "reward": float(r),
            "feasible": int(is_feasible(y, goal)),
            "sim_count": int(self.sim_count),
            "runtime": float(time.time() - self.t0),
        })
        if len(_ROWS) >= 25:
            flush_csv()

    def _update(self):
        # SAC 参数更新：
        # 1) 更新双 Q 网络（降低过估计）
        # 2) 更新策略网络（最大化 Q - alpha*entropy）
        # 3) 软更新目标网络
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
            self.q2(torch.cat([s, a_pi, g], dim=-1))
        )
        lpi = (self.alpha * logp - q_pi).mean()
        self.opt_pi.zero_grad(); lpi.backward(); self.opt_pi.step()

        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.tq1.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)
            for p, tp in zip(self.q2.parameters(), self.tq2.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)

    def verify_full_pvt(self, verify_step: int, u_design: np.ndarray, goal: Dict[str, Tuple[float, int]]) -> bool:
        # 全 PVT 验证：15 个角点逐一检查
        # 任一角点失败即返回 False，全部通过返回 True
        xvar = xvar_from_u(u_design)
        pass_rows: List[Dict[str, Any]] = []
        for c in ALL_PVT_STRINGS:
            y = sim_metrics(c, build_x_full(c, xvar))
            self.sim_count += 1
            update_best_fom(
                stage="verify",
                corner=c,
                y=y,
                step=verify_step,
                sim_count=self.sim_count,
                runtime=float(time.time() - self.t0),
            )
            r = reward_given_goal(y, goal)
            self.last_corner_r[c] = r
            self._log(-1, "verify", goal, c, y, r)

            row = {
                "verify_step": int(verify_step),
                "goal_tc": goal["TC"][0],
                "goal_pm": goal["PM"][0],
                "goal_psrr": goal["PSRR"][0],
                "goal_power": goal["Power"][0],
                "corner": c,
                "TC": float(y[0]), "PM": float(y[1]), "PSRR": float(y[2]), "Power": float(y[3]),
                "reward": float(r),
                "feasible": int(is_feasible(y, goal)),
                "sim_count": int(self.sim_count),
                "runtime": float(time.time() - self.t0),
            }
            pass_rows.append(row)

            if r < 0.2 - 1e-12:
                return False

        _FULLPVT_PASS_ROWS.extend(pass_rows)
        return True

    def run(self):
        best_r = -1e9
        best_u = self.u.copy()

        for step in range(1, MAX_STEPS + 1):
            self._current_step = step
            goal = self._select_goal()
            g_vec = goal_vector(goal)

            s = self.u.copy()
            s_t = torch.tensor(np.concatenate([s, g_vec])[None, :], device=DEVICE, dtype=torch.float32)
            with torch.no_grad():
                action, _ = self.pi.sample(s_t)
            action = action.cpu().numpy().reshape(-1)
            action = np.clip(action + np.random.normal(0, 0.08, size=action.shape), 0.0, 1.0)
            action = action * 2.0 - 1.0  # map to [-1, 1]
            u_new = np.clip(s + DELTA_SCALE * action, 0.0, 1.0)

            res = self._evaluate_with_skip(u_new, goal)
            self._log(step, "train", goal, res.worst_corner, res.y, res.r)

            d = 1.0 if res.r >= 0.2 - 1e-12 else 0.0
            self.train_success_hist.append(int(d > 0.5))
            self.replay.add(s, u_new, res.r, u_new, d, g_vec)

            # CHER: 从未来真实 achieved goals 中采样（同回合缓存），替代纯随机 easier-goal
            future_goal_candidates: List[np.ndarray] = []
            if len(self.goal_pool) > 0:
                recent = self.goal_pool[-min(50, len(self.goal_pool)):]
                for yy in recent:
                    if isinstance(yy, np.ndarray) and yy.shape[0] >= 4:
                        future_goal_candidates.append(np.asarray(yy[:4], dtype=float))

            if future_goal_candidates:
                for _ in range(CHER_K):
                    y_future = future_goal_candidates[np.random.randint(len(future_goal_candidates))]
                    # 仅用有效 achieved-goal 做 CHER，避免 PM/PSRR≈0 污染训练信号
                    if y_future[1] <= 0.1 or y_future[2] <= 1.0:
                        continue
                    hg = {
                        "TC": (float(np.clip(max(1e-9, y_future[0]), 1.0, 120.0)), 1),
                        "PM": (float(np.clip(y_future[1], 1.0, 90.0)), 0),
                        "PSRR": (float(np.clip(y_future[2], 10.0, 120.0)), 0),
                        "Power": (float(np.clip(max(1e-9, y_future[3]), 50.0, 3000.0)), 1),
                    }
                    hr = reward_given_goal(res.y, hg)
                    self.replay.add(s, u_new, hr, u_new, 1.0 if hr >= 0.2 - 1e-12 else 0.0, goal_vector(hg))

            if step > WARMUP_STEPS:
                self._update()

            self.u = u_new
            if res.r > best_r:
                best_r = res.r
                best_u = u_new.copy()

            if step % LOG_EVERY == 0:
                elapsed = time.time() - self.t0
                print(
                    f"[PPAAS] step={step}/{MAX_STEPS} "
                    f"r={res.r:.4f} best_r={best_r:.4f} sim={self.sim_count} "
                    f"elapsed={elapsed:.1f}s"
                )
                flush_csv()

            if step % VERIFY_EVERY == 0 and best_r >= 0.2 - 1e-12:
                ok = self.verify_full_pvt(step, best_u, cons_tight)
                print(f"[PPAAS] full-PVT verify @step={step}: {ok}")
                if ok:
                    print(f"[PPAAS] success: {len(ALL_PVT_STRINGS)} corners all pass.")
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

    print("=" * 80)
    print(f"[PPAAS] Start seed={SEED}")
    print("SAVE_DIRECTORY:", SAVE_DIRECTORY)
    print("BEST_FOM_FILE_CSV:", BEST_FOM_FILE_CSV)
    print("DEVICE:", DEVICE)
    print("PVT corners:", len(ALL_PVT_STRINGS))

    t0 = time.time()
    agent = PPAASAgent()
    agent.run()
    flush_csv()

    runtime = float(time.time() - t0)
    best_r = None
    best_train_feasible = 0
    try:
        with open(RESULT_FILE_CSV, "r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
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
    print(
        f"[PPAAS] Done seed={SEED} | sim={out['sim_count']} | best_r={out['best_train_reward']} "
        f"| best_FOM={out['best_FOM']} | fullpvt_pass={out['fullpvt_pass']}"
    )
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
    print("[PPAAS] Batch run seeds:", SEED_LIST)

    summary_rows: List[Dict[str, Any]] = []
    for s in SEED_LIST:
        row = run_one_seed(int(s))
        summary_rows.append(row)

    write_summary(summary_rows)

    aggregate_seed_csvs(
        os.path.join(SAVE_DIRECTORY, "PPAAS_bandgap_best_FOM_seed_*.csv"),
        os.path.join(SAVE_DIRECTORY, "PPAAS_bandgap_best_FOM_all_seeds.csv"),
    )

    n = len(summary_rows)
    n_pass = sum(int(r["fullpvt_pass"]) for r in summary_rows)
    n_train_feas = sum(int(r["has_train_feasible"]) for r in summary_rows)
    print("=" * 80)
    print(f"[PPAAS] Batch done: {n} seeds")
    print(f"[PPAAS] Train-feasible seeds: {n_train_feas}/{n}")
    print(f"[PPAAS] Full-PVT pass seeds: {n_pass}/{n}")
    print("[PPAAS] Summary CSV:", SUMMARY_FILE_CSV)


if __name__ == "__main__":
    main()
