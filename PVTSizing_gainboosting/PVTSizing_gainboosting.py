#2号
# -*- coding: utf-8 -*-
"""
GainBoosting TuRBO + RL (PCGrad) sizing script  —— 参数迁移版
关键改动：
1) 初始化采样（TuRBO阶段）: VDD 固定 3.3V（不作为TuRBO自变量）
2) RL优化阶段：action 向量 = 87 个设计参数（6电容 + 27晶体管W/L/NF），不含 VDD
   - VDD 由 corner 字符串的第二位（vdd code 0/1/2 -> 3.2/3.3/3.4）决定
   - 45 组 PVT corner = 5 工艺 × 3 电压 × 3 温度
3) 仿真返回顺序（你确认）：[gain_db, gbw_mhz, pm_deg, power_uw] = [Gain, GBW, PM, Power]
"""

import os
import sys
import math
import time
import pickle
import random
import numpy as np
import pandas as pd
from copy import deepcopy
from pathlib import Path
from itertools import accumulate
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import atexit

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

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


# =========================
#  Path & Simulator import
# =========================
sys.path.append("/home/wjtemp/PVT_demo/simulator")
# 你的 gainboosting 仿真接口：返回顺序必须是 [Gain(dB), GBW(MHz), PM(deg), Power(uW)]
from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit


# =========================
#  Global Config
# =========================
NUM_TRANSISTORS = 27

# 6 个电容 (C_load + C_comp_OP2 + C_comp_OP1)
CONT_EXTRA = 6

# TuRBO阶段的“设计变量”不包含VDD（VDD固定3.3注入仿真）
TURBO_VAR_DIM = CONT_EXTRA + NUM_TRANSISTORS * 3  # 6 + 27*3 = 87

# RL阶段 action 向量：与TuRBO相同的 87 个设计参数（不含VDD，VDD由corner决定）
RL_VAR_DIM = TURBO_VAR_DIM  # 87

SAVE_DIRECTORY = "/home/wjtemp/PVT_demo/Baseline/initial_sampling/save_data"
Path(SAVE_DIRECTORY).mkdir(parents=True, exist_ok=True)

# ============================================================
# FOM CSV recording infrastructure (每次仿真记录FoM)
# 输出: SAVE_DIRECTORY_FOM/seed_X_fom.csv
# 列: simulation_count, fom, best_fom
# ============================================================
SAVE_DIRECTORY_FOM = "/home/wjtemp/PVT_demo/Baseline/PVTSizing_Fom_gainboosting"

FOM_CSV_COLUMNS = ["simulation_count", "fom", "best_fom"]
FOM_FLUSH_EVERY = 10

_BEST_FOM_PER_SEED = {}
_FOM_CSV_PATH = {}
_FOM_CSV_BUFFER = {}
_SEED_SIM_COUNT = {}


def ensure_fom_dir():
    global SAVE_DIRECTORY_FOM
    try:
        os.makedirs(SAVE_DIRECTORY_FOM, exist_ok=True)
    except PermissionError:
        fallback = os.path.join(os.getcwd(), os.path.basename(SAVE_DIRECTORY_FOM))
        os.makedirs(fallback, exist_ok=True)
        SAVE_DIRECTORY_FOM = fallback


def init_seed_csvs(seed):
    """为某个 seed 初始化 FOM CSV"""
    ensure_fom_dir()
    fom_path = os.path.join(SAVE_DIRECTORY_FOM, f"seed_{seed}_fom.csv")
    _FOM_CSV_PATH[seed] = fom_path
    _FOM_CSV_BUFFER[seed] = []
    _BEST_FOM_PER_SEED[seed] = float("-inf")
    _SEED_SIM_COUNT[seed] = 0
    with open(fom_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FOM_CSV_COLUMNS).writeheader()
    print(f"[FOM CSV] seed {seed} -> {fom_path}")


def compute_fom(perf):
    """计算单次仿真的FoM（tight约束）"""
    return float(calc_FoM([perf], tight=True)[0])


def record_fom(seed, perf):
    """每发生一次仿真就调用：写入 FOM CSV 一行"""
    if seed not in _FOM_CSV_PATH:
        init_seed_csvs(seed)

    _SEED_SIM_COUNT[seed] += 1
    sim_count = _SEED_SIM_COUNT[seed]

    fom = compute_fom(perf)

    current_best = _BEST_FOM_PER_SEED[seed]
    if fom > current_best:
        _BEST_FOM_PER_SEED[seed] = fom

    row = {
        "simulation_count": sim_count,
        "fom": round(fom, 6),
        "best_fom": round(_BEST_FOM_PER_SEED[seed], 6),
    }
    _FOM_CSV_BUFFER[seed].append(row)

    if len(_FOM_CSV_BUFFER[seed]) >= FOM_FLUSH_EVERY:
        _flush_fom_csv(seed)


def _flush_fom_csv(seed):
    if seed not in _FOM_CSV_BUFFER or not _FOM_CSV_BUFFER[seed]:
        return
    with open(_FOM_CSV_PATH[seed], "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FOM_CSV_COLUMNS)
        for row in _FOM_CSV_BUFFER[seed]:
            w.writerow(row)
    _FOM_CSV_BUFFER[seed] = []


def get_best_fom_for_seed(seed):
    return _BEST_FOM_PER_SEED.get(seed, float("-inf"))


def flush_all_fom():
    for seed in list(_FOM_CSV_BUFFER.keys()):
        _flush_fom_csv(seed)


atexit.register(flush_all_fom)

# 指标顺序： [Gain, GBW, PM, Power]
perf_names = ["Gain", "GBW", "PM", "Power"]
PM_MAX = 120.0

# 初始化采样固定 VDD
FIXED_VDD_INIT = 3.3

# corner 第二位(vdd code) -> 真实VDD（你可按实际字典改这里）
VDD_CODE_TO_REAL = {
    0: 3.2,
    1: 3.3,
    2: 3.4,
}

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# =========================
#  Bounds
# =========================
# 27 组晶体管的 (W_lo, W_hi, L_lo, L_hi, NF_lo, NF_hi)，与 generate_gainboosting.py / 最新网表一致
TRANSISTOR_GROUP_BOUNDS = [
    (5.0e-6, 14.0e-6, 1.6e-6, 2.6e-6, 4, 18),    # Grp 1  w1  主amp PMOS输入对
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 3, 16),    # Grp 2  w2  主amp输入尾共栅
    (16.0e-6, 38.0e-6, 1.6e-6, 2.6e-6, 1, 10),   # Grp 3  w3  A2尾电流叠管
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 4  w4  偏置 Vb1
    (2.5e-6, 9.0e-6, 1.6e-6, 2.6e-6, 4, 16),     # Grp 5  w5  A1输入+Vcm1参考
    (6.0e-6, 20.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 6  w6  CMFB感知
    (4.0e-6, 14.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 7  w7  CMFB参考
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 8  w8  CMFB NMOS叠管
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 9  w9  偏置 NMOS
    (2.5e-6, 10.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 10 w10 主amp上支路(CMFB控)
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 11 w11 A1尾电流叠管
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 8),     # Grp 12 w12 主amp折叠电流源
    (18.0e-6, 42.0e-6, 1.6e-6, 2.6e-6, 1, 6),    # Grp 13 w13 CMFB二极管负载
    (5.0e-6, 18.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 14 w14 A2输出共栅
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 3, 16),    # Grp 15 w15 主amp输入尾电流源
    (2.5e-6, 10.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 16 w16 主amp PMOS共栅
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 17 w17 偏置 Vb4
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 18 w18 偏置 PMOS共栅
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 19 w19 A2 PMOS共栅负载
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 20 w20 A1 PMOS共栅负载
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 21 w21 A1底部电流源
    (5.0e-6, 18.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 22 w22 主amp NMOS共栅
    (5.0e-6, 14.0e-6, 1.6e-6, 2.6e-6, 4, 18),    # Grp 23 w23 A2输入+Vcm2参考
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 3, 16),    # Grp 24 w24 A1 PMOS电流源
    (3.5e-6, 12.0e-6, 1.6e-6, 2.6e-6, 1, 10),    # Grp 25 w25 A2 Vb1电流源
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 26 w26 A2底部电流源
    (6.0e-6, 16.0e-6, 1.6e-6, 2.6e-6, 1, 6),     # Grp 27 w27 A1输出NMOS共栅
]

CAP_BOUNDS = [15e-6, 180e-6]   # 6 个电容统一的 W/L 范围

# 已知能工作的默认设计（网表 parameters 块里那套值），去掉 VDD 后的 87 维，
# 顺序与 TuRBO/RL 变量一致：6 电容 + 27×(W, L, NF)。
# 用于给优化器“播种”：随机 LHS 在 87 维里几乎全是 -107dB 的坏电路，
# 把这个好点塞进去，TuRBO 会把信任域中心落在它附近，从能工作的点开始优化。
DEFAULT_DESIGN_87 = np.array([
    # 6 电容 wc1, lc1, wc2, lc2, wc3, lc3
    40e-6, 100e-6, 40e-6, 45e-6, 40e-6, 45e-6,
    # 27 组晶体管，每组 (W, L, NF)
    8.095e-6, 2.2e-6, 10,    # 1
    6.6e-6,   2.2e-6, 8,     # 2
    26.4e-6,  2.2e-6, 4,     # 3
    6.6e-6,   2.2e-6, 4,     # 4
    5e-6,     2.2e-6, 10,    # 5
    12.5e-6,  2.2e-6, 4,     # 6
    7.5e-6,   2.2e-6, 4,     # 7
    10.15e-6, 2.2e-6, 2,     # 8
    10.15e-6, 2.2e-6, 1,     # 9
    5.1e-6,   2.2e-6, 4,     # 10
    10.15e-6, 2.2e-6, 4,     # 11
    10.15e-6, 2.2e-6, 3,     # 12
    30.4e-6,  2.2e-6, 1,     # 13
    10.92e-6, 2.2e-6, 1,     # 14
    6.6e-6,   2.2e-6, 8,     # 15
    5.1e-6,   2.2e-6, 4,     # 16
    10.15e-6, 2.2e-6, 1,     # 17
    6.6e-6,   2.2e-6, 4,     # 18
    6.6e-6,   2.2e-6, 4,     # 19
    6.6e-6,   2.2e-6, 4,     # 20
    10.15e-6, 2.2e-6, 1,     # 21
    10.15e-6, 2.2e-6, 1,     # 22
    8.095e-6, 2.2e-6, 10,    # 23
    6.6e-6,   2.2e-6, 8,     # 24
    6.6e-6,   2.2e-6, 4,     # 25
    10.15e-6, 2.2e-6, 2,     # 26
    10.15e-6, 2.2e-6, 1,     # 27
], dtype=np.float64)
assert DEFAULT_DESIGN_87.shape[0] == TURBO_VAR_DIM, \
    f"默认设计维度错误: {DEFAULT_DESIGN_87.shape[0]} != {TURBO_VAR_DIM}"

assert len(TRANSISTOR_GROUP_BOUNDS) == NUM_TRANSISTORS


def _nf_bounds_for_offset(offset):
    """返回 {NF索引: (lo, hi)}，offset 是第一个晶体管组的起始索引。"""
    return {
        offset + 3 * i + 2: (nf_lo, nf_hi)
        for i, (_, _, _, _, nf_lo, nf_hi) in enumerate(TRANSISTOR_GROUP_BOUNDS)
    }


_NF_BOUNDS_TURBO = _nf_bounds_for_offset(CONT_EXTRA)
_NF_BOUNDS_RL = _nf_bounds_for_offset(CONT_EXTRA)


def generate_initial_bounds_gainboosting():
    """
    初始化采样用（TuRBO阶段）：
    第一个bound是固定3.3V（占位），后面是 6个连续参数 + 27*(w,l,f)
    [0]: VDD(固定3.3)
    [1-6]: 6 电容 (C_load, C_comp_OP2, C_comp_OP1)
    [7:]: 27组晶体管 (W,L,NF)
    """
    bounds = []
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])
    for _ in range(CONT_EXTRA):
        bounds.append(CAP_BOUNDS[:])
    for (w_lo, w_hi, l_lo, l_hi, nf_lo, nf_hi) in TRANSISTOR_GROUP_BOUNDS:
        bounds.append([w_lo, w_hi])
        bounds.append([l_lo, l_hi])
        bounds.append([nf_lo, nf_hi])
    return bounds


def generate_rl_bounds_gainboosting():
    """
    RL优化用：
    6个连续参数 + 27*(w,l,f)，共 87 维（不含 VDD，VDD 由 corner 决定）
    """
    bounds = []
    for _ in range(CONT_EXTRA):
        bounds.append(CAP_BOUNDS[:])
    for (w_lo, w_hi, l_lo, l_hi, nf_lo, nf_hi) in TRANSISTOR_GROUP_BOUNDS:
        bounds.append([w_lo, w_hi])
        bounds.append([l_lo, l_hi])
        bounds.append([nf_lo, nf_hi])
    return bounds


# =========================
#  Constraints for FoM
# =========================
# cons[name] = (C, dir_)
# dir_==0 -> >= C (min constraint)
# dir_==1 -> <= C (max constraint)

cons_loose = {
    "Gain": (60.0, 0),      # Gain >= 60 dB
    "GBW": (5.0, 0),        # GBW >= 5 MHz
    "PM": (55.0, 0),        # PM >= 55 deg
    "Power": (2500.0, 1),   # Power <= 2500 uW
}

cons_tight = {
    "Gain": (70.0, 0),
    "GBW": (10.0, 0),
    "PM": (55.0, 0),
    "Power": (1000.0, 1),
}


# =========================
#  Discrete indices
# =========================
def get_discrete_indices_turbo():
    """
    TuRBO的变量排列（长度87）：
    [extra0, extra1, w0,l0,f0, w1,l1,f1, ...]
    finger idx = CONT_EXTRA + 3*i + 2
    """
    return [CONT_EXTRA + 3 * i + 2 for i in range(NUM_TRANSISTORS)]


def get_discrete_indices_rl():
    """
    RL的变量排列（长度87）：
    [extra0, extra1, w0,l0,f0, w1,l1,f1, ...]
    离散：fingers
    finger idx = CONT_EXTRA + 3*i + 2
    """
    base = CONT_EXTRA
    fingers = [base + 3 * i + 2 for i in range(NUM_TRANSISTORS)]
    return fingers


# =========================
#  FoM
# =========================
def calc_FoM(perf_list, tight=False):
    """
    perf: [Gain, GBW, PM, Power]
    r >= 0 -> FoM = 0.2 (satisfied)
    r < 0  -> FoM = r   (negative penalty)
    """
    cons = cons_tight if tight else cons_loose
    foms = []
    for perf in perf_list:
        r = 0.0
        for idx, name in enumerate(perf_names):
            Fv = float(perf[idx])
            C, dir_ = cons[name]
            denom = max(Fv + C, C, 1e-6)
            if dir_ == 0:  # >= min
                r += min((Fv - C) / denom, 0.0)
            else:          # <= max
                r += min((C - Fv) / denom, 0.0)

        # PM upper bound constraint: PM <= PM_MAX
        pm = float(perf[2])  # PM index = 2
        if pm > PM_MAX:
            C = PM_MAX
            denom = max(pm + C, C, 1e-6)
            r += min((C - pm) / denom, 0.0)

        foms.append(0.2 if r >= 0 else r)
    return foms


# =========================
#  Simulator wrappers
# =========================
def simulate_function_turbo(corner_str, full_x):
    """
    TuRBO阶段仿真：full_x = [vdd_real, ...87个参数...]
    pvtf_gainboosting_circuit 必须返回:
    [gain_db, gbw_mhz, pm_deg, power_uw]
    """
    # if perf is None or len(perf) != 4:
    #     return [100, 0.0, 0.0, 5000]
    try:
        perf = pvtf_gainboosting_circuit(corner_str, full_x)
    except Exception as e:
        perf =  [0.0, 0.0, 0.0, 5000.0]
        # 把真实异常打出来，别再吞掉——这样才知道到底为什么失败
        print(f"[simulate_function_turbo] 仿真抛异常 corner={corner_str} "
              f"{type(e).__name__}: {e}")

    return [float(perf[0]), float(perf[1]), float(perf[2]), float(perf[3])]


def simulate_function_rl(base_corner_str, action_rl):
    """
    RL阶段仿真：
    action_rl 是长度87向量（6电容 + 27晶体管W/L/NF），不含 VDD。
    VDD 由 base_corner_str 的第二位（vdd code 0/1/2）决定，corner 全量使用
    （process/vdd/temp 都来自 base_corner_str，不再被 action 覆盖）。
    """
    action_rl = np.array(action_rl, dtype=np.float64).flatten()
    assert action_rl.shape[0] == RL_VAR_DIM, f"RL action dim mismatch: {action_rl.shape[0]} vs {RL_VAR_DIM}"

    vdd_code = int(base_corner_str[1])
    vdd_real = float(VDD_CODE_TO_REAL.get(vdd_code, 3.3))

    # full_x = [真实VDD] + 87个设计参数，corner_str 三位完整传入
    sim_x = np.hstack([vdd_real, action_rl])
    return simulate_function_turbo(base_corner_str, sim_x)


def simulate_corner_task_rl(args):
    """
    并行仿真子进程任务（RL）
    """
    corner_id, base_corner_str, action_rl = args
    perf = simulate_function_rl(base_corner_str, action_rl)
    fom_tight = calc_FoM([perf], tight=True)[0]
    return corner_id, perf, fom_tight


# =========================
#  GP model
# =========================
class Gaussian_Process(ExactGP):
    def __init__(self, train_x, train_y, likelihood, lengthscale_constraint,
                 outputscale_constraint, ard_dims):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        base_kernel = MaternKernel(lengthscale_constraint=lengthscale_constraint,
                                   ard_num_dims=ard_dims, nu=2.5)
        self.covar_module = ScaleKernel(base_kernel,
                                        outputscale_constraint=outputscale_constraint)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class MultiGaussianProcess(nn.Module):
    """
    4 个独立 GP（输出：Gain, GBW, PM, Power）
    """
    def __init__(self, train_x, train_y, use_ard, lengthscale_constraint, outputscale_constraint):
        super().__init__()
        self.train_x = train_x
        self.train_y = train_y
        self.n_outputs = train_y.shape[1]
        self.gps = nn.ModuleList()
        self.likelihoods = nn.ModuleList()

        ard_dims = train_x.shape[1] if use_ard else None
        for i in range(self.n_outputs):
            train_y_i = train_y[:, i]
            likelihood = GaussianLikelihood(noise_constraint=Interval(5e-4, 0.2)).to(
                device=train_x.device, dtype=train_y.dtype
            )
            self.likelihoods.append(likelihood)
            gp = Gaussian_Process(
                train_x=train_x,
                train_y=train_y_i,
                likelihood=likelihood,
                lengthscale_constraint=lengthscale_constraint,
                outputscale_constraint=Interval(0.05, 20.0),
                ard_dims=ard_dims,
            ).to(device=train_x.device, dtype=train_y.dtype)
            self.gps.append(gp)

    def forward(self, x):
        means = torch.stack(
            [self.likelihoods[i](self.gps[i](x)).mean for i in range(self.n_outputs)],
            dim=-1
        )
        return means


def train_gp(train_x, train_y, use_ard, num_steps, hypers=None):
    assert train_x.ndim == 2 and train_y.ndim == 2 and train_x.shape[0] == train_y.shape[0]
    hypers = hypers or {}

    lengthscale_constraint = Interval(0.005, 2.0) if use_ard else Interval(0.005, math.sqrt(train_x.shape[1]))

    model = MultiGaussianProcess(
        train_x=train_x,
        train_y=train_y,
        use_ard=use_ard,
        lengthscale_constraint=lengthscale_constraint,
        outputscale_constraint=Interval(0.05, 20.0),
    )

    if not hypers:
        with torch.no_grad():
            for gp in model.gps:
                gp.likelihood.noise_covar.raw_noise.fill_(0.005)
                gp.covar_module.raw_outputscale.fill_(1.0)
                gp.covar_module.base_kernel.raw_lengthscale.fill_(0.5)

    mll_list = [ExactMarginalLogLikelihood(model.likelihoods[i], model.gps[i])
                for i in range(model.n_outputs)]

    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    for gp in model.gps:
        gp.train()
    for lk in model.likelihoods:
        lk.train()

    for _ in range(num_steps):
        optimizer.zero_grad()
        total_loss = 0.0
        for i in range(model.n_outputs):
            output = model.gps[i](train_x)
            loss_i = -mll_list[i](output, model.train_y[:, i])
            total_loss += loss_i
        total_loss.backward()
        optimizer.step()

    for gp in model.gps:
        gp.eval()
    for lk in model.likelihoods:
        lk.eval()

    return model


# =========================
#  LHS Sampler (mixed)
# =========================
class LatinHypercubeSampler:
    def __init__(self, lb, ub, discrete_indices=None):
        lb = np.array(lb, dtype=np.float64).flatten()
        ub = np.array(ub, dtype=np.float64).flatten()
        assert lb.ndim == 1 and ub.ndim == 1 and len(lb) == len(ub)
        assert np.all(ub > lb), "All ub must be > lb (no fixed vars allowed here)."

        self.lb = lb
        self.ub = ub
        self.dim = len(lb)

        self.discrete_indices = discrete_indices or []
        for idx in self.discrete_indices:
            assert 0 <= idx < self.dim

    def to_unit_cube(self, x):
        x = np.array(x, dtype=np.float64)
        return (x - self.lb) / (self.ub - self.lb)

    def from_unit_cube(self, x):
        x = np.array(x, dtype=np.float64)
        return x * (self.ub - self.lb) + self.lb

    @staticmethod
    def latin_hypercube(n_pts, dim):
        X = np.zeros((n_pts, dim))
        centers = (1.0 + 2.0 * np.arange(0.0, n_pts)) / float(2 * n_pts)
        for i in range(dim):
            X[:, i] = centers[np.random.permutation(n_pts)]
        pert = np.random.uniform(-1.0, 1.0, (n_pts, dim)) / float(2 * n_pts)
        return X + pert

    def sample(self, n_pts):
        unit_samples = self.latin_hypercube(n_pts, self.dim)
        samples = self.from_unit_cube(unit_samples)
        for idx in self.discrete_indices:
            samples[:, idx] = np.round(samples[:, idx])
        print(f"sample:{samples}")
        return samples


# =========================
#  Pymoo Problem (PF search)
# =========================
class MyProblem(Problem):
    """
    Objectives:
      f1 = -Gain   (maximize Gain)
      f2 = -GBW    (maximize GBW)
      f3 = -PM     (maximize PM)
      f4 = Power   (minimize)
    Constraint:
      g1 = PM - PM_MAX <= 0
    """
    def __init__(self, model, n_var, xl, xu, n_obj=4, n_constr=1):
        variables = [Real(bounds=(xl[i], xu[i])) for i in range(n_var)]
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr, vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().numpy()

        gain_mean  = mean[:, 0]
        gbw_mean   = mean[:, 1]
        pm_mean    = mean[:, 2]
        power_mean = mean[:, 3]

        out["F"] = np.column_stack([-gain_mean, -gbw_mean, -pm_mean, power_mean])
        out["G"] = (pm_mean - PM_MAX).reshape(-1, 1)


def CreatePF(model, n_var, xl, xu):
    problem = MyProblem(model, n_var, xl, xu, n_obj=4, n_constr=1)
    algorithm = NSGA2(pop_size=n_var)
    res = minimize(problem, algorithm, ("n_gen", 300), seed=1, verbose=False)
    return res.X


# =========================
#  TuRBO (仅优化87维：不含VDD)
# =========================
class Turbo1_new:
    def __init__(
        self,
        f,
        lb,
        ub,
        n_init,
        max_evals,
        batch_size=1,
        verbose=True,
        use_ard=True,
        max_cholesky_size=2000,
        n_training_steps=50,
        device="cpu",
        dtype="float64",
        discrete_indices=None,
    ):
        lb = np.array(lb, dtype=np.float64).flatten()
        ub = np.array(ub, dtype=np.float64).flatten()
        assert len(lb) == len(ub) == TURBO_VAR_DIM
        assert np.all(ub > lb)

        self.f = f
        self.dim = TURBO_VAR_DIM
        self.lb = lb
        self.ub = ub
        self.discrete_indices = discrete_indices if discrete_indices is not None else get_discrete_indices_turbo()

        self.n_init = n_init
        self.max_evals = max_evals
        self.n_evals = 0
        self.batch_size = batch_size
        self.verbose = verbose
        self.use_ard = use_ard
        self.max_cholesky_size = max_cholesky_size
        self.n_training_steps = n_training_steps
        self.global_region = 0

        self.X = np.zeros((0, self.dim))
        self.fX = np.zeros((0, 4))  # [Gain, GBW, PM, Power]

        self.dtype = torch.float32 if dtype == "float32" else torch.float64
        self.device = torch.device("cuda" if device == "cuda" else "cpu")
        if verbose:
            print(f"Using dtype = {self.dtype} \nUsing device = {self.device}")

        self._restart()

    def _restart(self):
        self._X = []
        self._fX = []
        self.failcount = 0
        self.successcount = 0
        self.length = 0.8

    def _adjust_length(self, fX_next):
        current_best_power = np.min(self._fX[:, 3] if len(self._fX) > 0 else np.inf)
        next_best_power = np.min(fX_next[:, 3])
        if next_best_power < current_best_power - 1e-3 * abs(current_best_power):
            self.successcount += 1
            self.failcount = 0
        else:
            self.successcount = 0
            self.failcount += 1

        if self.successcount == 3:
            self.length = min(2.0 * self.length, 1.6)
            self.successcount = 0
        elif self.failcount == np.ceil(max(4.0 / self.batch_size, self.dim / self.batch_size)):
            self.length /= 2.0
            self.failcount = 0

    def _create_candidates(self, X, fX, length, n_training_steps, hypers, global_region=0):
        assert X.min() >= 0.0 and X.max() <= 1.0

        fX_std = np.copy(fX)
        for i in range(4):
            mu, sigma = np.mean(fX[:, i]), np.std(fX[:, i])
            sigma = max(sigma, 1e-6)
            fX_std[:, i] = (fX[:, i] - mu) / sigma

        device_t, dtype_t = (torch.device("cpu"), torch.float64) if len(X) < 1024 else (self.device, self.dtype)

        with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
            X_torch = torch.tensor(X, dtype=dtype_t, device=device_t)
            y_torch = torch.tensor(fX_std, dtype=dtype_t, device=device_t)
            gp = train_gp(
                train_x=X_torch,
                train_y=y_torch,
                use_ard=self.use_ard,
                num_steps=n_training_steps,
                hypers=hypers,
            )

        x_center = X[np.argmin(fX[:, 3]), :]  # center at best Power

        weights = gp.gps[0].covar_module.base_kernel.lengthscale.cpu().detach().numpy().ravel()
        weights = weights / weights.mean()
        weights = weights / np.prod(np.power(weights, 1.0 / len(weights)))

        if global_region == 0:
            lb_tr = np.clip(x_center - weights * length / 2.0, 0.0, 1.0)
            ub_tr = np.clip(x_center + weights * length / 2.0, 0.0, 1.0)
        else:
            lb_tr = np.zeros(self.dim)
            ub_tr = np.ones(self.dim)

        X_cand = CreatePF(gp, self.dim, lb_tr, ub_tr)
        return X_cand, {}

    def optimize(self):
        sampler = LatinHypercubeSampler(self.lb, self.ub, self.discrete_indices)

        while self.n_evals < self.max_evals:
            if len(self._fX) > 0 and self.verbose:
                print(f"{self.n_evals}) Restarting with best Power = {np.min(self._fX[:, 3]):.4f}")

            self._restart()

            X_init = sampler.sample(self.n_init)  # 87维
            # 用已知能工作的默认设计替换第一个随机点，保证初始数据里至少有一个好电路
            X_init[0] = DEFAULT_DESIGN_87
            fX_init = np.array([self.f("011", np.hstack([FIXED_VDD_INIT, x])) for x in X_init])

            self.n_evals += self.n_init
            self._X = deepcopy(X_init)
            self._fX = deepcopy(fX_init)
            self.X = np.vstack((self.X, deepcopy(X_init)))
            self.fX = np.vstack((self.fX, deepcopy(fX_init)))

            if self.verbose:
                print(f"Starting from best Power = {np.min(self._fX[:, 3]):.4f}")

            while self.n_evals < self.max_evals and self.length >= 0.5 ** 7:
                X_unit = sampler.to_unit_cube(deepcopy(self._X))
                fX_current = deepcopy(self._fX)

                X_cand, _ = self._create_candidates(
                    X_unit, fX_current, self.length, self.n_training_steps, {}, self.global_region
                )

                np.random.shuffle(X_cand)
                X_next = X_cand[: self.batch_size]

                X_next = sampler.from_unit_cube(X_next)
                for x in X_next:
                    for idx in self.discrete_indices:
                        lo, hi = _NF_BOUNDS_TURBO[idx]
                        x[idx] = np.clip(np.round(x[idx]), lo, hi)

                fX_next = np.array([self.f("011", np.hstack([FIXED_VDD_INIT, x])) for x in X_next])

                self._adjust_length(fX_next)

                self.n_evals += self.batch_size
                self._X = np.vstack((self._X, X_next))
                self._fX = np.vstack((self._fX, fX_next))
                self.X = np.vstack((self.X, deepcopy(X_next)))
                self.fX = np.vstack((self.fX, deepcopy(fX_next)))

            best_idx = np.argmin(self.fX[:, 3])
            print(f"TuRBO done. Best idx={best_idx}, Power={self.fX[best_idx, 3]:.4f}")
            return self.X, self.fX


# =========================
#  Actor / Critic
# =========================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, action_ub, action_lb, typical_state,
                 hidden_layer1=500, hidden_layer2=600, hidden_layer3=600, hidden_layer5=200):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_layer1)
        self.fc2 = nn.Linear(hidden_layer1, hidden_layer2)
        self.fc3 = nn.Linear(hidden_layer2, hidden_layer3)
        self.fc5 = nn.Linear(hidden_layer3, hidden_layer5)
        self.fc6 = nn.Linear(hidden_layer5, action_dim)

        self.action_lb = torch.tensor(action_lb, dtype=torch.float32, device=device)
        self.action_ub = torch.tensor(action_ub, dtype=torch.float32, device=device)
        self.typical_state = torch.tensor(typical_state, dtype=torch.float32, device=device)

    def forward(self, state):
        a = F.relu(self.fc1(state))
        a = F.relu(self.fc2(a))
        a = F.relu(self.fc3(a))
        a = F.relu(self.fc5(a))
        a = self.fc6(a)
        a = torch.sigmoid(a) - 0.5
        a = torch.clamp(a, -0.5, 0.5)
        return a


class Critic(nn.Module):
    def __init__(self, state_num, action_dim,
                 hidden_layer1=500, hidden_layer2=600, hidden_layer3=600, hidden_layer5=200):
        super().__init__()
        self.fc1 = nn.Linear(action_dim, hidden_layer1)
        self.fc2 = nn.Linear(hidden_layer1, hidden_layer2)
        self.fc3 = nn.Linear(hidden_layer2, hidden_layer3)
        self.fc5 = nn.Linear(hidden_layer3, hidden_layer5)
        self.fc6 = nn.Linear(hidden_layer5, state_num)

    def forward(self, action):
        q = F.relu(self.fc1(action))
        q = F.relu(self.fc2(q))
        q = F.relu(self.fc3(q))
        q = F.relu(self.fc5(q))
        q = self.fc6(q)
        return q


# =========================
#  Buffers
# =========================
class Opt_Buffer:
    def __init__(self):
        self.sizings = []
        self.FoM_rms = []
        self.count = 0

    def push(self, sizing, FoM):
        self.sizings.append(sizing)
        self.FoM_rms.append([FoM])
        self.count += 1


class Replay_Buffer:
    def __init__(self, max_size):
        self.storage = []
        self.max_size = max_size
        self.ptr = 0

    def push(self, data):
        if len(self.storage) == self.max_size:
            self.storage[int(self.ptr)] = data
            self.ptr = (self.ptr + 1) % self.max_size
        else:
            self.storage.append(data)

    def sample(self, batch_size):
        ind = np.random.randint(0, len(self.storage), size=batch_size)
        s, a, r, p, i = [], [], [], [], []
        for j in ind:
            S, A, R, P, I = self.storage[j]
            s.append(S)
            a.append(A)
            r.append(R)
            p.append(P)
            i.append(I)
        return np.array(s), np.array(a), np.array(r), np.array(p), np.array(i)


class Plot_Buffer:
    def __init__(self, task_ID):
        self.action = []
        self.perf = []
        self.reward = []
        self.count = 0
        self.task_ID = task_ID
        self.last_sample = None  # (action_raw, reward, perf)

    def push(self, actions, rewards, perfs):
        num = len(actions)
        for i in range(num):
            self.action.append(actions[i])
            self.perf.append(perfs[i])
            self.reward.append(rewards[i])
            self.count += 1
        if num > 0:
            self.last_sample = (actions[-1], rewards[-1], perfs[-1])


# =========================
#  Agent (PCGrad)
# =========================
class Agent:
    def __init__(self, state_dim, action_dim, action_lb, action_ub, action_unit,
                 perf_names, cons_tight, corner_num, typical_state,
                 training_iters_per_epi=3, updating_batchsize=16, capacity=10000):

        self.actor = Actor(state_dim, action_dim, action_ub, action_lb, typical_state).to(device)
        self.critic = Critic(corner_num, action_dim).to(device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-4)

        self.perf_names = perf_names
        self.cons_tight = cons_tight

        self.action_ub = torch.tensor(action_ub, dtype=torch.float32, device=device)
        self.action_lb = torch.tensor(action_lb, dtype=torch.float32, device=device)
        self.action_unit = torch.tensor(action_unit, dtype=torch.float32, device=device)

        self.capacity = capacity
        self.corner_num = corner_num
        self.typical_state = typical_state
        self.training_iters_per_epi = training_iters_per_epi
        self.updating_batchsize = updating_batchsize

        self.history = [Plot_Buffer(i) for i in range(corner_num)]
        self.memory = [Replay_Buffer(self.capacity) for _ in range(corner_num)]

        self.opt_history = Opt_Buffer()
        self.P = 0.7
        self.PA = 0.5
        self.Tu = 1.0
        self.Ts = 0.2

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight)

    def network_init(self):
        self.actor.apply(self.init_weights)
        self.critic.apply(self.init_weights)

    def encode_action(self, action_raw):
        """
        raw -> normalized(-0.5..0.5)
        """
        action_raw = action_raw.to(self.action_lb.device).float()
        action = (action_raw - self.action_lb) / (self.action_ub - self.action_lb + 1e-12)
        action = action - 0.5
        return action

    def decode_action(self, action_norm):
        """
        normalized(-0.5..0.5) -> raw
        """
        action_norm = action_norm.to(self.action_lb.device).float()
        action = action_norm + 0.5
        action = action * (self.action_ub - self.action_lb) + self.action_lb
        return action

    def PCGrad_backward(self, opt, X, Y, mode, loss_layer=nn.MSELoss()):
        task_num = len(X)
        grads = []

        grad_shapes = [p.shape if p.requires_grad else None
                       for group in opt.param_groups for p in group["params"]]
        grad_numel = [p.numel() if p.requires_grad else 0
                      for group in opt.param_groups for p in group["params"]]

        losses = []
        opt.zero_grad()

        for i in range(task_num):
            if mode == "critic":
                result = self.critic(X[i][1])[:, X[i][2]] - 0.5
            elif mode == "actor":
                state = X[i][0]
                action = self.actor(state)
                result = self.critic(action)[:, X[i][2]] - 0.5
            else:
                raise ValueError("Undefined Mode")

            target = -Y[i].flatten().to(result.dtype)
            loss = loss_layer(result, target)
            losses.append(loss.item())
            loss.backward()

            devices = [p.device for group in opt.param_groups for p in group["params"]]
            grad = [
                p.grad.detach().clone().flatten()
                if (p.requires_grad and p.grad is not None)
                else None
                for group in opt.param_groups for p in group["params"]
            ]

            packed = []
            dtype0 = None
            for g in grad:
                if g is not None:
                    dtype0 = g.dtype
                    break
            if dtype0 is None:
                dtype0 = torch.float32

            for j, g in enumerate(grad):
                if g is None:
                    packed.append(torch.zeros(grad_numel[j], device=devices[j], dtype=dtype0))
                else:
                    packed.append(g)

            grads.append(torch.cat(packed))
            opt.zero_grad()

        random.shuffle(grads)
        grads = torch.stack(grads, dim=0)
        proj_grad = grads.clone()

        def _proj_grad(grad_task):
            for k in range(task_num):
                inner_product = torch.sum(grad_task * grads[k])
                proj_direction = inner_product / (torch.sum(grads[k] * grads[k]) + 1e-12)
                grad_task = grad_task - torch.min(proj_direction, torch.zeros_like(proj_direction)) * grads[k]
            return grad_task

        proj_grad = torch.sum(torch.stack(list(map(_proj_grad, list(proj_grad)))), dim=0)

        indices = [0] + [v for v in accumulate(grad_numel)]
        params = [p for group in opt.param_groups for p in group["params"]]

        for param, grad_shape, start_idx, end_idx in zip(params, grad_shapes, indices[:-1], indices[1:]):
            if grad_shape is not None:
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                param.grad[...] = proj_grad[start_idx:end_idx].view(grad_shape)

        return losses

    def select_action(self, state_np):
        state = torch.tensor(state_np, dtype=torch.float32, device=device).unsqueeze(0)
        return self.actor(state).clone().detach()

    def select_replay_data(self, task_IDs, batch_size):
        corner_samples = {}
        for task_ID in task_IDs:
            s, a, r, p, i = self.memory[task_ID].sample(batch_size)
            corner_samples[f"task_{task_ID}"] = {"state": s, "action": a, "reward": r, "perf": p, "id": i}
        return corner_samples

    def update(self, task_IDs):
        loss_a_this_iter = 0.0
        loss_c_this_iter = 0.0

        for _ in range(self.training_iters_per_epi):
            # Critic updates
            for _ in range(3):
                corner_samples = self.select_replay_data(task_IDs, self.updating_batchsize)
                state_action_ID = []
                fom = []
                for task_ID in task_IDs:
                    s = torch.tensor(corner_samples[f"task_{task_ID}"]["state"], dtype=torch.float32, device=device)
                    a = torch.tensor(corner_samples[f"task_{task_ID}"]["action"], dtype=torch.float32, device=device)
                    p = corner_samples[f"task_{task_ID}"]["perf"]

                    f_list = []
                    for pp in p:
                        tmp = calc_FoM([pp], tight=True)[0]
                        if not math.isfinite(tmp):
                            tmp = -10.0
                        f_list.append(tmp)
                    f = torch.tensor(f_list, dtype=torch.float32, device=device)

                    state_action_ID.append([s, a, task_ID])
                    fom.append(f)

                self.critic_optimizer.zero_grad()
                loss_c = self.PCGrad_backward(self.critic_optimizer, state_action_ID, fom, mode="critic")
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
                self.critic_optimizer.step()
                loss_c_this_iter = float(np.mean(np.array(loss_c)))

            # Actor updates
            for _ in range(1):
                corner_samples = self.select_replay_data(task_IDs, self.updating_batchsize)
                state_action_ID = []
                for task_ID in task_IDs:
                    s = torch.tensor(corner_samples[f"task_{task_ID}"]["state"], dtype=torch.float32, device=device)
                    a = torch.tensor(corner_samples[f"task_{task_ID}"]["action"], dtype=torch.float32, device=device)
                    state_action_ID.append([s, a, task_ID])

                tmp = 0.2 * torch.ones(self.updating_batchsize, 1, dtype=torch.float32, device=device)
                baseline = [tmp for _ in range(len(task_IDs))]

                self.actor_optimizer.zero_grad()
                loss_a = self.PCGrad_backward(self.actor_optimizer, state_action_ID, baseline, mode="actor")
                self.actor_optimizer.step()
                loss_a_this_iter = float(np.mean(np.array(loss_a)))

        print(f"The loss for Actor is {loss_a_this_iter}")
        print(f"The loss for Critic is {loss_c_this_iter}")

    def FoM_opt_res_real(self, history):
        FoM_neg = 0.0
        for i in range(self.corner_num):
            p = history[i].last_sample[2]
            f = calc_FoM([p], tight=False)[0]
            if f < 0:
                FoM_neg += f * f
        return math.sqrt(FoM_neg)

    def pruning(self, B):
        P = float(self.P)
        PA = float(self.PA)
        Tu = float(self.Tu)
        Ts = float(self.Ts)

        PH = P * PA + (1.0 - P) * (1.0 - PA)
        PL = P + PA - 2.0 * P * PA

        IH = (P + PA - 1.0) / PH if PH > 1e-12 else 0.0
        IL = (P - PA) / PL if PL > 1e-12 else 0.0

        best_n = 0
        max_F = -1e18

        for n in range(B + 1):
            In = 0.0
            Pn = 0.0
            for i in range(n, B + 1):
                comb = math.comb(B, i)
                prob = (PH ** i) * (PL ** (B - i))
                In += comb * prob * (i * IH + (B - i) * IL)
                Pn += comb * prob

            Ps = 1.0 - ((1.0 - Pn) ** B) if Pn > 0 else 0.0
            denom = Pn * Ts + Tu
            if denom <= 1e-12:
                continue
            F = (In * Ps) / denom
            if F > max_F:
                max_F = F
                best_n = n

        print(f"pruning: B={B}, beta={best_n}, P={self.P:.3f}, PA={self.PA:.3f}")
        return best_n


# =========================
#  PVT corners
#  base_corner_str 是 3位：process / vdd / temp，全量使用（不再被 action 覆盖）
#  45 组 = 5 process × 3 vdd × 3 temp
# =========================
def generate_PVT_conbination_base():
    corners = []
    for i in range(5):          # process: 0..4
        for j in range(3):      # vdd: 0..2 (3.2/3.3/3.4)
            for k in range(3):  # temp: 0..2 (-40/27/125)
                corners.append(f"{i}{j}{k}")
    return corners


def K_means_cluster(agent, cluster_num, corners):
    last_sample_output = []
    last_sample_fom = []
    constraints = cons_loose

    corner_num = len(corners)

    for i in range(agent.corner_num):
        if agent.history[i].last_sample is None:
            # 如果没历史，随便返回前几个
            return list(range(min(cluster_num, corner_num)))

        _, r, p = agent.history[i].last_sample
        p_dict = dict(zip(perf_names, p))

        data = []
        for para in constraints:
            C = constraints[para][0]
            Fv = float(p_dict[para])
            denom = max(Fv + C, C, 1e-6)
            if constraints[para][1] == 0:  # min constraint (>=)
                tmp = min((Fv - C) / denom, 0.0)
            else:  # max constraint (<=)
                tmp = min((C - Fv) / denom, 0.0)
            data.append(tmp)

        last_sample_output.append(data)
        last_sample_fom.append(r)

    ind = list(range(agent.corner_num))
    random.shuffle(ind)

    last_sample_output = np.array(last_sample_output)
    last_sample_fom = np.array(last_sample_fom)

    noise = np.random.normal(0, 0.001, last_sample_output.shape)
    last_sample_output = last_sample_output * (1 + noise) + noise

    centers = np.array([last_sample_output[ind[i]] for i in range(cluster_num)])
    clusters = [-1] * agent.corner_num

    while True:
        clusters_new = [-1] * agent.corner_num
        for i in range(agent.corner_num):
            point = last_sample_output[i]
            dist = [np.linalg.norm(point - centers[j]) for j in range(cluster_num)]
            clusters_new[i] = int(np.argmin(dist))

        if clusters == clusters_new:
            break
        clusters = clusters_new[:]
        for i in range(cluster_num):
            ind_tmp = np.where(np.array(clusters_new) == i)[0]
            if len(ind_tmp) == 0:
                ind_tmp = np.random.randint(0, agent.corner_num, agent.corner_num // 2)
            centers[i] = np.mean(last_sample_output[ind_tmp], axis=0)

    min_fom = [float("inf")] * cluster_num
    min_corner = [-1] * cluster_num
    for i in range(agent.corner_num):
        c = clusters[i]
        if last_sample_fom[i] < min_fom[c]:
            min_fom[c] = last_sample_fom[i]
            min_corner[c] = i

    min_corner = [c for c in min_corner if c != -1]
    print("\nReduced Corner Set (min_corner):")
    print(min_corner)
    return min_corner


# =========================
#  Main
# =========================
def main(num_seeds=10, n_init=20, max_evals=100,
         output_dir="/home/wjtemp/PVT_demo/Baseline/PVTSizing_results_gainboosting"):

    # state: onehot(process=5) + (v_norm,t_norm占位=0)
    # def get_state(base_corner_str):
    #     i = int(base_corner_str[0])  # process id
    #     onehot = [1.0 if idx == i else 0.0 for idx in range(5)]
    #     v_norm = 0.0
    #     t_norm = 0.0
    #     return onehot + [v_norm, t_norm]  # 7-dim

    def get_state(corner_str):
        i = int(corner_str[0])
        j = int(corner_str[1])
        k = int(corner_str[2])
        onehot = [1.0 if idx == i else 0.0 for idx in range(5)]
        v = [3.2, 3.3, 3.4][j]
        t = [-40, 27, 125][k]
        v_min, v_max = 3.2, 3.4
        t_min, t_max = -40.0, 125.0
        v_norm = (v - v_min) / (v_max - v_min)
        t_norm = (t - t_min) / (t_max - t_min)
        return onehot + [v_norm, t_norm]

    # ---- TuRBO bounds（固定VDD=3.3，不作为变量）----
    bounds_init = generate_initial_bounds_gainboosting()
    lb_turbo = np.array([b[0] for b in bounds_init[1:]], dtype=np.float64)  # 去掉 VDD
    ub_turbo = np.array([b[1] for b in bounds_init[1:]], dtype=np.float64)
    assert lb_turbo.shape[0] == TURBO_VAR_DIM

    # ---- RL bounds（87维，不含VDD）----
    bounds_rl = generate_rl_bounds_gainboosting()
    lb_rl = np.array([b[0] for b in bounds_rl], dtype=np.float64)
    ub_rl = np.array([b[1] for b in bounds_rl], dtype=np.float64)
    assert lb_rl.shape[0] == RL_VAR_DIM

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    corners = generate_PVT_conbination_base()
    corner_num = len(corners)
    corner_to_id = {c: i for i, c in enumerate(corners)}

    typical_corner = "011"
    typical_state_list = get_state(typical_corner)
    print("Typical PVT state:", typical_state_list)
    print("corner_num:", corner_num, "corners:", corners)

    discrete_rl = get_discrete_indices_rl()

    for seed in range(0, num_seeds):
        print(f"\n=== Running GainBoosting TuRBO(init VDD=3.3) + RL(45 PVT corners) with seed {seed} ===")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        start_time = time.time()
        simulation_count = 0

        # 初始化本 seed 的 FOM CSV
        init_seed_csvs(seed)

        best_x = None
        best_y = None
        best_Power = 10000

        # ---------- TuRBO ----------
        result_file = os.path.join(output_dir, f"turbo_seed_{seed}_X_fX.pkl")
        if os.path.exists(result_file):
            print(f"Loading existing TuRBO results from {result_file}")
            with open(result_file, "rb") as f:
                data = pickle.load(f)
                X_turbo = data["X"]      # (N,87)
                fX_turbo = data["fX"]    # (N,4)
        else:
            # 包装仿真函数以记录FOM
            def _turbo_f_with_fom(c_str, full_x):
                perf = simulate_function_turbo(c_str, full_x)
                record_fom(seed, perf)
                return perf

            turbo = Turbo1_new(
                f=_turbo_f_with_fom,
                lb=lb_turbo,
                ub=ub_turbo,
                n_init=n_init,
                max_evals=max_evals,
                batch_size=1,
                verbose=True,
                use_ard=True,
                device=device,
                dtype="float64",
                discrete_indices=get_discrete_indices_turbo(),
            )
            X_turbo, fX_turbo = turbo.optimize()
            with open(result_file, "wb") as f:
                pickle.dump({"X": X_turbo, "fX": fX_turbo}, f)
            print(f"TuRBO results saved to {result_file}")

        # ---------- RL warm start ----------
        print("Starting RL Phase...")
        agent = Agent(
            state_dim=7,
            action_dim=RL_VAR_DIM,
            action_lb=lb_rl,
            action_ub=ub_rl,
            action_unit=np.ones(RL_VAR_DIM),
            perf_names=perf_names,
            cons_tight=cons_tight,
            corner_num=corner_num,
            typical_state=typical_state_list,
            training_iters_per_epi=3,
            updating_batchsize=16,
            capacity=10000,
        )
        agent.network_init()

        # 选一些 TuRBO 的好点，用“典型角 + VDD=3.3”下的FoM排序
        typical_foms = [calc_FoM([p], tight=False)[0] for p in fX_turbo]
        top_idxs = np.argsort(typical_foms)[-20:]
        initial_designs_turbo = X_turbo[top_idxs]  # (K,87)

        print(f"Selected top designs under typical (init VDD=3.3): indices {top_idxs}")

        # warm-start：TuRBO 的设计(87维)直接作为 action 向量（VDD 由 corner 决定）
        for di, des46 in enumerate(initial_designs_turbo):
            action_rl = np.array(des46, dtype=np.float64).flatten()  # (87,)
            # round离散（fingers）
            action_rl2 = action_rl.copy()
            for idx in discrete_rl:
                action_rl2[idx] = np.round(action_rl2[idx])
            action_rl = action_rl2

            for base_c in corners:
                c_id = corner_to_id[base_c]
                perf = simulate_function_rl(base_c, action_rl)
                
                simulation_count += 1
                record_fom(seed, perf)
                fom_tight = calc_FoM([perf], tight=True)[0]
                print(f"Turbo_perf:{perf},fom_tight:{fom_tight}")

                state_np = np.array(get_state(base_c))
                action_norm_np = agent.encode_action(
                    torch.tensor(action_rl, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()

                reward_np = np.array([fom_tight])
                done = 0

                agent.memory[c_id].push((state_np, action_norm_np, reward_np, perf, done))
                agent.history[c_id].push([action_rl], [fom_tight], [perf])
                agent.history[c_id].last_sample = (action_rl, fom_tight, perf)

            print(f"Warm-start designs: {di + 1}/{len(initial_designs_turbo)} done")

        all_ids = list(range(corner_num))
        agent.update(all_ids)
        print("Warm start finished")

        # ---------- RL iterations ----------
        max_rl_iters = 1500
        B = min(5, corner_num)

        result_file_csv = os.path.join(output_dir, f"seed_{seed}_results.csv")
        if not os.path.exists(result_file_csv):
            pd.DataFrame(columns=["best_y_row", "runtime", "simulation_count"]).to_csv(result_file_csv, index=False)

        best_Power = float("inf")

        for rl_iter in range(max_rl_iters):
            print(f"\nRL Iter {rl_iter + 1}/{max_rl_iters}")

            reduced = K_means_cluster(agent, B, corners)
            if len(reduced) == 0:
                print("No reduced corners, skipping")
                continue

            states = [np.array(get_state(corners[r])) for r in reduced]
            actions_norm = [agent.select_action(s).cpu().numpy().flatten() for s in states]
            actions_raw = [
                agent.decode_action(torch.tensor(an, dtype=torch.float32, device=device)).cpu().numpy().flatten()
                for an in actions_norm
            ]

            # round离散：fingers
            actions_raw_processed = []
            for ar in actions_raw:
                ar2 = ar.copy()
                for idx in discrete_rl:
                    lo, hi = _NF_BOUNDS_RL[idx]
                    ar2[idx] = np.clip(np.round(ar2[idx]), lo, hi)
                actions_raw_processed.append(ar2)
            actions_raw = actions_raw_processed

            # critic-assisted pruning
            last_pred_foms_all = np.zeros(corner_num)
            with torch.no_grad():
                for cid in range(corner_num):
                    last_action_raw = np.array(agent.history[cid].last_sample[0], dtype=np.float64)
                    last_action_raw_t = torch.tensor(last_action_raw, dtype=torch.float32, device=device).unsqueeze(0)
                    last_action_enc = agent.encode_action(last_action_raw_t)
                    critic_out = agent.critic(last_action_enc)[0, cid].item()
                    last_pred_foms_all[cid] = 0.5 - critic_out

            up_nums = []
            for act_raw in actions_raw:
                act_raw_t = torch.tensor(act_raw, dtype=torch.float32, device=device).unsqueeze(0)
                act_enc = agent.encode_action(act_raw_t)
                with torch.no_grad():
                    critic_out_vec = agent.critic(act_enc)[0].detach().cpu().numpy()
                FoM_pred_new = 0.5 - critic_out_vec
                up = 0
                for rr in reduced:
                    if FoM_pred_new[rr] > last_pred_foms_all[rr]:
                        up += 1
                up_nums.append(up)

            beta_raw = agent.pruning(len(reduced))
            beta_used = min(max(1, beta_raw), len(reduced))
            print(f"pruning: B={len(reduced)}, beta_raw={beta_raw}, beta_used={beta_used}, P={agent.P:.3f}, PA={agent.PA:.3f}")

            sel_idxs = [ii for ii, u in enumerate(up_nums) if u >= beta_used]
            sel_ii = int(np.argmax(up_nums)) if not sel_idxs else random.choice(sel_idxs)
            sel_raw = actions_raw[sel_ii]   # (87,)

            prev_last_foms = [agent.history[rr].last_sample[1] for rr in reduced]
            prev_last_pred = [last_pred_foms_all[rr] for rr in reduced]

            # parallel simulate reduced corners
            sample_start = time.time()
            tasks = []
            for rr in reduced:
                base_c = corners[rr]
                tasks.append((rr, base_c, sel_raw.copy()))

            simulation_results = []
            with ProcessPoolExecutor(max_workers=len(reduced)) as executor:
                future_to_order = {executor.submit(simulate_corner_task_rl, task): jj for jj, task in enumerate(tasks)}
                for future in as_completed(future_to_order):
                    simulation_results.append(future.result())

            simulation_results.sort(key=lambda x: reduced.index(x[0]))

            sample_foms_tight = []
            for corner_id, perf, fom_tight in simulation_results:
                simulation_count += 1
                record_fom(seed, perf)
                sample_foms_tight.append(fom_tight)

                state_np = np.array(get_state(corners[corner_id]))
                action_norm_np = agent.encode_action(
                    torch.tensor(sel_raw, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                reward_np = np.array([fom_tight])

                agent.memory[corner_id].push((state_np, action_norm_np, reward_np, perf, 0))
                agent.history[corner_id].push([sel_raw], [fom_tight], [perf])
                agent.history[corner_id].last_sample = (sel_raw, fom_tight, perf)

                print(f"Corner {corner_id} perf={perf}, FoM_tight={fom_tight}")

            sample_time = time.time() - sample_start
            agent.Ts = 0.9 * agent.Ts + 0.1 * (sample_time / 60.0)

            # update P / PA
            real_better = [f_new > f_old for f_new, f_old in zip(sample_foms_tight, prev_last_foms)]
            with torch.no_grad():
                sel_raw_t = torch.tensor(sel_raw, dtype=torch.float32, device=device).unsqueeze(0)
                sel_enc = agent.encode_action(sel_raw_t)
                critic_out_new_vec = agent.critic(sel_enc)[0].detach().cpu().numpy()
            FoM_pred_new_all = 0.5 - critic_out_new_vec
            pred_better = [FoM_pred_new_all[rr] > prev_last_pred[jj] for jj, rr in enumerate(reduced)]

            if len(real_better) > 0:
                new_pinc = float(np.mean(real_better))
                new_pa = float(np.mean([(rb and pb) or ((not rb) and (not pb))
                                        for rb, pb in zip(real_better, pred_better)]))
                agent.P = 0.9 * agent.P + 0.1 * new_pinc
                agent.PA = 0.9 * agent.PA + 0.1 * new_pa

            # if all corners satisfy loose constraints -> full test
            all_satisfy = all(calc_FoM([h.last_sample[2]], tight=False)[0] >= 0.2 for h in agent.history)
            if all_satisfy:
                print("All last samples satisfy loose, full PVT test...")
                full_start = time.time()
                full_perfs = []
                full_foms = []

                for cc in range(corner_num):
                    base_c = corners[cc]
                    perf = simulate_function_rl(base_c, sel_raw)
                    simulation_count += 1
                    record_fom(seed, perf)

                    full_perfs.append(perf)
                    fom_loose = calc_FoM([perf], tight=False)[0]
                    print(f"RL:perf:{perf} fom_loss:{fom_loose}")
                    full_foms.append(fom_loose)

                    state_np = np.array(get_state(base_c))
                    action_norm_np = agent.encode_action(
                        torch.tensor(sel_raw, dtype=torch.float32, device=device)
                    ).cpu().numpy().flatten()
                    reward_np = np.array([fom_loose])
                    done = 1 if fom_loose >= 0.2 else 0

                    agent.memory[cc].push((state_np, action_norm_np, reward_np, perf, done))
                    agent.history[cc].push([sel_raw], [fom_loose], [perf])
                    agent.history[cc].last_sample = (sel_raw, fom_loose, perf)

                full_time = time.time() - full_start
                agent.Ts = 0.9 * agent.Ts + 0.1 * (full_time / 60.0)

                all_satisfy_four = all(
                    (p[0] >= cons_loose["Gain"][0]) and
                    (p[1] >= cons_loose["GBW"][0]) and
                    (p[2] >= cons_loose["PM"][0]) and (p[2] <= PM_MAX) and
                    (p[3] <= cons_loose["Power"][0])
                    for p in full_perfs
                )

                min_power = float(np.min([p[3] for p in full_perfs])) if full_perfs else float("inf")
                best_y = np.array(full_perfs) if full_perfs else None

                if all_satisfy_four and min_power < best_Power:
                    best_Power = min_power
                    overall_fom = agent.FoM_opt_res_real(agent.history)
                    print("overall_fom:", overall_fom)

                    if overall_fom <= 0.2 and best_y is not None:
                        runtime = time.time() - start_time
                        try:
                            df = pd.read_csv(result_file_csv)
                        except Exception:
                            df = pd.DataFrame(columns=["best_y_row", "runtime", "simulation_count"])

                        for irow in range(best_y.shape[0]):
                            df = pd.concat([df, pd.DataFrame([{
                                "best_y_row": best_y[irow].tolist(),
                                "runtime": runtime,
                                "simulation_count": simulation_count
                            }])], ignore_index=True)
                        df.to_csv(result_file_csv, index=False)
                        print("Saved to csv:", result_file_csv)

                if all(f >= 0.2 for f in full_foms):
                    print(f"RL Success at iter {rl_iter}! Best-- design FoM all >= 0.2")
                    break

            # update networks
            upd_start = time.time()
            agent.update(reduced)
            upd_time = time.time() - upd_start
            agent.Tu = 0.9 * agent.Tu + 0.1 * (upd_time / 60.0)

            overall_fom = agent.FoM_opt_res_real(agent.history)
            print("Overall FoM:", overall_fom)

        _flush_fom_csv(seed)
        print(f"[FOM] seed {seed} best_fom = {get_best_fom_for_seed(seed):.6f}")
        print(f"Seed {seed} finished. total runtime = {time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main(num_seeds=10)
