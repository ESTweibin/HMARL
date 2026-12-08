# -*- coding: utf-8 -*-
"""
PVTSizing_comparator_final.py
Comparator TuRBO + RL (PCGrad) sizing script —— 并行warm-up版本

基于 PVTSizing_comparator_revise_1.py 修改：
  ★ warm-up 改为并行逻辑：一次仿真5个角点，45个corner分9批完成
    每个样本从串行45次仿真缩短为9次并行批次时间
  ★ 其余逻辑与 revise_1 完全一致
"""

import os
import sys
import argparse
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


#fom公式
def compute_paper_score_single(y):
    Offset, Power, InputNoise = y

    def phi(v, t, s):
        return float(np.exp(-max(0.0, v - t) / s))

    t_offset = phi(Offset, 650, 650)
    t_power  = phi(Power, 40, 40)
    t_noise  = phi(InputNoise, 200, 200)

    paper_score = 0.4 * t_offset + 0.3 * t_power + 0.3 * t_noise
    return float(np.clip(paper_score, 0.0, 1.0))


# =========================
#  Path & Simulator import
# =========================
sys.path.append("/home/wjtemp/PVT_demo/simulator")
sys.path.append("/home/wjtemp/PVT_demo/bound_generate")

from pvtf_comparator import pvtf_comparator_circuit_compat

try:
    from generate_comparator import generate_initial_bounds_comparator as _external_generate_bounds
except Exception:
    _external_generate_bounds = None


# =========================
#  Global Config
# =========================
NUM_TRANSISTORS = 8
FINGER_RANGE = [1, 20]

# TuRBO 变量：[(W,L,NF)*8, c0] 共 25 维（不含 VDD）
TURBO_VAR_DIM = NUM_TRANSISTORS * 3 + 1

# RL action：[(W,L,NF)*8, c0] 共 25 维（VDD 由 corner 决定，不再作为动作）
RL_VAR_DIM = TURBO_VAR_DIM

PERF_DIM = 3
OFFSET_IDX = 0
POWER_IDX = 1
NOISE_IDX = 2

perf_names = ["Offset", "Power", "Input_Noise"]

FIXED_VDD_INIT = 3.3

VDD_CODE_TO_REAL = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_CODE_TO_REAL = {0: -45, 1: 27, 2: 125}

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# =========================
#  Bounds
# =========================
def generate_initial_bounds_comparator_local():
    """Comparator 参数边界，与外部模块对齐。"""
    if _external_generate_bounds is not None:
        return _external_generate_bounds()

    bounds = []
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])  # VDD placeholder
    for _ in range(NUM_TRANSISTORS):
        bounds.append([0.2e-6, 4.0e-6])    # W
        bounds.append([60e-9, 200e-9])     # L
        bounds.append([1, 20])             # NF
    bounds.append([10e-15, 100e-15])       # c0
    return bounds


def generate_rl_bounds_comparator():
    """RL 优化用边界：[(W,L,NF)*8, c0]（VDD 由 corner 决定，不再作为动作）"""
    init_bounds = generate_initial_bounds_comparator_local()
    return init_bounds[1:]


# =========================
#  Constraints for FoM
# =========================
cons_loose = {
    "Offset": (700.0, 1),       # Offset <= 650 uV
    "Power": (65, 1),         # Power <= 40 uW
    "Input_Noise": (15, 1),   # Input_Noise <= 10 uV
}

cons_tight = {
    "Offset": (650.0, 1),       # 650 * 0.9
    "Power": (60.0, 1),         # 40 * 0.9
    "Input_Noise": (10.0, 1),    # 10 * 0.9
}


# =========================
#  Discrete indices
# =========================
def get_discrete_indices_turbo():
    """TuRBO 变量排列（25 维）：[w1,l1,nf1, ..., w8,l8,nf8, c0]
    NF 离散索引：2,5,8,...,23
    """
    return [3 * i + 2 for i in range(NUM_TRANSISTORS)]


def get_discrete_indices_rl():
    """RL 变量排列（25 维）：[w1,l1,nf1, ..., w8,l8,nf8, c0]
    离散索引：NF 位置（与 TuRBO 一致，VDD 不再是动作变量）
    """
    return [3 * i + 2 for i in range(NUM_TRANSISTORS)]


# =========================
#  FoM
# =========================
def calc_FoM(perf_list, tight=False):
    """
    perf: [Offset(uV), Power(uW), Input_Noise(uV)]
    与 PVTSizing.py 一致的公式。

    denom = max(Fv + C, C, 1e-6)（不使用 abs）
    无效仿真返回 -len(cons) 而非 -1e9
    """
    cons = cons_tight if tight else cons_loose
    foms = []
    for perf in perf_list:
        if perf is None or len(perf) < PERF_DIM:
            foms.append(-len(cons))
            continue

        r = 0.0
        for idx, name in enumerate(perf_names):
            Fv = float(perf[idx])
            C, dir_ = cons[name]
            denom = max(Fv + C, C, 1e-6)
            if dir_ == 0:  # >= min
                r += min((Fv - C) / denom, 0.0)
            else:           # <= max
                r += min((C - Fv) / denom, 0.0)

        foms.append(0.2 if r >= 0 else r)
    return foms


def is_perf_satisfied(perf, constraints=cons_loose):
    if perf is None or len(perf) < PERF_DIM:
        return False
    p_dict = dict(zip(perf_names, perf))
    for name, (C, dir_) in constraints.items():
        Fv = float(p_dict[name])
        if not np.isfinite(Fv):
            return False
        if dir_ == 0 and Fv < C:
            return False
        if dir_ == 1 and Fv > C:
            return False
    return True


# =========================
#  Simulator wrappers
# =========================
def simulate_function_turbo(corner_str, full_x):
    """TuRBO 阶段仿真：full_x = [vdd_placeholder, ...25个comparator参数...]"""
    try:
        perf = pvtf_comparator_circuit_compat(corner_str, full_x)
    except Exception as e:
        print(f"[simulate_function_turbo] failed at corner={corner_str}, err={e}")
        perf = [1e9, 1e9, 1e9]

    if perf is None or len(perf) < PERF_DIM:
        return [1e9, 1e9, 1e9]
    return [float(perf[0]), float(perf[1]), float(perf[2])]


def simulate_function_rl(base_corner_str, action_rl):
    """RL 阶段仿真：action_rl = [(W,L,NF)*8, c0]，VDD 由 corner 字符串决定"""
    action_rl = np.array(action_rl, dtype=np.float64).flatten()
    assert action_rl.shape[0] == RL_VAR_DIM, \
        f"RL action dim mismatch: {action_rl.shape[0]} vs {RL_VAR_DIM}"

    # corner 字符串第二位即 VDD code（0/1/2 → 3.20/3.30/3.40）
    vdd_code = int(base_corner_str[1])
    vdd_real = float(VDD_CODE_TO_REAL[vdd_code])

    # full_x = [VDD, (W,L,NF)*8, c0]
    sim_x = np.hstack([vdd_real, action_rl])
    return simulate_function_turbo(base_corner_str, sim_x)


def simulate_corner_task_rl(args):
    """并行仿真子进程任务（RL）"""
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
        base_kernel = MaternKernel(
            lengthscale_constraint=lengthscale_constraint,
            ard_num_dims=ard_dims, nu=2.5
        )
        self.covar_module = ScaleKernel(
            base_kernel, outputscale_constraint=outputscale_constraint
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class MultiGaussianProcess(nn.Module):
    """3 个独立 GP（输出：Offset, Power, Input_Noise）"""

    def __init__(self, train_x, train_y, use_ard,
                 lengthscale_constraint, outputscale_constraint):
        super().__init__()
        self.train_x = train_x
        self.train_y = train_y
        self.n_outputs = train_y.shape[1]
        self.gps = nn.ModuleList()
        self.likelihoods = nn.ModuleList()

        ard_dims = train_x.shape[1] if use_ard else None
        for i in range(self.n_outputs):
            train_y_i = train_y[:, i]
            likelihood = GaussianLikelihood(
                noise_constraint=Interval(5e-4, 0.2)
            ).to(device=train_x.device, dtype=train_y.dtype)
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
            [self.likelihoods[i](self.gps[i](x)).mean
             for i in range(self.n_outputs)],
            dim=-1
        )
        return means


def train_gp(train_x, train_y, use_ard, num_steps, hypers=None):
    assert train_x.ndim == 2 and train_y.ndim == 2 and \
        train_x.shape[0] == train_y.shape[0]
    hypers = hypers or {}

    lengthscale_constraint = (
        Interval(0.005, 2.0) if use_ard
        else Interval(0.005, math.sqrt(train_x.shape[1]))
    )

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

    mll_list = [
        ExactMarginalLogLikelihood(model.likelihoods[i], model.gps[i])
        for i in range(model.n_outputs)
    ]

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
    def __init__(self, lb, ub, discrete_indices=None, finger_range=None):
        lb = np.array(lb, dtype=np.float64).flatten()
        ub = np.array(ub, dtype=np.float64).flatten()
        assert lb.ndim == 1 and ub.ndim == 1 and len(lb) == len(ub)
        assert np.all(ub > lb), "All ub must be > lb."

        self.lb = lb
        self.ub = ub
        self.dim = len(lb)

        self.discrete_indices = discrete_indices or []
        for idx in self.discrete_indices:
            assert 0 <= idx < self.dim

        if finger_range is not None:
            self.finger_lb = np.full(len(self.discrete_indices), finger_range[0])
            self.finger_ub = np.full(len(self.discrete_indices), finger_range[1])
        else:
            self.finger_lb = None
            self.finger_ub = None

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
        if self.finger_lb is not None and self.finger_ub is not None:
            for i, idx in enumerate(self.discrete_indices):
                samples[:, idx] = np.round(samples[:, idx])
                samples[:, idx] = np.clip(
                    samples[:, idx], self.finger_lb[i], self.finger_ub[i]
                )
        else:
            for idx in self.discrete_indices:
                samples[:, idx] = np.round(samples[:, idx])
        return samples


# =========================
#  Pymoo Problem (PF search)
# =========================
class MyProblem(Problem):
    """
    Comparator objectives (all minimize):
      f1 = Offset, f2 = Power, f3 = Input_Noise
    """
    def __init__(self, model, n_var, xl, xu, n_obj=PERF_DIM, n_constr=0):
        variables = [Real(bounds=(xl[i], xu[i])) for i in range(n_var)]
        super().__init__(
            n_var=n_var, n_obj=n_obj, n_constr=n_constr,
            vars=variables, xl=xl, xu=xu
        )
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().numpy()

        offset_mean = mean[:, OFFSET_IDX]
        power_mean = mean[:, POWER_IDX]
        noise_mean = mean[:, NOISE_IDX]

        out["F"] = np.column_stack([offset_mean, power_mean, noise_mean])


def CreatePF(model, n_var, xl, xu):
    problem = MyProblem(model, n_var, xl, xu, n_obj=PERF_DIM, n_constr=0)
    algorithm = NSGA2(pop_size=max(n_var, 20))
    res = minimize(problem, algorithm, ("n_gen", 300), seed=1, verbose=False)
    return res.X


# =========================
#  TuRBO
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
        self.discrete_indices = (
            discrete_indices if discrete_indices is not None
            else get_discrete_indices_turbo()
        )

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
        self.fX = np.zeros((0, PERF_DIM))

        self.dtype = torch.float32 if dtype == "float32" else torch.float64
        self.device = torch.device("cuda" if device == "cuda" else "cpu")
        if verbose:
            print(f"Using dtype = {self.dtype}\nUsing device = {self.device}")

        self._restart()

    def _restart(self):
        self._X = []
        self._fX = []
        self.failcount = 0
        self.successcount = 0
        self.length = 0.8

    def _adjust_length(self, fX_next):
        current_best_power = np.min(
            self._fX[:, POWER_IDX] if len(self._fX) > 0 else np.inf
        )
        next_best_power = np.min(fX_next[:, POWER_IDX])
        if next_best_power < current_best_power - 1e-3 * abs(current_best_power):
            self.successcount += 1
            self.failcount = 0
        else:
            self.successcount = 0
            self.failcount += 1

        if self.successcount == 3:
            self.length = min(2.0 * self.length, 1.6)
            self.successcount = 0
        elif self.failcount == np.ceil(
            max(4.0 / self.batch_size, self.dim / self.batch_size)
        ):
            self.length /= 2.0
            self.failcount = 0

    def _create_candidates(self, X, fX, length, n_training_steps,
                           hypers, global_region=0):
        assert X.min() >= 0.0 and X.max() <= 1.0

        fX_std = np.copy(fX)
        for i in range(PERF_DIM):
            mu, sigma = np.mean(fX[:, i]), np.std(fX[:, i])
            sigma = max(sigma, 1e-6)
            fX_std[:, i] = (fX[:, i] - mu) / sigma

        device_t, dtype_t = (
            (torch.device("cpu"), torch.float64) if len(X) < 1024
            else (self.device, self.dtype)
        )

        with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
            X_torch = torch.tensor(X, dtype=dtype_t, device=device_t)
            y_torch = torch.tensor(fX_std, dtype=dtype_t, device=device_t)
            gp = train_gp(
                train_x=X_torch, train_y=y_torch,
                use_ard=self.use_ard, num_steps=n_training_steps,
                hypers=hypers,
            )

        x_center = X[np.argmin(fX[:, POWER_IDX]), :]

        weights = gp.gps[0].covar_module.base_kernel.lengthscale \
            .cpu().detach().numpy().ravel()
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
        sampler = LatinHypercubeSampler(
            self.lb, self.ub, self.discrete_indices,
            finger_range=FINGER_RANGE
        )

        while self.n_evals < self.max_evals:
            if len(self._fX) > 0 and self.verbose:
                print(
                    f"{self.n_evals}) Restarting with best Power = "
                    f"{np.min(self._fX[:, POWER_IDX]):.4f}"
                )

            self._restart()

            X_init = sampler.sample(self.n_init)
            fX_init = np.array([
                self.f("011", np.hstack([FIXED_VDD_INIT, x]))
                for x in X_init
            ])

            self.n_evals += self.n_init
            self._X = deepcopy(X_init)
            self._fX = deepcopy(fX_init)
            self.X = np.vstack((self.X, deepcopy(X_init)))
            self.fX = np.vstack((self.fX, deepcopy(fX_init)))

            if self.verbose:
                print(
                    f"Starting from best Power = "
                    f"{np.min(self._fX[:, POWER_IDX]):.4f}"
                )

            while self.n_evals < self.max_evals and self.length >= 0.5 ** 7:
                X_unit = sampler.to_unit_cube(deepcopy(self._X))
                fX_current = deepcopy(self._fX)

                X_cand, _ = self._create_candidates(
                    X_unit, fX_current, self.length,
                    self.n_training_steps, {}, self.global_region
                )

                np.random.shuffle(X_cand)
                X_next = X_cand[: self.batch_size]

                X_next = sampler.from_unit_cube(X_next)
                for x in X_next:
                    for idx in self.discrete_indices:
                        x[idx] = np.clip(
                            np.round(x[idx]),
                            FINGER_RANGE[0], FINGER_RANGE[1]
                        )

                fX_next = np.array([
                    self.f("011", np.hstack([FIXED_VDD_INIT, x]))
                    for x in X_next
                ])

                self._adjust_length(fX_next)

                self.n_evals += self.batch_size
                self._X = np.vstack((self._X, X_next))
                self._fX = np.vstack((self._fX, fX_next))
                self.X = np.vstack((self.X, deepcopy(X_next)))
                self.fX = np.vstack((self.fX, deepcopy(fX_next)))

            best_idx = np.argmin(self.fX[:, POWER_IDX])
            print(
                f"TuRBO done. Best idx={best_idx}, "
                f"Power={self.fX[best_idx, POWER_IDX]:.4f}"
            )
            return self.X, self.fX


# =========================
#  Actor / Critic
# =========================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, action_ub, action_lb,
                 typical_state,
                 hidden_layer1=500, hidden_layer2=600,
                 hidden_layer3=600, hidden_layer5=200):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_layer1)
        self.fc2 = nn.Linear(hidden_layer1, hidden_layer2)
        self.fc3 = nn.Linear(hidden_layer2, hidden_layer3)
        self.fc5 = nn.Linear(hidden_layer3, hidden_layer5)
        self.fc6 = nn.Linear(hidden_layer5, action_dim)

        self.action_lb = torch.tensor(
            action_lb, dtype=torch.float32, device=device
        )
        self.action_ub = torch.tensor(
            action_ub, dtype=torch.float32, device=device
        )
        self.typical_state = torch.tensor(
            typical_state, dtype=torch.float32, device=device
        )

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
                 hidden_layer1=500, hidden_layer2=600,
                 hidden_layer3=600, hidden_layer5=200):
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
        self.last_sample = None

    def push(self, actions, rewards, perfs):
        num = len(actions)
        for i in range(num):
            self.action.append(actions[i])
            self.perf.append(perfs[i])
            self.reward.append(rewards[i])
            self.count += 1
        if num > 0:
            self.last_sample = (actions[-1], rewards[-1], perfs[-1])

    def keep(self):
        if self.count < 1:
            print("Error: Buffer is empty!!!")
        self.action.append(self.action[self.count - 1])
        self.perf.append(self.perf[self.count - 1])
        self.reward.append(self.reward[self.count - 1])
        self.count += 1
        self.last_sample = (
            self.action[-1], self.reward[-1], self.perf[-1]
        )

    def replace(self, action, perf, reward):
        if self.count < 1:
            print("Error: Buffer is empty!!!")
        self.action[self.count - 1] = action
        self.perf[self.count - 1] = perf
        self.reward[self.count - 1] = reward
        self.last_sample = (action, reward, perf)


# =========================
#  Agent (PCGrad)
# =========================
class Agent:
    def __init__(self, state_dim, action_dim, action_lb, action_ub,
                 action_unit, perf_names, cons_tight, corner_num,
                 typical_state,
                 training_iters_per_epi=3, updating_batchsize=16,
                 capacity=10000):

        self.actor = Actor(
            state_dim, action_dim, action_ub, action_lb, typical_state
        ).to(device)
        self.critic = Critic(corner_num, action_dim).to(device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-4)

        self.perf_names = perf_names
        self.cons_tight = cons_tight

        self.action_ub = torch.tensor(
            action_ub, dtype=torch.float32, device=device
        )
        self.action_lb = torch.tensor(
            action_lb, dtype=torch.float32, device=device
        )
        self.action_unit = torch.tensor(
            action_unit, dtype=torch.float32, device=device
        )

        self.capacity = capacity
        self.corner_num = corner_num
        self.typical_state = typical_state
        self.training_iters_per_epi = training_iters_per_epi
        self.updating_batchsize = updating_batchsize

        self.history = [Plot_Buffer(i) for i in range(corner_num)]
        self.memory = [
            Replay_Buffer(self.capacity) for _ in range(corner_num)
        ]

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
        """raw -> normalized (-0.5..0.5)"""
        action_raw = action_raw.to(self.action_lb.device).float()
        eps = 1e-12
        action = (action_raw - self.action_lb) / (
            self.action_ub - self.action_lb + eps
        )
        action = action - 0.5
        return action

    def decode_action(self, action_norm):
        """normalized (-0.5..0.5) -> raw"""
        action_norm = action_norm.to(self.action_lb.device).float()
        action = action_norm + 0.5
        action = action * (self.action_ub - self.action_lb) + self.action_lb
        return action

    def PCGrad_backward(self, opt, X, Y, mode, loss_layer=nn.MSELoss()):
        task_num = len(X)
        grads = []

        grad_shapes = [
            p.shape if p.requires_grad else None
            for group in opt.param_groups for p in group["params"]
        ]
        grad_numel = [
            p.numel() if p.requires_grad else 0
            for group in opt.param_groups for p in group["params"]
        ]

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

            devices = [
                p.device for group in opt.param_groups for p in group["params"]
            ]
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
                    packed.append(
                        torch.zeros(grad_numel[j], device=devices[j],
                                    dtype=dtype0)
                    )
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
                proj_direction = inner_product / (
                    torch.sum(grads[k] * grads[k]) + 1e-12
                )
                grad_task = grad_task - torch.min(
                    proj_direction, torch.zeros_like(proj_direction)
                ) * grads[k]
            return grad_task

        proj_grad = torch.sum(
            torch.stack(list(map(_proj_grad, list(proj_grad)))), dim=0
        )

        indices = [0] + [v for v in accumulate(grad_numel)]
        params = [
            p for group in opt.param_groups for p in group["params"]
        ]

        for param, grad_shape, start_idx, end_idx in zip(
            params, grad_shapes, indices[:-1], indices[1:]
        ):
            if grad_shape is not None:
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                param.grad[...] = proj_grad[start_idx:end_idx].view(
                    grad_shape
                )

        return losses

    def select_action(self, state_np):
        state = torch.tensor(
            state_np, dtype=torch.float32, device=device
        ).unsqueeze(0)
        return self.actor(state).clone().detach()

    def select_replay_data(self, task_IDs, batch_size):
        corner_samples = {}
        for task_ID in task_IDs:
            s, a, r, p, i = self.memory[task_ID].sample(batch_size)
            corner_samples[f"task_{task_ID}"] = {
                "state": s, "action": a, "reward": r, "perf": p, "id": i
            }
        return corner_samples

    def update(self, task_IDs):
        """
        自适应 M/N 切换训练 + 早期停止。
        """
        history_c = []
        history_a = []
        flag_switch_training_method = False
        flag_end_training = False
        flag_end_count = 0
        loss_a_threshold_end = 0.02
        loss_c_threshold_end = 0.02
        loss_a_threshold_switch = 0.1
        loss_c_threshold_switch = 0.1
        loss_a_this_iter = loss_c_this_iter = 0

        for _ in range(self.training_iters_per_epi):
            if flag_switch_training_method:
                M, N = 1, 3
            else:
                M, N = 3, 1

            # -------- Critic 更新 M 次 --------
            for _ in range(M):
                corner_samples = self.select_replay_data(
                    task_IDs, self.updating_batchsize
                )
                state_action_ID = []
                fom = []
                for task_ID in task_IDs:
                    s = torch.tensor(
                        corner_samples[f"task_{task_ID}"]["state"],
                        dtype=torch.float32, device=device
                    )
                    a = torch.tensor(
                        corner_samples[f"task_{task_ID}"]["action"],
                        dtype=torch.float32, device=device
                    )
                    p = corner_samples[f"task_{task_ID}"]["perf"]

                    f_list = []
                    for pp in p:
                        tmp = calc_FoM([pp], tight=True)[0]
                        if not math.isfinite(tmp):
                            tmp = -len(self.cons_tight)
                        f_list.append(tmp)
                    f = torch.tensor(
                        f_list, dtype=torch.float32, device=device
                    )

                    state_action_ID.append([s, a, task_ID])
                    fom.append(f)

                self.critic_optimizer.zero_grad()
                loss_c = self.PCGrad_backward(
                    self.critic_optimizer, state_action_ID, fom,
                    mode='critic'
                )
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), max_norm=10.0
                )
                self.critic_optimizer.step()
                self.critic_optimizer.zero_grad()

                loss_c = np.array(loss_c)
                loss_c_this_iter = np.mean(loss_c)
                history_c.append(loss_c_this_iter)

            # -------- Actor 更新 N 次 --------
            for _ in range(N):
                corner_samples = self.select_replay_data(
                    task_IDs, self.updating_batchsize
                )
                state_action_ID = []
                for task_ID in task_IDs:
                    s = torch.tensor(
                        corner_samples[f"task_{task_ID}"]["state"],
                        dtype=torch.float32, device=device
                    )
                    a = torch.tensor(
                        corner_samples[f"task_{task_ID}"]["action"],
                        dtype=torch.float32, device=device
                    )
                    state_action_ID.append([s, a, task_ID])

                tmp = 0.2 * torch.ones(
                    self.updating_batchsize, 1,
                    dtype=torch.float32, device=device
                )
                baseline = [tmp for _ in range(len(task_IDs))]

                self.actor_optimizer.zero_grad()
                loss_a = self.PCGrad_backward(
                    self.actor_optimizer, state_action_ID, baseline,
                    mode='actor'
                )
                self.actor_optimizer.step()
                self.actor_optimizer.zero_grad()

                loss_a = np.array(loss_a)
                loss_a_this_iter = np.mean(loss_a)
                history_a.append(loss_a_this_iter)

            if not flag_switch_training_method and \
                    loss_c_this_iter < loss_c_threshold_switch:
                flag_switch_training_method = True

            if (loss_a_this_iter < loss_a_threshold_end) and \
                    (loss_c_this_iter < loss_c_threshold_end):
                flag_end_count += 1
            if flag_end_count >= 5:
                flag_end_training = True
                flag_end_count = 0
            if flag_end_training:
                break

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

        print(
            f"pruning: B={B}, beta={best_n}, "
            f"P={self.P:.3f}, PA={self.PA:.3f}"
        )
        return best_n


# =========================
#  PVT corners
# =========================
def generate_PVT_conbination_base():
    """
    corner 格式：process / vdd / temp，共 5×3×3 = 45 个组合。
    """
    corners = []
    for i in range(5):    # process
        for j in range(3):  # vdd
            for k in range(3):  # temp
                corners.append(f"{i}{j}{k}")
    return corners


def K_means_cluster(agent, cluster_num, corners):
    last_sample_output = []
    last_sample_fom = []
    constraints = cons_loose

    corner_num = len(corners)
    typical_corner = "011"

    for i in range(agent.corner_num):
        if agent.history[i].last_sample is None:
            try:
                typical_id = corners.index(typical_corner)
            except ValueError:
                typical_id = 0
            return [typical_id for _ in range(cluster_num)]

        _, r, p = agent.history[i].last_sample
        p_dict = dict(zip(perf_names, p))

        data = []
        for para in constraints:
            C = constraints[para][0]
            Fv = float(p_dict[para])
            denom = max(Fv + C, C, 1e-6)
            if constraints[para][1] == 0:  # min
                tmp = min((Fv - C) / denom, 0.0)
            else:  # max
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

    centers = np.array([
        last_sample_output[ind[i]] for i in range(cluster_num)
    ])
    clusters = [-1] * agent.corner_num

    while True:
        clusters_new = [-1] * agent.corner_num
        for i in range(agent.corner_num):
            point = last_sample_output[i]
            dist = [
                np.linalg.norm(point - centers[j])
                for j in range(cluster_num)
            ]
            clusters_new[i] = int(np.argmin(dist))

        if clusters == clusters_new:
            break
        clusters = clusters_new[:]
        for i in range(cluster_num):
            ind_tmp = np.where(np.array(clusters_new) == i)[0]
            if len(ind_tmp) == 0:
                ind_tmp = np.random.randint(
                    0, agent.corner_num, agent.corner_num // 2
                )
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
def main(n_init=20, max_evals=100,
         output_dir="/home/wjtemp/PVT_demo/Baseline/PVTSizing_comparator_results",
         seed_range=None):

    def get_state(corner_str):
        i = int(corner_str[0])
        j = int(corner_str[1])
        k = int(corner_str[2])
        onehot = [1.0 if idx == i else 0.0 for idx in range(5)]
        v = VDD_CODE_TO_REAL.get(j, 3.30)
        t = TEMP_CODE_TO_REAL.get(k, 27)
        v_min, v_max = min(VDD_CODE_TO_REAL.values()), \
                       max(VDD_CODE_TO_REAL.values())
        t_min, t_max = min(TEMP_CODE_TO_REAL.values()), \
                       max(TEMP_CODE_TO_REAL.values())
        v_norm = (v - v_min) / (v_max - v_min + 1e-12)
        t_norm = (t - t_min) / (t_max - t_min + 1e-12)
        return onehot + [v_norm, t_norm]

    # ---- TuRBO bounds（固定 VDD=3.3）----
    bounds_init = generate_initial_bounds_comparator_local()
    lb_turbo = np.array([b[0] for b in bounds_init[1:]], dtype=np.float64)
    ub_turbo = np.array([b[1] for b in bounds_init[1:]], dtype=np.float64)
    assert lb_turbo.shape[0] == TURBO_VAR_DIM

    # ---- RL bounds（25 维电路参数，VDD 由 corner 决定）----
    bounds_rl = generate_rl_bounds_comparator()
    lb_rl = np.array([b[0] for b in bounds_rl], dtype=np.float64)
    ub_rl = np.array([b[1] for b in bounds_rl], dtype=np.float64)
    assert lb_rl.shape[0] == RL_VAR_DIM

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    summary_csv = os.path.join(output_dir, "summary_all_seeds.csv")
    # 每次运行都重建表头，覆盖旧结果，避免多轮运行累积。
    pd.DataFrame(columns=[
        "Seed", "Best_FoM_RMS", "Best_Worst_Offset_uV",
        "Best_Worst_Power_uW", "Best_Worst_Input_Noise_uV",
        "Total_Simulations", "Run_Time_seconds", "Result_File"
    ]).to_csv(summary_csv, index=False)

    corners = generate_PVT_conbination_base()
    corner_num = len(corners)
    corner_to_id = {c: i for i, c in enumerate(corners)}

    typical_corner = "011"
    typical_state_list = get_state(typical_corner)
    print("Typical PVT state:", typical_state_list)
    print("corner_num:", corner_num, "corners:", corners)

    discrete_rl = get_discrete_indices_rl()

    if seed_range is None:
        seeds = range(2, 10)
    else:
        seeds = range(seed_range[0], seed_range[1])

    for seed in seeds:
        print(
            f"\n=== Running Comparator TuRBO(init VDD=3.3) + "
            f"RL(45 corners: 5P×3V×3T) with seed {seed} ==="
        )
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        start_time = time.time()
        simulation_count = 0

        best_design = None
        best_y = None
        best_fom_rms = float("inf")
        best_power = float("inf")

        # ---------- FoM record: 从第 1 次仿真开始记录 ----------
        fom_output_dir = os.path.join(output_dir, "fom_record")
        Path(fom_output_dir).mkdir(parents=True, exist_ok=True)
        fom_record_file = os.path.join(
            fom_output_dir, f"seed_{seed}_fom_record.csv"
        )
        best_fom_state = {"best_fom": -float("inf")}
        fom_sim_count = 0
        fom_record_columns = [
            "Simulation_Count", "Stage", "RL_Iter", "Candidate_Index",
            "Corner_ID", "PVT_Corner_Base", "PVT_Corner_Effective",
            "VDD_Code", "VDD_V",
            "Offset_uV", "Power_uW", "Input_Noise_uV",
            "FoM", "Best_FoM", "Run_Time_seconds"
        ]
        # 每个 seed 重新生成记录文件，避免旧结果和新结果混在一起。
        pd.DataFrame(columns=fom_record_columns).to_csv(
            fom_record_file, index=False
        )

        def record_fom(stage, perf, candidate_index=-1, corner_id=-1,
                       base_corner="", effective_corner="", rl_iter=-1,
                       vdd_code=np.nan, vdd_real=np.nan):
            """统一记录 paper_score FoM 和截至当前的 best_fom。"""
            nonlocal fom_sim_count
            fom_sim_count += 1

            perf_arr = np.array(perf, dtype=float).flatten() \
                if perf is not None else np.array([], dtype=float)
            if perf_arr.size < PERF_DIM:
                perf_arr = np.pad(
                    perf_arr, (0, PERF_DIM - perf_arr.size),
                    mode="constant", constant_values=np.nan
                )

            if np.all(np.isfinite(perf_arr[:PERF_DIM])):
                paper_score = compute_paper_score_single(perf_arr[:PERF_DIM])
            else:
                # 无效仿真不参与最佳值竞争，记录为 0，避免 NaN 误算成高 FoM。
                paper_score = 0.0

            if math.isfinite(paper_score):
                best_fom_state["best_fom"] = max(
                    best_fom_state["best_fom"], paper_score
                )

            row = {
                "Simulation_Count": fom_sim_count,
                "Stage": stage,
                "RL_Iter": rl_iter,
                "Candidate_Index": candidate_index,
                "Corner_ID": corner_id,
                "PVT_Corner_Base": base_corner,
                "PVT_Corner_Effective": effective_corner,
                "VDD_Code": vdd_code,
                "VDD_V": vdd_real,
                "Offset_uV": float(perf_arr[OFFSET_IDX]),
                "Power_uW": float(perf_arr[POWER_IDX]),
                "Input_Noise_uV": float(perf_arr[NOISE_IDX]),
                "FoM": float(paper_score),
                "Best_FoM": float(best_fom_state["best_fom"]),
                "Run_Time_seconds": time.time() - start_time,
            }
            pd.DataFrame([row], columns=fom_record_columns).to_csv(
                fom_record_file, mode="a", header=False, index=False
            )
            return paper_score

        def simulate_function_turbo_logged(corner_str, full_x):
            perf = simulate_function_turbo(corner_str, full_x)
            record_fom(
                stage="TURBO",
                perf=perf,
                candidate_index=-1,
                corner_id=corner_to_id.get(corner_str, -1),
                base_corner=corner_str,
                effective_corner=corner_str,
                vdd_code=1,
                vdd_real=FIXED_VDD_INIT,
            )
            return perf

        result_file_csv = os.path.join(output_dir, f"seed_{seed}_results.csv")
        # 每个 seed 都重建表头，覆盖旧结果，避免多轮运行累积。
        pd.DataFrame(columns=[
            "Candidate_Index", "Seed", "PVT_Corner_Base",
            "PVT_Corner_Effective", "VDD_Code", "VDD_V",
            "Temp_Code", "Temp_C",
            "Offset_uV", "Power_uW", "Input_Noise_uV", "FoM_Loose",
            "Total_Simulations", "Run_Time_seconds", "Action_Raw"
        ]).to_csv(result_file_csv, index=False)

        # ---------- TuRBO ----------
        result_file = os.path.join(
            output_dir, f"turbo_seed_{seed}_X_fX.pkl"
        )
        if os.path.exists(result_file):
            print(f"Loading existing TuRBO results from {result_file}")
            with open(result_file, "rb") as f:
                data = pickle.load(f)
                X_turbo = data["X"]
                fX_turbo = data["fX"]
            # 复用已有 TuRBO pkl 时，把历史仿真补进 FoM 记录。
            for cache_i, perf in enumerate(fX_turbo):
                record_fom(
                    stage="TURBO_CACHED",
                    perf=perf,
                    candidate_index=cache_i,
                    corner_id=corner_to_id.get(typical_corner, -1),
                    base_corner=typical_corner,
                    effective_corner=typical_corner,
                    vdd_code=1,
                    vdd_real=FIXED_VDD_INIT,
                )
        else:
            turbo = Turbo1_new(
                f=simulate_function_turbo_logged,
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

        # 选 TuRBO 的好点
        typical_foms = np.array([
            calc_FoM([p], tight=False)[0] for p in fX_turbo
        ], dtype=float)
        typical_power = np.array([
            p[POWER_IDX] for p in fX_turbo
        ], dtype=float)
        order = np.lexsort((typical_power, -typical_foms))
        top_idxs = order[:min(20, len(order))]
        initial_designs_turbo = X_turbo[top_idxs]

        print(
            f"Selected top comparator designs under typical corner: "
            f"indices {top_idxs}"
        )

        # ==== ★ warm-up 并行化：一次仿真5个角点，45个corner分9批完成 ====
        for di, des25 in enumerate(initial_designs_turbo):
            action_rl = np.array(des25, dtype=np.float64).copy()
            for idx in discrete_rl:
                action_rl[idx] = np.clip(
                    np.round(action_rl[idx]),
                    FINGER_RANGE[0], FINGER_RANGE[1]
                )

            # 将45个corners分成9组，每组5个，并行仿真
            corner_batches = [
                corners[i:i + 5] for i in range(0, len(corners), 5)
            ]

            for batch_corners in corner_batches:
                tasks = [
                    (corner_to_id[base_c], base_c, action_rl.copy())
                    for base_c in batch_corners
                ]

                with ProcessPoolExecutor(max_workers=len(tasks)) as executor:
                    future_to_order = {
                        executor.submit(simulate_corner_task_rl, task): jj
                        for jj, task in enumerate(tasks)
                    }
                    batch_results = []
                    for future in as_completed(future_to_order):
                        batch_results.append(future.result())

                # 按 corner_id 排序保证顺序一致性
                batch_results.sort(key=lambda x: x[0])

                for corner_id, perf, fom_tight in batch_results:
                    simulation_count += 1

                    vdd_code = int(corners[corner_id][1])
                    vdd_real = float(VDD_CODE_TO_REAL[vdd_code])
                    record_fom(
                        stage="WARM_START",
                        perf=perf,
                        candidate_index=di + 1,
                        corner_id=corner_id,
                        base_corner=corners[corner_id],
                        effective_corner=corners[corner_id],
                        vdd_code=vdd_code,
                        vdd_real=vdd_real,
                    )

                    state_np = np.array(get_state(corners[corner_id]))
                    action_norm_np = agent.encode_action(
                        torch.tensor(action_rl, dtype=torch.float32,
                                     device=device)
                    ).cpu().numpy().flatten()

                    reward_np = np.array([fom_tight])
                    done = 1 if fom_tight >= 0.2 else 0

                    agent.memory[corner_id].push(
                        (state_np, action_norm_np, reward_np, perf, done)
                    )
                    agent.history[corner_id].push(
                        [action_rl], [fom_tight], [perf]
                    )
                    agent.history[corner_id].last_sample = (
                        action_rl, fom_tight, perf
                    )

            print(
                f"Warm-start designs: {di + 1}/"
                f"{len(initial_designs_turbo)} done"
            )

        all_ids = list(range(corner_num))
        agent.update(all_ids)
        print("Warm start finished")

        # ---------- RL iterations ----------
        max_rl_iters = 500
        B = min(5, corner_num)
        candidate_index = 0

        for rl_iter in range(max_rl_iters):
            print(f"\nRL Iter {rl_iter + 1}/{max_rl_iters}")

            reduced = K_means_cluster(agent, B, corners)
            if len(reduced) == 0:
                print("No reduced corners, skipping")
                continue

            states = [
                np.array(get_state(corners[r])) for r in reduced
            ]
            actions_norm = [
                agent.select_action(s).cpu().numpy().flatten()
                for s in states
            ]
            actions_raw = [
                agent.decode_action(
                    torch.tensor(an, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                for an in actions_norm
            ]

            # round 离散变量
            actions_raw_processed = []
            for ar in actions_raw:
                ar2 = ar.copy()
                for idx in discrete_rl:
                    ar2[idx] = np.clip(
                        np.round(ar2[idx]),
                        FINGER_RANGE[0], FINGER_RANGE[1]
                    )
                actions_raw_processed.append(ar2)
            actions_raw = actions_raw_processed

            # critic-assisted pruning
            last_pred_foms_all = np.zeros(corner_num)
            with torch.no_grad():
                for cid in range(corner_num):
                    last_action_raw = np.array(
                        agent.history[cid].last_sample[0], dtype=np.float64
                    )
                    last_action_raw_t = torch.tensor(
                        last_action_raw, dtype=torch.float32, device=device
                    ).unsqueeze(0)
                    last_action_enc = agent.encode_action(last_action_raw_t)
                    critic_out = agent.critic(last_action_enc)[0, cid].item()
                    last_pred_foms_all[cid] = 0.5 - critic_out

            up_nums = []
            for act_raw in actions_raw:
                act_raw_t = torch.tensor(
                    act_raw, dtype=torch.float32, device=device
                ).unsqueeze(0)
                act_enc = agent.encode_action(act_raw_t)
                with torch.no_grad():
                    critic_out_vec = agent.critic(act_enc)[0] \
                        .detach().cpu().numpy()
                FoM_pred_new = 0.5 - critic_out_vec
                up = 0
                for rr in reduced:
                    if FoM_pred_new[rr] > last_pred_foms_all[rr]:
                        up += 1
                up_nums.append(up)

            beta_raw = agent.pruning(len(reduced))
            beta_used = min(max(1, beta_raw), len(reduced))
            print(
                f"pruning: B={len(reduced)}, beta_raw={beta_raw}, "
                f"beta_used={beta_used}, P={agent.P:.3f}, "
                f"PA={agent.PA:.3f}"
            )

            sel_idxs = [
                ii for ii, u in enumerate(up_nums) if u >= beta_used
            ]
            sel_ii = int(np.argmax(up_nums)) if not sel_idxs \
                else random.choice(sel_idxs)
            sel_raw = actions_raw[sel_ii]

            prev_last_foms = [
                agent.history[rr].last_sample[1] for rr in reduced
            ]
            prev_last_pred = [
                last_pred_foms_all[rr] for rr in reduced
            ]

            # parallel simulate reduced corners
            sample_start = time.time()
            tasks = []
            for rr in reduced:
                base_c = corners[rr]
                tasks.append((rr, base_c, sel_raw.copy()))

            simulation_results = []
            with ProcessPoolExecutor(
                max_workers=max(1, len(reduced))
            ) as executor:
                future_to_order = {
                    executor.submit(simulate_corner_task_rl, task): jj
                    for jj, task in enumerate(tasks)
                }
                for future in as_completed(future_to_order):
                    simulation_results.append(future.result())

            simulation_results.sort(key=lambda x: reduced.index(x[0]))

            sample_foms_tight = []
            for corner_id, perf, fom_tight in simulation_results:
                simulation_count += 1
                vdd_code = int(corners[corner_id][1])
                vdd_real = float(VDD_CODE_TO_REAL[vdd_code])
                record_fom(
                    stage="RL_REDUCED",
                    perf=perf,
                    candidate_index=rl_iter + 1,
                    corner_id=corner_id,
                    base_corner=corners[corner_id],
                    effective_corner=corners[corner_id],
                    rl_iter=rl_iter + 1,
                    vdd_code=vdd_code,
                    vdd_real=vdd_real,
                )
                sample_foms_tight.append(fom_tight)

                state_np = np.array(get_state(corners[corner_id]))
                action_norm_np = agent.encode_action(
                    torch.tensor(sel_raw, dtype=torch.float32,
                                 device=device)
                ).cpu().numpy().flatten()
                reward_np = np.array([fom_tight])

                agent.memory[corner_id].push(
                    (state_np, action_norm_np, reward_np, perf, 0)
                )
                agent.history[corner_id].push(
                    [sel_raw], [fom_tight], [perf]
                )
                agent.history[corner_id].last_sample = (
                    sel_raw, fom_tight, perf
                )

                print(
                    f"Corner {corner_id} perf={perf}, "
                    f"FoM_tight={fom_tight}"
                )

            sample_time = time.time() - sample_start
            agent.Ts = 0.9 * agent.Ts + 0.1 * (sample_time / 60.0)

            # update P / PA
            real_better = [
                f_new > f_old
                for f_new, f_old in zip(
                    sample_foms_tight, prev_last_foms
                )
            ]
            with torch.no_grad():
                sel_raw_t = torch.tensor(
                    sel_raw, dtype=torch.float32, device=device
                ).unsqueeze(0)
                sel_enc = agent.encode_action(sel_raw_t)
                critic_out_new_vec = agent.critic(sel_enc)[0] \
                    .detach().cpu().numpy()
            FoM_pred_new_all = 0.5 - critic_out_new_vec
            pred_better = [
                FoM_pred_new_all[rr] > prev_last_pred[jj]
                for jj, rr in enumerate(reduced)
            ]

            if len(real_better) > 0:
                new_pinc = float(np.mean(real_better))
                new_pa = float(np.mean([
                    (rb and pb) or ((not rb) and (not pb))
                    for rb, pb in zip(real_better, pred_better)
                ]))
                agent.P = 0.9 * agent.P + 0.1 * new_pinc
                agent.PA = 0.9 * agent.PA + 0.1 * new_pa

            # full PVT verification — trigger when current reduced corners all satisfy FoM >= 0.2
            all_satisfy = all(f >= 0.2 for f in sample_foms_tight)
            if all_satisfy:
                print(
                    f"Reduced corners all satisfy FoM >= 0.2, "
                    f"running full PVT verification on all {corner_num} corners..."
                )
                full_start = time.time()
                full_perfs = []
                full_foms = []
                rows_to_save = []
                candidate_index += 1

                for cc in range(corner_num):
                    base_c = corners[cc]
                    vdd_code = int(base_c[1])
                    vdd_real = float(VDD_CODE_TO_REAL[vdd_code])
                    perf = simulate_function_rl(base_c, sel_raw)
                    simulation_count += 1
                    record_fom(
                        stage="FULL_PVT",
                        perf=perf,
                        candidate_index=candidate_index,
                        corner_id=cc,
                        base_corner=base_c,
                        effective_corner=base_c,
                        rl_iter=rl_iter + 1,
                        vdd_code=vdd_code,
                        vdd_real=vdd_real,
                    )

                    full_perfs.append(perf)
                    fom_loose = calc_FoM([perf], tight=True)[0]
                    full_foms.append(fom_loose)
                    print(
                        f"FullPVT corner={base_c}, perf={perf}, "
                        f"FoM_loose={fom_loose}"
                    )

                    state_np = np.array(get_state(base_c))
                    action_norm_np = agent.encode_action(
                        torch.tensor(sel_raw, dtype=torch.float32,
                                     device=device)
                    ).cpu().numpy().flatten()
                    reward_np = np.array([fom_loose])
                    done = 1 if fom_loose >= 0.2 else 0

                    agent.memory[cc].push(
                        (state_np, action_norm_np, reward_np, perf, done)
                    )
                    agent.history[cc].push(
                        [sel_raw], [fom_loose], [perf]
                    )
                    agent.history[cc].last_sample = (
                        sel_raw, fom_loose, perf
                    )

                    rows_to_save.append({
                        "Candidate_Index": candidate_index,
                        "Seed": seed,
                        "PVT_Corner_Base": base_c,
                        "PVT_Corner_Effective": base_c,
                        "VDD_Code": vdd_code,
                        "VDD_V": vdd_real,
                        "Temp_Code": int(base_c[2]),
                        "Temp_C": TEMP_CODE_TO_REAL.get(
                            int(base_c[2]), 27
                        ),
                        "Offset_uV": float(perf[OFFSET_IDX]),
                        "Power_uW": float(perf[POWER_IDX]),
                        "Input_Noise_uV": float(perf[NOISE_IDX]),
                        "FoM_Loose": float(fom_loose),
                        "Total_Simulations": simulation_count,
                        "Run_Time_seconds": time.time() - start_time,
                        "Action_Raw": np.array(
                            sel_raw, dtype=float
                        ).tolist(),
                    })

                full_time = time.time() - full_start
                agent.Ts = 0.9 * agent.Ts + 0.1 * (full_time / 60.0)

                all_satisfy_comparator = all(
                    is_perf_satisfied(p, cons_loose) for p in full_perfs
                )
                overall_fom = agent.FoM_opt_res_real(agent.history)
                worst_offset = float(
                    np.max([p[OFFSET_IDX] for p in full_perfs])
                ) if full_perfs else float("inf")
                worst_power = float(
                    np.max([p[POWER_IDX] for p in full_perfs])
                ) if full_perfs else float("inf")
                worst_noise = float(
                    np.max([p[NOISE_IDX] for p in full_perfs])
                ) if full_perfs else float("inf")

                should_save = False
                if all_satisfy_comparator:
                    if overall_fom < best_fom_rms - 1e-12:
                        should_save = True
                    elif abs(overall_fom - best_fom_rms) <= 1e-12 \
                            and worst_power < best_power:
                        should_save = True

                if should_save:
                    best_fom_rms = overall_fom
                    best_power = worst_power
                    best_design = sel_raw.copy()
                    best_y = np.array(full_perfs)

                    try:
                        old_df = pd.read_csv(result_file_csv)
                    except Exception:
                        old_df = pd.DataFrame()
                    new_df = pd.concat(
                        [old_df, pd.DataFrame(rows_to_save)],
                        ignore_index=True
                    )
                    new_df.to_csv(result_file_csv, index=False)
                    print(
                        "Saved comparator candidate to csv:",
                        result_file_csv
                    )

                    try:
                        summary_df = pd.read_csv(summary_csv)
                    except Exception:
                        summary_df = pd.DataFrame()
                    summary_df = pd.concat(
                        [summary_df, pd.DataFrame([{
                            "Seed": seed,
                            "Best_FoM_RMS": best_fom_rms,
                            "Best_Worst_Offset_uV": worst_offset,
                            "Best_Worst_Power_uW": worst_power,
                            "Best_Worst_Input_Noise_uV": worst_noise,
                            "Total_Simulations": simulation_count,
                            "Run_Time_seconds": time.time() - start_time,
                            "Result_File": result_file_csv,
                        }])], ignore_index=True
                    )
                    summary_df.to_csv(summary_csv, index=False)

                if all(f >= 0.2 for f in full_foms):
                    print(
                        f"RL Success at iter {rl_iter}! "
                        f"Comparator constraints satisfied on all "
                        f"base PVT tasks."
                    )
                    break

            # update networks
            upd_start = time.time()
            agent.update(reduced)
            upd_time = time.time() - upd_start
            agent.Tu = 0.9 * agent.Tu + 0.1 * (upd_time / 60.0)

            overall_fom = agent.FoM_opt_res_real(agent.history)
            print("Overall FoM:", overall_fom)

        runtime = time.time() - start_time
        print(
            f"Seed {seed} finished. total runtime = {runtime:.2f}s, "
            f"simulation_count={simulation_count}"
        )

        marker_file = os.path.join(
            output_dir, f"seed_{seed}_finished_marker.csv"
        )
        pd.DataFrame([{
            "Seed": seed,
            "Finished": True,
            "Total_Simulations": simulation_count,
            "Run_Time_seconds": runtime,
            "Best_FoM_RMS": best_fom_rms,
            "Best_Power_uW": best_power,
        }]).to_csv(marker_file, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Comparator TuRBO + RL (PCGrad) sizing script"
    )
    parser.add_argument(
        "--seed-range", nargs=2, type=int, metavar=("LO", "HI"),
        help="Run seeds in [LO, HI), e.g. --seed-range 2 5 runs seeds 2,3,4. "
             "Default is seeds 2..9 (i.e. --seed-range 2 10)."
    )
    parser.add_argument(
        "--n-init", type=int, default=20,
        help="Number of initial TuRBO samples per restart"
    )
    parser.add_argument(
        "--max-evals", type=int, default=100,
        help="Max TuRBO evaluations per seed"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default="/home/wjtemp/PVT_demo/Baseline/PVTSizing_comparator_results",
        help="Output directory for results"
    )
    args = parser.parse_args()

    main(
        n_init=args.n_init,
        max_evals=args.max_evals,
        output_dir=args.output_dir,
        seed_range=args.seed_range,
    )
