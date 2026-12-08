# -*- coding: utf-8 -*-
"""
PVTSizing for VCO circuit
------------------------------------------------------------
Two-stage sizing:
1) TuRBO + GP + NSGA-II under typical corner.
2) RL + PCGrad over full PVT corners.

VCO simulator interface:
    from pvtf_vco import pvtf_vco_circuit
    perf = pvtf_vco_circuit(xyz, wlf_values)

VCO performance order:
    [PhaseNoise(dBc/Hz), OutputSwing(Vpp), Power(mW)]

Final loose constraints:
    PhaseNoise <= -90 dBc/Hz
    OutputSwing > 2.5 Vpp
    Power <= 3 mW

The result CSV records:
    PhaseNoise, OutputSwing, Power, constraint FoM, simulation_count, runtime_sec, corner, and design vector.

A separate formula-based FoM trace is saved under:
    /home/wjfan/PVT_demo/Baseline/PVTSizing_vco_Fom
using the PaperScore defined by weighted exponential penalty terms.
"""

import os
import sys
import math
import time
import pickle
import random
import re
import types
from datetime import datetime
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


# =========================
#  Path & simulator import
# =========================
SIMULATOR_DIR = "/home/wjfan/PVT_demo/simulator"
BOUND_DIR = "/home/wjfan/PVT_demo/bound_generate"
VCO_INTERFACE_PATH = os.path.join(SIMULATOR_DIR, "pvtf_vco.py")
VCO_NETLIST_PATH = "/home/wjfan/PVT_demo/netlist/vco.scs"
VCO_PROCESS_DIR = "/home/wjfan/PVT_demo/Baseline/vco_sim_runtime"
VCO_ABS_MODEL = os.environ.get(
    "VCO_ABS_MODEL",
    "/home/wjfan/T65ANALOG/models/spectre/toplevel.scs",
)

sys.path.append(SIMULATOR_DIR)
sys.path.append(BOUND_DIR)

from generate_vco import generate_initial_bounds_vco


def _prepare_runtime_netlist() -> str:
    """
    Create a runtime-only copy of the original VCO netlist with a valid model include.
    This does not modify /home/wjfan/PVT_demo/netlist/vco.scs or pvtf_vco.py.
    """
    if not os.path.isfile(VCO_NETLIST_PATH):
        raise FileNotFoundError(f"VCO netlist not found: {VCO_NETLIST_PATH}")
    if not os.path.isfile(VCO_ABS_MODEL):
        raise FileNotFoundError(
            "VCO model file does not exist: "
            f"{VCO_ABS_MODEL}. Set it before running, e.g. "
            "export VCO_ABS_MODEL=/actual/path/to/toplevel.scs"
        )

    Path(VCO_PROCESS_DIR).mkdir(parents=True, exist_ok=True)
    runtime_netlist = os.path.join(VCO_PROCESS_DIR, "vco_runtime_template.scs")

    netlist_text = Path(VCO_NETLIST_PATH).read_text(encoding="utf-8")
    netlist_text, replace_count = re.subn(
        r'"[^"\n]*toplevel[.]scs"',
        f'"{VCO_ABS_MODEL}"',
        netlist_text,
        count=1,
    )
    if replace_count != 1:
        raise RuntimeError(
            "Cannot find a quoted toplevel.scs include in the original VCO netlist: "
            f"{VCO_NETLIST_PATH}"
        )

    Path(runtime_netlist).write_text(netlist_text, encoding="utf-8")
    return runtime_netlist


def _load_vco_simulator_in_memory():
    """
    Load pvtf_vco.py without modifying it on disk.

    The interface creates RUNS_DIR during module loading, so path constants must
    be redirected in memory before its module-level code is executed.
    The model include is fixed in a runtime netlist copy instead of rewriting
    code inside pvtf_vco.py.
    """
    if not os.path.isfile(VCO_INTERFACE_PATH):
        raise FileNotFoundError(f"VCO interface not found: {VCO_INTERFACE_PATH}")

    runtime_netlist = _prepare_runtime_netlist()
    source = Path(VCO_INTERFACE_PATH).read_text(encoding="utf-8")

    runtime_assignments = {
        "NETLIST_ORIG": runtime_netlist,
        "PROCESS_DIR": VCO_PROCESS_DIR,
        "ABS_MODEL": VCO_ABS_MODEL,
    }
    for variable, value in runtime_assignments.items():
        source, number = re.subn(
            rf"^{variable}\s*=.*$",
            f"{variable} = {value!r}",
            source,
            count=1,
            flags=re.MULTILINE,
        )
        if number != 1:
            raise RuntimeError(
                f"Cannot override {variable} in simulator source: {VCO_INTERFACE_PATH}"
            )

    module = types.ModuleType("pvtf_vco_runtime_loaded_by_pvtsizing")
    module.__file__ = VCO_INTERFACE_PATH
    exec(compile(source, VCO_INTERFACE_PATH, "exec"), module.__dict__)

    # Retain raw/log output during preflight or a failed simulation.
    module.KEEP_RAW = True
    return module


vco_sim = _load_vco_simulator_in_memory()
pvtf_vco_circuit = vco_sim.pvtf_vco_circuit


# =========================
#  Global config
# =========================
NUM_TRANSISTORS = 13
VAR_DIM = NUM_TRANSISTORS * 3       # 13 groups * (W, L, NF) = 39
FINGER_RANGE = [1, 30]

PERF_DIM = 3
perf_names = ["PhaseNoise", "OutputSwing", "Power"]

# Typical corner: process=tt(0), VDD=1.8(1), temp=27(1)
TYPICAL_CORNER = "011"

# VCO pvtf_vco.py uses:
# CORNER_MAP = {0: tt, 1: ss, 2: ff, 3: sf, 4: fs}
# VDD_MAP    = {0: 1.6, 1: 1.8, 2: 2.0}
# TEMP_MAP   = {0: -40, 1: 27}
PROCESS_IDS = list(range(5))
VDD_IDS = list(range(3))
TEMP_IDS = list(range(2))
VDD_VALUES = {0: 1.6, 1: 1.8, 2: 2.0}
TEMP_VALUES = {0: -40, 1: 27}

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)


# =========================
#  Output directories
# =========================
SAVE_DIRECTORY = "/home/wjfan/PVT_demo/Baseline/initial_sampling/save_data"
Path(SAVE_DIRECTORY).mkdir(parents=True, exist_ok=True)


# =========================
#  Bounds & discrete indices
# =========================
def get_bounds_vco():
    bounds = generate_initial_bounds_vco()
    assert len(bounds) == VAR_DIM, f"VCO bounds dimension mismatch: {len(bounds)} vs {VAR_DIM}"
    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    return lb, ub


def get_discrete_indices():
    """
    VCO parameter order:
      [w1,l1,f1, w2,l2,f2, ..., w13,l13,f13]
    NF/finger index = 3*i + 2
    """
    return [3 * i + 2 for i in range(NUM_TRANSISTORS)]


def round_discrete(x):
    x = np.array(x, dtype=np.float64).copy()
    for idx in get_discrete_indices():
        x[idx] = np.clip(np.round(x[idx]), FINGER_RANGE[0], FINGER_RANGE[1])
    return x


# =========================
#  Constraints, PaperScore & simulator wrappers
# =========================
# dir_ == 0: performance must be >= C
# dir_ == 1: performance must be <= C
# Final constraints:
#   PhaseNoise <= -90 dBc/Hz; OutputSwing > 2.5 Vpp; Power <= 3 mW
cons_loose = {
    "PhaseNoise": (-90.0, 1),
    "OutputSwing": (2.5, 0),
    "Power": (3.0, 1),
}

# Training/early full-PVT trigger uses a little margin.
cons_tight = {
    "PhaseNoise": (-92.0, 1),
    "OutputSwing": (2.7, 0),
    "Power": (2.7, 1),
}

# User-provided PaperScore weighting.
# Power is the dominant failure mode observed in full-PVT checks, especially at VDD=2.0V.
# Keep PhaseNoise/Swing in the score, but make the continuous score power-aware.
PAPER_SCORE_WEIGHTS = {
    "PhaseNoise": 0.25,
    "OutputSwing": 0.15,
    "Power": 0.60,
}
PAPER_SCORE_TARGETS = {
    "PhaseNoise": -90.0,
    "OutputSwing": 2.5,
    "Power": 3.0,
}
# Scale terms remain centralized here so they can be adjusted if the paper gives
# exact values. These are meaningful defaults in dB, Vpp and mW respectively.
PAPER_SCORE_SCALES = {
    "PhaseNoise": 10.0,
    "OutputSwing": 0.5,
    # Smaller scale: power above 3mW is penalized much more aggressively.
    "Power": 0.3,
}

# Extra hard-constraint penalty for power violations in the RL/critic reward.
POWER_EXTRA_PENALTY = 0.8

# A simulation with these metrics is unambiguously unusable for VCO sizing.
# The supplied simulator returns [0, 0, 0] when Spectre or data extraction fails.
INVALID_PERF = [0.0, 0.0, 1.0e6]


def is_invalid_perf(perf):
    if perf is None or len(perf) < PERF_DIM:
        return True
    values = np.asarray(perf[:PERF_DIM], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        return True
    # pvtf_vco.py's failure return and metric extraction default are zeros.
    if np.allclose(values, np.zeros(PERF_DIM), rtol=0.0, atol=1e-18):
        return True
    if np.allclose(values, np.asarray(INVALID_PERF, dtype=np.float64), rtol=0.0, atol=1e-12):
        return True
    return False


def compute_paper_score_components(perf):
    """
    PaperScore = 0.4*s_pn + 0.2*s_sw + 0.4*s_pw.
    Invalid simulator results receive a zero PaperScore and cannot become Best_FoM.
    """
    if is_invalid_perf(perf):
        return {
            "s_pn": 0.0, "s_sw": 0.0, "s_pw": 0.0,
            "paper_score": 0.0, "valid": False,
        }

    pn, swing, power = [float(v) for v in perf[:PERF_DIM]]
    s_pn = float(np.exp(-max(0.0, pn - PAPER_SCORE_TARGETS["PhaseNoise"]) /
                        PAPER_SCORE_SCALES["PhaseNoise"]))
    s_sw = float(np.exp(-max(0.0, PAPER_SCORE_TARGETS["OutputSwing"] - swing) /
                        PAPER_SCORE_SCALES["OutputSwing"]))
    s_pw = float(np.exp(-max(0.0, power - PAPER_SCORE_TARGETS["Power"]) /
                        PAPER_SCORE_SCALES["Power"]))
    paper_score = (
        PAPER_SCORE_WEIGHTS["PhaseNoise"] * s_pn
        + PAPER_SCORE_WEIGHTS["OutputSwing"] * s_sw
        + PAPER_SCORE_WEIGHTS["Power"] * s_pw
    )
    return {
        "s_pn": s_pn, "s_sw": s_sw, "s_pw": s_pw,
        "paper_score": float(np.clip(paper_score, 0.0, 1.0)),
        "valid": True,
    }


def compute_paper_score_single(perf):
    return compute_paper_score_components(perf)["paper_score"]


def calc_constraint_FoM(perf_list, tight=False):
    """Original constraint-violation FoM, retained for result reporting."""
    cons = cons_tight if tight else cons_loose
    foms = []
    for perf in perf_list:
        if is_invalid_perf(perf):
            foms.append(-float(PERF_DIM))
            continue
        r = 0.0
        for idx, name in enumerate(perf_names):
            Fv = float(perf[idx])
            C, dir_ = cons[name]
            denom = max(abs(Fv), abs(C), 1e-6)
            if dir_ == 0:       # >= C
                r += min((Fv - C) / denom, 0.0)
            else:               # <= C
                r += min((C - Fv) / denom, 0.0)
        foms.append(0.2 if r >= 0.0 else r)
    return foms


def calc_FoM(perf_list, tight=False):
    """
    Constraint-first optimization reward.

    Why this change:
      Earlier reward = 0.2 * PaperScore. A design with Power slightly above 3mW
      could still obtain a high score, so RL preferred high-swing / good-PN but
      over-power designs. This version follows the comparator-style principle:
      violations are negative; only constraint-satisfying points get positive
      rewards up to 0.2.
    """
    cons = cons_tight if tight else cons_loose
    rewards = []
    for perf in perf_list:
        if is_invalid_perf(perf):
            rewards.append(-1.0)
            continue

        # Hard constraint violation part, same sign convention as calc_constraint_FoM.
        r = 0.0
        for idx, name in enumerate(perf_names):
            Fv = float(perf[idx])
            C, dir_ = cons[name]
            denom = max(abs(Fv), abs(C), 1e-6)
            if dir_ == 0:       # >= C
                r += min((Fv - C) / denom, 0.0)
            else:               # <= C
                r += min((C - Fv) / denom, 0.0)

        # Extra pressure on the true bottleneck: high-VDD power.
        power = float(perf[2])
        power_limit = float(cons["Power"][0])
        if power > power_limit:
            r -= POWER_EXTRA_PENALTY * ((power - power_limit) / max(power_limit, 1e-6))

        if r < 0.0:
            rewards.append(float(r))
        else:
            # Positive range remains compatible with the Actor target 0.2.
            # PaperScore only ranks already-feasible points.
            ps = compute_paper_score_single(perf)
            rewards.append(float(0.15 + 0.05 * ps))
    return rewards


def is_vco_satisfied(perf, constraints=cons_loose):
    if is_invalid_perf(perf):
        return False
    pn, swing, power = [float(v) for v in perf[:PERF_DIM]]
    return (pn <= constraints["PhaseNoise"][0]) and \
           (swing > constraints["OutputSwing"][0]) and \
           (power <= constraints["Power"][0])


# Nominal values from the supplied VCO interface testbench; used only for a
# one-run preflight check before spending thousands of optimization simulations.
REFERENCE_DESIGN = np.array([
    2.8e-6, 220e-9, 1, 2.0e-6, 220e-9, 1,
    6.5e-6, 240e-9, 10, 6.5e-6, 240e-9, 10,
    6.5e-6, 240e-9, 10, 6.5e-6, 240e-9, 10,
    9.2e-6, 240e-9, 16, 9.2e-6, 240e-9, 16,
    9.2e-6, 240e-9, 16,
    1.8e-6, 220e-9, 1, 1.8e-6, 220e-9, 1,
    700e-9, 220e-9, 1, 700e-9, 220e-9, 1,
], dtype=np.float64)


def simulate_function_vco(corner_str, action_wlf):
    """
    action_wlf is 39-dimensional: [w1,l1,f1, ..., w13,l13,f13].
    VDD is controlled by corner_str[1] inside pvtf_vco_circuit.
    """
    action_wlf = round_discrete(np.array(action_wlf, dtype=np.float64).flatten())
    assert action_wlf.shape[0] == VAR_DIM, (
        f"VCO action dim mismatch: {action_wlf.shape[0]} vs {VAR_DIM}"
    )
    try:
        perf = pvtf_vco_circuit(corner_str, action_wlf)
        if is_invalid_perf(perf):
            print(
                f"[VCO invalid result] corner={corner_str}, perf={perf}. "
                "This is treated as a failed/non-oscillating simulation."
            )
            return list(INVALID_PERF)
        return [float(perf[0]), float(perf[1]), float(perf[2])]
    except Exception as exc:
        print(f"[VCO simulate error] corner={corner_str}, err={exc}")
        return list(INVALID_PERF)


def preflight_vco_simulator():
    """
    Verify one known nominal VCO simulation before optimization.
    KEEP_RAW is enabled only for this check so an invalid run keeps its log/raw data.
    """
    old_keep_raw = getattr(vco_sim, "KEEP_RAW", False)
    vco_sim.KEEP_RAW = True
    try:
        raw_perf = pvtf_vco_circuit(TYPICAL_CORNER, REFERENCE_DESIGN.copy())
    finally:
        if not is_invalid_perf(locals().get("raw_perf", None)):
            vco_sim.KEEP_RAW = old_keep_raw

    if is_invalid_perf(raw_perf):
        runs_dir = getattr(vco_sim, "RUNS_DIR", os.path.join(VCO_PROCESS_DIR, "runs"))
        latest_run = ""
        if os.path.isdir(runs_dir):
            dirs = [os.path.join(runs_dir, d) for d in os.listdir(runs_dir)]
            dirs = [d for d in dirs if os.path.isdir(d)]
            if dirs:
                latest_run = max(dirs, key=os.path.getmtime)
        detail = f" Latest retained run: {latest_run}" if latest_run else ""
        raise RuntimeError(
            "VCO preflight simulation returned [0, 0, 0]. This is not an "
            "optimization plateau: pvtf_vco reports failed Spectre execution "
            "or failed performance extraction with zeros. Check the retained "
            f"spectre.out/raw data under {runs_dir}.{detail} "
            "Also verify VCO_ABS_MODEL and the netlist/model include paths."
        )
    print(f"VCO preflight passed at {TYPICAL_CORNER}: {raw_perf}")
    return [float(v) for v in raw_perf]


def simulate_corner_task_vco(args):
    corner_id, corner_str, action_wlf, tight = args
    perf = simulate_function_vco(corner_str, action_wlf)
    fom = calc_FoM([perf], tight=tight)[0]
    return corner_id, perf, fom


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
    def __init__(self, train_x, train_y, use_ard, lengthscale_constraint, outputscale_constraint):
        super().__init__()
        self.train_x = train_x
        self.train_y = train_y
        self.n_outputs = train_y.shape[1]
        self.gps = nn.ModuleList()
        self.likelihoods = nn.ModuleList()

        ard_dims = train_x.shape[1] if use_ard else None
        for i in range(self.n_outputs):
            likelihood = GaussianLikelihood(noise_constraint=Interval(5e-4, 0.2)).to(
                device=train_x.device, dtype=train_y.dtype
            )
            self.likelihoods.append(likelihood)
            gp = Gaussian_Process(
                train_x=train_x,
                train_y=train_y[:, i],
                likelihood=likelihood,
                lengthscale_constraint=lengthscale_constraint,
                outputscale_constraint=outputscale_constraint,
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
    assert train_x.ndim == 2 and train_y.ndim == 2
    assert train_x.shape[0] == train_y.shape[0]

    hypers = hypers or {}
    lengthscale_constraint = Interval(0.005, 2.0) if use_ard else Interval(0.005, math.sqrt(train_x.shape[1]))
    outputscale_constraint = Interval(0.05, 20.0)

    model = MultiGaussianProcess(
        train_x=train_x,
        train_y=train_y,
        use_ard=use_ard,
        lengthscale_constraint=lengthscale_constraint,
        outputscale_constraint=outputscale_constraint,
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
#  LHS Sampler
# =========================
class LatinHypercubeSampler:
    def __init__(self, lb, ub, discrete_indices=None):
        lb = np.array(lb, dtype=np.float64).flatten()
        ub = np.array(ub, dtype=np.float64).flatten()
        assert lb.ndim == 1 and ub.ndim == 1 and len(lb) == len(ub)
        assert np.all(ub > lb)

        self.lb = lb
        self.ub = ub
        self.dim = len(lb)
        self.discrete_indices = discrete_indices or []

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
        return samples


# =========================
#  Pymoo Problem
# =========================
class MyProblem(Problem):
    """
    Objectives:
      f1 = PhaseNoise       minimize, more negative is better
      f2 = -OutputSwing     maximize swing
      f3 = Power            minimize
    Constraints are handled by FoM and final full-PVT validation.
    """
    def __init__(self, model, n_var, xl, xu, n_obj=3, n_constr=0):
        variables = [Real(bounds=(float(xl[i]), float(xu[i]))) for i in range(n_var)]
        super().__init__(n_var=n_var, n_obj=n_obj, n_constr=n_constr,
                         vars=variables, xl=xl, xu=xu)
        self.model = model

    def _evaluate(self, x, out, *args, **kwargs):
        x_torch = torch.from_numpy(x).float()
        mean = self.model(x_torch).detach().numpy()

        pn_mean = mean[:, 0]
        swing_mean = mean[:, 1]
        power_mean = mean[:, 2]

        # Power is placed first because full-PVT failures are dominated by high-VDD power.
        out["F"] = np.column_stack([power_mean, pn_mean, -swing_mean])


def CreatePF(model, n_var, xl, xu):
    problem = MyProblem(model, n_var, xl, xu, n_obj=PERF_DIM, n_constr=0)
    algorithm = NSGA2(pop_size=max(40, n_var))
    res = minimize(problem, algorithm, ("n_gen", 300), seed=1, verbose=False)
    return res.X


# =========================
#  TuRBO for VCO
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
        assert len(lb) == len(ub) == VAR_DIM
        assert np.all(ub > lb)
        assert max_evals > n_init and max_evals >= batch_size

        self.f = f
        self.dim = VAR_DIM
        self.lb = lb
        self.ub = ub
        self.discrete_indices = discrete_indices if discrete_indices is not None else get_discrete_indices()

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
            print(f"Using dtype = {self.dtype} \nUsing device = {self.device}")

        self._restart()

    def _restart(self):
        self._X = []
        self._fX = []
        self.failcount = 0
        self.successcount = 0
        self.length = 0.8

    @staticmethod
    def _score(perfs):
        return np.array(calc_FoM(perfs, tight=False), dtype=np.float64)

    def _adjust_length(self, fX_next):
        if len(self._fX) == 0:
            return

        cur_best = np.max(self._score(self._fX))
        next_best = np.max(self._score(fX_next))

        if next_best > cur_best + 1e-4:
            self.successcount += 1
            self.failcount = 0
        else:
            self.successcount = 0
            self.failcount += 1

        if self.successcount == 3:
            self.length = min(2.0 * self.length, 1.6)
            self.successcount = 0
            print("TuRBO trust region expanded.")
        elif self.failcount == np.ceil(max(4.0 / self.batch_size, self.dim / self.batch_size)):
            self.length /= 2.0
            self.failcount = 0
            print("TuRBO trust region shrunk.")

    def _create_candidates(self, X, fX, length, n_training_steps, hypers, global_region=0):
        assert X.min() >= -1e-12 and X.max() <= 1.0 + 1e-12

        fX_std = np.copy(fX)
        for i in range(PERF_DIM):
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

        # center around best current FoM; tie-breaker: lower power, lower phase noise, higher swing
        scores = self._score(fX)
        idxs = np.where(scores == np.max(scores))[0]
        if len(idxs) > 1:
            idxs = sorted(idxs, key=lambda i: (fX[i, 2], fX[i, 0], -fX[i, 1]))
            best_idx = idxs[0]
        else:
            best_idx = int(np.argmax(scores))
        x_center = X[best_idx, :]

        # average ARD lengthscales over all GP outputs
        lengthscales = []
        for i in range(PERF_DIM):
            lengthscales.append(gp.gps[i].covar_module.base_kernel.lengthscale.cpu().detach().numpy().ravel())
        weights = np.mean(np.vstack(lengthscales), axis=0)
        weights = weights / np.mean(weights)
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
                best_fom = np.max(self._score(self._fX))
                print(f"{self.n_evals}) Restarting with best FoM = {best_fom:.4f}")

            self._restart()

            X_init = sampler.sample(self.n_init)
            X_init = np.array([round_discrete(x) for x in X_init])
            fX_init = np.array([self.f(TYPICAL_CORNER, x) for x in X_init], dtype=np.float64)

            if not any(not is_invalid_perf(p) for p in fX_init):
                raise RuntimeError(
                    "All TuRBO initial samples produced invalid VCO metrics. "
                    "Optimization is stopped because a GP cannot learn from identical "
                    "failed simulations. Inspect vco_sim_runtime/runs logs first."
                )

            self.n_evals += self.n_init
            self._X = deepcopy(X_init)
            self._fX = deepcopy(fX_init)
            self.X = np.vstack((self.X, deepcopy(X_init)))
            self.fX = np.vstack((self.fX, deepcopy(fX_init)))

            if self.verbose:
                print(f"Starting from best FoM = {np.max(self._score(self._fX)):.4f}")

            while self.n_evals < self.max_evals and self.length >= 0.5 ** 7:
                X_unit = sampler.to_unit_cube(deepcopy(self._X))
                fX_current = deepcopy(self._fX)

                X_cand, _ = self._create_candidates(
                    X_unit, fX_current, self.length, self.n_training_steps, {}, self.global_region
                )

                np.random.shuffle(X_cand)
                X_next = X_cand[: self.batch_size]

                X_next = sampler.from_unit_cube(X_next)
                X_next = np.array([round_discrete(x) for x in X_next])

                fX_next = np.array([self.f(TYPICAL_CORNER, x) for x in X_next], dtype=np.float64)

                self._adjust_length(fX_next)

                self.n_evals += self.batch_size
                self._X = np.vstack((self._X, X_next))
                self._fX = np.vstack((self._fX, fX_next))
                self.X = np.vstack((self.X, deepcopy(X_next)))
                self.fX = np.vstack((self.fX, deepcopy(fX_next)))

                if self.verbose:
                    print(f"{self.n_evals}) latest={fX_next.tolist()}, best FoM={np.max(self._score(self.fX)):.4f}")

            best_idx = int(np.argmax(self._score(self.fX)))
            print(f"TuRBO done. Best idx={best_idx}, perf={self.fX[best_idx].tolist()}, FoM={self._score(self.fX)[best_idx]:.4f}")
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
        """Worst PaperScore among the most recently sampled PVT corners."""
        scores = []
        for i in range(self.corner_num):
            p = history[i].last_sample[2]
            scores.append(compute_paper_score_single(p))
        return float(np.min(scores)) if scores else 0.0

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
#  PVT corners & corner reduction
# =========================
def generate_PVT_conbination_vco():
    corners = []
    for i in PROCESS_IDS:
        for j in VDD_IDS:
            for k in TEMP_IDS:
                corners.append(f"{i}{j}{k}")
    return corners


# VDD=2.0V corners repeatedly caused power failures in full-PVT checks.
# Rotate these into every reduced-corner batch so RL cannot ignore high-power PVTs.
HIGH_POWER_CORNER_STRS = [
    "020", "021", "120", "121", "220", "221", "320", "321", "420", "421"
]


def inject_power_focus_corners(reduced, corners, max_size, rl_iter, mandatory_slots=3):
    """
    Keep K-means corner reduction, but force several high-VDD corners into each
    reduced set. The exact high-VDD corners rotate with rl_iter to cover all
    process/temp cases without increasing the per-iteration simulation budget.
    """
    reduced = list(dict.fromkeys(int(x) for x in reduced))
    high_ids = [corners.index(c) for c in HIGH_POWER_CORNER_STRS if c in corners]
    if not high_ids or max_size <= 0:
        return reduced[:max_size]

    slots = min(mandatory_slots, max_size, len(high_ids))
    start = (rl_iter * slots) % len(high_ids)
    chosen = [high_ids[(start + i) % len(high_ids)] for i in range(slots)]

    merged = []
    for cid in chosen + reduced:
        if cid not in merged:
            merged.append(cid)
        if len(merged) >= max_size:
            break
    return merged


def get_state(corner_str):
    i = int(corner_str[0])
    j = int(corner_str[1])
    k = int(corner_str[2])

    onehot = [1.0 if idx == i else 0.0 for idx in PROCESS_IDS]
    v = VDD_VALUES[j]
    t = TEMP_VALUES[k]

    v_norm = (v - min(VDD_VALUES.values())) / (max(VDD_VALUES.values()) - min(VDD_VALUES.values()) + 1e-12)
    t_norm = (t - min(TEMP_VALUES.values())) / (max(TEMP_VALUES.values()) - min(TEMP_VALUES.values()) + 1e-12)
    return onehot + [v_norm, t_norm]  # 7-dim


def K_means_cluster(agent, cluster_num, corners):
    last_sample_output = []
    last_sample_fom = []
    constraints = cons_loose
    corner_num = len(corners)

    for i in range(agent.corner_num):
        if agent.history[i].last_sample is None:
            return list(range(min(cluster_num, corner_num)))

        _, r, p = agent.history[i].last_sample
        p_dict = dict(zip(perf_names, p))

        data = []
        for para in constraints:
            C, dir_ = constraints[para]
            Fv = float(p_dict[para])
            denom = max(abs(Fv), abs(C), 1e-6)
            if dir_ == 0:  # >=
                tmp = min((Fv - C) / denom, 0.0)
            else:          # <=
                tmp = min((C - Fv) / denom, 0.0)
            data.append(tmp)

        last_sample_output.append(data)
        last_sample_fom.append(r)

    if cluster_num >= agent.corner_num:
        return list(range(agent.corner_num))

    ind = list(range(agent.corner_num))
    random.shuffle(ind)

    last_sample_output = np.array(last_sample_output, dtype=np.float64)
    last_sample_fom = np.array(last_sample_fom, dtype=np.float64)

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
                ind_tmp = np.random.randint(0, agent.corner_num, max(1, agent.corner_num // 2))
            centers[i] = np.mean(last_sample_output[ind_tmp], axis=0)

    min_fom = [float("inf")] * cluster_num
    min_corner = [-1] * cluster_num
    for i in range(agent.corner_num):
        c = clusters[i]
        if last_sample_fom[i] < min_fom[c]:
            min_fom[c] = last_sample_fom[i]
            min_corner[c] = i

    min_corner = [c for c in min_corner if c != -1]
    print("\nReduced Corner Set:", min_corner)
    return min_corner


# =========================
#  Result logging -- Comparator-compatible final-candidate format
# =========================
RESULT_COLUMNS = [
    "Candidate_Index", "Seed",
    "PVT_Corner_Base", "PVT_Corner_Effective",
    "VDD_Code", "VDD_V", "Temp_Code", "Temp_C",
    "PhaseNoise_dBc_per_Hz", "OutputSwing_Vpp", "Power_mW",
    "FoM_Loose", "Total_Simulations", "Run_Time_seconds", "Action_Raw",
]

SUMMARY_COLUMNS = [
    "Seed", "Best_Min_PaperScore", "Best_Worst_PhaseNoise_dBc_per_Hz",
    "Best_Min_OutputSwing_Vpp", "Best_Worst_Power_mW",
    "Total_Simulations", "Run_Time_seconds", "Result_File",
]


def write_result_rows(result_file_csv, rows):
    """Write only the current best feasible full-PVT candidate, as Comparator does."""
    df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    df.to_csv(result_file_csv, index=False)


def make_result_row(candidate_index, seed, corner_str, perf, fom_loose,
                    runtime, simulation_count, design):
    return {
        "Candidate_Index": candidate_index,
        "Seed": seed,
        "PVT_Corner_Base": corner_str,
        # VCO has no VDD action override; effective corner equals base corner.
        "PVT_Corner_Effective": corner_str,
        "VDD_Code": int(corner_str[1]),
        "VDD_V": VDD_VALUES[int(corner_str[1])],
        "Temp_Code": int(corner_str[2]),
        "Temp_C": TEMP_VALUES[int(corner_str[2])],
        "PhaseNoise_dBc_per_Hz": float(perf[0]),
        "OutputSwing_Vpp": float(perf[1]),
        "Power_mW": float(perf[2]),
        "FoM_Loose": float(fom_loose),
        "Total_Simulations": int(simulation_count),
        "Run_Time_seconds": float(runtime),
        "Action_Raw": np.array(design, dtype=np.float64).tolist(),
    }


# =========================
#  Main
# =========================
def main(
    num_seeds=10,
    n_init=20,
    max_evals=100,
    max_rl_iters=1500,
    output_dir="/home/wjfan/PVT_demo/Baseline/PVTSizing_results_vco",
    fom_output_dir="/home/wjfan/PVT_demo/Baseline/PVTSizing_vco_Fom",
    warm_start_top_k=20,
    reduced_corner_num=5,
    max_workers=1,
):
    lb, ub = get_bounds_vco()
    discrete = get_discrete_indices()

    corners = generate_PVT_conbination_vco()
    corner_num = len(corners)
    corner_to_id = {c: i for i, c in enumerate(corners)}
    typical_state_list = get_state(TYPICAL_CORNER)

    print("VCO PVTSizing")
    print("VAR_DIM:", VAR_DIM)
    print("Corners:", corner_num, corners)
    print("Typical corner:", TYPICAL_CORNER, "state:", typical_state_list)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(fom_output_dir).mkdir(parents=True, exist_ok=True)

    summary_csv = os.path.join(output_dir, "summary_all_seeds.csv")
    if not os.path.exists(summary_csv):
        pd.DataFrame(columns=SUMMARY_COLUMNS).to_csv(summary_csv, index=False)

    # Prevent thousands of invalid zero-valued simulations from being mistaken for
    # an optimization plateau. This run is a simulator health check, not a training sample.
    preflight_vco_simulator()

    for seed in range(7,8):
        print(f"\n=== Running VCO PVTSizing seed={seed} ===")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        start_time = time.time()
        simulation_count = 0

        result_file_csv = os.path.join(output_dir, f"seed_{seed}_vco_results.csv")
        best_file_pkl = os.path.join(output_dir, f"seed_{seed}_best_vco.pkl")
        # As in Comparator: result CSV contains only accepted best full-PVT designs,
        # not warm-start/reduced-corner training samples.
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(result_file_csv, index=False)

        # ---------- Formula FoM record: write from the first actual optimization simulation ----------
        fom_record_file = os.path.join(fom_output_dir, f"seed_{seed}_vco_fom_record.csv")
        candidate_summary_file = os.path.join(fom_output_dir, f"seed_{seed}_vco_candidate_summary.csv")
        fom_record_columns = [
            "Simulation_Count", "Stage", "RL_Iter", "Candidate_Index",
            "Corner_ID", "PVT_Corner", "Process_ID", "VDD_ID", "VDD_V",
            "Temp_ID", "Temp_C",
            "PhaseNoise_dBc_per_Hz", "OutputSwing_Vpp", "Power_mW",
            "s_pn", "s_sw", "s_pw", "FoM", "Best_FoM",
            "Constraint_FoM_Loose", "Constraint_Satisfied", "Valid_Simulation",
            "Run_Time_seconds", "Design_Vector"
        ]
        pd.DataFrame(columns=fom_record_columns).to_csv(fom_record_file, index=False)

        candidate_summary_columns = [
            "Stage", "RL_Iter", "Candidate_Index", "Simulation_Count_End",
            "Num_Corners", "Corner_IDs", "PVT_Corners",
            "Min_PaperScore", "Mean_PaperScore", "Best_Min_PaperScore",
            "Loose_Satisfied_Count", "Tight_Satisfied_Count",
            "All_Loose_Satisfied", "All_Tight_Satisfied",
            "Worst_PhaseNoise_dBc_per_Hz", "Min_OutputSwing_Vpp", "Worst_Power_mW",
            "Power_Violation_Count", "HighVDD_Worst_Power_mW", "HighVDD_Satisfied_Count",
            "Trigger_Full_PVT", "Trigger_Reason", "Full_PVT_Ran",
            "Full_PVT_Satisfied", "Run_Time_seconds", "Design_Vector"
        ]
        pd.DataFrame(columns=candidate_summary_columns).to_csv(candidate_summary_file, index=False)

        # Best_FoM is the best single-corner PaperScore.
        # Best_Min_PaperScore in candidate_summary_file is the useful design-level progress metric.
        best_fom_state = {"best_fom": -float("inf")}
        best_candidate_state = {"best_min_score": -float("inf")}

        def record_formula_fom(stage, perf, design, corner_str, rl_iter=-1,
                               candidate_index=-1, corner_id=-1):
            """Record one actual simulator invocation using the PaperScore formula."""
            nonlocal simulation_count
            simulation_count += 1

            comp = compute_paper_score_components(perf)
            paper_score = comp["paper_score"]
            best_fom_state["best_fom"] = max(best_fom_state["best_fom"], paper_score)
            constraint_fom = calc_constraint_FoM([perf], tight=False)[0]

            row = {
                "Simulation_Count": simulation_count,
                "Stage": stage,
                "RL_Iter": rl_iter,
                "Candidate_Index": candidate_index,
                "Corner_ID": corner_id,
                "PVT_Corner": corner_str,
                "Process_ID": int(corner_str[0]),
                "VDD_ID": int(corner_str[1]),
                "VDD_V": VDD_VALUES[int(corner_str[1])],
                "Temp_ID": int(corner_str[2]),
                "Temp_C": TEMP_VALUES[int(corner_str[2])],
                "PhaseNoise_dBc_per_Hz": float(perf[0]),
                "OutputSwing_Vpp": float(perf[1]),
                "Power_mW": float(perf[2]),
                "s_pn": comp["s_pn"],
                "s_sw": comp["s_sw"],
                "s_pw": comp["s_pw"],
                "FoM": paper_score,
                "Best_FoM": best_fom_state["best_fom"],
                "Constraint_FoM_Loose": float(constraint_fom),
                "Constraint_Satisfied": bool(is_vco_satisfied(perf)),
                "Valid_Simulation": bool(comp["valid"]),
                "Run_Time_seconds": float(time.time() - start_time),
                "Design_Vector": np.array(design, dtype=np.float64).tolist(),
            }
            pd.DataFrame([row], columns=fom_record_columns).to_csv(
                fom_record_file, mode="a", header=False, index=False
            )
            return paper_score

        def record_candidate_summary(stage, perfs, design, corner_ids, corner_strs,
                                     rl_iter=-1, candidate_index=-1,
                                     trigger_full=False, trigger_reason="",
                                     full_pvt_ran=False, full_pvt_satisfied=False):
            """Record design-level progress. This avoids the single-corner Best_FoM saturation problem."""
            if len(perfs) == 0:
                return 0.0

            paper_scores = [compute_paper_score_single(p) for p in perfs]
            loose_flags = [is_vco_satisfied(p, cons_loose) for p in perfs]
            tight_flags = [is_vco_satisfied(p, cons_tight) for p in perfs]
            min_score = float(np.min(paper_scores))
            mean_score = float(np.mean(paper_scores))
            best_candidate_state["best_min_score"] = max(
                best_candidate_state["best_min_score"], min_score
            )

            power_violation_count = int(np.sum([not is_invalid_perf(p) and float(p[2]) > cons_loose["Power"][0] for p in perfs]))
            high_vdd_indices = [ii for ii, c in enumerate(corner_strs) if str(c)[1] == "2"]
            if high_vdd_indices:
                high_vdd_powers = [float(perfs[ii][2]) for ii in high_vdd_indices]
                high_vdd_flags = [is_vco_satisfied(perfs[ii], cons_loose) for ii in high_vdd_indices]
                high_vdd_worst_power = float(np.max(high_vdd_powers))
                high_vdd_satisfied_count = int(np.sum(high_vdd_flags))
            else:
                high_vdd_worst_power = float("nan")
                high_vdd_satisfied_count = 0

            row = {
                "Stage": stage,
                "RL_Iter": rl_iter,
                "Candidate_Index": candidate_index,
                "Simulation_Count_End": simulation_count,
                "Num_Corners": len(perfs),
                "Corner_IDs": list(map(int, corner_ids)),
                "PVT_Corners": list(corner_strs),
                "Min_PaperScore": min_score,
                "Mean_PaperScore": mean_score,
                "Best_Min_PaperScore": best_candidate_state["best_min_score"],
                "Loose_Satisfied_Count": int(np.sum(loose_flags)),
                "Tight_Satisfied_Count": int(np.sum(tight_flags)),
                "All_Loose_Satisfied": bool(all(loose_flags)),
                "All_Tight_Satisfied": bool(all(tight_flags)),
                "Worst_PhaseNoise_dBc_per_Hz": float(np.max([p[0] for p in perfs])),
                "Min_OutputSwing_Vpp": float(np.min([p[1] for p in perfs])),
                "Worst_Power_mW": float(np.max([p[2] for p in perfs])),
                "Power_Violation_Count": power_violation_count,
                "HighVDD_Worst_Power_mW": high_vdd_worst_power,
                "HighVDD_Satisfied_Count": high_vdd_satisfied_count,
                "Trigger_Full_PVT": bool(trigger_full),
                "Trigger_Reason": trigger_reason,
                "Full_PVT_Ran": bool(full_pvt_ran),
                "Full_PVT_Satisfied": bool(full_pvt_satisfied),
                "Run_Time_seconds": float(time.time() - start_time),
                "Design_Vector": np.array(design, dtype=np.float64).tolist(),
            }
            pd.DataFrame([row], columns=candidate_summary_columns).to_csv(
                candidate_summary_file, mode="a", header=False, index=False
            )
            return min_score

        def simulate_function_vco_logged(corner_str, action_wlf):
            """TuRBO simulator wrapper so FoM recording starts from simulation #1."""
            perf = simulate_function_vco(corner_str, action_wlf)
            record_formula_fom(
                stage="TURBO", perf=perf, design=action_wlf,
                corner_str=corner_str, rl_iter=-1, candidate_index=-1,
                corner_id=corner_to_id.get(corner_str, -1)
            )
            return perf

        best_design = None
        best_full_perfs = None
        best_min_paper_score = -float("inf")
        best_power = float("inf")
        candidate_index = 0

        # ---------- TuRBO ----------
        turbo_file = os.path.join(output_dir, f"turbo_seed_{seed}_vco_X_fX.pkl")
        use_turbo_cache = False
        if os.path.exists(turbo_file):
            print(f"Checking existing TuRBO results from {turbo_file}")
            with open(turbo_file, "rb") as f:
                data = pickle.load(f)
            cached_X = data["X"]
            cached_fX = data["fX"]
            if any(not is_invalid_perf(p) for p in cached_fX):
                X_turbo, fX_turbo = cached_X, cached_fX
                use_turbo_cache = True
                print("Valid TuRBO cache loaded; cached points are not counted as new simulations.")
            else:
                invalid_name = turbo_file + ".invalid_zero_metrics"
                os.replace(turbo_file, invalid_name)
                print(f"Ignoring invalid all-zero TuRBO cache; moved to {invalid_name}")

        if not use_turbo_cache:
            turbo = Turbo1_new(
                f=simulate_function_vco_logged,
                lb=lb,
                ub=ub,
                n_init=n_init,
                max_evals=max_evals,
                batch_size=1,
                verbose=True,
                use_ard=True,
                device=device,
                dtype="float64",
                discrete_indices=discrete,
            )
            X_turbo, fX_turbo = turbo.optimize()
            with open(turbo_file, "wb") as f:
                pickle.dump({"X": X_turbo, "fX": fX_turbo}, f)
            print(f"TuRBO results saved to {turbo_file}")

        # ---------- RL warm start ----------
        print("Starting RL Phase...")
        agent = Agent(
            state_dim=7,
            action_dim=VAR_DIM,
            action_lb=lb,
            action_ub=ub,
            action_unit=np.ones(VAR_DIM),
            perf_names=perf_names,
            cons_tight=cons_tight,
            corner_num=corner_num,
            typical_state=typical_state_list,
            training_iters_per_epi=3,
            updating_batchsize=16,
            capacity=10000,
        )
        agent.network_init()

        typical_foms = np.array([calc_FoM([p], tight=False)[0] for p in fX_turbo], dtype=np.float64)
        typical_power = np.array([p[2] for p in fX_turbo], dtype=np.float64)
        top_k = min(warm_start_top_k, len(X_turbo))
        # Higher reward first; if tied, lower typical-corner power first.
        top_idxs = np.lexsort((typical_power, -typical_foms))[:top_k]
        initial_designs = X_turbo[top_idxs]

        print(f"Selected top {top_k} TuRBO designs for warm start: {top_idxs.tolist()}")

        for di, des in enumerate(initial_designs):
            action_raw = round_discrete(des)
            warm_perfs = []

            # Warm-start all PVT corners; training traces go only to the FoM file.
            for c_str in corners:
                c_id = corner_to_id[c_str]
                perf = simulate_function_vco(c_str, action_raw)
                warm_perfs.append(perf)
                record_formula_fom(
                    stage="WARM_START", perf=perf, design=action_raw,
                    corner_str=c_str, rl_iter=-1, candidate_index=di + 1,
                    corner_id=c_id
                )
                fom_tight = calc_FoM([perf], tight=True)[0]

                state_np = np.array(get_state(c_str))
                action_norm_np = agent.encode_action(
                    torch.tensor(action_raw, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()

                reward_np = np.array([fom_tight])
                done = 1 if is_vco_satisfied(perf) else 0

                agent.memory[c_id].push((state_np, action_norm_np, reward_np, perf, done))
                agent.history[c_id].push([action_raw], [fom_tight], [perf])
                agent.history[c_id].last_sample = (action_raw, fom_tight, perf)

            record_candidate_summary(
                stage="WARM_START_SUMMARY",
                perfs=warm_perfs,
                design=action_raw,
                corner_ids=list(range(corner_num)),
                corner_strs=corners,
                rl_iter=-1,
                candidate_index=di + 1,
                full_pvt_ran=True,
                full_pvt_satisfied=all(is_vco_satisfied(p) for p in warm_perfs),
            )

            # Keep result CSV reserved for accepted full-PVT candidates only.
            print(f"Warm-start design {di + 1}/{len(initial_designs)} done.")

        all_ids = list(range(corner_num))
        agent.update(all_ids)
        print("Warm start finished.")

        # ---------- RL iterations ----------
        B = min(reduced_corner_num, corner_num)
        workers = max_workers if max_workers is not None else B

        # Full-PVT trigger policy:
        # The previous version required all reduced corners to satisfy tight constraints.
        # In seed 1 this never happened, so FULL_PVT was never reached. Now we still
        # trigger immediately when tight constraints pass, but also verify promising
        # designs when their reduced-corner worst PaperScore improves enough.
        FULL_TRIGGER_MIN_REDUCED_SCORE = 0.70
        FULL_TRIGGER_IMPROVE_EPS = 0.01
        FULL_PVT_PERIOD = 250
        FULL_TRIGGER_PERIODIC_MIN_SCORE = 0.65
        # Avoid spending full-PVT checks on candidates that are already clearly over-power
        # on the reduced high-VDD set.
        FULL_TRIGGER_MAX_REDUCED_POWER = 3.15
        FULL_TRIGGER_PERIODIC_MAX_POWER = 3.35
        MAX_FULL_PVT_CHECKS = 30
        full_pvt_checks = 0
        best_reduced_min_score_for_trigger = -float("inf")

        for rl_iter in range(max_rl_iters):
            print(f"\nRL Iter {rl_iter + 1}/{max_rl_iters}")

            reduced = K_means_cluster(agent, B, corners)
            reduced = inject_power_focus_corners(reduced, corners, B, rl_iter, mandatory_slots=3)
            if len(reduced) == 0:
                print("No reduced corners, skipping.")
                continue
            print("Power-aware Reduced Corner Set:", reduced, [corners[r] for r in reduced])

            states = [np.array(get_state(corners[r])) for r in reduced]
            actions_norm = [agent.select_action(s).cpu().numpy().flatten() for s in states]
            actions_raw = [
                round_discrete(agent.decode_action(torch.tensor(an, dtype=torch.float32, device=device)).cpu().numpy().flatten())
                for an in actions_norm
            ]

            # Critic-assisted pruning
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
            sel_raw = actions_raw[sel_ii]

            prev_last_foms = [agent.history[rr].last_sample[1] for rr in reduced]
            prev_last_pred = [last_pred_foms_all[rr] for rr in reduced]

            # Parallel simulate reduced corners
            sample_start = time.time()
            tasks = [(rr, corners[rr], sel_raw.copy(), True) for rr in reduced]

            simulation_results = []
            with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as executor:
                future_to_order = {executor.submit(simulate_corner_task_vco, task): jj for jj, task in enumerate(tasks)}
                for future in as_completed(future_to_order):
                    simulation_results.append(future.result())

            simulation_results.sort(key=lambda x: reduced.index(x[0]))

            sample_foms_tight = []
            reduced_perfs = []
            for corner_id, perf, fom_tight in simulation_results:
                record_formula_fom(
                    stage="RL_REDUCED", perf=perf, design=sel_raw,
                    corner_str=corners[corner_id], rl_iter=rl_iter + 1,
                    candidate_index=rl_iter + 1, corner_id=corner_id
                )
                sample_foms_tight.append(fom_tight)
                reduced_perfs.append(perf)

                state_np = np.array(get_state(corners[corner_id]))
                action_norm_np = agent.encode_action(
                    torch.tensor(sel_raw, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                reward_np = np.array([fom_tight])

                agent.memory[corner_id].push((state_np, action_norm_np, reward_np, perf, 0))
                agent.history[corner_id].push([sel_raw], [fom_tight], [perf])
                agent.history[corner_id].last_sample = (sel_raw, fom_tight, perf)

                print(f"Reduced corner {corner_id} {corners[corner_id]}: perf={perf}, FoM_tight={fom_tight}")


            # Reduced-corner samples are optimization history, not result rows.

            sample_time = time.time() - sample_start
            agent.Ts = 0.9 * agent.Ts + 0.1 * (sample_time / 60.0)

            # Update P and PA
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

            reduced_scores = [compute_paper_score_single(p) for p in reduced_perfs]
            reduced_min_score = float(np.min(reduced_scores)) if reduced_scores else 0.0
            reduced_mean_score = float(np.mean(reduced_scores)) if reduced_scores else 0.0
            reduced_loose_count = int(sum(is_vco_satisfied(p, cons_loose) for p in reduced_perfs))
            reduced_tight_count = int(sum(is_vco_satisfied(p, cons_tight) for p in reduced_perfs))
            reduced_max_power = float(np.max([p[2] for p in reduced_perfs])) if reduced_perfs else float("inf")

            all_satisfy_reduced_tight = all(is_vco_satisfied(p, cons_tight) for p in reduced_perfs)
            all_satisfy_reduced_loose = all(is_vco_satisfied(p, cons_loose) for p in reduced_perfs)
            improved_promising = (
                reduced_min_score >= FULL_TRIGGER_MIN_REDUCED_SCORE
                and reduced_max_power <= FULL_TRIGGER_MAX_REDUCED_POWER
                and reduced_min_score > best_reduced_min_score_for_trigger + FULL_TRIGGER_IMPROVE_EPS
            )
            periodic_promising = (
                (rl_iter + 1) % FULL_PVT_PERIOD == 0
                and reduced_min_score >= FULL_TRIGGER_PERIODIC_MIN_SCORE
                and reduced_max_power <= FULL_TRIGGER_PERIODIC_MAX_POWER
            )

            trigger_reason = ""
            if all_satisfy_reduced_tight:
                trigger_reason = "all_reduced_tight_satisfied"
            elif all_satisfy_reduced_loose:
                trigger_reason = "all_reduced_loose_satisfied"
            elif improved_promising:
                trigger_reason = "improved_reduced_min_paperscore"
            elif periodic_promising:
                trigger_reason = "periodic_promising_check"

            should_run_full_pvt = bool(trigger_reason) and (full_pvt_checks < MAX_FULL_PVT_CHECKS)

            if improved_promising:
                best_reduced_min_score_for_trigger = max(
                    best_reduced_min_score_for_trigger,
                    reduced_min_score
                )

            record_candidate_summary(
                stage="RL_REDUCED_SUMMARY",
                perfs=reduced_perfs,
                design=sel_raw,
                corner_ids=reduced,
                corner_strs=[corners[r] for r in reduced],
                rl_iter=rl_iter + 1,
                candidate_index=rl_iter + 1,
                trigger_full=should_run_full_pvt,
                trigger_reason=trigger_reason,
            )

            print(
                f"Reduced summary: min_score={reduced_min_score:.4f}, "
                f"mean_score={reduced_mean_score:.4f}, "
                f"loose={reduced_loose_count}/{len(reduced_perfs)}, "
                f"tight={reduced_tight_count}/{len(reduced_perfs)}, "
                f"max_power={reduced_max_power:.4f}mW, "
                f"trigger={should_run_full_pvt} ({trigger_reason})"
            )

            if should_run_full_pvt:
                full_pvt_checks += 1
                print(f"Running full PVT verification: {trigger_reason}")
                full_start = time.time()
                full_perfs = []
                full_foms = []
                full_paper_scores = []
                full_rows = []
                candidate_index += 1

                for cc, c_str in enumerate(corners):
                    perf = simulate_function_vco(c_str, sel_raw)
                    record_formula_fom(
                        stage="FULL_PVT", perf=perf, design=sel_raw,
                        corner_str=c_str, rl_iter=rl_iter + 1,
                        candidate_index=candidate_index, corner_id=cc
                    )
                    fom_loose = calc_constraint_FoM([perf], tight=False)[0]
                    full_perfs.append(perf)
                    full_foms.append(fom_loose)
                    full_paper_scores.append(compute_paper_score_single(perf))

                    state_np = np.array(get_state(c_str))
                    action_norm_np = agent.encode_action(
                        torch.tensor(sel_raw, dtype=torch.float32, device=device)
                    ).cpu().numpy().flatten()
                    fom_reward = calc_FoM([perf], tight=False)[0]
                    reward_np = np.array([fom_reward])
                    done = 1 if is_vco_satisfied(perf) else 0

                    agent.memory[cc].push((state_np, action_norm_np, reward_np, perf, done))
                    agent.history[cc].push([sel_raw], [fom_reward], [perf])
                    agent.history[cc].last_sample = (sel_raw, fom_reward, perf)

                    print(f"Full PVT corner {cc} {c_str}: perf={perf}, FoM={fom_loose}")

                    full_rows.append(make_result_row(
                        candidate_index=candidate_index,
                        seed=seed,
                        corner_str=c_str,
                        perf=perf,
                        fom_loose=fom_loose,
                        runtime=time.time() - start_time,
                        simulation_count=simulation_count,
                        design=sel_raw,
                    ))

                full_time = time.time() - full_start
                agent.Ts = 0.9 * agent.Ts + 0.1 * (full_time / 60.0)

                all_satisfy_vco = all(is_vco_satisfied(p) for p in full_perfs)
                max_power = float(np.max([p[2] for p in full_perfs])) if full_perfs else float("inf")
                worst_pn = float(np.max([p[0] for p in full_perfs])) if full_perfs else float("inf")
                min_swing = float(np.min([p[1] for p in full_perfs])) if full_perfs else 0.0

                min_paper_score = float(np.min(full_paper_scores)) if full_paper_scores else 0.0
                record_candidate_summary(
                    stage="FULL_PVT_SUMMARY",
                    perfs=full_perfs,
                    design=sel_raw,
                    corner_ids=list(range(corner_num)),
                    corner_strs=corners,
                    rl_iter=rl_iter + 1,
                    candidate_index=candidate_index,
                    trigger_full=True,
                    trigger_reason=trigger_reason,
                    full_pvt_ran=True,
                    full_pvt_satisfied=all_satisfy_vco,
                )

                should_save = (
                    all_satisfy_vco and (
                        min_paper_score > best_min_paper_score + 1e-12
                        or (
                            abs(min_paper_score - best_min_paper_score) <= 1e-12
                            and max_power < best_power
                        )
                    )
                )

                if should_save:
                    best_min_paper_score = min_paper_score
                    best_power = max_power
                    best_design = sel_raw.copy()
                    best_full_perfs = np.array(full_perfs, dtype=np.float64)

                    # Comparator-style result: one complete full-PVT candidate only.
                    write_result_rows(result_file_csv, full_rows)

                    best_data = {
                        "seed": seed,
                        "best_design": best_design,
                        "best_full_perfs": best_full_perfs,
                        "best_min_paper_score": best_min_paper_score,
                        "max_power_mw": max_power,
                        "worst_phase_noise_db": worst_pn,
                        "min_output_swing_vpp": min_swing,
                        "runtime_sec": time.time() - start_time,
                        "simulation_count": simulation_count,
                    }
                    with open(best_file_pkl, "wb") as f:
                        pickle.dump(best_data, f)

                    try:
                        summary_df = pd.read_csv(summary_csv)
                    except Exception:
                        summary_df = pd.DataFrame(columns=SUMMARY_COLUMNS)
                    summary_df = pd.concat([summary_df, pd.DataFrame([{
                        "Seed": seed,
                        "Best_Min_PaperScore": best_min_paper_score,
                        "Best_Worst_PhaseNoise_dBc_per_Hz": worst_pn,
                        "Best_Min_OutputSwing_Vpp": min_swing,
                        "Best_Worst_Power_mW": max_power,
                        "Total_Simulations": simulation_count,
                        "Run_Time_seconds": time.time() - start_time,
                        "Result_File": result_file_csv,
                    }])], ignore_index=True)
                    summary_df.to_csv(summary_csv, index=False)
                    print(f"Updated best feasible VCO design and Comparator-style CSV: {result_file_csv}")

                if all_satisfy_vco:
                    print(
                        f"RL Success at iter {rl_iter + 1}. "
                        "All VCO constraints passed on the full PVT set."
                    )
                    break

            # Update actor/critic networks
            upd_start = time.time()
            agent.update(reduced)
            upd_time = time.time() - upd_start
            agent.Tu = 0.9 * agent.Tu + 0.1 * (upd_time / 60.0)

            overall_fom = agent.FoM_opt_res_real(agent.history)
            print(f"Worst latest PaperScore across PVT corners: {overall_fom}")

        total_runtime = time.time() - start_time
        print(f"Seed {seed} finished. total runtime = {total_runtime:.2f}s, simulation_count={simulation_count}")
        print(f"Result CSV: {result_file_csv}")
        print(f"Formula FoM trace CSV: {fom_record_file}")
        print(f"Candidate-level FoM summary CSV: {candidate_summary_file}")


if __name__ == "__main__":
    main(num_seeds=1)
