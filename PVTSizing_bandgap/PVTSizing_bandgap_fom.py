import math
import os
import sys
from copy import deepcopy
import gpytorch
import numpy as np
import time
import gym
import torch
import torch.nn as nn
import torch.nn.functional as F 
import torch.optim as optim
from torch.distributions import Normal
from tensorboardX import SummaryWriter
from scipy import stats
import torch
from torch.quasirandom import SobolEngine
from gpytorch.constraints import Interval
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import MaternKernel,ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.models import ExactGP
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.problem import ElementwiseProblem
from botorch.acquisition.analytic import ExpectedImprovement, ProbabilityOfImprovement, UpperConfidenceBound
from scipy import stats
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
# 兼容旧服务器布局（若仍把依赖放在 PVT_demo 下）
sys.path.append("/home/wjtemp/PVT_demo/simulator")
sys.path.append("/home/wjtemp/PVT_demo/bound_generate")
from generate_bandgap import generate_initial_bounds_bandgap
from pvtf_bandgap_final import pvtf_bandgap_circuit
import math
from pathlib import Path
from botorch.models import MixedSingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from gpytorch.constraints.constraints import Interval
from gpytorch.likelihoods import GaussianLikelihood
from pymoo.core.mixed import MixedVariableGA
from pymoo.optimize import minimize
from pymoo.core.problem import Problem
from pymoo.core.variable import Real, Integer
from typing import Optional, Dict, Any, List
import pickle
import random
from itertools import accumulate
import atexit
import csv

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

import multiprocessing

FINGER_RANGE = [1, 30]  # finger range
EMBED_DIM = 8           # embedding dimension
CONT_PER_TRANS = 2      # W, L
DISC_PER_TRANS = 1      # f

# 从 generate_initial_bounds_bandgap() 动态推导电路参数（兼容不同版本的 bounds）
def _derive_circuit_params():
    _bounds = generate_initial_bounds_bandgap()
    _lb_raw = np.array([b[0] for b in _bounds[1:]], dtype=float)  # 去掉 VDD
    _ub_raw = np.array([b[1] for b in _bounds[1:]], dtype=float)
    _dim = int(_lb_raw.shape[0])

    # 检测 CONT_EXTRA：找到第一个 finger 信号 (边界为 [1,30])
    _cont_extra = 3  # fallback
    for i in range(_dim):
        lo, hi = _lb_raw[i], _ub_raw[i]
        if abs(lo - FINGER_RANGE[0]) < 0.5 and abs(hi - FINGER_RANGE[1]) < 0.5:
            _cont_extra = i - 2  # 第一个 finger 前面有 W,L 两个连续参数
            break

    _num_trans = (_dim - _cont_extra) // 3
    _param_cont_dim = _cont_extra + _num_trans * CONT_PER_TRANS
    _param_disc_dim = _num_trans * DISC_PER_TRANS
    _total_var_dim = _param_cont_dim + _param_disc_dim
    # 离散变量索引：每个晶体管的 finger (f) 位置
    _disc = [_cont_extra + 3 * i + 2 for i in range(_num_trans)]

    print(f"[动态推导] TOTAL_VAR_DIM={_total_var_dim}, NUM_TRANSISTORS={_num_trans}, "
          f"CONT_EXTRA={_cont_extra}, PARAM_CONT_DIM={_param_cont_dim}, PARAM_DISC_DIM={_param_disc_dim}")
    print(f"[动态推导] DISCRETE_INDICES={_disc}")
    return _total_var_dim, _num_trans, _cont_extra, _param_cont_dim, _param_disc_dim, _lb_raw, _ub_raw, _disc

TOTAL_VAR_DIM, NUM_TRANSISTORS, CONT_EXTRA, PARAM_CONT_DIM, PARAM_DISC_DIM, _lb_raw, _ub_raw, DISCRETE_INDICES = _derive_circuit_params()

SAVE_DIRECTORY = os.path.join(_THIS_DIR, "initial_sampling", "save_data")
SAVE_DIRECTORY_FOM = os.path.join(_THIS_DIR, "PVTSizing_bandgap_Fom")

specs = {
    'TC': {'max': 150, 'bound': 100, 'weight': -1},
    'PM': {'min': 10, 'bound': 55, 'weight':1},
    'Power': {'max': 2500, 'bound': 1000, 'weight': -1},
    'PSRR': {'min': 10, 'bound': 60, 'weight': 1}
}

FIXED_VDD = 1.80

simulate_function = pvtf_bandgap_circuit

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)

perf_names = ['TC', 'PM', 'Power', 'PSRR']


# 松弛约束（用于最终验证）
cons_loose = {
    'TC': (50, 1),      # ≤ 50 ppm/°C
    'PM': (55, 0),       # ≥ 55 deg
    'Power': (2500, 1),   # ≤ 500 µW
    'PSRR': (60, 0),     # ≥ 60 dB
}

# 紧约束（用于训练，10% 更严格）
cons_tight = {
    'TC': (30, 1),      # ≤ 30 ppm/°C (更严格)
    'PM': (58, 0),       # ≥ 60 deg
    'Power': (1000, 1),   # ≤ 450 µW
    'PSRR': (66, 0),     # ≥ 66 dB
}


CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 1.7, 1: 1.8, 2: 1.9}
TEMP_MAP   = {1:  27}

FOCUS_DIR_MAX = True
FOCUS_METRIC = "PSRR"
def simulate_corner_task(args):
    """
    只负责电路仿真和 FoM 计算，返回纯数据。
    不引用 agent、torch、device 等任何不可 pickle 对象。
    """
    corner_id, corner_str, vdd, design = args
    full_x = np.hstack([vdd, design])
    print(f"full_x:{full_x}")
    perf = simulate_function(corner_str, full_x)
    fom_tight = calc_FoM([perf], tight=True)[0]
    return corner_id, perf, fom_tight


def save_samples(seed, dbx):
    # Save the dbx to a file in the specified directory
    filename = os.path.join(SAVE_DIRECTORY, f"bandgap_dbx_seed_{seed}.pkl")
    with open(filename, 'wb') as f:
        pickle.dump(dbx, f)

def load_samples(seed):
    # Load the dbx from a file in the specified directory if it exists
    filename = os.path.join(SAVE_DIRECTORY, f"bandgap_dbx_seed_{seed}.pkl")
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            dbx = pickle.load(f)
        return dbx
    else:
        return None


def calc_FoM(perf_list, tight=False):
    """计算FoM, perf_list: list of [gain, gbw, pm, power]"""
    if tight:
        cons = cons_tight
    else:
        cons = cons_loose
    foms = []
    for perf in perf_list:
        r = 0.0
        for idx, name in enumerate(perf_names):
            F = perf[idx]
            C, dir_ = cons[name]
            denom = max(F + C, C , 1e-6)
            if dir_ == 0:  # >= min
                r += min((F - C) / denom, 0.0)
            else:  # <= max
                r += min((C - F) / denom, 0.0)
        if r >= 0:
            fom = 0.2
        else:
            fom = r
        foms.append(fom)
    return foms


# ============================================================
# FOM CSV Recording —— 每一次仿真记录 fom + best_fom
# ============================================================
FOM_CSV_COLUMNS = ["simulation_count", "fom", "best_fom"]
FOM_FLUSH_EVERY = 10

_BEST_FOM_PER_SEED: Dict[int, float] = {}
_FOM_CSV_PATH: Dict[int, str] = {}
_FOM_CSV_BUFFER: Dict[int, List[Dict[str, Any]]] = {}
_SEED_SIM_COUNT: Dict[int, int] = {}


def ensure_save_dirs():
    """确保两个输出目录都存在（results + fom）"""
    for d in [SAVE_DIRECTORY, SAVE_DIRECTORY_FOM]:
        try:
            os.makedirs(d, exist_ok=True)
        except PermissionError:
            fallback = os.path.join(os.getcwd(), os.path.basename(d))
            os.makedirs(fallback, exist_ok=True)


def init_seed_csvs(seed: int):
    """为某个 seed 初始化 FOM CSV"""
    ensure_save_dirs()

    fom_path = os.path.join(SAVE_DIRECTORY_FOM, f"seed_{seed}_fom.csv")
    _FOM_CSV_PATH[seed] = fom_path
    _FOM_CSV_BUFFER[seed] = []
    _BEST_FOM_PER_SEED[seed] = float("-inf")
    _SEED_SIM_COUNT[seed] = 0
    with open(fom_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=FOM_CSV_COLUMNS).writeheader()
    print(f"[FOM CSV] seed {seed} → {fom_path}")


def record_fom(seed: int, perf):
    """每发生一次仿真就调用：写入 FOM CSV 一行（使用 tight 约束计算 FoM）"""
    if seed not in _FOM_CSV_PATH:
        init_seed_csvs(seed)

    _SEED_SIM_COUNT[seed] += 1
    sim_count = _SEED_SIM_COUNT[seed]

    fom = calc_FoM([perf], tight=True)[0]
    if not math.isfinite(fom):
        fom = -10.0

    current_best = _BEST_FOM_PER_SEED[seed]
    if fom > current_best:
        _BEST_FOM_PER_SEED[seed] = fom

    row = {
        "simulation_count": sim_count,
        "fom":              round(fom, 6),
        "best_fom":         round(_BEST_FOM_PER_SEED[seed], 6),
    }
    _FOM_CSV_BUFFER[seed].append(row)

    if len(_FOM_CSV_BUFFER[seed]) >= FOM_FLUSH_EVERY:
        _flush_fom_csv(seed)


def _flush_fom_csv(seed: int):
    if seed not in _FOM_CSV_BUFFER or not _FOM_CSV_BUFFER[seed]:
        return
    with open(_FOM_CSV_PATH[seed], "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FOM_CSV_COLUMNS)
        for row in _FOM_CSV_BUFFER[seed]:
            w.writerow(row)
    _FOM_CSV_BUFFER[seed] = []


def get_best_fom_for_seed(seed: int) -> float:
    return _BEST_FOM_PER_SEED.get(seed, float("-inf"))


def get_sim_count(seed: int) -> int:
    return _SEED_SIM_COUNT.get(seed, 0)


def flush_all():
    """退出时全部刷出"""
    for seed in list(_FOM_CSV_BUFFER.keys()):
        _flush_fom_csv(seed)


atexit.register(flush_all)


class Gaussian_Process(ExactGP):
    def __init__(self,train_x,train_y,likelihood,lengthscale_constraint,
                    outputscale_constraint,ard_dims):
        
        super(Gaussian_Process,self).__init__(train_x,train_y,likelihood)
        self.ard_dims = ard_dims
        self.mean_module = ConstantMean()    #常量均值
        base_kernel = MaternKernel(lengthscale_constraint = lengthscale_constraint , ard_num_dims=ard_dims,nu=2.5)  #Matern核
        self.covar_module = ScaleKernel(base_kernel,outputscale_constraint=outputscale_constraint)   #尺度核

    def forward(self,x):
        mean_x = self.mean_module(x) 
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x,covar_x)   #给定输入x，返回后验分布（MultivariateNormal），
                                                    #用于预测均值和协方差。在优化中，用于建模观测数据到性能指标的映射。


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
        # For prediction: return stacked means from likelihood(gp(x))
        means = torch.stack([self.likelihoods[i](self.gps[i](x)).mean for i in range(self.n_outputs)], dim=-1)
        return means


class LatinHypercubeSampler:   #超立方采样
    def __init__(self, lb, ub, discrete_indices=None):
        """
        初始化 Latin Hypercube Sampler，支持混合连续-离散变量。
        
        参数:
        - lb: 下界，一维 NumPy 数组（排除 VDD）。
        - ub: 上界，一维 NumPy 数组（排除 VDD）。
        - discrete_indices: 离散变量的索引列表（可选，默认从 DISCRETE_INDICES 动态获取）。
        """
        assert np.all(lb < ub) and lb.ndim == 1 and ub.ndim == 1, "边界必须为一维数组且 lb < ub。"
        self.lb = lb
        self.ub = ub
        self.dim = len(lb)  # 自动推断维度（54）
        
        # 处理离散索引：默认针对 23 个晶体管的 f（索引从 0 开始，C1/R1/R2 占 0-2，trans1 f at 5 等）
        if discrete_indices is None:
            NUM_TRANSISTORS = 23
            self.discrete_indices = list(DISCRETE_INDICES)
        else:
            self.discrete_indices = discrete_indices
        assert all(0 <= idx < self.dim for idx in self.discrete_indices), "离散索引必须在 [0, dim-1] 内。"
        # 确保 f 的边界为 [1, 30]
        self.finger_lb = np.full(len(self.discrete_indices), 1.0)
        self.finger_ub = np.full(len(self.discrete_indices), 30.0)

    def to_unit_cube(self, x):
        """
        将点从 [lb, ub] 投影到 [0, 1]^d。
        
        参数:
        - x: 输入点，形状为 (n_samples, dim) 的二维 NumPy 数组。
        
        返回:
        - 归一化后的数组。
        """
        assert x.ndim == 2 and x.shape[1] == self.dim, "x 必须为二维数组且维度匹配。"
        xx = (x - self.lb) / (self.ub - self.lb)
        return xx

    def from_unit_cube(self, x):
        """
        将点从 [0, 1]^d 投影到 [lb, ub]。
        
        参数:
        - x: 输入点，形状为 (n_samples, dim) 的二维 NumPy 数组。
        
        返回:
        - 转换后的数组。
        """
        assert x.ndim == 2 and x.shape[1] == self.dim, "x 必须为二维数组且维度匹配。"
        xx = x * (self.ub - self.lb) + self.lb
        return xx

    @staticmethod
    def latin_hypercube(n_pts, dim):
        """
        生成 Latin Hypercube 采样点在 [0, 1]^d 中（连续假设）。
        
        参数:
        - n_pts: 采样点数量。
        - dim: 维度。
        
        返回:
        - 形状为 (n_pts, dim) 的数组。
        """
        X = np.zeros((n_pts, dim))
        centers = (1.0 + 2.0 * np.arange(0.0, n_pts)) / float(2 * n_pts)
        for i in range(dim):
            X[:, i] = centers[np.random.permutation(n_pts)]
        pert = np.random.uniform(-1.0, 1.0, (n_pts, dim)) / float(2 * n_pts)
        X += pert
        return X

    def sample(self, n_pts):
        """
        生成 n_pts 个采样点在 [lb, ub] 中，使用 LHS，并处理离散变量。
        
        返回:
        - 形状为 (n_pts, dim) 的数组（排除 VDD）。
        """
        # 生成单位立方体中的连续采样点
        unit_samples = self.latin_hypercube(n_pts, self.dim)
        samples = self.from_unit_cube(unit_samples)
        # 处理离散变量：四舍五入并剪裁到 [1, 30]
        for i, idx in enumerate(self.discrete_indices):
            samples[:, idx] = np.round(samples[:, idx])
            samples[:, idx] = np.clip(samples[:, idx], self.finger_lb[i], self.finger_ub[i])
        
        print(f"init_samples:{samples}")
        return samples
    

class MyProblem(Problem):   #定义Pymoo多目标优化问题，封装GP代理模型，用于在信任域内搜索Pareto前沿。

    def __init__(self,model,best_obs,n_var,xl,xu,var_types,specs,n_obj=4,n_constr=3):

        """初始化4个目标（n_obj=4）和3个约束（n_constr=3）"""

        variables = [Real(bounds=(xl[i], xu[i])) for i in range(n_var)]
        
        super().__init__(n_var=n_var,n_obj=n_obj,n_constr=n_constr,
                            vars=variables,xl=xl,xu=xu)
        
        self.model = model              #存储GP模型
        self.best_obs = best_obs
        self.var_types = var_types
        self.specs =specs
    
    def _evaluate(self,x,out,*args,**kwargs):
        x_torch = torch.from_numpy(x).float()
        # Modified to handle multi-output GP: predict means directly from forward
        mean = self.model(x_torch).detach().numpy()

        tc_mean = mean[:,0]
        pm_mean = mean[:,1]
        power_mean = mean[:,2]
        psrr_mean = mean[:,3]

        f1 = tc_mean
        f2 = -pm_mean
        f3 = power_mean
        f4 = -psrr_mean

        out["F"] = np.column_stack([f1,f2,f3,f4])
        out["G"] = np.zeros((len(x),3))


def train_gp(train_x, train_y, use_ard, num_steps, hypers={}, discrete_dims=None):
    # Treat all dimensions as continuous (ignore discrete_dims for GP fitting; round during sampling)
    assert train_x.ndim == 2 and train_y.ndim == 2 and train_x.shape[0] == train_y.shape[0]

    noise_constraint = Interval(5e-4, 0.2)
    lengthscale_constraint = Interval(0.005, 2.0) if use_ard else Interval(0.005, math.sqrt(train_x.shape[1]))
    outputscale_constraint = Interval(0.05, 20.0)

    # Instantiate MultiGaussianProcess using Gaussian_Process for each output
    model = MultiGaussianProcess(
        train_x=train_x,
        train_y=train_y,
        use_ard=use_ard,
        lengthscale_constraint=lengthscale_constraint,
        outputscale_constraint=outputscale_constraint,
    )

    # Initialize hypers if available (simplified; assumes no pre-loaded hypers for multi)
    if hypers:
        # Would need to load per sub-model; skipping for simplicity
        pass
    else:
        with torch.no_grad():
            for gp in model.gps:
                gp.likelihood.noise_covar.raw_noise.fill_(0.005)
                # Initialize kernel params
                gp.covar_module.raw_outputscale.fill_(1.0)
                gp.covar_module.base_kernel.raw_lengthscale.fill_(0.5)

    # Create separate MLLs for each output
    mll_list = []
    for i in range(model.n_outputs):
        mll = ExactMarginalLogLikelihood(model.likelihoods[i], model.gps[i])
        mll_list.append(mll)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    
    # Training loop: train all sub-models jointly
    for gp in model.gps:
        gp.train()
    for lik in model.likelihoods:
        lik.train()
    
    for _ in range(num_steps):
        optimizer.zero_grad()
        total_loss = 0.0
        for i in range(model.n_outputs):
            output = model.gps[i](train_x)
            loss_i = -mll_list[i](output, model.train_y[:, i])
            total_loss += loss_i
        total_loss.backward()
        optimizer.step()

    # Eval mode
    for gp in model.gps:
        gp.eval()
    for lik in model.likelihoods:
        lik.eval()
    return model

def CreatePF(model, best_obs, n_var, xl, xu, var_types, specs):
    print(f"创建Pareto前沿")
    # Instantiate with 4 objectives
    problem = MyProblem(model, best_obs, n_var, xl, xu, var_types, specs, n_obj=4, n_constr=3)
    
    # MixedVariableGA for NSGA-II on mixed vars (unchanged)
    algorithm = NSGA2(pop_size=n_var)
    
    res = minimize(problem, algorithm, ('n_gen', 300), seed=1, verbose=False)
    b = res.X  # Pareto front candidates, shape (n_solutions, n_var)
    return b



class Turbo1_new:
    def __init__(
        self,
        f,
        lb,
        ub,
        n_init,
        max_evals,
        specs,
        batch_size=1,
        verbose=True,
        use_ard=True,
        max_cholesky_size=2000,
        n_training_steps=50,
        min_cuda=1024,
        device="cpu",
        dtype="float64",
        discrete_indices=None,
    ):
        assert lb.ndim==1 and ub.ndim==1
        print(f"len_TOTAL_VAR_DIM:{TOTAL_VAR_DIM}")
        assert len(lb) == len(ub) ==TOTAL_VAR_DIM
        assert np.all(ub>lb)
        assert max_evals > n_init and max_evals > batch_size
        assert device in ["cpu","cuda"]
        assert dtype in ['float32','float64']
        if device =='cuda':
            assert torch.cuda.is_available()

        self.f = f
        self.dim = TOTAL_VAR_DIM
        self.lb = lb
        self.ub = ub
        self.discrete_indices = discrete_indices or list(DISCRETE_INDICES)
        self.specs = specs  # Store for multi-obj

        # Settings
        self.n_init = n_init
        self.max_evals = max_evals
        self.n_evals = 0
        self.batch_size = batch_size
        self.verbose = verbose
        self.use_ard = use_ard
        self.max_cholesky_size = max_cholesky_size
        self.n_training_steps = n_training_steps
        self.global_region = 0

        # History
        self.X = np.zeros((0, self.dim))
        self.fX = np.zeros((0, 4))  # Multi-output: (n_evals, 4)

        # Device/Dtype
        self.dtype = torch.float32 if dtype == "float32" else torch.float64
        self.device = torch.device("cuda" if device == "cuda" else "cpu")
        if verbose:
            print(f"Using dtype = {self.dtype} \nUsing device = {self.device}")
            sys.stdout.flush()

        self._restart()

    def _restart(self):
        self._X = []
        self._fX=[]
        self.failcount = 0
        self.successcount = 0
        self.length = 0.8
    
    def _adjust_length(self,fX_next):

        idx = perf_names.index(FOCUS_METRIC)
        if len(self._fX) == 0:
            return 
        
        cur = np.max(self._fX[:idx]) if FOCUS_DIR_MAX else np.min(self._fX[:,idx])
        nxt = np.max(fX_next[:,idx]) if FOCUS_DIR_MAX else np.min(fX_next[:,idx])
        # current_best_power = np.min(self._fX[:,2] if len(self._fX) > 0 else np.inf)
        # next_best_power = np.min(fX_next[:,2])
        if nxt < cur - 1e-3*abs(cur):
            self.successcount+=1
            self.failcount=0
        else:
            self.successcount=0
            self.failcount+=1
        
        if self.successcount==3:
            print(f"长度扩大")
            self.length=min(2.0*self.length,1.6)
            self.successcount=0
        elif self.failcount==np.ceil(max(4.0/self.batch_size,self.dim/self.batch_size)):
            print(f"长度缩小")
            self.length/=2.0
            self.failcount=0
    
    def _create_candidates(self,X,fX,length,n_training_steps,hypers,global_region=0):
        """
        训练GP,
        确认信任域x_center(当前最优功耗点)
        根据GP的长度尺度（ARD权重)和当前的length,定于局部新人区域[lb,ub]
        调用CreatePF在信任域搜索下一批候选点
        """
        assert X.min()>=0.0 and X.max()<=1.0

        fX_std = np.copy(fX)
        for i in range(4):
            mu,sigma = np.mean(fX[:,i]),np.std(fX[:,i])
            sigma = max(sigma,1e-6)
            fX_std[:,i] = (fX[:,i]-mu)/sigma
        
        device,dtype = (torch.device("cpu"),torch.float64) if len(X) <1024 else (self.device,self.dtype)

        with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
            X_torch = torch.tensor(X,dtype=dtype,device=device)
            y_torch = torch.tensor(fX_std,dtype=dtype,device=device)
            gp = train_gp(
                train_x = X_torch,train_y=y_torch,use_ard=self.use_ard,
                num_steps=n_training_steps,hypers=hypers,discrete_dims=self.discrete_indices
            )
            hypers = {k: v.cpu().detach() for k, v in gp.state_dict().items() if 'gps' in k or 'likelihoods' in k}  # Simplified hypers save
        

        idx = perf_names.index(FOCUS_METRIC)  #-->PSRR
        x_center = X[np.argmax(fX[:,idx]),:]
        # For lengthscales, average from first GP (or adjust as needed)
        weights = gp.gps[idx].covar_module.base_kernel.lengthscale.cpu().detach().numpy().ravel()
        weights = weights / weights.mean()
        weights = weights / np.prod(np.power(weights,1.0/len(weights)))

        if global_region == 0:
            lb_tr = np.clip(x_center-weights*length/2.0,0.0,1.0)
            ub_tr = np.clip(x_center+weights*length/2.0,0.0,1.0)
        else:
            lb_tr = np.zeros(self.dim)
            ub_tr = np.ones(self.dim)
        
        best_obs = np.min(fX,axis=0)
        #X_cand = CreatePF(gp,best_ops,self.dim,lb_tr,ub_tr,{'discrete_indices':self.discrete_indices},self.specs)
        X_cand = CreatePF(gp, best_obs, self.dim, lb_tr, ub_tr, {'discrete_indices': self.discrete_indices}, self.specs)
        del X_torch,y_torch,gp
        return X_cand,hypers
    
    def optimize(self):
        sampler = LatinHypercubeSampler(self.lb,self.ub,self.discrete_indices)

        while self.n_evals<self.max_evals:
            if len(self._fX)>0 and self.verbose:
                print(f"{self.n_evals}) Restarting with best Power = {np.min(self._fX[:, 2]):.4f}")
                sys.stdout.flush()
            
            self._restart()

            X_init =sampler.sample(self.n_init)
            vdd_col = np.full((self.n_init,1),FIXED_VDD)
            full_X_init = np.hstack((vdd_col,X_init))
            #full_X_init = np.hstack(np.full((self.n_init,1),FIXED_VDD),X_init)
            fX_init = np.array([self.f("011",full_x) for full_x in full_X_init])
            print(f"y_init:{fX_init}")
            self.n_evals += self.n_init
            self._X = deepcopy(X_init)
            self._fX = deepcopy(fX_init)
            self.X =np.vstack((self.X,deepcopy(X_init)))
            self.fX = np.vstack((self.fX,deepcopy(fX_init)))

            if self.verbose:
                print(f"Starting from best power = {np.min(self._fX[:,2]):.4f}")
                sys.stdout.flush()
            
            while self.n_evals < self.max_evals and self.length>=0.5**7:
                X_unit = sampler.to_unit_cube(deepcopy(self._X))
                fX_current = deepcopy(self._fX)

                X_cand,_ = self._create_candidates(
                    X_unit,fX_current,self.length,self.n_training_steps,{},self.global_region
                )

                np.random.shuffle(X_cand)    #选取一个批量
                X_next = X_cand[:self.batch_size]

                X_next = sampler.from_unit_cube(X_next)
                for x in X_next:
                    for idx in self.discrete_indices:
                        x[idx] = np.round(x[idx])
                        x[idx] = np.clip(x[idx],FINGER_RANGE[0],FINGER_RANGE[1])

                full_X_next = np.hstack((np.full((self.batch_size, 1), FIXED_VDD), X_next))
                fX_next = np.array([self.f("011",full_x) for full_x in full_X_next])
                print(f"fX_next:{fX_next}")
                self._adjust_length(fX_next)

                self.n_evals+= self.batch_size
                self._X = np.vstack((self._X,X_next))
                self._fX = np.vstack((self._fX,fX_next))
                self.X = np.vstack((self.X,deepcopy(X_next)))
                self.fX = np.vstack((self.fX,deepcopy(fX_next)))

                if self.verbose and np.min(fX_next[:, 2]) < np.min(self.fX[:, 2]):
                    print(f"{self.n_evals}) New best Power: {np.min(fX_next[:, 2]):.4f}")
                    sys.stdout.flush()

            best_idx = np.argmin(self.fX[:, 2])
            print(f"Optimization complete. Best configuration: X[{best_idx}], Power = {self.fX[best_idx, 2]:.4f}")
            return self.X, self.fX




class Actor(nn.Module):
    def __init__(self,state_dim,action_dim,action_ub,action_lb,typical_state,
                 hidden_layer1=500,hidden_layer2=600,hidden_layer3=600,
                 hidden_layer4=600,hidden_layer5=200):
        super(Actor,self).__init__()

        self.fc1 = nn.Linear(state_dim,hidden_layer1)
        self.fc2 = nn.Linear(hidden_layer1,hidden_layer2)
        self.fc3 = nn.Linear(hidden_layer2,hidden_layer3)
        #self.fc4 = nn.Linear(hidden_layer3,hidden_layer4)
        #self.fc5 = nn.Linear(hidden_layer4,hidden_layer5)
        self.fc5 = nn.Linear(hidden_layer3, hidden_layer5)
        self.fc6 = nn.Linear(hidden_layer5,action_dim)

        # self.action_lb = torch.tensor(action_lb).to(device)
        # self.action_ub = torch.tensor(action_ub).to(device)
        # self.typical_state = torch.tensor(typical_state).to(device)
        # self.beta = 0.5
        # self.raw = torch.tensor(action_lb).to(device)
        # self.discrete_indices = list(DISCRETE_INDICES)
        self.action_lb = torch.tensor(action_lb, dtype=torch.float32, device=device)
        self.action_ub = torch.tensor(action_ub, dtype=torch.float32, device=device)
        self.typical_state = torch.tensor(typical_state, dtype=torch.float32, device=device)
        self.beta = 0.5
        self.raw = torch.tensor(action_lb, dtype=torch.float32, device=device)
        self.discrete_indices = list(DISCRETE_INDICES)

    def forward(self,state):
        a = F.relu(self.fc1(state))
        a = F.relu(self.fc2(a))
        a = F.relu(self.fc3(a))
        #a = F.relu(self.fc4(a))
        a = F.relu(self.fc5(a))
        a = self.fc6(a)
        # 统一映射到 [-0.5, 0.5]，只做归一化，不在这里动离散变量
        a = torch.sigmoid(a) - 0.5
        a = torch.clamp(a, -0.5, 0.5)
        return a


    
class Critic(nn.Module):
    def __init__(self,state_num,action_dim,hidden_layer1=500,hidden_layer2=600,
                    hidden_layer3=600,hidden_layer4=600,hidden_layer5=200):
        super(Critic,self).__init__()

        self.fc1 = nn.Linear(action_dim,hidden_layer1)
        self.fc2 = nn.Linear(hidden_layer1,hidden_layer2)
        self.fc3 = nn.Linear(hidden_layer2,hidden_layer3)
        #self.fc4 = nn.Linear(hidden_layer3,hidden_layer4)
        #self.fc5 = nn.Linear(hidden_layer4,hidden_layer5)
        self.fc5 = nn.Linear(hidden_layer3, hidden_layer5)
        self.fc6 = nn.Linear(hidden_layer5,state_num)

    def forward(self,action):
        q = F.relu(self.fc1(action))
        q = F.relu(self.fc2(q))
        q = F.relu(self.fc3(q))
        #q = F.relu(self.fc4(q))
        q = F.relu(self.fc5(q))
        q = self.fc6(q)
        return q 


class Opt_Buffer:
    def __init__(self):
        self.sizings =[]
        self.FoM_rms = []
        self.count = 0
    
    def push(self,sizing,FoM):
        self.sizings.append(sizing)
        self.FoM_rms.append([FoM])
        self.count += 1

class Replay_Buffer:
    def __init__(self,max_size):
        self.storage = []
        self.max_size = max_size
        self.ptr = 0
    
    def push(self,data):
        if len(self.storage) == self.max_size:
            self.storage[int(self.ptr)] = data
            self.ptr = (self.ptr + 1) % self.max_size
        else:
            self.storage.append(data)
    
    def sample(self,batch_size):
        ind = np.random.randint(0,len(self.storage),size=batch_size)
        s,a,r,p,i = [],[],[],[],[]

        for j in ind:
            S,A,R,P,I = self.storage[j]
            s.append(S)
            a.append(A)
            r.append(R)
            p.append(P)
            i.append(I)

        return np.array(s),np.array(a),np.array(r),np.array(p),np.array(i)

class Plot_Buffer:
    def __init__(self,task_ID):
        self.action = []
        self.perf = []
        self.reward = []
        self.count = 0 
        self.task_ID =task_ID
        self.last_sample = None  # (action, reward, perf)
    
    def push(self,actions,rewards,perfs):
        num = len(actions)
        for i in range(num):
            self.action.append(actions[i])
            self.perf.append(perfs[i])
            self.reward.append(rewards[i])
            self.count +=1
        # Update last_sample
        if num > 0:
            self.last_sample = (actions[-1], rewards[-1], perfs[-1])
    
    def keep(self):
        if self.count < 1:
            print(f"Error: Buffer is empty!!!")
        self.action.append(self.action[self.count-1])
        self.perf.append(self.perf[self.count-1])
        self.reward.append(self.reward[self.count-1])
        self.count+=1
        self.last_sample = (self.action[-1], self.reward[-1], self.perf[-1])
    
    def replace(self,action,perf,reward):
        if self.count<1:
            print(f"Error: Buffer is empty!!!")
        self.action[self.count-1] = action
        self.perf[self.count-1] = perf
        self.reward[self.count-1]=reward
        self.last_sample = (action, reward, perf)


class Agent:
    def __init__(self,state_dim,action_dim,action_lb,action_ub,action_unit,
                    perf_names,cons_tight,corner_num,typical_state,training_iters_per_epi=10,  # 减小
                    updating_batchsize=16,  # 减小
                    capacity=10000):
        self.actor = Actor(state_dim, action_dim, action_ub, action_lb, typical_state).to(device)
        self.critic = Critic(corner_num, action_dim).to(device)

        self.actor_optimizer = optim.Adam(self.actor.parameters(),lr=1e-3)
        self.critic_optimizer = optim.Adam(self.critic.parameters(),lr=1e-4)

        # Env-independent attributes
        self.perf_names = perf_names
        self.cons_tight = cons_tight
        # self.action_ub = torch.tensor(action_ub).clone().detach().double()
        # self.action_lb = torch.tensor(action_lb).clone().detach().double()
        # self.action_unit = torch.tensor(action_unit).clone().detach().double()
        self.action_ub = torch.tensor(action_ub, dtype=torch.float32, device=device)
        self.action_lb = torch.tensor(action_lb, dtype=torch.float32, device=device)
        self.action_unit = torch.tensor(action_unit, dtype=torch.float32, device=device)
        self.action_ub_dev = self.action_ub.to(device)
        self.action_lb_dev = self.action_lb.to(device)
        self.action_unit_dev = self.action_unit.to(device)
        self.capacity = capacity
        self.corner_num = corner_num
        self.typical_state = typical_state        
        self.training_iters_per_epi = training_iters_per_epi
        self.updating_batchsize = updating_batchsize
        
        # Buffers (memory management)
        self.history = [Plot_Buffer(i) for i in range(corner_num)]
        self.memory = [Replay_Buffer(self.capacity) for _ in range(corner_num)]
        
        self.opt_history = Opt_Buffer()
        self.P = 0.7  # Pinc initial
        self.PA = 0.5  # Pa initial
        self.Tu = 1.0  # Update time (min)
        self.Ts = 0.2  # Sample time (min)

        self.num_critic_update_iteration = 0
        self.num_actor_update_iteration = 0
        self.model_iters = 0 

    def init_weights(self,m):
        if type(m) == nn.Linear:
            nn.init.kaiming_uniform_(m.weight)
    
    def network_init(self):
        self.actor.apply(self.init_weights)
        self.critic.apply(self.init_weights)
    
    def Refine_action(self,action):
        action = torch.floor(action / self.action_unit_dev)*self.action_unit_dev
        action = action.clamp(self.action_lb_dev,self.action_ub_dev)
        return action

    
    def encode_action(self,action):
        action = action.to(self.action_lb_dev.device).float()
        action = (action - self.action_lb_dev) / (self.action_ub_dev - self.action_lb_dev)
        action = action - 0.5
        return action   

    def decode_action(self,action):
        action = action.to(self.action_lb_dev.device).float()
        action = action + 0.5
        action = action * (self.action_ub_dev - self.action_lb_dev) + self.action_lb_dev
        return action
    

    def PCGrad_backward(self, opt, X, Y, mode, loss_layer=nn.MSELoss()):
        ts = time.time()

        task_num = len(X)
        grads = []
        grad_shapes = [p.shape if p.requires_grad is True else None
                    for group in opt.param_groups for p in group['params']]
        grad_numel = [p.numel() if p.requires_grad is True else 0
                    for group in opt.param_groups for p in group['params']]
        losses = []
        opt.zero_grad()

        t1 = time.time()

        for i in range(task_num):

            if mode == 'critic':
                # X[i][1] 是已经 encode 过的一批 action，shape: [B, action_dim] (double)
                result = self.critic(X[i][1])[:, X[i][2]] - 0.5

            elif mode == 'actor':
                # 用 state 过 actor，再喂 critic，全部用 double
                state = X[i][0]                      # [B, state_dim], double
                action = self.actor(state)           # [B, action_dim], double
                result = self.critic(action)[:, X[i][2]] - 0.5
            else:
                raise ValueError("Undefined Mode")

            # 和作者保持一致：拟合 -Y
            target = -Y[i].flatten().to(result.dtype)   # 显式对齐 dtype
            loss = loss_layer(result, target)
            losses.append(loss.item())
            loss.backward()

            devices = [p.device for group in opt.param_groups for p in group['params']]
            grad = [
                p.grad.detach().clone().flatten()
                if (p.requires_grad is True and p.grad is not None)
                else None
                for group in opt.param_groups for p in group['params']
            ]

            grads.append(torch.cat([
                g if g is not None else torch.zeros(grad_numel[j],
                                                    device=devices[j],
                                                    dtype=grad[0].dtype if grad[0] is not None else torch.float32)
                for j, g in enumerate(grad)
            ]))

            opt.zero_grad()

        t2 = time.time()

        # -------- PCGrad 投影部分：保持与原始代码一致 --------
        random.shuffle(grads)
        grads = torch.stack(grads, dim=0)  # (T, #params)
        proj_grad = grads.clone()

        def _proj_grad(grad_task):
            for k in range(task_num):
                inner_product = torch.sum(grad_task * grads[k])
                proj_direction = inner_product / (torch.sum(grads[k] * grads[k]) + 1e-12)
                grad_task = grad_task - torch.min(
                    proj_direction, torch.zeros_like(proj_direction)
                ) * grads[k]
            return grad_task

        proj_grad = torch.sum(torch.stack(
            list(map(_proj_grad, list(proj_grad)))
        ), dim=0)  # (#params, )

        indices = [0, ] + [v for v in accumulate(grad_numel)]
        params = [p for group in opt.param_groups for p in group['params']]
        assert len(params) == len(grad_shapes) == len(indices[:-1])

        for param, grad_shape, start_idx, end_idx in zip(params, grad_shapes,
                                                        indices[:-1], indices[1:]):
            if grad_shape is not None:
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
                param.grad[...] = proj_grad[start_idx:end_idx].view(grad_shape)

        t3 = time.time()

        return losses, [t1 - ts, t2 - ts, t3 - ts]



    def select_action(self, state):
        #state = torch.tensor(state).double().to(device).unsqueeze(0)
        state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        return self.actor(state).clone().detach()
    
    def select_replay_data(self, task_IDs, batch_size):
        corner_samples = {}
        for task_ID in task_IDs:
            s, a, r, p, i = self.memory[task_ID].sample(batch_size)
            corner_samples[f"task_{task_ID}"] = {"state": s, "action": a, "reward": r, "perf": p, "id": i}
        return corner_samples




    def update(self, task_IDs):
        history_c = []
        history_a = []
        time_PCGrad = 0
        time_PCGrad_1_1 = time_PCGrad_1_2 = time_PCGrad_1_3 = 0
        time_PCGrad_2_1 = time_PCGrad_2_2 = time_PCGrad_2_3 = 0
        time_step = 0
        ts = time.time()
        M = N = 0
        flag_switch_training_method = False
        flag_end_training = False
        flag_end_count = 0
        loss_a_threshold_end = 0.02
        loss_c_threshold_end = 0.02
        loss_a_threshold_switch = 0.1
        loss_c_threshold_switch = 0.1
        loss_a_this_iter = loss_c_this_iter = 0
        
        for i in range(self.training_iters_per_epi):
            if flag_switch_training_method:
                #M, N = 1, 3
                M, N = 1, 3

            else:
                #M, N = 3, 1
                M, N = 3, 1

                
            # -------- Critic 更新 --------
            for j in range(M):
                corner_samples = self.select_replay_data(task_IDs, self.updating_batchsize)
                state_action_ID = []
                fom = []
                for task_ID in task_IDs:		

                    s = torch.tensor(corner_samples[f"task_{task_ID}"]["state"],
                                     dtype=torch.float32, device=device)
                    # buffer 里 action 已经是 encode 过的，直接转 float32
                    a = torch.tensor(corner_samples[f"task_{task_ID}"]["action"],
                                     dtype=torch.float32, device=device)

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
                    
                t0 = time.time()
                loss_c, time_PCGrad_1_tmp = self.PCGrad_backward(
                    self.critic_optimizer, state_action_ID, fom, mode='critic'
                )

                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)

                self.critic_optimizer.step()
                self.critic_optimizer.zero_grad()

                t1 = time.time()
                time_PCGrad += (t1 - t0)
                time_PCGrad_1_1 += time_PCGrad_1_tmp[0]
                time_PCGrad_1_2 += time_PCGrad_1_tmp[1]
                time_PCGrad_1_3 += time_PCGrad_1_tmp[2]

                loss_c = np.array(loss_c)
                loss_c_this_iter = np.mean(loss_c)
                history_c.append(loss_c_this_iter)

            # -------- Actor 更新 --------
            for j in range(N):
                corner_samples = self.select_replay_data(task_IDs, self.updating_batchsize)
                state_action_ID = []
                for task_ID in task_IDs:		

                    s = torch.tensor(corner_samples[f"task_{task_ID}"]["state"],
                                     dtype=torch.float32, device=device)
                    a = torch.tensor(corner_samples[f"task_{task_ID}"]["action"],
                                     dtype=torch.float32, device=device)

                    state_action_ID.append([s, a, task_ID])

                tmp = 0.2 * torch.ones(self.updating_batchsize, 1, dtype=torch.float32, device=device)

                baseline = [tmp for _ in range(len(task_IDs))]
                
                t0 = time.time()
                loss_a, time_PCGrad_2_tmp = self.PCGrad_backward(
                    self.actor_optimizer, state_action_ID, baseline, mode='actor'
                )

                self.actor_optimizer.step()
                self.actor_optimizer.zero_grad()

                t1 = time.time()
                time_PCGrad += (t1 - t0)
                time_PCGrad_2_1 += time_PCGrad_2_tmp[0]
                time_PCGrad_2_2 += time_PCGrad_2_tmp[1]
                time_PCGrad_2_3 += time_PCGrad_2_tmp[2]
                
                loss_a = np.array(loss_a)
                loss_a_this_iter = np.mean(loss_a)
                history_a.append(loss_a_this_iter)

            self.num_critic_update_iteration += 1

            if not flag_switch_training_method and loss_c_this_iter < loss_c_threshold_switch:
                flag_switch_training_method = True
            
            if (loss_a_this_iter < loss_a_threshold_end) and (loss_c_this_iter < loss_c_threshold_end):
                flag_end_count += 1
            if flag_end_count >= 5:
                flag_end_training = True
                flag_end_count = 0 
            if flag_end_training:
                break
                
        self.model_iters += 1
        
        action = self.select_action(self.typical_state).clone().detach()
        action = self.decode_action(action)
        action = self.Refine_action(action).cpu()
        
        reinit_flag = 0
        if history_a[-1] > 1:
            reinit_flag = 1
            
        te = time.time()
        time_tot = te - ts
        
        print(f"The loss for Actor is {loss_a_this_iter}")
        print(f"The loss for Critic is {loss_c_this_iter}")
        return reinit_flag


    def FoM_opt_res_real(self, history):  # Pass history if needed
        FoM_neg = 0
        for i in range(self.corner_num):
            p = history[i].last_sample[2]
            f = calc_FoM([p], tight=False)[0]
            if f < 0:
                FoM_neg += f * f
        return math.sqrt(FoM_neg)
    
    def FoM_opt_res(self, history):
        FoM_neg = 0
        for i in range(self.corner_num):
            f = history[i].last_sample[1][0]
            if f < 0:
                FoM_neg += f * f
        return math.sqrt(FoM_neg)

    def nCr(self, M, N):
        return math.factorial(M) / (math.factorial(N)*math.factorial(M-N))




    def nCr(self, M, N):
        """组合数 C(M, N)，直接照原 RL_agent 的实现"""
        if N < 0 or N > M:
            return 0.0
        return math.factorial(M) / (math.factorial(N) * math.factorial(M - N))


    def pruning(self, B):
        """
        按原 Framework 里的公式，根据当前 P（实际改善概率）、PA（预测正确率），
        以及 Tu/Ts（更新/仿真时间），求一个最优的 up-number 阈值 beta。

        输入:
            B : 本轮参与 pruning 的 corner 数量 (len(reduced))

        返回:
            best_n (beta) : 至少有多少个 corner 预测 "improve" 才愿意真去仿真
        """
        P  = float(self.P)
        PA = float(self.PA)
        Tu = float(self.Tu)
        Ts = float(self.Ts)

        # 高/低置信预测的概率
        PH = P * PA + (1.0 - P) * (1.0 - PA)
        PL = P + PA - 2.0 * P * PA

        # 高/低置信预测对应的期望改善幅度（方向性指标）
        IH = (P + PA - 1.0) / PH if PH > 1e-12 else 0.0
        IL = (P - PA) / PL       if PL > 1e-12 else 0.0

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



    def show_PVT(self, history, plot=False):
        PVT_FoM = []
        PVT_satisfied = []
        cnt = 0
        for i in range(self.corner_num):
            p = history[i].last_sample[2]
            f = calc_FoM([p], tight=False)[0]
            if f >= 0.2:
                PVT_satisfied.append("Y")
                cnt += 1
            else:
                PVT_satisfied.append("N")
            PVT_FoM.append(f)

        print(f"\nSatisfied Corners: {cnt}/{self.corner_num}")
        s = str()
        for i in range(self.corner_num):
            tmp = f"Corner {i}:   %s   FoM = %.03g                   " % (PVT_satisfied[i], PVT_FoM[i])
            s += tmp[:40]
            if i % 5 == 4:
                s += "\n"
        s += "\n"
        print(s)
        # Plot code if plot=True (as previous)


def generate_PVT_conbination():
    """生成PVT corners, 假设5 process, 2 voltage, 3 temp"""
    corners = []
    for i in range(5):  # process
        for j in range(3):  # voltage
            for k in [1]:  # temp
                corners.append(f"{i}{j}{k}")
    return corners

def K_means_cluster(agent, cluster_num):
    last_sample_output = []
    last_sample_fom = []
    constraints = cons_loose  # use loose for clustering
    corners = generate_PVT_conbination()
    corner_to_id = {c:i for i,c in enumerate(corners)}
    corner_normal = "011"
    corner_normal_ID = corner_to_id[corner_normal]
    for i in range(agent.corner_num):
        if agent.history[i].last_sample is None:
            return [corner_normal_ID for _ in range(cluster_num)]
        else:
            a, r, p = agent.history[i].last_sample
            p_dict = dict(zip(perf_names, p))
            data = []
            for para in constraints:
                C = constraints[para][0]
                F = p_dict[para]
                denom = max(F + C, C)
                if constraints[para][1] == 0:  # min
                    tmp = min((F - C) / denom, 0.)
                else:  # max
                    tmp = min((C - F) / denom, 0.)
                data.append(tmp)
            last_sample_output.append(data)
            last_sample_fom.append(r)  # scalar

    ind = list(range(agent.corner_num))
    random.shuffle(ind)
    
    last_sample_output = np.array(last_sample_output)
    last_sample_fom = np.array(last_sample_fom)
    
    noise = np.random.normal(0, 0.001, last_sample_output.shape)
    noise_mul = 1 + noise
    last_sample_output = last_sample_output * noise_mul + noise
    
    centers = []
    for i in range(cluster_num):
        centers.append(last_sample_output[ind[i]])
    centers = np.array(centers)
    
    clusters = [-1] * agent.corner_num
    
    while True:
        clusters_new = [-1] * agent.corner_num
        for i in range(agent.corner_num):
            point = last_sample_output[i]
            dist = [np.linalg.norm(point - centers[j]) for j in range(cluster_num)]
            clusters_new[i] = np.argmin(dist)

        if clusters == clusters_new:
            break
        else:
            clusters = clusters_new[:]
            for i in range(cluster_num):
                ind_tmp = np.where(np.array(clusters_new) == i)[0]
                if len(ind_tmp) == 0:
                    ind_tmp = np.random.randint(0, agent.corner_num, agent.corner_num // 2)
                centers[i] = np.mean(last_sample_output[ind_tmp], axis=0)

    min_fom = [float('inf')] * cluster_num
    # min_corner = [-1] * cluster_num
    
    min_corner = [-1]*cluster_num
    for i in range(agent.corner_num):
        cluster = clusters[i]
        if last_sample_fom[i] < min_fom[cluster]:
            min_fom[cluster] = last_sample_fom[i]
            min_corner[cluster] = i

    min_corner = [c for c in min_corner if c != -1]

    print("\nReduced Corner Set (min_corner):")
    print(min_corner)  # B 个最差角 ID

    return min_corner  # reduced set: B worst corners from clusters





import time
import random
import numpy as np
import torch
import pickle
import pandas as pd
from pathlib import Path



def main(num_seeds=10, n_init=50, max_evals=150,
         output_dir="/home/wjtemp/PVT_demo/Baseline/PVTSizing_results"):
    """
    TuRBO + RL Main Process (modified version):
    1. TuRBO for global initial exploration
    2. Use these points for simulation in all PVTs, build initial RL buffer (warm start)
    3. RL continues to search with reduced corners + Critic-assisted pruning + adaptive pruning
    """

    v_min, v_max = 1.70, 1.90
    #t_min, t_max = -40, 27

    def get_state(corner_str):
        i = int(corner_str[0])
        j = int(corner_str[1])
        k = int(corner_str[2])
        onehot = [1.0 if idx == i else 0.0 for idx in range(5)]
        v = [1.70, 1.80, 1.90][j]
        #t = [-40, 27][k]
        v_norm = (v - v_min) / (v_max - v_min)
        #t_norm = (t - t_min) / (t_max - t_min)
        t_norm = 0.5
        return onehot + [v_norm, 1]

    v_map = {0: 1.70, 1: 1.80, 2: 1.90}

    global specs, NUM_TRANSISTORS, TOTAL_VAR_DIM, perf_names, cons_loose, cons_tight
    lb = _lb_raw.copy()
    ub = _ub_raw.copy()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    ensure_save_dirs()

    best_powers = []
    all_results = {}

    corners = generate_PVT_conbination()
    corner_num = len(corners)
    corner_to_id = {c: i for i, c in enumerate(corners)}
    typical_corner = "011"
    typical_state_list = get_state(typical_corner)
    print(f"Typical PVT state: {typical_state_list}")

    for seed in range(0, num_seeds):  # Loop through the seeds
        #start_time = time.time()
        print(f"\n=== Running TuRBO + RL optimization with seed {seed} ===")

        # ★ 初始化 FOM CSV（每次仿真记录 fom + best_fom）
        init_seed_csvs(seed)

        random.seed(seed)   
        np.random.seed(seed)
        torch.manual_seed(seed)

        best_x = None
        best_y = None
        best_Power = 10000

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        result_file = os.path.join(output_dir, f"bandgap_turbo_seed_{seed}_X_fX.pkl")
        if os.path.exists(result_file):
            print(f"Loading existing TuRBO results from {result_file}")
            with open(result_file, 'rb') as f:
                data = pickle.load(f)
                X_turbo = data['X']
                fX_turbo = data['fX']
        else:
            print(f"No existing file found, running TuRBO optimization...")
            turbo = Turbo1_new(
                f=simulate_function,
                lb=lb,
                ub=ub,
                n_init=n_init,
                max_evals=max_evals,
                specs=specs,
                batch_size=1,
                verbose=True,
                use_ard=True,
                device=device,
                dtype="float64",
                discrete_indices=None
            )

            X_turbo, fX_turbo = turbo.optimize()
            print(f"X_turbo:{X_turbo}")

            with open(result_file, 'wb') as f:
                pickle.dump({'X': X_turbo, 'fX': fX_turbo}, f)
            print(f"TuRBO results saved to {result_file}")

        # ★ 记录 TuRBO 阶段所有仿真的 FOM
        for perf in fX_turbo:
            record_fom(seed, perf)
        print(f"[FOM] TuRBO done: {len(fX_turbo)} samples recorded, "
              f"best_fom={get_best_fom_for_seed(seed):.6f}")

        # ================= RL warm start =================
        print("Starting RL Phase...")
        start_time = time.time()

        simulation_count = 0

        typical_state = typical_state_list
        agent = Agent(
            state_dim=7,
            action_dim=TOTAL_VAR_DIM,
            action_lb=lb,
            action_ub=ub,
            action_unit=np.ones(TOTAL_VAR_DIM),
            perf_names=perf_names,
            cons_tight=cons_tight,
            corner_num=corner_num,
            typical_state=typical_state,
            training_iters_per_epi=3,
            updating_batchsize=16,
            capacity=10000
        )
        agent.network_init()

        # Using TuRBO results to calculate FoM for each corner and select top designs
        typical_foms = [calc_FoM([p], tight=False)[0] for p in fX_turbo]
        top_idxs = np.argsort(typical_foms)[-20:]  # Top 16 initial designs
        initial_designs = X_turbo[top_idxs]
        print(f"Selected top designs under typical: indices {top_idxs}")

        print(f"corners:{corners}")
        designs_count = 0
        for des in initial_designs:
            for c_str in corners:
                c_id = corner_to_id[c_str]
                vdd = v_map[int(c_str[1])]
                full_x_base = np.hstack([[vdd], des])
                perf = simulate_function(c_str, full_x_base)
                simulation_count += 1
                fom_tight = calc_FoM([perf], tight=True)[0]

                # ★ 记录 FOM
                record_fom(seed, perf)

                state_np = np.array(get_state(c_str))
                action_norm_np = agent.encode_action(
                    torch.tensor(des, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                reward_np = np.array([fom_tight])
                done = 0

                agent.memory[c_id].push((state_np, action_norm_np, reward_np, perf, done))
                agent.history[c_id].push([des], [fom_tight], [perf])
                agent.history[c_id].last_sample = (des, fom_tight, perf)

            designs_count += 1
            print(f"Completed {designs_count} initial designs")

        print("Initial buffer construction complete")
        print("Warm start complete")
        all_ids = list(range(corner_num))
        agent.update(all_ids)
        print("Warm start finished")

        # ================= RL Iterations =================
        max_rl_iters = 1500
        B = 3  # Cluster number
        success = False
        best_design = None
        print("Starting training")

        # Prepare CSV file to save results
        result_file_csv = os.path.join(output_dir, f"bandgap_seed_{seed}_results.csv")
        if not os.path.exists(result_file_csv):
            df = pd.DataFrame(columns=["best_y_row", "runtime","simulation_count"])
            df.to_csv(result_file_csv, index=False)

        for rl_iter in range(max_rl_iters):
            print(f"\nRL Iter {rl_iter + 1}/{max_rl_iters}")

            reduced = K_means_cluster(agent, B)
            if len(reduced) == 0:
                print("No reduced corners, skipping")
                continue

            # Actor generates new actions for reduced corners
            states = [np.array(get_state(corners[r])) for r in reduced]
            actions_norm = [agent.select_action(s).cpu().numpy().flatten() for s in states]
            actions_raw = [
                agent.decode_action(
                    torch.tensor(an, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                for an in actions_norm
            ]

            # Process actions in physical space
            discrete_indices = list(DISCRETE_INDICES)
            actions_raw_processed = []
            for ar in actions_raw:
                ar2 = ar.copy()
                for idx in discrete_indices:
                    ar2[idx] = np.clip(np.round(ar2[idx]), FINGER_RANGE[0], FINGER_RANGE[1])
                actions_raw_processed.append(ar2)
            actions_raw = actions_raw_processed

            # 3) Critic-assisted pruning: update improvement count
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

            # 1) warmup阶段：前 80~100 次迭代，或者 PA 很低时，不做 pruning
            beta_raw = None
            # Get pruning suggestion from pruning()
            beta_raw = agent.pruning(B)
            beta_cap = max(1, int(B))   # B=5 => beta_cap=2
            beta = min(beta_raw, beta_cap)


            print(f"pruning: B={B}, beta_raw={beta_raw}, beta_used={beta}, P={agent.P:.3f}, PA={agent.PA:.3f}")

            sel_idxs = [ii for ii, u in enumerate(up_nums) if u >= beta]
            if not sel_idxs:
                print("No candidate selected by pruning, fallback to candidate with max up_number")
                sel_ii = int(np.argmax(up_nums))
            else:
                sel_ii = random.choice(sel_idxs)

            sel_raw = actions_raw[sel_ii]

            prev_last_foms = [agent.history[rr].last_sample[1] for rr in reduced]  # FoM
            prev_last_pred = [last_pred_foms_all[rr] for rr in reduced]


            # ==================== 并行仿真 reduced corners ====================
            sample_start = time.time()

            # 准备任务（design 用 copy 防止潜在共享内存问题）
            tasks = []
            for jj, rr in enumerate(reduced):
                c_str = corners[rr]
                vdd = v_map[int(c_str[1])]
                tasks.append((rr, c_str, vdd, sel_raw.copy()))  # copy 更安全

            simulation_results = []
            with ProcessPoolExecutor(max_workers=len(reduced)) as executor:
                future_to_order = {executor.submit(simulate_corner_task, task): jj for jj, task in enumerate(tasks)}
                for future in as_completed(future_to_order):
                    try:
                        result = future.result()
                        simulation_results.append(result)
                    except Exception as exc:
                        jj = future_to_order[future]
                        rr = reduced[jj]
                        print(f"Simulation failed for corner {rr}: {exc}")
                        raise

            # 按 reduced 顺序排序结果（保持顺序一致，便于调试）
            simulation_results.sort(key=lambda x: reduced.index(x[0]))

            sample_foms_tight = []
            for corner_id, perf, fom_tight in simulation_results:
                simulation_count += 1
                sample_foms_tight.append(fom_tight)

                # ★ 记录 FOM
                record_fom(seed, perf)

                # 主进程中安全地更新 agent
                state_np = np.array(get_state(corners[corner_id]))
                action_norm_np = agent.encode_action(
                    torch.tensor(sel_raw, dtype=torch.float32, device=device)
                ).cpu().numpy().flatten()
                reward_np = np.array([fom_tight])

                agent.memory[corner_id].push((state_np, action_norm_np, reward_np, perf, 0))
                agent.history[corner_id].push([sel_raw], [fom_tight], [perf])
                agent.history[corner_id].last_sample = (sel_raw, fom_tight, perf)

                print(f"Corner {corner_id} simulation result: Perf = {perf}, FoM_tight = {fom_tight}")

            sample_time = time.time() - sample_start
            agent.Ts = 0.9 * agent.Ts + 0.1 * (sample_time / 60.0)
            # ==================================================================

            # 5) Update P and PA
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

            # 6) If all corners satisfy loose constraints, perform full PVT test
            all_satisfy = all(calc_FoM([h.last_sample[2]], tight=False)[0] >= 0.2 for h in agent.history)
            if all_satisfy:
                print("All last samples satisfy loose, full PVT test...")
                full_start = time.time()
                full_foms = []
                full_perfs = []
                for cc in range(corner_num):
                    c_str = corners[cc]
                    vdd = v_map[int(c_str[1])]
                    full_x = np.hstack([vdd, sel_raw])
                    perf = simulate_function(c_str, full_x)

                    simulation_count += 1

                    # ★ 记录 FOM
                    record_fom(seed, perf)

                    full_perfs.append(perf)
                    fom_loose = calc_FoM([perf], tight=False)[0]
                    full_foms.append(fom_loose)

                    state_np = np.array(get_state(c_str))
                    action_norm_np = agent.encode_action(
                        torch.tensor(sel_raw, dtype=torch.float32, device=device)
                    ).cpu().numpy().flatten()
                    reward_np = np.array([fom_loose])
                    done = 1 if fom_loose >= 0.2 else 0

                    agent.memory[cc].push((state_np, action_norm_np, reward_np, perf, done))
                    agent.history[cc].push([sel_raw], [fom_loose], [perf])
                    agent.history[cc].last_sample = (sel_raw, fom_loose, perf)

                    print(f"Full PVT Corner {cc} result: Perf = {perf}, FoM_loose = {fom_loose}")

                full_time = time.time() - full_start
                agent.Ts = 0.9 * agent.Ts + 0.1 * (full_time / 60.0)

                all_satisfy_three = all(
                    perf[0] <= cons_loose['TC'][0] and
                    perf[1] >= cons_loose['PM'][0] and
                    perf[3] >= cons_loose['PSRR'][0]
                    for perf in full_perfs
                )
                if full_perfs:
                    min_power_idx = np.argmin([perf[2] for perf in full_perfs])
                    min_power = full_perfs[min_power_idx][2]
                    best_y = np.array(full_perfs)

                else:
                    min_power = float("inf")
                    best_y = None

                if all_satisfy_three and min_power < best_Power:
                    best_x = sel_raw.copy()
                    best_Power = min_power

                    # Save best_y and runtime to CSV with all 30 corners' simulation results
                    overall_fom = agent.FoM_opt_res_real(agent.history)
                    print(f"overall_fom:{overall_fom}")

                    if overall_fom <= 0.2:
                        print(f"准备保存csv文件")
                        # Save each row of best_y as a separate row in CSV
                        end_time = time.time()
                        runtime = end_time - start_time
                        
                        for i in range(best_y.shape[0]):
                            # Create a result data for each row of best_y
                            result_data = {
                        
                                "best_y_row": best_y[i].tolist(),  # Convert each row of best_y to a list
                                "runtime": runtime,
                                "simulation_count":simulation_count
                            }

                            try:
                                df = pd.read_csv(result_file_csv)
                            except Exception as e:
                                print(f"Error reading CSV file: {e}")
                                df = pd.DataFrame(columns=["best_y_row", "runtime","simulation_count"])

                            # Append the row for each best_y row
                            df = pd.concat([df, pd.DataFrame([result_data])], ignore_index=True)
                            df.to_csv(result_file_csv, index=False)
                        print(f"Successfully saved to csv file")


                    print(f"Update best_x! best_y:{best_y}")

                if all(f >= 0.2 for f in full_foms):

                    success = True
                    best_design = sel_raw
                    print(f"RL Success at iter {rl_iter}! Best design FoM all >= 0.2")
                    break  # Exit the loop after success

            # Update Actor/Critic
            update_start = time.time()
            agent.update(reduced)
            update_time = time.time() - update_start
            agent.Tu = 0.9 * agent.Tu + 0.1 * (update_time / 60.0)

            # Calculate overall FoM
            overall_fom = agent.FoM_opt_res_real(agent.history)
            print(f"Overall FoM: {overall_fom}")
        

        # ★ 每个 seed 结束后刷出 FOM CSV
        _flush_fom_csv(seed)
        print(f"[FOM] seed {seed} best_fom = {get_best_fom_for_seed(seed):.6f}, "
              f"sim_count = {get_sim_count(seed)}")

        # One seed finished, save results
        end_time = time.time()
        total_time = end_time - start_time
        print(f"Total time for seed {seed}: {total_time:.2f}s")


    flush_all()
    print("\n" + "=" * 60)
    print("  PVTSizing Bandgap 全部种子运行完毕！")
    print("=" * 60)


if __name__ == "__main__":
    main()








