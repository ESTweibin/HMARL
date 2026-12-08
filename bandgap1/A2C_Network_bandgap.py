import hashlib
import torch
import torch.nn as nn
import math
import random
import torch.optim as optim
import torch.nn.functional as F 
from concurrent.futures import ProcessPoolExecutor, as_completed
from torch.distributions import Normal,Categorical
from sklearn.preprocessing import MinMaxScaler
import numpy as np 
import sys
from generate_bandgap import generate_initial_bounds_bandgap
from robust_aggregation import aggregate_robust_reward
from simulation_tracker import (
    POWER_TARGET_UW,
    FINAL_CONSTRAINTS,
    FAIL_Y_PVTF,
    get_tracker,
    is_failed_result,
    run_spectre_simulation,
)
from progress_recorder import record_progress

#=================================常量定义========================================
NUM_TRANSISTORS = 14  # 14个晶体管 (bandgap)
FINGER_MIN = 1
FINGER_MAX = 40
FINGER_CHOICES = FINGER_MAX - FINGER_MIN + 1
EMBED_DIM = 8        # embedding 映射向量维度

CONT_EXTRA = 2    # R, K（Agent 内部参数不含 VDD）
CONT_PER_TRANS = 2 # W, L
PARAM_CONT_DIM = CONT_EXTRA + NUM_TRANSISTORS * CONT_PER_TRANS   # 2+14*2=30
PARAM_EMBED_DIM = NUM_TRANSISTORS * EMBED_DIM   # 14*8=112
PARAM_STATE_DIM = PARAM_CONT_DIM + PARAM_EMBED_DIM   # 连续+embedding = 142
STATE_DIM = PARAM_STATE_DIM
# 网络输入的原始状态：连续特征 + finger 索引（在 forward 内 embedding，保证可学习）
RAW_STATE_DIM = PARAM_CONT_DIM + NUM_TRANSISTORS  # 30+14=44
CONT_ACTION_DIM = PARAM_CONT_DIM  # 30
DISC_ACTION_DIM = NUM_TRANSISTORS # 14

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.2, 1: 3.3, 2: 3.4}
TEMP_MAP   = {1: 27}

VDD_VALUES = [3.2, 3.3, 3.4]

# TC bound=10 为 A2C reward 优化目标，不等于论文最终合格约束 TC<=30
# Power bound 一律引用 POWER_TARGET_UW（正式上限）
specs = {
    'TC': {'max': 5000, 'bound': 10, 'weight': -1},
    'PM': {'min': 10, 'bound': 55, 'weight': 1},
    'PSRR': {'min': 10, 'bound': 60, 'weight': 1},
    'Power': {'max': 2500, 'bound': POWER_TARGET_UW, 'weight': -1},
}

# 具名 reward 常量（不同语义不可混用）
# 单角点正常 Reward 理论范围约 [-8, 5.5]；以下固定值为特殊结果/迁移保护，≠正常下界
REWARD_SIMULATION_FAILED = -50.0   # 仿真失败 / 异常占位
REWARD_SEVERE_VIOLATION = -30.0    # 可解析但明显非物理（PM<=0 或 PSRR<=0）
REWARD_TRANSFER_FLOOR = -30.0      # 样本迁移保护裁剪下限（≠单角点 Reward 下界）
REWARD_MERGE_BAD_FLOOR = -100.0    # 合并时极差样本填充下限（≠单角点 Reward 下界）

# replay buffer 裁剪策略（参数化；当前保留最高 reward 样本）
REPLAY_BUFFER_SOFT_LIMIT = 600
REPLAY_BUFFER_KEEP = 500
# 策略说明：只保留 reward 最高的 KEEP 个样本；边界/失败样本可能被永久删除。



#=====================================工具函数======================================

# 兼容旧引用：外部若仍 import simulate_function，导向统一包装（默认 phase=unknown）
simulate_function = lambda pvt, x: run_spectre_simulation(pvt, x, phase="unknown")


def prepare_raw_state(params):
    """将可调参数（不含 VDD）编码为原始 state（连续 + finger 索引）。

    params: [R, K, w0, l0, f0, ..., w13, l13, f13]
    返回 shape (RAW_STATE_DIM,) 的 numpy：前 30 为连续，后 14 为 finger 索引。
    embedding 在 Actor/Critic.forward 内执行，保证可反传。
    """
    params = np.asarray(params, dtype=np.float64).flatten()
    R, K = float(params[0]), float(params[1])
    ws = np.asarray(params[2::3], dtype=np.float64)
    ls = np.asarray(params[3::3], dtype=np.float64)
    fingers = np.clip(params[4::3], FINGER_MIN, FINGER_MAX).astype(np.float64)
    return np.concatenate([[R, K], ws, ls, fingers])


def prepare_state(params, embedding_layer=None, device=None):
    """兼容旧接口：返回原始 state tensor（不再在此 detach embedding）。

    embedding_layer 参数保留以兼容旧调用，但不再使用；网络 forward 内 embedding。
    """
    raw = prepare_raw_state(params)
    if device is None and embedding_layer is not None:
        device = next(embedding_layer.parameters()).device
    return torch.tensor(raw, dtype=torch.float32, device=device)


def embed_raw_state(raw_state, embedding_layer):
    """将 [..., RAW_STATE_DIM] 经可学习 embedding 变为 [..., STATE_DIM]。"""
    squeeze = False
    if raw_state.dim() == 1:
        raw_state = raw_state.unsqueeze(0)
        squeeze = True
    cont = raw_state[..., :PARAM_CONT_DIM]
    fingers = raw_state[..., PARAM_CONT_DIM:].long().clamp(FINGER_MIN, FINGER_MAX)
    embeds = embedding_layer(fingers).reshape(raw_state.size(0), -1)
    out = torch.cat([cont, embeds], dim=-1)
    return out.squeeze(0) if squeeze else out

def _simulate_single_pvt(pvt, params, phase="stage1"):
    """单个 PVT 仿真（ProcessPool 子进程入口）。

    计数由父进程在成功 submit 后 begin_call；此处 precounted=True，只跑 Spectre。
    注意：电路第0个参数是 pvt 中的 vdd（由 pvt[1] 映射到 VDD_MAP）。
    """
    vdd = VDD_VALUES[int(pvt[1])]
    full_x = np.concatenate([[vdd], np.array(params, dtype=float).flatten()])
    y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase, precounted=True)

    print(f"y | TC: {y[0]} PM: {y[1]} PSRR: {y[2]} Power: {y[3]}")
    failed = is_failed_result(y)
    if failed:
        return REWARD_SIMULATION_FAILED, y, True
    fom = FOMCalculator().get_fom(y)
    r = calculate_reward(y, fom)
    return r, y, False


_INVALID_FOM = -1.0
_FOM_FEASIBLE_TOL = 1e-12


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def compute_fom_components(y):
    """单角点 FoM 公共分量入口。

    y = [TC, PM, PSRR, Power]
    违反量 V>0 时 FoM=-V；刚好可行时 FoM=0；可行后 FoM=0.5*G ∈ [0, 0.5]。
    """
    invalid = {
        "v_tc": 1.0,
        "v_pm": 1.0,
        "v_psrr": 1.0,
        "v_power": 1.0,
        "g_tc": 0.0,
        "g_pm": 0.0,
        "g_psrr": 0.0,
        "g_power": 0.0,
        "V": 1.0,
        "G": 0.0,
        "is_feasible": False,
        "fom": _INVALID_FOM,
    }
    if y is None:
        return dict(invalid)
    try:
        vals = [float(v) for v in y[:4]]
    except (TypeError, ValueError):
        return dict(invalid)
    if len(vals) < 4 or any(math.isnan(v) or math.isinf(v) for v in vals):
        return dict(invalid)

    tc, pm, psrr, power = vals
    tc_max = float(FINAL_CONSTRAINTS["tc_max"])
    tc_target = float(FINAL_CONSTRAINTS["tc_target"])
    pm_min = float(FINAL_CONSTRAINTS["pm_min"])
    pm_max = float(FINAL_CONSTRAINTS["pm_max"])
    psrr_min = float(FINAL_CONSTRAINTS["psrr_min"])
    power_max = float(FINAL_CONSTRAINTS["power_max"])

    v_tc = _clip01((tc - tc_max) / tc_max)
    v_pm = _clip01(max((pm_min - pm) / pm_min, (pm - pm_max) / pm_max, 0.0))
    v_psrr = _clip01((psrr_min - psrr) / psrr_min)
    v_power = _clip01((power - power_max) / power_max)

    g_tc = _clip01((tc_max - tc) / (tc_max - tc_target))
    pm_half_span = (pm_max - pm_min) / 2.0
    g_pm = _clip01(min(pm - pm_min, pm_max - pm) / pm_half_span)
    g_psrr = _clip01((psrr - psrr_min) / psrr_min)
    g_power = _clip01((power_max - power) / power_max)

    V = (v_tc + v_pm + v_psrr + v_power) / 4.0
    G = (g_tc + g_pm + g_psrr + g_power) / 4.0
    is_feasible = V <= _FOM_FEASIBLE_TOL
    fom = 0.5 * G if is_feasible else -V

    return {
        "v_tc": v_tc,
        "v_pm": v_pm,
        "v_psrr": v_psrr,
        "v_power": v_power,
        "g_tc": g_tc,
        "g_pm": g_pm,
        "g_psrr": g_psrr,
        "g_power": g_power,
        "V": float(V),
        "G": float(G),
        "is_feasible": bool(is_feasible),
        "fom": float(fom),
    }


class FOMCalculator:
    def __init__(self, bounds=None, mins=None, maxs=None, weights=None):
        # 旧参数保留以兼容调用方；单角点 FoM 统一走 compute_fom_components。
        if bounds is None:
            bounds = [
                float(FINAL_CONSTRAINTS["tc_target"]),
                float(FINAL_CONSTRAINTS["pm_min"]),
                float(FINAL_CONSTRAINTS["psrr_min"]),
                float(POWER_TARGET_UW),
            ]
        if mins is None:
            mins = [0.0, 0.0, 0.0, 1.0]
        if maxs is None:
            maxs = [5000.0, np.inf, np.inf, 5000.0]
        if weights is None:
            weights = [-1.0, 1.0, 1.0, -1.0]
        self.bounds = np.array(bounds, dtype=float)
        self.mins = np.array(mins, dtype=float)
        self.maxs = np.array(maxs, dtype=float)
        self.weights = np.array(weights, dtype=float)

    def calculate_FOM(self, y):
        """y: [TC, PM, PSRR, Power] -> 单角点 FoM（越大越好）。"""
        return float(compute_fom_components(y)["fom"])

    def get_fom(self, results):
        """返回单角点 FoM。"""
        return self.calculate_FOM(results)


#====================================reward============================================

def calculate_reward(y, fom, alpha=5.0, beta=3.0, gamma=3.0):
    """单角点 Reward：r = α·FoM + β·I_feas·U_power − γ·V。

    处理顺序：
      1) 仿真失败 / 占位 → REWARD_SIMULATION_FAILED (-50)
      2) 可解析但 PM<=0 或 PSRR<=0 → REWARD_SEVERE_VIOLATION (-30)
      3) 其余一律走统一公式（违约由 V 连续处罚，不做 TC/PM/PSRR/Power 硬切）

    FoM / V / is_feasible 一律来自 compute_fom_components；fom 入参仅保留接口兼容。
    系数默认 α=5, β=3, γ=3。正常范围约：违约 [-8,0)，可行 [0, 5.5]。
    """
    _ = fom  # 接口兼容；真实 FoM 由公共分量函数给出
    if is_failed_result(y):
        return REWARD_SIMULATION_FAILED

    _, PM, PSRR, Power = [float(v) for v in y[:4]]

    # 明显非物理但可解析：不做连续 V 处罚，直接固定值
    if PM <= 0.0 or PSRR <= 0.0:
        return REWARD_SEVERE_VIOLATION

    comps = compute_fom_components(y)
    FoM = float(comps["fom"])
    V = float(comps["V"])
    I_feas = 1.0 if comps["is_feasible"] else 0.0
    U_power = float(
        np.clip((POWER_TARGET_UW - Power) / POWER_TARGET_UW, 0.0, 1.0)
    )

    return float(alpha * FoM + beta * I_feas * U_power - gamma * V)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(FINGER_MAX + 1, EMBED_DIM)

        self.fc_shared = nn.Sequential(
            nn.Linear(STATE_DIM, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, CONT_ACTION_DIM * 2),
        )
        self.disc_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, DISC_ACTION_DIM * FINGER_CHOICES),
        )

    def embed_state(self, state):
        """接受 RAW_STATE_DIM 或已 embedding 的 STATE_DIM。"""
        if state.size(-1) == RAW_STATE_DIM:
            return embed_raw_state(state, self.embedding)
        if state.size(-1) == STATE_DIM:
            return state
        raise ValueError(
            f"Actor 期望输入维 {RAW_STATE_DIM} 或 {STATE_DIM}，收到 {state.size(-1)}"
        )

    def forward(self, state):
        state = self.embed_state(state)
        shared = self.fc_shared(state)
        cont_out = self.cont_head(shared)
        mu, log_std = cont_out.chunk(2, dim=-1)
        mu = torch.tanh(mu) * 0.5
        log_std = log_std.clamp(-3.0, 3.0)
        logits = self.disc_head(shared).view(-1, DISC_ACTION_DIM, FINGER_CHOICES)
        return mu, log_std, logits


class Critic(nn.Module):
    def __init__(self, state_dim=STATE_DIM, embedding=None):
        super().__init__()
        self.state_dim = int(state_dim)
        # 可选共享 Actor.embedding；Critic 路径对 embedding detach，避免误更新
        self.embedding = embedding
        self.fc1 = nn.Linear(self.state_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc_v = nn.Linear(128, 1)

    def _ensure_embedded(self, state):
        if state.size(-1) == self.state_dim:
            return state
        if state.size(-1) == RAW_STATE_DIM and self.embedding is not None:
            # detach：embedding 仅由 Actor optimizer 更新
            return embed_raw_state(state, self.embedding).detach()
        raise ValueError(
            f"Critic 期望输入维 {self.state_dim} 或 {RAW_STATE_DIM}，收到 {state.size(-1)}"
        )

    def forward(self, state):
        state = self._ensure_embedded(state)
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc_v(x)


#===================================Agent代理模型=====================================
#A2C代理模型
class RobustA2CAgent:
    def __init__(self,pvt_list,bounds,stage):
        self.pvt_list = pvt_list
        self.variance_penalty = 0.2   #方差惩罚系数（可调）
        self.bounds = np.array(bounds)
        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]
        self.actor = Actor()
        self.critic = Critic(state_dim=STATE_DIM, embedding=self.actor.embedding)
        actor_lr = 2e-4 if stage == 3 else 3e-4
        critic_lr = 1e-3
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        # Critic optimizer 不含 embedding（embedding 挂在 Actor 上）
        self.critic_optimizer = optim.Adam(
            [p for n, p in self.critic.named_parameters() if "embedding" not in n],
            lr=critic_lr,
        )

        self.embedding = self.actor.embedding
        self.fom_calculator = FOMCalculator()

        self.state_scaler = MinMaxScaler(feature_range=(0, 1))
        self.reward_scaler = MinMaxScaler(feature_range=(0, 1))
        self.bias = nn.Parameter(torch.zeros(1))

        self.states = []
        self.pvt_for_states = []
        self.rewards = []
        # 与 rewards 对齐：False=真实仿真 robust；True=估计/免仿真注入（不得作最终可行证据）
        self.reward_is_estimated = []
        self.reward_meta = []  # 可选元数据：来源 agent / bias 等
        self.candidates = []

        self.best_robust_in_datasets = -9999

        self.state_scaler_fitted = None

        self.temp = 1.0
        self.value_ema = 0.0
        self.entropy_coef_start = 0.10
        self.entropy_coef_end = 0.03
        self.entropy_decay = 0.9995

        self.stage = stage
        self.step_count = 0
        self.sub_gradients = []
        self.mean_gradient = None

        self.replay_buffer_soft_limit = REPLAY_BUFFER_SOFT_LIMIT
        self.replay_buffer_keep = REPLAY_BUFFER_KEEP

        if stage == 2:
            self.alignment_beta = 0.05
            self.history_limit = 3
            self.update_interval = 3
            self.exploration_noise = 0.02
        elif stage == 3:
            self.alignment_beta = 0.1
            self.history_limit = 5
            self.update_interval = 5
            self.exploration_noise = 0
        else:
            self.alignment_beta = 0
            self.history_limit = 0
            self.update_interval = 0
            self.exploration_noise = 0

        self.alignment_active = False
        self.min_sample_samples_for_alignment = 120
        self.top_ratio_for_alignment = 0.15
        # 新单角点正常 Reward ≈ [-8, 5.5]；3.5 仍为“高质量可行”对齐门槛，保留
        self.quality_reward_threshold = 3.5

        if stage == 1:
            self.variance_penalty = 0.2
        elif stage == 2:
            self.variance_penalty = 0.3
        else:
            self.variance_penalty = 0.5

        self.eval_min_pvts = 3
        if stage == 1:
            self.eval_target_pvts = 3
        elif stage == 2:
            self.eval_target_pvts = 4
        else:
            self.eval_target_pvts = 6
        # 代表性 PVT 候选池（训练子集，非最终全 PVT 判定）
        self.representative_pvt_pool = [
            "001", "101", "201", "301", "401",
            "011", "111", "211", "311", "411",
            "021", "121", "221", "321", "421",
        ]

    def append_sample(self, state, reward, *, estimated=False, meta=None):
        """统一追加训练样本，保持 state/reward/估计标签同步。"""
        self.states.append(np.asarray(state, dtype=np.float64).copy())
        self.rewards.append(float(reward))
        self.reward_is_estimated.append(bool(estimated))
        self.reward_meta.append(meta)

    def fit_state_scaler(self, state_data):
        """
        使用提供的状态数据来拟合 state_scaler。
        只关注每个状态向量的前 CONT_ACTION_DIM 个连续特征。
        
        :param state_data: 一个 numpy 数组，形状为 (n_samples, STATE_DIM)
        """
        if state_data is None or len(state_data) == 0:
            print("警告：没有足够的数据拟合 state_scaler")
            return
            
        # 只提取每个样本的前 CONT_ACTION_DIM 个特征
        continuous_features_data = state_data[:, :CONT_ACTION_DIM]
        
        # 使用这些连续特征数据来拟合 scaler
        self.state_scaler.fit(continuous_features_data)
        self.state_scaler_fitted = True
        print(f"state_scaler (MinMax) 已成功拟合，基于 {len(state_data)} 个样本的连续特征。")
        

    def clip(self, x):
        # 确保 x 是一个 numpy 数组
        if isinstance(x, list):
            x = np.array(x)
        
        # 使用 np.clip 进行限制
        return np.clip(x, self.lb[1:], self.ub[1:])


    def verify(self, params, phase="verify"):
        """逐角点仿真；整轮完成后由父进程写一行进度（不逐角点写行）。"""
        params = np.array(params).flatten()
        phase = str(phase or "verify")
        pvt_y_pairs = []
        for pvt in self.pvt_list:
            vdd = VDD_VALUES[int(pvt[1])]
            full_x = np.concatenate([[vdd], params])
            y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase)
            print(f"仿真结果")
            print(f"y | TC: {y[0]} PM: {y[1]} PSRR: {y[2]} Power: {y[3]}")
            pvt_y_pairs.append((pvt, y))
        # 按实际角点数写一行；不把部分 PVT 标成全 15-PVT
        record_progress(phase, pvt_y_pairs)
        return pvt_y_pairs


    def unnormal_X(self,x):   #只处理连续部分
        return np.array(x) * (self.ub[:CONT_ACTION_DIM] - self.lb[:CONT_ACTION_DIM] + 1e-12) + self.lb[:CONT_ACTION_DIM]

    def _pvt_process_idx(self, pvt):
        try:
            return int(str(pvt)[0])
        except Exception:
            return -1

    def _pvt_vdd_idx(self, pvt):
        try:
            return int(str(pvt)[1])
        except Exception:
            return -1

    def _select_representative_pvts(self):
        """训练子集代表性角点：覆盖 cluster 内不同 process/VDD，同 seed 可复现。

        这是训练子集，不是最终全 PVT 判定。数量由 eval_target_pvts / eval_min_pvts 控制。
        """
        source = list(dict.fromkeys([str(p) for p in self.pvt_list]))
        pool = list(dict.fromkeys(source + self.representative_pvt_pool))

        if len(pool) == 0:
            return source

        target = min(self.eval_target_pvts, len(pool))
        if len(pool) >= self.eval_min_pvts:
            target = max(target, self.eval_min_pvts)

        # 确定性 RNG：用 hashlib（勿用内置 hash，PYTHONHASHSEED 会导致跨进程不可复现）
        seed_material = f"{self.stage}|{target}|{','.join(sorted(source))}"
        seed_int = int(hashlib.md5(seed_material.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed_int)

        # 按 process 分组，轮询选取，避免长期只取列表前几个
        by_proc = {}
        for p in source:
            by_proc.setdefault(self._pvt_process_idx(p), []).append(p)
        for proc in by_proc:
            by_proc[proc] = sorted(by_proc[proc])
            rng.shuffle(by_proc[proc])

        selected = []
        procs = sorted(by_proc.keys())
        while len(selected) < target and any(by_proc[p] for p in procs):
            for proc in procs:
                if len(selected) >= target:
                    break
                if by_proc[proc]:
                    selected.append(by_proc[proc].pop(0))

        if len(selected) >= target:
            return selected

        source_proc_set = set(self._pvt_process_idx(p) for p in source)
        source_vdd_set = set(self._pvt_vdd_idx(p) for p in source)
        remaining = [p for p in pool if p not in selected]

        same_proc = [p for p in remaining if self._pvt_process_idx(p) in source_proc_set]
        same_proc_sorted = sorted(
            same_proc,
            key=lambda p: (1 if self._pvt_vdd_idx(p) in source_vdd_set else 0, p),
            reverse=True,
        )
        for p in same_proc_sorted:
            if len(selected) >= target:
                break
            selected.append(p)

        if len(selected) >= target:
            return selected

        others = sorted(p for p in remaining if p not in selected)
        for p in others:
            if len(selected) >= target:
                break
            selected.append(p)

        return selected


    def evaluate(self, params, phase="stage1"):
        """多 PVT 评估，返回 avg, normalized_var, robust, rewards, pvt_y_pairs。

        normalized_var（兼容变量名 var）表示 Var_c(r_c)/N，即 np.var(rewards)/N，
        不是原始方差。robust = avg - lambda * normalized_var。

        所有被选中 corner（含仿真失败的 -50）均参与聚合；rewards[i] 与
        pvt_y_pairs[i] 一一对应。

        并行时：先创建进程池，再对每个成功 submit 的任务 begin_call（计 1 次），
        子进程只跑 Spectre（precounted）；父进程拿到结果后 finish_call。
        避免进程池创建失败时提前虚增全部角点计数。
        """
        rewards = []
        pvt_y_pairs = []
        print(f"self_pvt_list:{self.pvt_list}")

        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)

        selected_pvt_list = self._select_representative_pvts()
        num_selected_pvt = len(selected_pvt_list)
        print(f"Evaluating | phase={phase} | representative_pvts({num_selected_pvt}):{selected_pvt_list}")

        tracker = get_tracker()
        max_workers = 10
        tracker.note_workers(max_workers)
        call_index_by_pvt = {}

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {}
            for pvt in selected_pvt_list:
                fut = executor.submit(_simulate_single_pvt, pvt, params, phase)
                call_index_by_pvt[pvt] = tracker.begin_call(phase)
                futures[fut] = pvt

            for future in as_completed(futures):
                pvt = futures[future]

                try:
                    result = future.result()
                    if len(result) == 3:
                        reward, y, failed = result
                    else:
                        reward, y = result
                        failed = is_failed_result(y)
                except Exception as e:
                    print(f"仿真错误: {str(e)}")
                    y = list(FAIL_Y_PVTF)
                    reward = REWARD_SIMULATION_FAILED
                    failed = True
                tracker.finish_call(
                    failed=failed, y=y, call_id=call_index_by_pvt.get(pvt)
                )
                # 失败 corner 以 REWARD_SIMULATION_FAILED 进入 rewards，参与 robust 聚合
                rewards.append(reward)
                pvt_y_pairs.append((pvt, y))

        # 父进程整批完成后写一行；子进程 precounted 路径不写进度。
        # stage* → stage*_evaluate；initial_injection / transfer_anchor 保持原名。
        if phase in ("stage1", "stage2", "stage3"):
            progress_kind = f"{phase}_evaluate"
        else:
            progress_kind = phase
        record_progress(progress_kind, pvt_y_pairs)

        # var 语义：方差/N（normalized_var），非原始方差
        avg, var, robust = aggregate_robust_reward(rewards, self.variance_penalty)
        print(
            f"rewards: mean={avg} | variance/N={var} | lambda={self.variance_penalty} "
            f"| robust={robust} | N={len(rewards)}"
        )
        return avg, var, robust, rewards, pvt_y_pairs



    def apply_action(self, params, action):

        # 1. 转为 numpy
        if isinstance(params, torch.Tensor):
            params = params.detach().cpu().numpy().flatten()
        elif isinstance(params, list):
            params = np.array(params, dtype=float)
        new_x = params.copy()

        # ==================== 连续动作（归一化空间操作） ====================
        # 提取当前连续物理值（bandgap：R, K + 每管(w,l)，finger走离散动作）
        rk_part = new_x[0:2]                      # R, K
        ws = new_x[2::3]                          # 所有 W
        ls = new_x[3::3]                          # 所有 L
        current_cont_physical = np.concatenate([rk_part, ws, ls])  # shape: (30,)

        # 归一化 → 得到 current_cont_norm (1, 37)
        if self.state_scaler_fitted:
            current_cont_norm = self.state_scaler.transform(current_cont_physical.reshape(1, -1))
        else:
            current_cont_norm = current_cont_physical.reshape(1, -1)  # 


        cont_delta = action['cont_delta'].detach().cpu().numpy().flatten()  # shape: (37,)

        cont_delta = np.clip(cont_delta, -1.5, 1.5)   

        new_cont_norm = current_cont_norm + cont_delta  # shape: (1, 37)

        if self.stage == 3:
            ratio_low, ratio_high = 0.7, 1.5
        else:
            ratio_low, ratio_high = 0.5, 2.0

        new_cont_norm = np.clip(
            new_cont_norm,
            current_cont_norm * ratio_low,
            current_cont_norm * ratio_high
        )

        # 反归一化 → 得到新的物理值
        if self.state_scaler_fitted:
            new_cont_physical = self.state_scaler.inverse_transform(new_cont_norm).flatten()
        else:
            new_cont_physical = new_cont_norm.flatten()

        # 填回原始交错数组
        new_x[0:2] = new_cont_physical[0:2]
        new_x[2::3] = new_cont_physical[2:2+NUM_TRANSISTORS]
        new_x[3::3] = new_cont_physical[2+NUM_TRANSISTORS:2+2*NUM_TRANSISTORS]

        # ==================== 离散动作（finger） ====================
        disc_fingers = action['disc_finger'].detach().cpu().numpy().flatten()
        
        disc_fingers = np.clip(disc_fingers, FINGER_MIN, FINGER_MAX).astype(int)   # 强制 1~40
        new_x[4::3] = disc_fingers
        # print(f"未修建的new_x:{new_x}")
        # ==================== 最终物理约束 clip ====================
        new_x = self.clip(new_x)  # 你的原始 clip 函数，防止超出 lb/ub

        # # 调试打印
        # print(f"cont_delta (norm space, clipped): {cont_delta}")
        # print(f"disc_fingers (final): {disc_fingers}")

        return new_x


    def select_action(self, state, add_entropy=True, entropy_coef=0.1, temp=1.0):
        """
        选择动作，并返回log_prob和entropy_bonus。
        :param state: 当前状态 (torch.Tensor)
        :param add_entropy: 是否添加熵（训练时True，评估时False）
        :param entropy_coef: 熵缩放系数
        :param temp: 温度参数（用于退火，控制探索强度）
        :return: action (dict), log_prob (Tensor), entropy_bonus (Tensor)
        """
        mu, log_std, logits = self.actor(state)
        
        # 连续动作分布（温度缩放std）
        std = log_std.exp() * self.temp
        cont_dist = Normal(mu, std)
        cont_action = cont_dist.rsample() if add_entropy else mu  # rsample用于重参数化梯度
        
        # 离散动作分布（温度软化logits）
        logits /= self.temp
        disc_dist = Categorical(logits=logits)
        finger_idx = disc_dist.sample()
        finger_action = finger_idx + FINGER_MIN
        
        # 计算log_prob（连续+离散）
        cont_log_prob = cont_dist.log_prob(cont_action).sum(-1, keepdim=True)
        disc_log_prob = disc_dist.log_prob(finger_idx).sum(-1, keepdim=True)
        log_prob = cont_log_prob + disc_log_prob
        #print(f"cont_log_prob:{cont_log_prob}")
        #print(f"disc_log_prob:{disc_log_prob}")
        # 计算熵（混合）
        entropy = cont_dist.entropy().mean() + disc_dist.entropy().mean()
        entropy_bonus = entropy * entropy_coef
        #print(f"entropy_bonus:{entropy_bonus}")
        action = {'cont_delta': cont_action, 'disc_finger': finger_action}
        
        if add_entropy:
            return action, log_prob, entropy_bonus
        return action, log_prob, torch.zeros_like(log_prob)

    def update_mean_grandient(self,sample_states):
        """
        使用Critic对Actor产生的样本"打分"，然后再这些样本上
        计算一条"policy gradient(log_pi*advantage)",
        用来更新mean_gradient(主攻方向)

        sample_states:一般传入的是next_final_states(Actor新产生的候选点)
        """
        if sample_states is None:
            return 
        if isinstance(sample_states,np.ndarray):
            states = torch.tensor(
                sample_states,
                dtype=torch.float32,
                device=next(self.actor.parameters()).device
            )
        elif isinstance(sample_states,torch.Tensor):
            states = sample_states.detach().to(next(self.actor.parameters()).device)
        else:
            states = torch.tensor(
                np.array(sample_states),
                dtype=torch.float32,
                device=next(self.actor.parameters()).device
            )
        
        if states.dim() == 1:
            states = states.unsqueeze(0)

        with torch.no_grad():
            values = self.critic(states).squeeze()
        if values.dim() == 0:
            values = values.view(1)

        scores = values.detach()
        scores_np = scores.cpu().numpy().reshape(-1)
        n = len(scores_np)
        if n == 0:
            return 

        #只用top_k个最高分的样本确认主攻方向
        k = max(10,int(n*self.top_ratio_for_alignment))
        k = min(k,n)
        top_indices = np.argsort(scores_np)[-k:]
        states_top = states[top_indices]
        scores_top = scores[top_indices]

        #以top_k个样本的平均值构建baseline,构造advantage
        baseline = scores_top.mean().detach()
        advantages = (scores_top - baseline).detach()

        self.actor.zero_grad()
        _,log_prob,_ = self.select_action(
            states_top,
            add_entropy=False,
            entropy_coef=0.0
        )
        log_prob = log_prob.view(-1)
        
        pg_loss = -(log_prob * advantages).mean()
        pg_loss.backward()

        grads = [
            p.grad.detach().clone().view(-1)
            for p in self.actor.parameters()
            if p.grad is not None
        ]

        if len(grads) == 0:
            return
        
        flat_current = torch.cat(grads)
        
        self.sub_gradients.append(flat_current)
        if len(self.sub_gradients) > self.history_limit:
            self.sub_gradients.pop(0)

        if len(self.sub_gradients) > 0:
            stacked_grads = torch.stack(self.sub_gradients)
            mean_grad = stacked_grads.mean(dim=0)

            if self.stage == 2 and self.exploration_noise > 0:
                noise = torch.normal(
                    0.0,
                    self.exploration_noise,
                    size =mean_grad.shape,
                    device=mean_grad.device
                )
                mean_grad = mean_grad + noise
            
            self.mean_gradient = mean_grad
            print(
                f"第{self.stage}层主攻梯度更新："
                f"范数 {self.mean_gradient.norm().item():.4f}, "
                f"历史长度 {len(self.sub_gradients)}, "
                f"对齐权重 {self.alignment_beta}"
            )

            for p in self.actor.parameters():
                if p.grad is not None:
                    p.grad.zero_()


            
   
    def maybe_activate_alignment(self):
        """判断是否拥有足够的样本"""
        if self.stage < 2:
            return 
        if self.alignment_active == True:
            return 
        if len(self.rewards) < self.min_sample_samples_for_alignment:
            return 
        
        rewards_np = np.array(self.rewards,dtype=float)
        n = len(rewards_np)
        k = max(10,int(n*self.top_ratio_for_alignment))

        #取reward排名前k个样本
        top_indices = np.argsort(rewards_np)[-k:]
        top_rewards = rewards_np[top_indices]
        top_mean = top_rewards.mean()

        if top_mean >= self.quality_reward_threshold:
            self.alignment_active = True
            print(f"主攻方向对齐机制已激活，样本数={n},top:{k}个,平均reward:{top_mean:.3f}")
        else:
            print(f"暂时不启动对其机制")

        


    def _params_to_raw_batch(self, params_list, device):
        """参数列表 → 归一化连续特征 + finger 索引的 RAW_STATE 张量 [B, 44]。"""
        raw_np = np.stack([prepare_raw_state(p) for p in params_list], axis=0)
        cont = raw_np[:, :CONT_ACTION_DIM]
        fingers = raw_np[:, CONT_ACTION_DIM:]
        if not self.state_scaler_fitted:
            self.fit_state_scaler(raw_np)
        norm_cont = self.state_scaler.transform(cont)
        final_np = np.concatenate([norm_cont, fingers], axis=1)
        return torch.tensor(final_np, dtype=torch.float32, device=device)

    def train_step(self):
        if len(self.states) < 30:
            return

        # 样本集裁剪：保留最高 reward 的 keep 个（同步裁剪估计标签）
        # 算法决策：当前策略可能永久删除边界/失败样本；容量已参数化。
        if len(self.states) > self.replay_buffer_soft_limit:
            sorted_indices = np.argsort(self.rewards)[::-1]
            keep_indices = sorted_indices[: self.replay_buffer_keep]
            self.states = [self.states[i] for i in keep_indices]
            self.rewards = [self.rewards[i] for i in keep_indices]
            if len(self.reward_is_estimated) == len(keep_indices) or len(self.reward_is_estimated) > max(keep_indices):
                self.reward_is_estimated = [
                    self.reward_is_estimated[i] if i < len(self.reward_is_estimated) else False
                    for i in keep_indices
                ]
            if len(self.reward_meta) > 0:
                self.reward_meta = [
                    self.reward_meta[i] if i < len(self.reward_meta) else None
                    for i in keep_indices
                ]
            print(f"样本集裁剪完成！当前样本数量：{len(self.states)}")

        print(f"当前样本数量：{len(self.states)}")

        batch_params = self.states
        batch_rewards = np.array(self.rewards, dtype=np.float64)
        device = next(self.actor.parameters()).device

        final_batch_states = self._params_to_raw_batch(batch_params, device)

        batch_rewards_reshaped = batch_rewards.reshape(-1, 1)
        self.reward_scaler.fit(batch_rewards_reshaped)
        batch_rewards_scaled = torch.tensor(
            self.reward_scaler.transform(batch_rewards_reshaped).flatten(),
            dtype=torch.float32,
            device=device,
        )  # 监督标签，禁止 requires_grad

        print("Critic训练")
        for _ in range(20):
            self.critic_optimizer.zero_grad()
            values = self.critic(final_batch_states).squeeze(-1)
            if values.dim() == 0:
                values = values.view(1)
            baseline = values.mean().detach()
            advantages = batch_rewards_scaled - baseline
            critic_loss = (
                F.mse_loss(values, batch_rewards_scaled)
                + 0.01 * advantages.var(unbiased=False)
                + 1e-5 * sum(p.pow(2).sum() for p in self.critic.parameters() if p.requires_grad)
            )
            critic_loss.backward()
            self.critic_optimizer.step()
            self.value_ema = 0.05 * batch_rewards_scaled.mean().item() + 0.95 * self.value_ema

        print("actor训练")
        for _ in range(20):
            self.step_count += 1
            entropy_coef_now = max(
                self.entropy_coef_end,
                self.entropy_coef_start * (self.entropy_decay ** self.step_count),
            )

            self.actor_optimizer.zero_grad()
            action, log_prob, entropy_bonus = self.select_action(
                final_batch_states,
                add_entropy=True,
                entropy_coef=entropy_coef_now,
            )

            next_batch_x = []
            for b, cont_delta, disc_finger in zip(
                batch_params, action["cont_delta"], action["disc_finger"]
            ):
                a = {"cont_delta": cont_delta, "disc_finger": disc_finger}
                next_x = self.clip(self.apply_action(b, a))
                next_batch_x.append(next_x)

            next_final_states = self._params_to_raw_batch(next_batch_x, device)

            with torch.no_grad():
                v_s = self.critic(final_batch_states).squeeze(-1)
                v_sp = self.critic(next_final_states).squeeze(-1)
                if v_s.dim() == 0:
                    v_s = v_s.view(1)
                if v_sp.dim() == 0:
                    v_sp = v_sp.view(1)

            adv = (v_sp - v_s).reshape(-1)
            # 单样本 std 安全分支，避免 NaN
            if adv.numel() <= 1:
                adv = adv - adv.mean()
            else:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            adv = adv.detach()

            log_prob = log_prob.reshape(-1)
            entropy_bonus = entropy_bonus.reshape(-1)
            if entropy_bonus.numel() == 1 and log_prob.numel() > 1:
                entropy_bonus = entropy_bonus.expand_as(log_prob)
            assert log_prob.shape == adv.shape, (
                f"actor loss 广播风险: log_prob={tuple(log_prob.shape)} adv={tuple(adv.shape)}"
            )
            assert entropy_bonus.shape == log_prob.shape, (
                f"entropy 形状不匹配: {tuple(entropy_bonus.shape)} vs {tuple(log_prob.shape)}"
            )

            per_sample = log_prob * adv + entropy_bonus
            assert per_sample.dim() == 1, f"期望 [B]，得到 {tuple(per_sample.shape)}"
            actor_loss = -per_sample.mean()
            assert actor_loss.ndim == 0, "actor_loss 必须为标量"

            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
            self.actor_optimizer.step()

            self.temp = max(0.1, self.temp * 0.995)


            # #version2

            # predicted_value = self.critic(next_final_states)

            # actor_loss = -(log_prob*advantages.detach()+entropy_bonus).mean()

           
                
            # actor_loss.backward()
            # self.actor_optimizer.step()

            # self.temp = max(0.1, self.temp * 0.995)

            


    # def generate_candidates_step(self, num_candidates=2):
    #     """
    #     生成指定数量的新候选点。
    #     - 策略：首先选出 rewards 前 50 名的样本作为候选池，然后从中随机抽取 num_candidates 个样本作为起点。
    #     """
        
    #     if len(self.states) < num_candidates:
    #         print(f"错误：状态缓冲区 ({len(self.states)}) 小于请求的候选点数 ({num_candidates})。请先收集更多初始样本。")
    #         return
        

        
    #     # =========================================================================
    #     # 1. 确定采样池 (Top 20 或 整个 Buffer)
    #     # =========================================================================
        
    #     target_pool_size = 20
        
    #     if len(self.states) >= target_pool_size:
    #         # 样本足够：使用 rewards 前 50 名的样本
    #         # 获取 rewards 降序排列的索引
    #         sorted_indices = np.argsort(self.rewards)[::-1]
    #         # 选取前 50 个索引作为采样池
    #         pool_indices = sorted_indices[:target_pool_size]
    #     else:
    #         pool_indices = np.arange(len(self.states))
    #         print(f"⭐ 采样策略：样本不足 {target_pool_size}，从全部 {len(self.states)} 个样本中选择起点。")
            
    #     # 2. 从采样池中随机抽取 num_candidates 个样本索引
    #     # 由于 num_candidates=2 且 pool_indices 至少有 2 个元素（已被检查），所以 replace=False 安全
    #     idx = np.random.choice(pool_indices, num_candidates, replace=False)
        
    #     # Retrieve raw parameters using the indices 'idx'
    #     batch_params = [self.states[i] for i in idx]

    #     # =========================================================================
    #     # 3. Scaler 更新 
    #     # =========================================================================
        
    #     all_states_list = [prepare_state(p, self.embedding).cpu().numpy() for p in self.states]
    #     all_states_np = np.array(all_states_list)
    #     all_cont_features = all_states_np[:, :CONT_ACTION_DIM]
        
    #     self.state_scaler.fit(all_cont_features)
    #     self.state_scaler_fitted = True

    #     # =========================================================================
    #     # 4. 状态准备、动作生成与应用 
    #     # =========================================================================
        
    #     # 准备状态 (Prepare -> Normalize -> Tensor)
    #     raw_batch_states_list = [prepare_state(p, self.embedding).cpu().numpy() for p in batch_params]
    #     raw_batch_states = np.array(raw_batch_states_list)
        
    #     continuous_part = raw_batch_states[:, :CONT_ACTION_DIM]
    #     embedding_part = raw_batch_states[:, CONT_ACTION_DIM:]
        
    #     normalized_continous_part = self.state_scaler.transform(continuous_part)
    #     final_batch_states_np = np.concatenate([normalized_continous_part, embedding_part], axis=1)
        
    #     final_batch_states = torch.tensor(
    #         final_batch_states_np, 
    #         dtype=torch.float32, 
    #         device=next(self.actor.parameters()).device
    #     )

        
    #     action,_,_ = self.select_action(final_batch_states,add_entropy=True)
    #     new_candidates = []
    #     for b_phys,cont_delta_tensor,disc_finger_tensor in zip(
    #         batch_params,
    #         action['cont_delta'],
    #         action['disc_finger']
    #     ):
    #         single_action={
    #             'cont_delta':cont_delta_tensor,
    #             'disc_finger':disc_finger_tensor
    #         }
    #         next_x_phys = self.apply_action(b_phys,single_action)
    #         new_candidates.append(next_x_phys)

    #     print(f"✅ 成功生成 {len(new_candidates)} 个新的探索候选点，已添加到 self.candidates。")
    #     return new_candidates

    
    def generate_candidates_step(self, num_candidates=2):
        """
        生成至多 num_candidates 个新候选点（不重复起点）。

        策略说明（与实现一致）：
          1) 从 rewards 前 20 的池中随机抽取起点（非确定性「全局最优」）；
          2) 每个起点采样 K 次动作，用 Critic 打分后从 top-2 中随机选 1 个。
        """
        if len(self.states) < num_candidates:
            print(
                f"错误：状态缓冲区 ({len(self.states)}) 小于请求的候选点数 "
                f"({num_candidates})。请先收集更多初始样本。"
            )
            return []

        target_pool_size = 20
        if len(self.states) >= target_pool_size:
            sorted_indices = np.argsort(self.rewards)[::-1]
            pool_indices = sorted_indices[:target_pool_size]
        else:
            pool_indices = np.arange(len(self.states))
            print(
                f"采样策略：样本不足 {target_pool_size}，"
                f"从全部 {len(self.states)} 个样本中随机选择起点。"
            )

        idx = np.random.choice(pool_indices, num_candidates, replace=False)
        batch_params = [self.states[i] for i in idx]

        device = next(self.actor.parameters()).device
        all_raw = np.stack([prepare_raw_state(p) for p in self.states], axis=0)
        self.fit_state_scaler(all_raw)

        final_batch_states = self._params_to_raw_batch(batch_params, device)

        K = 24 if self.stage == 3 else 16
        repeated_states = final_batch_states.repeat_interleave(K, dim=0)
        action, _, _ = self.select_action(repeated_states, add_entropy=True)
        repeated_params = [p for p in batch_params for _ in range(K)]

        all_candidates = []
        for b_phys, cont_delta_tensor, disc_finger_tensor in zip(
            repeated_params, action["cont_delta"], action["disc_finger"]
        ):
            single_action = {
                "cont_delta": cont_delta_tensor,
                "disc_finger": disc_finger_tensor,
            }
            next_x_phys = self.clip(self.apply_action(b_phys, single_action))
            all_candidates.append(next_x_phys)

        cand_final_states = self._params_to_raw_batch(all_candidates, device)
        with torch.no_grad():
            scores = self.critic(cand_final_states).squeeze(-1)
            scores_np = scores.detach().cpu().numpy().reshape(-1)

        new_candidates = []
        for i in range(num_candidates):
            start = i * K
            end = (i + 1) * K
            group_scores = scores_np[start:end]
            top_count = min(2, len(group_scores))
            top_offsets = np.argsort(group_scores)[-top_count:]
            # 在 Critic top-2 中随机选一（非严格 argmax）
            best_offset = int(random.choice(top_offsets.tolist()))
            new_candidates.append(all_candidates[start + best_offset])

        print(
            f"成功生成 {len(new_candidates)} 个候选"
            f"（请求={num_candidates}，每起点采样 {K} 次，Critic top-2 随机选）。"
        )
        return new_candidates[:num_candidates]
