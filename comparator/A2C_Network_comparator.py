import math
import random
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from progress_recorder import record_progress
from simulation_tracker import (
    FAIL_Y_EXCEPTION,
    FAIL_Y_PVTF,
    get_tracker,
    is_failed_result,
    run_spectre_simulation,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.distributions import Categorical, Normal
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    F = None
    optim = None
    Categorical = None
    Normal = None
    TORCH_AVAILABLE = False

# ================================= 常量定义 =================================
NUM_TRANSISTORS = 8
FINGER_MIN = 1
FINGER_MAX = 20
FINGER_RANGE = FINGER_MAX - FINGER_MIN + 1  # embedding/action 索引范围 [0, 19]
EMBED_DIM = 8

# Comparator 参数布局（不含固定 VDD）：
# [C0] + 8 * [W, L, NF]
CONT_EXTRA = 1
CONT_PER_TRANS = 2
PARAM_CONT_DIM = CONT_EXTRA + NUM_TRANSISTORS * CONT_PER_TRANS
PARAM_EMBED_DIM = NUM_TRANSISTORS * EMBED_DIM
STATE_DIM = PARAM_CONT_DIM + PARAM_EMBED_DIM
CONT_ACTION_DIM = PARAM_CONT_DIM
DISC_ACTION_DIM = NUM_TRANSISTORS

SPECS = {
    # 正式约束唯一配置源（微单位）：Offset(μV), Power(μW), InputNoise(μV)
    # 三个指标均为越小越好；bound 为正式约束上界。
    "Offset": {"max": 1500.0, "bound": 650.0, "weight": -1.0},
    "Power": {"max": 200.0, "bound": 50.0, "weight": -1.0},
    "InputNoise": {"max": 1000.0, "bound": 30.0, "weight": -1.0},
}

# 具名 reward 常量（不同语义不可混用）
REWARD_SIMULATION_FAILED = -50.0   # 仿真失败 / 异常占位 / 不可解析
REWARD_SEVERE_VIOLATION = -30.0    # 可解析但明显非物理（Offset/Power/Noise <= 0）

# 仿真异常占位：兼容旧引用名（真实常量定义在 simulation_tracker）
_SIM_FAIL_THRESHOLD = 1e6
_SIM_FAIL_Y = tuple(FAIL_Y_EXCEPTION)
_SIM_FAIL_Y_PVTF = tuple(FAIL_Y_PVTF)

VDD_VALUES = [3.20, 3.30, 3.40]

# ================================ 工具函数 ================================

# 兼容旧引用：外部若仍 import simulate_function，导向统一包装（默认 phase=unknown）
simulate_function = lambda pvt, x: run_spectre_simulation(pvt, x, phase="unknown")


def _split_comparator_params(params, transistor_start=0):
    # 将扁平参数拆成：晶体管 W/L/NF 三类序列 + 其他连续参数（如末尾 c0）
    params = np.array(params, dtype=float).flatten()
    trans_dim = NUM_TRANSISTORS * 3

    trans_block = params[transistor_start : transistor_start + trans_dim]
    extra_prefix = params[:transistor_start]
    extra_suffix = params[transistor_start + trans_dim :]

    extra = np.concatenate([extra_prefix, extra_suffix]) if (len(extra_prefix) + len(extra_suffix)) > 0 else np.array([], dtype=float)
    ws = trans_block[0::3]
    ls = trans_block[1::3]
    nfs = trans_block[2::3]
    return extra, ws, ls, nfs


def prepare_state(params, embedding_layer, transistor_start=0):
    # 状态构造思路：
    # 1) 连续参数直接拼接
    # 2) NF 离散参数先经过 embedding，再拼接到连续参数后面
    device = next(embedding_layer.parameters()).device
    extra, ws, ls, nfs = _split_comparator_params(params, transistor_start)
    fingers = np.clip(nfs, FINGER_MIN, FINGER_MAX).astype(int)
    finger_indices = fingers - FINGER_MIN
    
    # 创建 finger_tensor 并通过 embedding_layer
    finger_tensor = torch.tensor(finger_indices, dtype=torch.long, device=device)
    finger_embeds = embedding_layer(finger_tensor).view(-1)

    # 拼接连续参数
    cont_part = np.concatenate([extra, ws, ls])
    
    # 拼接归一化后的连续参数和 embedding 输出
    full_state = np.concatenate([cont_part, finger_embeds.detach().cpu().numpy()])
    return torch.tensor(full_state, dtype=torch.float32, device=device)


def _simulate_single_pvt(pvt, params, phase="stage1"):
    """单个 PVT 仿真（ProcessPool 子进程入口）。

    计数由父进程在成功 submit 后 begin_call；此处 precounted=True，只跑 Spectre。
    """
    vdd = VDD_VALUES[int(pvt[1])]
    full_x = np.concatenate([[vdd], np.array(params, dtype=float).flatten()])
    y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase, precounted=True)

    if is_failed_result(y):
        print(f"仿真失败 | PVT={pvt} | 返回结果={y}")
        return REWARD_SIMULATION_FAILED, y, True

    print(
        f"y | PVT={pvt} Offset: {y[0]} Power: {y[1]} InputNoise: {y[2]}"
    )
    fom = FOMCalculator().get_fom(y)
    r = calculate_reward(y, fom)
    return r, y, False


# =============================== FOM计算 ================================

_INVALID_FOM = -1.0
_FOM_FEASIBLE_TOL = 1e-12


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def compute_fom_components(y):
    """单角点 FoM 公共分量入口。

    y = [Offset, Power, InputNoise]（微单位）
    正式 bound 来自 SPECS：Offset<=650, Power<=50, InputNoise<=30。
    违反量 V>0 时 FoM=-V；刚好可行时 FoM=0；可行后 FoM=0.5*G ∈ [0, 0.5]。
    无效输入返回稳定负值 fom=-1.0（非 NaN）。
    """
    invalid = {
        "v_offset": 1.0,
        "v_power": 1.0,
        "v_noise": 1.0,
        "g_offset": 0.0,
        "g_power": 0.0,
        "g_noise": 0.0,
        "V": 1.0,
        "G": 0.0,
        "is_feasible": False,
        "fom": _INVALID_FOM,
    }
    if y is None:
        return dict(invalid)
    try:
        vals = [float(v) for v in list(y)[:3]]
    except (TypeError, ValueError):
        return dict(invalid)
    if len(vals) < 3 or any(math.isnan(v) or math.isinf(v) for v in vals):
        return dict(invalid)

    offset, power, noise = vals
    b_offset = float(SPECS["Offset"]["bound"])
    b_power = float(SPECS["Power"]["bound"])
    b_noise = float(SPECS["InputNoise"]["bound"])

    v_offset = _clip01((offset - b_offset) / b_offset)
    v_power = _clip01((power - b_power) / b_power)
    v_noise = _clip01((noise - b_noise) / b_noise)

    g_offset = _clip01((b_offset - offset) / b_offset)
    g_power = _clip01((b_power - power) / b_power)
    g_noise = _clip01((b_noise - noise) / b_noise)

    V = (v_offset + v_power + v_noise) / 3.0
    G = (g_offset + g_power + g_noise) / 3.0
    is_feasible = V <= _FOM_FEASIBLE_TOL
    fom = 0.5 * G if is_feasible else -V

    return {
        "v_offset": v_offset,
        "v_power": v_power,
        "v_noise": v_noise,
        "g_offset": g_offset,
        "g_power": g_power,
        "g_noise": g_noise,
        "V": float(V),
        "G": float(G),
        "is_feasible": bool(is_feasible),
        "fom": float(fom),
    }


class FOMCalculator:
    def __init__(
        self,
        bounds=None,
        mins=(0.0, 0.0, 0.0),
        maxs=None,
        weights=None,
    ):
        # 旧参数保留以兼容调用方；单角点 FoM 统一走 compute_fom_components（用正式 bound，不用 max）。
        if bounds is None:
            bounds = (
                SPECS["Offset"]["bound"],
                SPECS["Power"]["bound"],
                SPECS["InputNoise"]["bound"],
            )
        if maxs is None:
            maxs = (
                SPECS["Offset"]["max"],
                SPECS["Power"]["max"],
                SPECS["InputNoise"]["max"],
            )
        if weights is None:
            weights = (
                SPECS["Offset"]["weight"],
                SPECS["Power"]["weight"],
                SPECS["InputNoise"]["weight"],
            )
        self.bounds = np.array(bounds, dtype=float)
        self.mins = np.array(mins, dtype=float)
        self.maxs = np.array(maxs, dtype=float)
        self.weights = np.array(weights, dtype=float)

    def calculate_FOM(self, y):
        """y: [Offset, Power, InputNoise] -> 单角点 FoM（越大越好）。"""
        return float(compute_fom_components(y)["fom"])

    def get_fom(self, results):
        return self.calculate_FOM(results)

# ============================== 奖励函数 ==============================

def calculate_reward(y, fom, alpha=5.0, beta=3.0, gamma=3.0):
    """单角点 Reward：r = α·FoM + β·I_feas·U_power − γ·V。

    处理顺序：
      1) 仿真失败 / 占位 / 无法解析 → REWARD_SIMULATION_FAILED (-50)
      2) 可解析但 Offset<=0 或 Power<=0 或 InputNoise<=0 → REWARD_SEVERE_VIOLATION (-30)
      3) 其余一律走统一公式（普通超标由 V 连续处罚，不做固定惩罚）

    FoM / V / is_feasible 一律来自 compute_fom_components；fom 入参仅保留接口兼容。
    系数默认 α=5, β=3, γ=3。
    """
    _ = fom  # 接口兼容；真实 FoM 由公共分量函数给出
    if is_failed_result(y):
        return REWARD_SIMULATION_FAILED

    offset, power, noise = [float(v) for v in y[:3]]

    # 明显非物理但可解析：不做连续 V 处罚，直接固定值
    if offset <= 0.0 or power <= 0.0 or noise <= 0.0:
        return REWARD_SEVERE_VIOLATION

    comps = compute_fom_components(y)
    FoM = float(comps["fom"])
    V = float(comps["V"])
    I_feas = 1.0 if comps["is_feasible"] else 0.0
    b_power = float(SPECS["Power"]["bound"])
    U_power = float(np.clip((b_power - power) / b_power, 0.0, 1.0))

    return float(alpha * FoM + beta * I_feas * U_power - gamma * V)

# ============================== A2C 网络定义 ==============================

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        # 每个 NF（离散值）映射到一个低维向量
        self.embedding = nn.Embedding(FINGER_RANGE, EMBED_DIM)

        self.fc_shared = nn.Sequential(
            nn.Linear(STATE_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.cont_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, CONT_ACTION_DIM * 2),
        )
        self.disc_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, DISC_ACTION_DIM * FINGER_RANGE),
        )

    def forward(self, state):
        # 连续动作输出均值/方差，离散动作输出 logits
        shared = self.fc_shared(state)
        cont_out = self.cont_head(shared)
        mu, log_std = cont_out.chunk(2, dim=-1)
        mu = torch.tanh(mu) * 0.5
        log_std = log_std.clamp(-3.5, 3.5)
        logits = self.disc_head(shared).view(-1, DISC_ACTION_DIM, FINGER_RANGE)
        return mu, log_std, logits


class Critic(nn.Module):
    def __init__(self, state_dim=STATE_DIM):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc_v = nn.Linear(64, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc_v(x)

# ============================= A2C Agent 定义 ==============================

class RobustA2CAgent:
    def __init__(self, pvt_list, bounds, stage):
        self.pvt_list = pvt_list
        self.bounds = np.array(bounds, dtype=float)
        self.lb = self.bounds[:, 0]
        self.ub = self.bounds[:, 1]

        self.stage = stage
        if stage == 1:
            self.variance_penalty = 0.2
        elif stage == 2:
            self.variance_penalty = 0.3
        else:
            self.variance_penalty = 0.5

        # comparator 当前参数顺序固定为：[W,L,NF]*8 + [c0]
        self.transistor_start = 0
        self.transistor_param_dims = NUM_TRANSISTORS * 3
        self.temp = 0.7
        self.value_ema = 0.0
        self.step_count = 0
        # self.debug_action = False

        self.states = []
        self.rewards = []
        self.candidates = []

        self.fom_calculator = FOMCalculator()

        self.state_scaler_fitted = False
        self.cont_lb, self.cont_ub = self._extract_continuous(self.lb), self._extract_continuous(self.ub)

        self.use_torch = TORCH_AVAILABLE
        if self.use_torch:
            self.actor = Actor()
            self.critic = Critic()
            self.embedding = self.actor.embedding
            self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=1e-4)
            self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=1e-3)

    def _extract_continuous(self, x):
        # 提取连续特征顺序：其他连续参数（如 c0）+ 所有 W + 所有 L
        x = np.array(x, dtype=float).flatten()
        trans_block = x[self.transistor_start : self.transistor_start + self.transistor_param_dims]
        extra_prefix = x[: self.transistor_start]
        extra_suffix = x[self.transistor_start + self.transistor_param_dims :]
        extra = np.concatenate([extra_prefix, extra_suffix]) if (len(extra_prefix) + len(extra_suffix)) > 0 else np.array([], dtype=float)

        ws = trans_block[0::3]
        ls = trans_block[1::3]
        return np.concatenate([extra, ws, ls])

    def _inject_continuous(self, x, cont_vals):
        # 将连续特征按既定布局回填到原始交错参数向量，不改变 c0 在末尾的位置
        x = np.array(x, dtype=float).flatten().copy()
        cont_vals = np.array(cont_vals, dtype=float).flatten()

        extra_len = len(x) - self.transistor_param_dims
        extra_vals = cont_vals[:extra_len]
        split = self.transistor_start
        if split > 0:
            x[:split] = extra_vals[:split]
        x[self.transistor_start + self.transistor_param_dims :] = extra_vals[split:]

        ws = cont_vals[extra_len : extra_len + NUM_TRANSISTORS]
        ls = cont_vals[extra_len + NUM_TRANSISTORS : extra_len + NUM_TRANSISTORS * 2]

        trans_block = x[self.transistor_start : self.transistor_start + self.transistor_param_dims].copy()
        trans_block[0::3] = ws
        trans_block[1::3] = ls
        x[self.transistor_start : self.transistor_start + self.transistor_param_dims] = trans_block
        return x

    def _normalize_cont(self, cont_vals):
        return (cont_vals - self.cont_lb) / (self.cont_ub - self.cont_lb + 1e-12)

    def _denormalize_cont(self, cont_norm):
        return cont_norm * (self.cont_ub - self.cont_lb + 1e-12) + self.cont_lb

    def fit_state_scaler(self, state_data):
        # 这里保留与 gainboosting 同名接口，当前版本仅作为启用标记
        if state_data is None or len(state_data) == 0:
            print("警告：没有足够的数据拟合 state_scaler")
            return
        self.state_scaler_fitted = True

    def clip(self, x):
        # 统一参数安全裁剪：先整体 clip，再将 NF 强制为整数
        x = np.array(x, dtype=float).flatten()
        x = np.clip(x, self.lb, self.ub)

        for idx in range(self.transistor_start + 2, len(x), 3):
            x[idx] = int(round(x[idx]))
        return x

    def verify(self, params, phase="verify"):
        """逐角点仿真；整轮完成后由父进程写一行进度（不逐角点写行）。

        少量角点不得标为全 PVT；是否 full_45pvt 由进度记录器按覆盖判定。
        """
        params = np.array(params, dtype=float).flatten()
        phase = str(phase or "verify")
        pvt_y_pairs = []
        for pvt in self.pvt_list:
            vdd = VDD_VALUES[int(pvt[1])]
            full_x = np.concatenate([[vdd], params])
            y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase)
            print(
                f"verify | PVT={pvt} Offset: {y[0]} Power: {y[1]} InputNoise: {y[2]}"
            )
            pvt_y_pairs.append((pvt, y))
        record_progress(phase, pvt_y_pairs)
        return pvt_y_pairs

    def _default_eval_phase(self, phase=None):
        """未显式传 phase 时按 agent.stage 映射；勿把注入/锚点误记为 stage1。"""
        if phase is not None:
            return str(phase)
        return {1: "stage1", 2: "stage2", 3: "stage3"}.get(int(self.stage), "stage1")

    def evaluate(self, params, phase=None):
        """在当前 agent 覆盖的 PVT 集合上并行评估鲁棒回报。

        并行时：先创建进程池，再对每个成功 submit 的任务 begin_call（计 1 次），
        子进程只跑 Spectre（precounted）；父进程拿到结果后 finish_call，并写一行进度。
        """
        phase = self._default_eval_phase(phase)
        rewards = []
        pvt_y_pairs = []
        print(f"self_pvt_list:{self.pvt_list}")

        if not self.pvt_list:
            print("警告：当前 agent 的 pvt_list 为空，返回惩罚性评估结果")
            penalty_reward = REWARD_SIMULATION_FAILED
            return penalty_reward, 0.0, penalty_reward, [penalty_reward], []

        params = np.array(params, dtype=np.float32).flatten()

        num_selected_pvt = max(1, math.ceil(1.0 * len(self.pvt_list)))
        selected_pvt_list = random.sample(self.pvt_list, num_selected_pvt)
        print(f"Evaluating | phase={phase} | selected_pvt_list:{selected_pvt_list}")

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
                    y = list(_SIM_FAIL_Y)
                    reward = REWARD_SIMULATION_FAILED
                    failed = True
                tracker.finish_call(
                    failed=failed, y=y, call_id=call_index_by_pvt.get(pvt)
                )
                rewards.append(reward)
                pvt_y_pairs.append((pvt, y))

        # 父进程在整批完成后写一行；子进程 precounted 路径不写进度
        if phase in ("stage1", "stage2", "stage3"):
            progress_kind = f"{phase}_evaluate"
        else:
            progress_kind = phase
        record_progress(progress_kind, pvt_y_pairs)

        avg = float(np.mean(rewards))
        var = float(np.var(rewards) / max(1, num_selected_pvt))
        robust = float(avg - self.variance_penalty * var)
        print(f"rewards: 均值{avg} | 方差：{var} | robust:{robust}")
        return avg, var, robust, rewards, pvt_y_pairs

    def apply_action(self, params, action):
        # 动作应用逻辑：
        # 1) 连续部分在归一化空间做增量（硬限制每步改动）
        # 2) 离散部分直接替换 NF
        # 3) 最终统一 clip
        if isinstance(params, torch.Tensor):
            params = params.detach().cpu().numpy().flatten()
        elif isinstance(params, list):
            params = np.array(params, dtype=float)

        new_x = np.array(params, dtype=float).copy()

        # ==================== 连续动作（归一化空间操作） ====================
        current_cont_physical = self._extract_continuous(new_x)
        current_cont_norm = self._normalize_cont(current_cont_physical)

        cont_delta = action["cont_delta"].detach().cpu().numpy().flatten()
        cont_delta = np.clip(cont_delta, -0.05, 0.05)  # 每步最多 ±5%（归一化空间）

        new_cont_norm = current_cont_norm + cont_delta
        new_cont_norm = np.clip(new_cont_norm, 0.0, 1.0)

        # 进一步做物理空间硬限制：每维最多 ±5%
        new_cont_physical_raw = self._denormalize_cont(new_cont_norm)
        ratio_limit = 0.05
        lower_raw = current_cont_physical * (1.0 - ratio_limit)
        upper_raw = current_cont_physical * (1.0 + ratio_limit)
        lower_phys = np.minimum(lower_raw, upper_raw)
        upper_phys = np.maximum(lower_raw, upper_raw)
        new_cont_physical = np.clip(new_cont_physical_raw, lower_phys, upper_phys)

        new_x = self._inject_continuous(new_x, new_cont_physical)

        # 注入离散参数
        disc_fingers = action["disc_finger"].detach().cpu().numpy().flatten()
        disc_fingers = np.clip(disc_fingers, FINGER_MIN, FINGER_MAX).astype(int)
        new_x[self.transistor_start + 2 :: 3] = disc_fingers

        return self.clip(new_x)

    def select_action(self, state, add_entropy=True, entropy_coef=0.015):
        """
        选择动作，并返回log_prob和entropy_bonus。
        :param state: 当前状态 (torch.Tensor)
        :param add_entropy: 是否添加熵（训练时True，评估时False）
        :param entropy_coef: 熵缩放系数
        :return: action (dict), log_prob (Tensor), entropy_bonus (Tensor)
        """
        # 混合动作采样：连续 Normal + 离散 Categorical
        mu, log_std, logits = self.actor(state)

        # 连续动作分布（温度缩放std）
        std = log_std.exp() * self.temp
        cont_dist = Normal(mu, std)
        cont_action = cont_dist.rsample() if add_entropy else mu

        # 离散动作分布（温度软化logits）
        logits = logits / self.temp
        disc_dist = Categorical(logits=logits)
        finger_idx = disc_dist.sample()
        finger_action = finger_idx + FINGER_MIN

        # 计算log_prob（连续+离散）
        cont_log_prob = cont_dist.log_prob(cont_action).sum(-1, keepdim=True)
        disc_log_prob = disc_dist.log_prob(finger_idx).sum(-1, keepdim=True)
        log_prob = cont_log_prob + disc_log_prob

        # 计算熵（混合）
        entropy = cont_dist.entropy().mean() + disc_dist.entropy().mean()
        entropy_bonus = entropy * entropy_coef

        action = {"cont_delta": cont_action, "disc_finger": finger_action}

        if add_entropy:
            return action, log_prob, entropy_bonus
        return action, log_prob, torch.zeros_like(log_prob)

    def _prepare_state_batch(self, param_batch):
        # 将一批物理参数转换为网络输入状态（含归一化 + embedding）
        raw_states = [prepare_state(p, self.embedding, self.transistor_start).detach().cpu().numpy() for p in param_batch]
        raw_states = np.array(raw_states)

        cont_part = raw_states[:, :CONT_ACTION_DIM]
        emb_part = raw_states[:, CONT_ACTION_DIM:]

        norm_cont = self._normalize_cont(cont_part)
        final_np = np.concatenate([norm_cont, emb_part], axis=1)

        device = next(self.actor.parameters()).device
        return torch.tensor(final_np, dtype=torch.float32, device=device)

    def warm_up_on_elite_samples(self, elite_states, elite_rewards, epochs=4, lr_mult=2.0):
        # 对齐 gainboosting：用精英样本对 actor+critic 做联合预热
        if not self.use_torch:
            return
        if len(elite_states) < 3:
            print("精英样本太少，跳过预训练")
            return

        original_lr = self.actor_optimizer.param_groups[0]["lr"]
        for g in self.actor_optimizer.param_groups:
            g["lr"] *= lr_mult

        print(f"预训练开始 | 样本数: {len(elite_states)} | epochs: {epochs}")

        for epoch in range(epochs):
            elite_batch = random.sample(
                list(zip(elite_states, elite_rewards)),
                min(32, len(elite_states)),
            )

            for params, reward in elite_batch:
                state = prepare_state(params, self.embedding, self.transistor_start).unsqueeze(0)

                mu, log_std, logits = self.actor(state)

                target_mu = torch.zeros_like(mu)
                target_idx = torch.argmax(logits, dim=-1).view(-1)
                loss_actor = F.mse_loss(mu, target_mu) + 0.1 * F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    target_idx,
                )

                value = self.critic(state).squeeze()
                loss_critic = F.mse_loss(
                    value,
                    torch.tensor([reward], device=state.device, dtype=torch.float32),
                )

                total_loss = loss_actor + loss_critic

                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                total_loss.backward()
                self.actor_optimizer.step()
                self.critic_optimizer.step()

            print(f" Epoch {epoch + 1} | Avg Loss: {total_loss.item():.2f}")

        for g in self.actor_optimizer.param_groups:
            g["lr"] = original_lr

        print("预训练完成！")

    def train_step(self):
        # 按 gainboosting 的训练逻辑迁移：采样 -> critic(含正则) -> actor(A2C)
        if len(self.states) < 30:
            return

        # ========================== 样本集裁剪，保留前600个高reward的样本 ==========================
        if len(self.states) > 600:
            # 按照reward从高到低排序，保留前600个样本
            sorted_indices = np.argsort(self.rewards)[::-1]
            keep_indices = sorted_indices[:600]
            self.states = [self.states[i] for i in keep_indices]
            self.rewards = [self.rewards[i] for i in keep_indices]
            print(f"样本集裁剪完成！当前样本数量：{len(self.states)}")

        print(f"当前样本数量：{len(self.states)}")

        if not self.use_torch:
            return

        batch_size = min(200, len(self.states))
        weights = np.array(self.rewards, dtype=float) + 35.0
        weights = np.clip(weights, 1.0, None)
        weights = weights ** 1.6
        weights = weights / weights.sum()

        indices = np.random.choice(len(self.states), batch_size, replace=False, p=weights)
        batch_params = [self.states[i] for i in indices]
        batch_rewards = np.array([self.rewards[i] for i in indices], dtype=float)

        batch_states = self._prepare_state_batch(batch_params)

        reward_min = float(batch_rewards.min())
        reward_max = float(batch_rewards.max())
        reward_span = reward_max - reward_min
        if reward_span < 1e-12:
            rewards_scaled = np.zeros_like(batch_rewards)
        else:
            rewards_scaled = (batch_rewards - reward_min) / (reward_span + 1e-12)

        rewards_tensor = torch.tensor(
            rewards_scaled,
            dtype=torch.float32,
            device=next(self.actor.parameters()).device,
            requires_grad=True,
        )

        # ========================== 训练 critic ==========================
        print("开始训练 critic...")
        for _ in range(10):
            self.critic_optimizer.zero_grad()
            values = self.critic(batch_states).squeeze(-1)
            baseline = values.mean().detach()
            advantages = rewards_tensor - baseline
            critic_loss = (
                F.mse_loss(values, rewards_tensor)
                + 0.01 * advantages.var()
                + 1e-5 * sum(p.pow(2).sum() for p in self.critic.parameters())
            )
            critic_loss.backward()
            self.critic_optimizer.step()
            self.value_ema = 0.05 * rewards_tensor.mean() + 0.95 * self.value_ema
        print("critic 训练完成！")
        
        # ========================== 训练 actor ==========================
        print("开始训练 actor...")
        for _ in range(10):
            self.step_count += 1
            self.actor_optimizer.zero_grad()
            action, log_prob, entropy_bonus = self.select_action(batch_states)

            next_batch_x = []
            for b, cont_delta, disc_finger in zip(batch_params, action["cont_delta"], action["disc_finger"]):
                # 为每个参数组 b 创建一个对应的动作字典 a
                a = {"cont_delta": cont_delta, "disc_finger": disc_finger}
                # 调用 apply_action 方法生成下一个参数配置 next_x，并添加到 next_batch_x 列表中
                next_x = self.apply_action(b, a)
                next_x = self.clip(next_x)
                next_batch_x.append(next_x)

            next_states = self._prepare_state_batch(next_batch_x)
            with torch.no_grad():
                v_s = self.critic(batch_states).squeeze(-1)
                v_sp = self.critic(next_states).squeeze(-1)

            adv = v_sp - v_s
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            adv = adv.detach()

            # 逐样本对齐：[B,1] 与 [B] 外积会广播成 [B,B]
            adv = adv.reshape(-1)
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
        print("actor 训练完成！")

    def _fallback_perturb_one(self, base):
        # 无 torch 兜底分支：随机扰动生成候选点
        x = np.array(base, dtype=float).copy()

        cont_ratio = 0.20 if self.stage == 1 else (0.12 if self.stage == 2 else 0.08)
        nf_step = 2 if self.stage == 1 else 1

        dim_count = len(x)
        n_change = max(1, int(round(dim_count * 0.25)))
        dims = np.random.choice(np.arange(dim_count), size=n_change, replace=False)

        for d in dims:
            if d >= self.transistor_start + 2 and (d - self.transistor_start) % 3 == 2:
                x[d] = x[d] + random.choice([-nf_step, nf_step])
            else:
                delta = random.uniform(-cont_ratio, cont_ratio) * max(abs(x[d]), 1e-15)
                x[d] = x[d] + delta

        return self.clip(x)

    def generate_candidates_step(self, num_candidates=3):
        # 候选生成策略：
        # 1) 从 top-reward 池抽基点
        # 2) 每个基点采样 K 个动作
        # 3) 用 critic 打分后保留每组最优
        if len(self.states) < num_candidates:
            print(f"错误：状态缓冲区 ({len(self.states)}) 小于请求的候选点数 ({num_candidates})。请先收集更多初始样本。")
            return []

        # 1. 确定采样池 (Top 20 或 整个 Buffer)
        target_pool_size = 20
        if len(self.states) >= target_pool_size:
            sorted_idx = np.argsort(self.rewards)[::-1]
            pool_indices = sorted_idx[:target_pool_size]
        else:
            pool_indices = np.arange(len(self.states))
            print(f"⭐ 采样策略：样本不足 {target_pool_size}，从全部 {len(self.states)} 个样本中选择起点。")

        # 2. 从采样池中随机抽取 size 个样本索引
        base_indices = np.random.choice(pool_indices, size=min(num_candidates, len(pool_indices)), replace=False)
        batch_params = [self.states[i] for i in base_indices]

        if not self.use_torch:
            out = [self._fallback_perturb_one(b) for b in batch_params]
            self.candidates = out
            return out

        # 3. 准备状态批次输入网络
        batch_states = self._prepare_state_batch(batch_params)

        # 4. 每个基点采样 K 个动作，生成 K 个候选参数配置
        K = 24  #采样倍数（可适当增大）
        # 由于动作采样是基于状态批次的，我们需要将每个状态重复 K 次，以便网络输出对应数量的动作
        repeated_states = batch_states.repeat_interleave(K, dim=0)
        # 批量采样动作
        action, _, _ = self.select_action(repeated_states, add_entropy=True)
        # 由于 action 是基于 repeated_states 采样的，我们需要将 batch_params 中的每个参数配置重复 K 次，以便后续逐一应用动作生成候选点
        repeated_params = [p for p in batch_params for _ in range(K)]
        # 生成所有候选点（数量 = len(batch_params) * K）
        all_candidates = []
        for b_phys, cont_delta_tensor, disc_finger_tensor in zip(
            repeated_params, action["cont_delta"], action["disc_finger"]
        ):
            single_action = {
                "cont_delta": cont_delta_tensor,
                "disc_finger": disc_finger_tensor,
            }
            next_x_phys = self.apply_action(b_phys, single_action)
            all_candidates.append(next_x_phys)

        # 5. 将所有候选点转换为状态输入格式，批量计算 critic 评分
        cand_states = self._prepare_state_batch(all_candidates)

        with torch.no_grad():
            scores = self.critic(cand_states).squeeze(-1)
            scores_np = scores.detach().cpu().numpy()

        # 6. 每组 K 个候选点中，保留 critic 评分最高的那个
        new_candidates = []
        for i in range(num_candidates):
            start = i * K
            end = (i + 1) * K
            best_offset = int(np.argmax(scores_np[start:end]))
            best_index = start + best_offset
            new_candidates.append(all_candidates[best_index])

        self.candidates = new_candidates
        print(f"✅ 成功生成 {len(new_candidates)} 个新的探索候选点（每个起点采样 {K} 次，用 Critic 选最优）。")
        return new_candidates
