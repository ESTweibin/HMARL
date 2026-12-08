import random
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

from pvtf_vco import pvtf_vco_circuit
from generate_vco import generate_initial_bounds_vco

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
NUM_TRANSISTORS = 13


def _derive_finger_bounds():
    """从 generate_vco 边界推导全局 NF 动作/Embedding 范围，与 bounds 保持一致。"""
    bounds = generate_initial_bounds_vco()
    nf_lows = [b[0] for i, b in enumerate(bounds) if i % 3 == 2]
    nf_highs = [b[1] for i, b in enumerate(bounds) if i % 3 == 2]
    return int(min(nf_lows)), int(max(nf_highs))


FINGER_MIN, FINGER_MAX = _derive_finger_bounds()
FINGER_RANGE = FINGER_MAX - FINGER_MIN + 1
EMBED_DIM = 8

# VCO 参数布局：
# 13 * [W, L, NF]
CONT_EXTRA = 0
CONT_PER_TRANS = 2
PARAM_CONT_DIM = CONT_EXTRA + NUM_TRANSISTORS * CONT_PER_TRANS
PARAM_EMBED_DIM = NUM_TRANSISTORS * EMBED_DIM
STATE_DIM = PARAM_CONT_DIM + PARAM_EMBED_DIM
CONT_ACTION_DIM = PARAM_CONT_DIM
DISC_ACTION_DIM = NUM_TRANSISTORS

SPECS = {
    # pvtf_vco 返回: PhaseNoise(dBc/Hz), OutputSwing(Vpp), Power(mW)
    "PhaseNoise": {"max": 0.0, "bound": -90.0, "weight": -1.0},
    "OutputSwing": {"max": 3.5, "bound": 2.5, "weight": 1.0},
    "Power": {"max": 10.0, "bound": 3.4, "weight": -1.0},
}

VDD_VALUES = [1.6, 1.8, 2.0]

# ================================ 工具函数 ================================

simulate_function = pvtf_vco_circuit


def _split_vco_params(params, transistor_start=0):
    # 将扁平参数拆成：晶体管 W/L/NF 三类序列 + 其他连续参数（若存在）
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
    extra, ws, ls, nfs = _split_vco_params(params, transistor_start)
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


def _simulate_single_pvt(pvt, params):
    # 在指定 PVT 下做一次仿真，返回 reward 与原始性能 y
    try:
        y = simulate_function(pvt, np.array(params, dtype=float).flatten().tolist())
    except Exception as e:
        print(f"仿真错误 | PVT={pvt}: {str(e)}")
        # 失败时返回明显劣化指标，避免被误判为优质样本
        y = [0.0, 0.0, 1e6]

    yy = np.array(y, dtype=float)
    if (not np.all(np.isfinite(yy))) or yy.shape[0] < 3:
        print(f"仿真失败 | PVT={pvt} | 返回结果={y}")
        y = [0.0, 0.0, 1e6]
    else:
        print(
            f"y | PVT={pvt} PhaseNoise: {y[0]} OutputSwing: {y[1]} Power: {y[2]}"
        )

    fom = FOMCalculator().get_fom(y)
    r = calculate_reward(y, fom)
    return r, y


# =============================== FOM计算 ================================
class FOMCalculator:
    def __init__(
        self,
        pn_bound=SPECS["PhaseNoise"]["bound"],
        swing_bound=SPECS["OutputSwing"]["bound"],
        power_bound=SPECS["Power"]["bound"],
    ):
        self.pn_bound = float(pn_bound)
        self.swing_bound = float(swing_bound)
        self.power_bound = float(power_bound)

    def calculate_FOM(self, y):
        y = np.array(y, dtype=float).flatten()
        if y.shape[0] < 3 or not np.all(np.isfinite(y[:3])):
            return -1e6

        pn, swing, power = y[:3]
        eps = 1e-12

        # Phase noise: smaller is better (more negative is better)
        pn_violation = max(pn - self.pn_bound, 0.0) / (abs(self.pn_bound) + eps)
        pn_bonus = max(self.pn_bound - pn, 0.0) / (abs(self.pn_bound) + eps)

        # Output swing: bigger is better
        swing_violation = max(self.swing_bound - swing, 0.0) / (self.swing_bound + eps)
        swing_bonus = max(swing - self.swing_bound, 0.0) / (self.swing_bound + eps)

        # Power: smaller is better
        power_violation = max(power - self.power_bound, 0.0) / (self.power_bound + eps)
        power_bonus = max(self.power_bound - power, 0.0) / (self.power_bound + eps)

        fom = (
            -1.2 * pn_violation + 0.5 * pn_bonus
            -1.0 * swing_violation + 0.5 * swing_bonus
            -1.0 * power_violation + 0.5 * power_bonus
        )
        return float(fom)

    def get_fom(self, results):
        return self.calculate_FOM(results)

# ============================== 奖励函数 ==============================

def calculate_reward(
    y,
    fom,
    alpha=5.0,
    beta=3.0,
    gamma=3.0,
):
    # 与 gainboosting 同风格：raw_reward = R_fom + R_current - P_constraint
    phase_noise, output_swing, power = y
    constraint_times = 1.0

    satisfied = (
        phase_noise <= SPECS["PhaseNoise"]["bound"] * constraint_times
        and output_swing >= SPECS["OutputSwing"]["bound"]
        and power <= SPECS["Power"]["bound"] * constraint_times
    )

    target_power = SPECS["Power"]["bound"]
    r_fom = alpha * fom
    r_current = beta * max(0.0, (target_power - power) / (target_power + 1e-12)) if satisfied else 0.0

    v_pn = max(0.0, phase_noise - SPECS["PhaseNoise"]["bound"]) / (abs(SPECS["PhaseNoise"]["bound"]) + 1e-12)
    v_swing = max(0.0, SPECS["OutputSwing"]["bound"] - output_swing) / (SPECS["OutputSwing"]["bound"] + 1e-12)
    v_power = max(0.0, power - SPECS["Power"]["bound"]) / (SPECS["Power"]["bound"] + 1e-12)

    p_constraint = gamma * ((v_pn + v_swing + v_power) / 3.0)

    raw_reward = r_fom + r_current - p_constraint

    if output_swing <= 0 or power <= 0:
        return -30.0
    return float(raw_reward)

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

# ============================= A2C Agent 定义 =============================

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

        # vco 当前参数顺序固定为：[W,L,NF]*13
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
        # 提取连续特征顺序：其他连续参数（如 vc）+ 所有 W + 所有 L
        x = np.array(x, dtype=float).flatten()
        trans_block = x[self.transistor_start : self.transistor_start + self.transistor_param_dims]
        extra_prefix = x[: self.transistor_start]
        extra_suffix = x[self.transistor_start + self.transistor_param_dims :]
        extra = np.concatenate([extra_prefix, extra_suffix]) if (len(extra_prefix) + len(extra_suffix)) > 0 else np.array([], dtype=float)

        ws = trans_block[0::3]
        ls = trans_block[1::3]
        return np.concatenate([extra, ws, ls])

    def _inject_continuous(self, x, cont_vals):
        # 将连续特征按既定布局回填到原始交错参数向量，不改变 vc 在前缀的位置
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

        for idx in range(self.transistor_start + 2, self.transistor_start + self.transistor_param_dims, 3):
            x[idx] = int(round(x[idx]))
        return x

    def verify(self, params):
        # 对给定参数逐个 PVT 进行直连仿真，便于人工检查
        params = np.array(params, dtype=float).flatten()
        for pvt in self.pvt_list:
            try:
                y = simulate_function(pvt, params.tolist())
            except Exception as e:
                print(f"verify仿真错误 | PVT={pvt}: {str(e)}")
                continue

            print(
                f"verify | PVT={pvt} PhaseNoise: {y[0]} OutputSwing: {y[1]} Power: {y[2]}"
            )

    def evaluate(self, params):
        # 在当前 agent 覆盖的 PVT 集合上并行评估鲁棒回报
        rewards = []
        pvt_y_pairs = []
        print(f"self_pvt_list:{self.pvt_list}")

        if not self.pvt_list:
            print("警告：当前 agent 的 pvt_list 为空，返回惩罚性评估结果")
            penalty_reward = -30.0
            return penalty_reward, 0.0, penalty_reward, [penalty_reward], []

        params = np.array(params, dtype=np.float32).flatten()

        selected_pvt_list = sorted(self.pvt_list)
        num_selected_pvt = len(selected_pvt_list)
        print(f"Evaluating | pvt_count={num_selected_pvt} | pvt_list={selected_pvt_list}")

        with ProcessPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(_simulate_single_pvt, pvt, params): pvt for pvt in selected_pvt_list}
            for future in as_completed(futures):
                pvt = futures[future]
                try:
                    reward, y = future.result()
                except Exception as e:
                    print(f"仿真错误: {str(e)}")
                    y = [0.0, 0.0, 1e6, 0.0]
                    reward = -30.0
                rewards.append(reward)
                pvt_y_pairs.append((pvt, y))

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
        new_x[self.transistor_start + 2 : self.transistor_start + self.transistor_param_dims : 3] = disc_fingers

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

            actor_loss = -(log_prob * adv + entropy_bonus).mean()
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
            if d >= self.transistor_start + 2 and d < self.transistor_start + self.transistor_param_dims and (d - self.transistor_start) % 3 == 2:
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
        for i in range(len(batch_params)):
            start = i * K
            end = (i + 1) * K
            best_offset = int(np.argmax(scores_np[start:end]))
            best_index = start + best_offset
            new_candidates.append(all_candidates[best_index])

        self.candidates = new_candidates
        print(f"✅ 成功生成 {len(new_candidates)} 个新的探索候选点（每个起点采样 {K} 次，用 Critic 选最优）。")
        return new_candidates
