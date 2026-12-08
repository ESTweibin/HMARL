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
from pvtf_bandgap_final import pvtf_bandgap_circuit
from generate_bandgap import generate_initial_bounds_bandgap

#=================================常量定义========================================
NUM_TRANSISTORS = 14  # 14个晶体管 (bandgap)  #17个晶体管
FINGER_MIN = 1
FINGER_MAX = 40
FINGER_CHOICES = FINGER_MAX - FINGER_MIN + 1
EMBED_DIM = 8        #embedding映射向量维度

CONT_EXTRA = 2    # R, K    #C1,R1,R2
CONT_PER_TRANS = 2 #W,L
PARAM_CONT_DIM = CONT_EXTRA + NUM_TRANSISTORS * CONT_PER_TRANS   #2+14*2=30
PARAM_EMBED_DIM = NUM_TRANSISTORS * EMBED_DIM   #14*8=112
PARAM_STATE_DIM = PARAM_CONT_DIM + PARAM_EMBED_DIM   # 连续维度+embedding(finger) = 142
#PVT_ONEHOT_DIM = 11  #pvt独热编码（11维度  5+3+3）
#STATE_DIM = PARAM_STATE_DIM + PVT_ONEHOT_DIM   #总维度 184
STATE_DIM = PARAM_STATE_DIM
CONT_ACTION_DIM = PARAM_CONT_DIM  #30
DISC_ACTION_DIM = NUM_TRANSISTORS #14

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.2, 1: 3.3, 2: 3.4}
TEMP_MAP   = {1: 27} 

VDD_VALUES=[3.2,3.3,3.4]

specs = {
    'TC': {'max': 5000, 'bound': 10, 'weight': -1},
    'PM': {'min': 10, 'bound': 55, 'weight': 1},
    'PSRR': {'min': 10, 'bound': 60, 'weight': 1},
    'Power': {'max': 2500, 'bound': 500, 'weight': -1}
}



#=====================================工具函数======================================

simulate_function = pvtf_bandgap_circuit   # 仿真函数 (bandgap)


def prepare_state(params, embedding_layer):
    """将 bandgap 的可调参数（不含VDD）编码成 state。
    params: [R, K, w0, l0, f0, ..., w13, l13, f13]
    """
    device = next(embedding_layer.parameters()).device

    R, K = params[0], params[1]
    ws = params[2::3]
    ls = params[3::3]
    fingers = np.clip(params[4::3], FINGER_MIN, FINGER_MAX).astype(int)

    finger_tensor = torch.tensor(fingers, dtype=torch.long, device=device)
    finger_embeds = embedding_layer(finger_tensor).view(-1)

    cont_part = np.concatenate([[R, K], ws, ls])
    param_state = np.concatenate([cont_part, finger_embeds.detach().cpu().numpy()])
    return torch.tensor(param_state, dtype=torch.float32, device=device)

def _simulate_single_pvt(pvt, params):
    """单个 PVT 仿真。
    注意：电路第0个参数是 pvt 中的 vdd（由 pvt[1] 映射到 VDD_MAP）。"""
    vdd = VDD_VALUES[int(pvt[1])]
    full_x = np.concatenate([[vdd], np.array(params, dtype=float).flatten()])
    try:
        y = simulate_function(pvt, full_x.tolist())  # y: [TC, PM, PSRR, Power]
    except Exception as e:
        print(f"仿真错误: {str(e)}")
        y = [1000, 0, 0, 1e9]

    print(f"y | TC: {y[0]} PM: {y[1]} PSRR: {y[2]} Power: {y[3]}")
    fom = FOMCalculator().get_fom(y)
    r = calculate_reward(y, fom)
    return r, y

class FOMCalculator:
    def __init__(self, bounds=[10.0, 55.0, 60.0, 1000],
                       mins=[0, 0.0, 0.0, 1.0],
                       maxs=[5000.0, np.inf, np.inf, 5000.0],
                       weights=[-1.0, 1.0, 1.0, -1.0]):

        self.bounds = np.array(bounds)
        self.mins = np.array(mins, dtype=float)
        self.maxs = np.array(maxs, dtype=float)
        self.weights = np.array(weights, dtype=float)
        self.tc_focus_scale = 140.0
        self.power_focus_scale = 1200.0

    def calculate_FOM(self, y):
        """
        y: [TC, PM, PSRR, Power]
        """

        eps = 1e-12

        y = np.array(y, dtype=float)
        tc, pm, psrr, power = y[0], y[1], y[2], y[3]

        tc_bound = float(self.bounds[0])
        power_bound = float(self.bounds[3])

        tc_excess = max(0.0, tc - tc_bound)
        tc_term = float(np.exp(-tc_excess / max(self.tc_focus_scale, eps)))

        pm_min = float(self.mins[1])
        pm_bound = float(self.bounds[1])
        pm_denom = max(pm_bound - pm_min, eps)
        pm_term = float(np.clip((min(pm, pm_bound) - pm_min) / pm_denom, 0.0, 1.0))

        psrr_min = float(self.mins[2])
        psrr_bound = float(self.bounds[2])
        psrr_denom = max(psrr_bound - psrr_min, eps)
        psrr_term = float(np.clip((min(psrr, psrr_bound) - psrr_min) / psrr_denom, 0.0, 1.0))

        power_excess = max(0.0, power - power_bound)
        power_term = float(np.exp(-power_excess / max(self.power_focus_scale, eps)))

        fom = tc_term + pm_term + psrr_term + power_term
        return float(np.clip(fom, 0.0, 4.0))

    def get_fom(self, results):
        """返回 FOM 作为 reward"""
        return self.calculate_FOM(results)


#====================================reward============================================

def calculate_reward(y, fom, alpha=9.0,beta=5.0,gamma=6.0):
    """reward 主要由 FOM 决定；不再使用 foldedcascode 的额外项。"""
    # y: [TC, PM, PSRR, Power]
    TC, PM, PSRR, Power = [float(v) for v in y]
    PM_MAX = 120.0
    constraint_times_high = 1.02
    constraint_times_low = 0.98
    # # 基本防御：明显错误的仿真结果直接给大负值
    # if any([math.isnan(v) or math.isinf(v) for v in [TC, PM, PSRR, Power]]):
    #     return -50.0
    # if Power < 0:
    #     return -50.0
    if TC >= 180 or PM <= 5 or PSRR < 5 or Power >= 2200 or PM >= 120:
        return -30
    
    Target_ref = specs['Power']['bound']

    satisfied =(TC <= 20 and
                PM >= 50 and
                PSRR >= 55 and
                Power <= 1400 and
                PM <= PM_MAX)
    
    R_fom = alpha*fom
    R_current = beta* np.maximum(0,(Target_ref-Power) / Target_ref) if satisfied else 0

    tc_drive = 0.0
    if PM >= 50 and PM <= PM_MAX and PSRR >= 55 and Power <= 1300:
        tc_drive += 12.0 / (1.0 + np.exp((TC - 18.0) / 3.0))
        tc_drive += 8.0 / (1.0 + np.exp((TC - 30.0) / 4.0))
        tc_drive += 4.0 * np.clip((10.0 - TC) / 10.0, 0.0, 1.0)

    tc_target = specs['TC']['bound'] * constraint_times_high
    tc_over = np.maximum(0.0, TC - tc_target)
    if tc_over <= 20.0:
        tc_penalty = ((tc_over / 20.0) ** 1.6) * 2.5
    else:
        tc_penalty = 2.5 + (((tc_over - 20.0) / 25.0) ** 1.3) * 2.5
    tc_penalty = np.minimum(tc_penalty, 6.0)

    tc_over_30 = np.maximum(0.0, TC - 30.0)
    if tc_over_30 <= 0.0:
        tc_hard_penalty = 0.0
    else:
        tc_hard_penalty = np.minimum((tc_over_30 / 2.0) ** 1.5, 4.0)

    psrr_penalty = np.minimum(np.maximum(0.0, 60.0 - PSRR) / 30.0, 1.2)
    pm_penalty = np.minimum(np.maximum(0.0, 55.0 - PM) / 20.0, 1.8)
    power_penalty = np.minimum(np.maximum(0.0, Power - 1000.0) / 500.0, 2.0)
    pm_upper_penalty = np.minimum(np.maximum(0.0, PM - 120.0) / 20.0, 1.5)

    P_constraint = gamma * (
        tc_penalty +
        1.2 * tc_hard_penalty +
        psrr_penalty +
        pm_penalty +
        0.7 * power_penalty +
        0.6 * pm_upper_penalty
    )
    

    raw_reward = R_fom + R_current + tc_drive - P_constraint
    return raw_reward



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
            nn.ReLU()
        )
        self.cont_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, CONT_ACTION_DIM * 2) 
        )
        self.disc_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, DISC_ACTION_DIM * FINGER_CHOICES)
        )
    
    def forward(self, state):
        shared = self.fc_shared(state)
        cont_out = self.cont_head(shared)
        mu, log_std = cont_out.chunk(2, dim=-1)
        #mu = torch.tanh(mu) * 0.5
        mu = torch.tanh(mu) * 0.5
        log_std = log_std.clamp(-3.0, 3.0)
        logits = self.disc_head(shared).view(-1, DISC_ACTION_DIM, FINGER_CHOICES)
        return mu, log_std, logits

#Critic网络
class Critic(nn.Module):
    def __init__(self,state_dim=STATE_DIM):
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM,512)
        self.fc2 = nn.Linear(512,256)
        self.fc3 = nn.Linear(256,128)
        self.fc_v = nn.Linear(128,1)

    def forward(self,state):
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
        self.critic = Critic()
        actor_lr = 2e-4 if stage == 3 else 3e-4
        critic_lr = 1e-3
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)


        self.embedding = self.actor.embedding
        self.fom_calculator = FOMCalculator()

        self.state_scaler = MinMaxScaler(feature_range=(0, 1))  
        self.reward_scaler = MinMaxScaler(feature_range=(0, 1))  
        self.bias = nn.Parameter(torch.zeros(1))

        self.states = []
        self.pvt_for_states=[]
        self.rewards = []
        self.candidates = []

        self.best_robust_in_datasets = -9999   #最差参考值

        self.state_scaler_fitted = None

        self.candidates=[]

        self.temp = 1.0  # Temperature for annealing
        self.value_ema = 0.0  # EMA for baseline
        self.entropy_coef_start = 0.10
        self.entropy_coef_end = 0.03
        self.entropy_decay = 0.9995

        self.stage=stage
        self.step_count = 0
        self.sub_gradients = []
        self.mean_gradient = None

        if stage == 2:
            self.alignment_beta = 0.05
            self.history_limit = 3
            self.update_interval= 3
            self.exploration_noise = 0.02
        elif stage == 3:
            self.alignment_beta = 0.1
            self.history_limit = 5
            self.update_interval = 5
            self.exploration_noise = 0
        elif stage == 1:
            self.alignment_beta = 0
            self.history_limit = 0 
            self.update_interval = 0
            self.exploration_noise = 0

        self.alignment_active = False    #是否启动主攻方向对齐
        self.min_sample_samples_for_alignment = 120
        self.top_ratio_for_alignment = 0.15
        self.quality_reward_threshold = 3.5   #reward的阈值

        self.step_count = 0


        if stage == 1:
            self.variance_penalty = 0.2   #方差惩罚系数（可调）
        elif stage ==2:
            self.variance_penalty = 0.3   #方差惩罚系数（可调）
        else:
            self.variance_penalty = 0.5   #方差惩罚系数（可调）

        self.eval_min_pvts = 3
        if stage == 1:
            self.eval_target_pvts = 3
            self.eval_tail_ratio = 0.3
        elif stage == 2:
            self.eval_target_pvts = 4
            self.eval_tail_ratio = 0.3
        else:
            self.eval_target_pvts = 6
            self.eval_tail_ratio = 0.4
        self.representative_pvt_pool = [
            "001", "101", "201", "301", "401",
            "011", "111", "211", "311", "411",
            "021", "121", "221", "321", "421"
        ]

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


    def verify(self,params):
        params = params.flatten()
        for pvt in self.pvt_list:
            vdd = VDD_VALUES[int(pvt[1])]
            full_x = np.concatenate([[vdd], params])
            y = simulate_function(pvt, full_x.tolist())
            print(f"仿真结果")
            print(f"y | TC: {y[0]} PM: {y[1]} PSRR: {y[2]} Power: {y[3]}")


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
        source = list(dict.fromkeys([str(p) for p in self.pvt_list]))
        pool = list(dict.fromkeys(source + self.representative_pvt_pool))

        if len(pool) == 0:
            return source

        target = min(self.eval_target_pvts, len(pool))
        if len(pool) >= self.eval_min_pvts:
            target = max(target, self.eval_min_pvts)

        selected = []
        source_proc_set = set([self._pvt_process_idx(p) for p in source])
        source_vdd_set = set([self._pvt_vdd_idx(p) for p in source])

        for p in source:
            if len(selected) >= target:
                break
            selected.append(p)

        if len(selected) >= target:
            return selected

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

        others = [p for p in remaining if p not in selected]
        others_sorted = sorted(others)
        for p in others_sorted:
            if len(selected) >= target:
                break
            selected.append(p)

        return selected


    def evaluate(self,params):
        """返回avg_reward,var_reward,individual_rewards"""
        rewards = []
        pvt_y_pairs = []
        print(f"self_pvt_list:{self.pvt_list}")

        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)

        selected_pvt_list = self._select_representative_pvts()
        num_selected_pvt = len(selected_pvt_list)
        print(f"Evaluating | representative_pvts({num_selected_pvt}):{selected_pvt_list}")
        
        

        with ProcessPoolExecutor(max_workers=10) as executor:
            pvt_params_pairs = [(pvt) for pvt in selected_pvt_list]

            #提交所有任务
            futures = {executor.submit(_simulate_single_pvt,pvt,params): pvt for pvt in selected_pvt_list}

            for future in as_completed(futures):
                pvt = futures[future]
                
                try:
                    reward ,y  = future.result()
                except Exception as e:
                    print(f"仿真错误: {str(e)}")
                    y = [1000,10,10,5000]
                    reward = -50
                rewards.append(reward)
                pvt_y_pairs.append((pvt,y))

        
        avg = float(np.mean(rewards))
        var = float(np.var(rewards))
        tail_count = max(1, int(math.ceil(self.eval_tail_ratio * num_selected_pvt)))
        worst_tail_mean = float(np.mean(np.sort(rewards)[:tail_count]))
        variance_term = self.variance_penalty * np.minimum(np.sqrt(var), 20.0)
        robust = 0.60 * avg + 0.40 * worst_tail_mean - variance_term
        print(f"rewards: 均值{avg} | 方差：{var} | 最差{tail_count}均值:{worst_tail_mean} | robust:{robust}")
        return  avg, var, robust, rewards,pvt_y_pairs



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
        
        if states.dim == 1:
            states = states.unsqueeze(0)
        
        with torch.no_grad():
            values = self.critic(states).squeeze()
        if values.dim == 0:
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

        


    def train_step(self):
        #样本过少就不训练了
        if len(self.states) < 30: 
            return 

        #self.maybe_activate_alignment()    #激活逻辑

        #-----------------------样本集裁剪，只保留500个高reward样本----------------
        if len(self.states) > 600:
            #按照reward从高到低排序
            sorted_indices = np.argsort(self.rewards)[::-1]  #降序索引
            keep_indices = sorted_indices[:500]
            
            self.states = [self.states[i] for i in keep_indices]
            self.rewards = [self.rewards[i] for i in keep_indices]

            print(f"样本集裁剪完成！当前样本数量：{len(self.states)}")
        
        print(f"当前样本数量：{len(self.states)}")

        #-------------------------采集一个batch-----------------------------------
        # all_raw = np.stack(prepare_state(s,self.embedding).cpu.numpy() for s in self.states)
        # self.state_scaler.fit(all_raw)
        # self.reward_scaler.fit(np.array(self.rewards).reshape(-1,1))

        batch_size = len(self.states)

        # idx = np.random.choice(len(self.states),batch_size,replace=False)
        # batch_params = [self.states[i] for i in idx]
        # batch_rewards = np.array(self.rewards)[idx]
        batch_params = self.states
        batch_rewards = np.array(self.rewards)

        raw_batch_states_list = [prepare_state(p,self.embedding).cpu().numpy() for p in batch_params]
        raw_batch_states = np.array(raw_batch_states_list)

        continuous_part_to_normalize = raw_batch_states[:,:CONT_ACTION_DIM].reshape(-1, CONT_ACTION_DIM)
        embedding_part = raw_batch_states[:,CONT_ACTION_DIM:]

        if not self.state_scaler_fitted:
            self.fit_state_scaler(raw_batch_states)
        
        normalized_continous_part = self.state_scaler.transform(continuous_part_to_normalize)

        final_batch_states_np = np.concatenate([normalized_continous_part,embedding_part],axis=1)
        final_batch_states = torch.tensor(final_batch_states_np,dtype=torch.float32,device=next(self.actor.parameters()).device)
        
        batch_rewards_reshaped = batch_rewards.reshape(-1, 1)
        self.reward_scaler.fit(batch_rewards_reshaped)
        batch_rewards_scaled = torch.tensor(self.reward_scaler.transform(batch_rewards_reshaped).flatten(),dtype=torch.float32, device=next(self.actor.parameters()).device,requires_grad=True)
        #-----------------------------Critic训练-----------------------------------
        print(f"Critic训练")
        for _ in range(20):
            self.critic_optimizer.zero_grad()
            values = self.critic(final_batch_states).squeeze() 
            baseline = values.mean().detach()
            advantages = batch_rewards_scaled - baseline
            #pred = torch.tensor(pred, dtype=torch.float32, device=next(self.actor.parameters()).device)
            #target = torch.tensor(reward_scaler.transform(batch_rewards_np.reshape(-1, 1)), dtype=torch.float32).squeeze()
            #critic_loss = F.mse_loss(pred,batch_rewards_scaled)
            critic_loss = F.mse_loss(values, batch_rewards_scaled) + 0.01 * advantages.var() + 1e-5 * sum(p.pow(2).sum() for p in self.critic.parameters())

            #print(f"critic_loss:{critic_loss}")

            critic_loss.backward()
            self.critic_optimizer.step()
            self.value_ema = 0.05 * batch_rewards_scaled.mean() + 0.95 * self.value_ema



        print(f"actor训练")
        #--------------------------------Actor训练-----------------------------------
        for i in range(20):

            self.step_count += 1
            entropy_coef_now = max(
                self.entropy_coef_end,
                self.entropy_coef_start * (self.entropy_decay ** self.step_count)
            )

            self.actor_optimizer.zero_grad()
            # idx = np.random.randint(len(X_scaled))
            # state = X_scaled[idx:idx+1]
            action,log_prob,entropy_bonus = self.select_action(
                final_batch_states,
                add_entropy=True,
                entropy_coef=entropy_coef_now
            ) 
            #print(f"action:{action}")
            next_batch_x=[]
            for b, cont_delta, disc_finger in zip(batch_params, action['cont_delta'], action['disc_finger']):
                # 为每个参数组 b 创建一个对应的动作字典 a
                a = {
                    'cont_delta': cont_delta,
                    'disc_finger': disc_finger
                }
                # 调用 apply_action
                next_x = self.apply_action(b, a)
                next_x = self.clip(next_x)
                #print(f"next_x:{next_x}")
                next_batch_x.append(next_x)
            #next_x = self.apply_action(batch_params,action)
            next_batch_x_np = np.array(next_batch_x)

            next_raw_states_list = [prepare_state(p,self.embedding).cpu().numpy() for p in next_batch_x]
            next_raw_states = np.array(next_raw_states_list)

            next_cont_part = next_raw_states[:,:CONT_ACTION_DIM]
            next_emb_part = next_raw_states[:,CONT_ACTION_DIM:]

            next_norm_cont = self.state_scaler.transform(next_cont_part)
            next_final_states = torch.tensor(
                np.concatenate([next_norm_cont,next_emb_part],axis=1),
                dtype = torch.float32,
                device = next(self.actor.parameters()).device
            )

            #version1
            with torch.no_grad():
                v_s = self.critic(final_batch_states).squeeze(-1)
                v_sp = self.critic(next_final_states).squeeze(-1)
            

            adv = (v_sp - v_s)
            adv = (adv - adv.mean()) / (adv.std()+ 1e-8)
            adv = adv.detach()

            actor_loss = -(log_prob * adv + entropy_bonus).mean()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(),5.0)
            self.actor_optimizer.step()

            self.temp = max(0.1,self.temp* 0.995)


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
        生成指定数量的新候选点。
        - 策略：首先选出 rewards 前 20 名的样本作为候选池，然后从中随机抽取 num_candidates 个样本作为起点。
        - 改进：每个起点采样 K 次动作 -> 得到 K 个 next_x -> 用 Critic 打分 -> 每个起点选 1 个最优
        """

        if len(self.states) < num_candidates:
            print(f"错误：状态缓冲区 ({len(self.states)}) 小于请求的候选点数 ({num_candidates})。请先收集更多初始样本。")
            return

        # =========================================================================
        # 1. 确定采样池 (Top 20 或 整个 Buffer)
        # =========================================================================
        target_pool_size = 20

        if len(self.states) >= target_pool_size:
            sorted_indices = np.argsort(self.rewards)[::-1]
            pool_indices = sorted_indices[:target_pool_size]
        else:
            pool_indices = np.arange(len(self.states))
            print(f"⭐ 采样策略：样本不足 {target_pool_size}，从全部 {len(self.states)} 个样本中选择起点。")

        # 2. 从采样池中随机抽取 num_candidates 个样本索引
        idx = np.random.choice(pool_indices, num_candidates, replace=False)

        # Retrieve raw parameters using the indices 'idx'
        batch_params = [self.states[i] for i in idx]

        # =========================================================================
        # 3. Scaler 更新
        # =========================================================================
        all_states_list = [prepare_state(p, self.embedding).detach().cpu().numpy() for p in self.states]
        all_states_np = np.array(all_states_list)
        all_cont_features = all_states_np[:, :CONT_ACTION_DIM]

        self.state_scaler.fit(all_cont_features)
        self.state_scaler_fitted = True

        # =========================================================================
        # 4. 状态准备 (Prepare -> Normalize -> Tensor)
        # =========================================================================
        raw_batch_states_list = [prepare_state(p, self.embedding).detach().cpu().numpy() for p in batch_params]
        raw_batch_states = np.array(raw_batch_states_list)

        continuous_part = raw_batch_states[:, :CONT_ACTION_DIM]
        embedding_part = raw_batch_states[:, CONT_ACTION_DIM:]

        normalized_continous_part = self.state_scaler.transform(continuous_part)
        final_batch_states_np = np.concatenate([normalized_continous_part, embedding_part], axis=1)

        device = next(self.actor.parameters()).device
        final_batch_states = torch.tensor(
            final_batch_states_np,
            dtype=torch.float32,
            device=device
        )

        # =========================================================================
        # 5. 每个起点采样 K 次动作 -> 生成 K 候选 -> Critic 选最优
        # =========================================================================
        K = 24 if self.stage == 3 else 16  # 仅 stage3 提升采样次数，stage1/2 保持不变

        # 把 num_candidates 个 state 扩展成 num_candidates*K 个 state
        repeated_states = final_batch_states.repeat_interleave(K, dim=0)

        # 批量采样动作
        action, _, _ = self.select_action(repeated_states, add_entropy=True)

        # 为了和 repeated_states 对齐，把每个起点参数也重复 K 次
        repeated_params = [p for p in batch_params for _ in range(K)]

        # 生成所有候选（总数 = num_candidates*K）
        all_candidates = []
        for b_phys, cont_delta_tensor, disc_finger_tensor in zip(
            repeated_params,
            action['cont_delta'],
            action['disc_finger']
        ):
            single_action = {
                'cont_delta': cont_delta_tensor,
                'disc_finger': disc_finger_tensor
            }
            next_x_phys = self.apply_action(b_phys, single_action)
            next_x_phys = self.clip(next_x_phys)  # 建议保留，避免越界
            all_candidates.append(next_x_phys)

        # ---- 用 Critic 给所有候选打分 ----
        cand_states_list = [prepare_state(p, self.embedding).detach().cpu().numpy() for p in all_candidates]
        cand_states_np = np.array(cand_states_list)

        cand_continuous = cand_states_np[:, :CONT_ACTION_DIM]
        cand_embedding = cand_states_np[:, CONT_ACTION_DIM:]
        cand_norm_cont = self.state_scaler.transform(cand_continuous)
        cand_final_np = np.concatenate([cand_norm_cont, cand_embedding], axis=1)

        cand_final_states = torch.tensor(
            cand_final_np,
            dtype=torch.float32,
            device=device
        )

        with torch.no_grad():
            scores = self.critic(cand_final_states).squeeze(-1)  # shape: (num_candidates*K,)
            scores_np = scores.detach().cpu().numpy()

        # ---- 每个起点挑选一个最优（每段 K 个里选最大）----
        new_candidates = []
        for i in range(num_candidates):
            start = i * K
            end = (i + 1) * K
            group_scores = scores_np[start:end]
            top_count = min(2, len(group_scores))
            top_offsets = np.argsort(group_scores)[-top_count:]
            best_offset = int(random.choice(top_offsets.tolist()))
            best_index = start + best_offset
            new_candidates.append(all_candidates[best_index])

        print(f"✅ 成功生成 {len(new_candidates)} 个新的探索候选点（每个起点采样 {K} 次，用 Critic 选最优）。")
        return new_candidates
