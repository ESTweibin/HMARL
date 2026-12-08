import torch
import torch.nn as nn
import math
import random
import torch.optim as optim
import torch.nn.functional as F 
from concurrent.futures import ProcessPoolExecutor, as_completed
from torch.distributions import Normal,Categorical
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
import numpy as np 
from generate_gainboosting import generate_initial_bounds_gainboosting
from concurrent.futures import ThreadPoolExecutor, as_completed  
from sklearn.preprocessing import StandardScaler
from simulation_tracker import (
    get_last_spectre_launch_stats,
    get_tracker,
    run_spectre_simulation,
)
from progress_recorder import record_progress

#=================================常量定义========================================
NUM_TRANSISTORS = 27  # 网表 w1..w27 共27组晶体管参数
FINGER_RANGE = 61    #[0,60]
EMBED_DIM = 8        #embedding映射向量维度

CAP_PARAM_DIM = 6    # C_load(2) + C_comp_OP2(2) + C_comp_OP1(2) = 6
CONT_EXTRA = CAP_PARAM_DIM
CONT_PER_TRANS = 2 #W,L
PARAM_CONT_DIM = CONT_EXTRA+NUM_TRANSISTORS*CONT_PER_TRANS   #6 + 27*2 = 60
PARAM_EMBED_DIM = NUM_TRANSISTORS*EMBED_DIM   #27*8=216
PARAM_STATE_DIM = PARAM_CONT_DIM + PARAM_EMBED_DIM   # 60 + 216 = 276
#PVT_ONEHOT_DIM = 11  #pvt独热编码（11维度  5+3+3）
#STATE_DIM = PARAM_STATE_DIM + PVT_ONEHOT_DIM   #总维度
STATE_DIM = PARAM_STATE_DIM
CONT_ACTION_DIM = PARAM_CONT_DIM
DISC_ACTION_DIM = NUM_TRANSISTORS
# params(不含VDD)布局: [0:6]=caps, 之后每组(W,L,NF)从下标6开始
TRANS_START = CAP_PARAM_DIM

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP   = {0: -45,  1:  27, 2: 125}

VDD_VALUES=[3.20,3.30,3.40]

# 正式单角点指标 y=[Gain, GBW, PM, Power] 与唯一 SPECS（勿在别处另维护数值）
SPECS = {
    'Gain': {'min': 0.0, 'bound': 80.0, 'weight': 1.0},              # Gain >= 80
    'GBW': {'min': 0.0, 'bound': 5.0, 'weight': 1.0},                 # GBW >= 5
    'PM': {'min': 60.0, 'bound': 60.0, 'max': 120.0, 'weight': 1.0},  # 60 <= PM <= 120
    'Power': {'max': 2500.0, 'bound': 2500.0, 'weight': -1.0},        # Power <= 2500
}
specs = SPECS  # 兼容旧引用；与 SPECS 为同一对象

# 仿真失败 / 异常占位
FAIL_Y_EXCEPTION = [0.0, 0.0, 0.0, 5000.0]
# pvtf_gainboosting_opamp 失败路径返回的全零占位（≠普通指标违约）
FAIL_Y_ZERO = [0.0, 0.0, 0.0, 0.0]

# 单角点 Reward 特殊固定值（≠正常连续下界）
# 新 Reward 正常范围约：违约 [-8,0)，可行 [0, 5.5]（α·0.5 + β·1 = 5.5）
REWARD_SIMULATION_FAILED = -50.0
REWARD_SEVERE_VIOLATION = -30.0

_INVALID_FOM = -1.0
_FOM_FEASIBLE_TOL = 1e-12


#=====================================工具函数======================================

# 正式算法路径一律经 SimulationTracker.run_spectre_simulation；
# ProcessPool 子进程用 precounted=True，父进程 begin/finish。
simulate_function = lambda pvt, x: run_spectre_simulation(pvt, x, phase="unknown")


def _clip01(x):
    return float(np.clip(x, 0.0, 1.0))


def is_failed_result(y) -> bool:
    """统一失败判定：None / 长度不足 / NaN·Inf / 无法解析 / 异常占位 → True。

    明确识别 FAIL_Y_EXCEPTION=[0,0,0,5000] 与 pvtf 全零占位 [0,0,0,0]。
    注意：普通指标违约（如 PM>120、Gain 不足）不算仿真失败。
    """
    if y is None:
        return True
    try:
        vals = [float(v) for v in y[:4]]
    except (TypeError, ValueError):
        return True
    if len(vals) < 4:
        return True
    if any(math.isnan(v) or math.isinf(v) for v in vals):
        return True
    if all(abs(a - b) <= 1e-12 for a, b in zip(vals, FAIL_Y_EXCEPTION)):
        return True
    if all(abs(a - b) <= 1e-12 for a, b in zip(vals, FAIL_Y_ZERO)):
        return True
    return False


def is_nonphysical_result(y) -> bool:
    """可解析但明显非物理：Gain/GBW/PM/Power 任一 <= 0。"""
    if is_failed_result(y):
        return False
    gain, gbw, pm, power = [float(v) for v in y[:4]]
    return gain <= 0.0 or gbw <= 0.0 or pm <= 0.0 or power <= 0.0


def is_formally_feasible(y) -> bool:
    """正式可行判定：Gain>=80, GBW>=5, 60<=PM<=120, 0<Power<=2500。"""
    if y is None:
        return False
    if is_failed_result(y):
        return False
    try:
        gain, gbw, pm, power = [float(v) for v in y[:4]]
    except (TypeError, ValueError, IndexError):
        return False
    return (
        gain >= float(SPECS['Gain']['bound'])
        and gbw >= float(SPECS['GBW']['bound'])
        and float(SPECS['PM']['min']) <= pm <= float(SPECS['PM']['max'])
        and 0.0 < power <= float(SPECS['Power']['bound'])
    )


def meets_official_specs(y) -> bool:
    """与 is_formally_feasible 同义（兼容其它电路命名）。"""
    return is_formally_feasible(y)


def prepare_state(params,embedding_layer):
    device = next(embedding_layer.parameters()).device
    # params(不含VDD): [C_load(2), C_comp_OP2(2), C_comp_OP1(2), 27×(W,L,NF)]
    # Caps: [0:6]; Transistors: W@6::3, L@7::3, NF@8::3

    caps = np.asarray(params[:CAP_PARAM_DIM], dtype=float)
    ws = params[TRANS_START::3]
    ls = params[TRANS_START + 1::3]
    fingers = np.clip(params[TRANS_START + 2::3], 1, 60).astype(int)

    # 创建 finger_tensor 并通过 embedding_layer
    finger_tensor = torch.tensor(fingers, dtype=torch.long, device=device)
    finger_embeds = embedding_layer(finger_tensor).view(-1)

    # 拼接连续参数: Caps(6) + Ws(27) + Ls(27) = 60 dims
    cont_part = np.concatenate([caps, ws, ls])

    # 拼接归一化后的 cont_part 和 finger_embeds
    param_state = np.concatenate([cont_part, finger_embeds.detach().cpu().numpy()])

    full_state = param_state
    return torch.tensor(full_state, dtype=torch.float32, device=device)


def _simulate_single_pvt(pvt, params, phase="stage1"):
    """单个 PVT 仿真（ProcessPool 子进程入口）。

    计数由父进程在成功 submit 后 begin_call；此处 precounted=True，只跑 Spectre。
    返回 (reward, y, failed, spectre_retries)，供父进程 finish_call 汇总重试启动。
    """
    expected = CAP_PARAM_DIM + 3 * NUM_TRANSISTORS  # 不含 VDD: 87
    params = np.asarray(params, dtype=float).flatten()
    if params.size != expected:
        raise ValueError(
            f"_simulate_single_pvt 参数维度错误: 期望 {expected} (不含VDD), 实际 {params.size}。"
            f"若加载了旧版 46/47 维 pkl 缓存，请删除 gainboosting 下旧的 Gainboosting_dbx_seed_*.pkl 后重跑初始采样。"
        )
    vdd = VDD_VALUES[int(pvt[1])]
    full_x = np.concatenate([[vdd], params])
    y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase, precounted=True)
    _, spectre_retries = get_last_spectre_launch_stats()
    print(f"y | Gain: {y[0]} GBW: {y[1]} PM: {y[2]} Power: {y[3]}")
    failed = is_failed_result(y)
    if failed:
        return REWARD_SIMULATION_FAILED, y, True, int(spectre_retries)
    fom = FOMCalculator().get_fom(y)
    r = calculate_reward(y, fom)
    return r, y, False, int(spectre_retries)


def compute_fom_components(y):
    """单角点 FoM 公共分量。y = [Gain, GBW, PM, Power]。

    违反量 V>0 时 FoM=-V；刚好可行时 FoM=0；可行后 FoM=0.5*G ∈ [0, 0.5]。
    PM 上下界合并为一个指标权重，不在平均时重复计权。
    """
    invalid = {
        "v_gain": 1.0, "v_gbw": 1.0, "v_pm": 1.0, "v_power": 1.0,
        "g_gain": 0.0, "g_gbw": 0.0, "g_pm": 0.0, "g_power": 0.0,
        "V": 1.0, "G": 0.0, "is_feasible": False, "fom": _INVALID_FOM,
    }
    if y is None:
        return dict(invalid)
    try:
        vals = [float(v) for v in y[:4]]
    except (TypeError, ValueError):
        return dict(invalid)
    if len(vals) < 4 or any(math.isnan(v) or math.isinf(v) for v in vals):
        return dict(invalid)

    gain, gbw, pm, power = vals
    gain_min = float(SPECS['Gain']['bound'])       # 80
    gbw_min = float(SPECS['GBW']['bound'])         # 5
    pm_min = float(SPECS['PM']['min'])             # 60
    pm_max = float(SPECS['PM']['max'])             # 120
    power_max = float(SPECS['Power']['bound'])     # 2500

    v_gain = _clip01((gain_min - gain) / gain_min)
    v_gbw = _clip01((gbw_min - gbw) / gbw_min)
    v_pm = _clip01(max((pm_min - pm) / pm_min, (pm - pm_max) / pm_max, 0.0))
    v_power = _clip01((power - power_max) / power_max)

    g_gain = _clip01((gain - gain_min) / gain_min)
    g_gbw = _clip01((gbw - gbw_min) / gbw_min)
    g_pm = _clip01(min(pm - pm_min, pm_max - pm) / 30.0)
    g_power = _clip01((power_max - power) / power_max)

    V = (v_gain + v_gbw + v_pm + v_power) / 4.0
    G = (g_gain + g_gbw + g_pm + g_power) / 4.0
    is_feasible = V <= _FOM_FEASIBLE_TOL
    fom = 0.5 * G if is_feasible else -V

    return {
        "v_gain": v_gain, "v_gbw": v_gbw, "v_pm": v_pm, "v_power": v_power,
        "g_gain": g_gain, "g_gbw": g_gbw, "g_pm": g_pm, "g_power": g_power,
        "V": float(V), "G": float(G),
        "is_feasible": bool(is_feasible),
        "fom": float(fom),
    }


#=================================FOM计算器===========================================
class FOMCalculator:
    """单角点 FoM：统一走 compute_fom_components；不再使用 mins/maxs/weights 旧公式。"""

    def __init__(self):
        self.bounds = np.array([
            float(SPECS['Gain']['bound']),
            float(SPECS['GBW']['bound']),
            float(SPECS['PM']['bound']),
            float(SPECS['Power']['bound']),
        ], dtype=float)

    def calculate_FOM(self, y):
        """y: [Gain, GBW, PM, Power] -> 单角点 FoM（越大越好）。"""
        return float(compute_fom_components(y)["fom"])

    def get_fom(self, results):
        """返回单角点 FoM。"""
        return self.calculate_FOM(results)


#====================================reward============================================

def calculate_reward(
    y,
    fom,
    alpha=5.0,
    beta=3.0,
    gamma=3.0,
    hard_fail_penalty=-50.0,
):
    """单角点 Reward：r = α·FoM + β·I_feas·U_power − γ·V。

    处理顺序：
      1) 仿真失败 / 异常占位 → hard_fail_penalty（默认 -50）
      2) 可解析但 Gain/GBW/PM/Power <=0 → REWARD_SEVERE_VIOLATION (-30)
      3) 其余走统一公式；PM>120 由 v_PM 连续处罚，不直接固定罚分

    FoM / V / is_feasible 一律来自 compute_fom_components；fom 入参仅保留接口兼容。
    正常范围约：违约 [-8,0)，可行 [0, 5.5]。
    """
    _ = fom  # 接口兼容；真实 FoM 由公共分量函数给出
    if is_failed_result(y):
        return float(hard_fail_penalty)

    Gain, GBW, PM, Power = [float(v) for v in y[:4]]
    if Gain <= 0.0 or GBW <= 0.0 or PM <= 0.0 or Power <= 0.0:
        return REWARD_SEVERE_VIOLATION

    comps = compute_fom_components(y)
    FoM = float(comps["fom"])
    V = float(comps["V"])
    I_feas = 1.0 if comps["is_feasible"] else 0.0
    power_max = float(SPECS['Power']['bound'])
    U_power = float(np.clip((power_max - Power) / power_max, 0.0, 1.0))

    return float(alpha * FoM + beta * I_feas * U_power - gamma * V)

#=============================A2C网络定义==========================================

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(FINGER_RANGE, EMBED_DIM)
        
        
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
            nn.Linear(64, DISC_ACTION_DIM * FINGER_RANGE)
        )
    
    def forward(self, state):
        shared = self.fc_shared(state)
        cont_out = self.cont_head(shared)
        mu, log_std = cont_out.chunk(2, dim=-1)
        #mu = torch.tanh(mu) * 0.5
        mu = torch.tanh(mu) * 0.65
        log_std = log_std.clamp(-3.5, 3.5)
        logits = self.disc_head(shared).view(-1, DISC_ACTION_DIM, FINGER_RANGE)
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
        self.actor_optimizer = optim.Adam(self.actor.parameters(),lr=1e-4)
        self.critic_optimizer = optim.Adam(self.critic.parameters(),lr=1e-3)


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
        # 强质量门槛；新 Reward 正常最大约 5.5（α·0.5 + β·1 = 5.5）
        self.quality_reward_threshold = 3.5

        self.step_count = 0


        if stage == 1:
            self.variance_penalty = 0.2   #方差惩罚系数（可调）
        elif stage ==2:
            self.variance_penalty = 0.3   #方差惩罚系数（可调）
        else:
            self.variance_penalty = 0.5   #方差惩罚系数（可调）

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
        # 注意：self.lb, self.ub 已经在初始化时确定，与 x 维度一致 (不含VDD: 87,)
        return np.clip(x, self.lb, self.ub)


    def verify(self, params, phase="verify"):
        """逐角点仿真；整轮完成后由父进程写一行进度（不逐角点写行）。"""
        params = np.array(params).flatten()
        phase = str(phase or "verify")
        pvt_y_pairs = []
        for pvt in self.pvt_list:
            vdd = VDD_VALUES[int(pvt[1])]
            full_x = np.concatenate([[vdd], params])
            if len(full_x) != 1 + CAP_PARAM_DIM + 3 * NUM_TRANSISTORS:
                raise ValueError(
                    f"verify 参数维度错误: 期望 {1 + CAP_PARAM_DIM + 3 * NUM_TRANSISTORS}, 实际 {len(full_x)}"
                )
            y = run_spectre_simulation(pvt, full_x.tolist(), phase=phase)
            print(f"仿真结果")
            print(f"y | gain: {y[0]} GBW: {y[1]} PM: {y[2]} Current: {y[3]}")
            pvt_y_pairs.append((pvt, y))
        record_progress(phase, pvt_y_pairs)
        return pvt_y_pairs


    def unnormal_X(self,x):   #只处理连续部分
        return np.array(x) * (self.ub[:CONT_ACTION_DIM] - self.lb[:CONT_ACTION_DIM] + 1e-12) + self.lb[:CONT_ACTION_DIM]


    def _default_eval_phase(self, phase=None):
        """未显式传 phase 时按 agent.stage 映射；勿把注入/锚点误记为 stage1。"""
        if phase is not None:
            return str(phase)
        return {1: "stage1", 2: "stage2", 3: "stage3"}.get(int(self.stage), "stage1")

    def evaluate(self, params, phase=None):
        """多 PVT 评估。并行时：成功 submit 后 begin_call；子进程 precounted；父进程 finish_call。"""
        phase = self._default_eval_phase(phase)
        rewards = []
        pvt_y_pairs = []
        print(f"self_pvt_list:{self.pvt_list}")

        if isinstance(params, list):
            params = np.array(params, dtype=np.float32)

        num_selected_pvt = math.ceil(1.0 * len(self.pvt_list))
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
                spectre_retries = 0
                try:
                    result = future.result()
                    if len(result) == 4:
                        reward, y, failed, spectre_retries = result
                    elif len(result) == 3:
                        reward, y, failed = result
                    else:
                        reward, y = result
                        failed = is_failed_result(y)
                except Exception as e:
                    print(f"仿真错误: {str(e)}")
                    y = list(FAIL_Y_EXCEPTION)
                    reward = REWARD_SIMULATION_FAILED
                    failed = True
                tracker.finish_call(
                    failed=failed,
                    y=y,
                    call_id=call_index_by_pvt.get(pvt),
                    spectre_retries=spectre_retries,
                )
                rewards.append(reward)
                pvt_y_pairs.append((pvt, y))

        # 进度 kind：stage* → stage*_evaluate；其余保持 phase 名（injection/anchor）
        if phase in ("stage1", "stage2", "stage3"):
            progress_kind = f"{phase}_evaluate"
        else:
            progress_kind = phase
        record_progress(progress_kind, pvt_y_pairs)

        avg = np.mean(rewards)
        var = np.var(rewards) / num_selected_pvt
        robust = avg - self.variance_penalty * var
        print(f"rewards: 均值{avg} | 方差：{var} | robust:{robust}")
        return avg, var, robust, rewards, pvt_y_pairs



    def apply_action(self, params, action):

        # 1. 转为 numpy
        if isinstance(params, torch.Tensor):
            params = params.detach().cpu().numpy().flatten()
        elif isinstance(params, list):
            params = np.array(params, dtype=float)
        new_x = params.copy()

        # ==================== 连续动作（归一化空间操作） ====================
        # params(不含VDD): 88-1=87 dims
        # [0:6]: Caps; 之后 W@6::3, L@7::3, NF@8::3

        c_r_part = new_x[0:CAP_PARAM_DIM]
        ws = new_x[TRANS_START::3]
        ls = new_x[TRANS_START + 1::3]
        current_cont_physical = np.concatenate([c_r_part, ws, ls])  # shape: (PARAM_CONT_DIM,)

        # 归一化 → 得到 current_cont_norm
        if self.state_scaler_fitted:
            current_cont_norm = self.state_scaler.transform(current_cont_physical.reshape(1, -1))
        else:
            current_cont_norm = current_cont_physical.reshape(1, -1)


        cont_delta = action['cont_delta'].detach().cpu().numpy().flatten()

        cont_delta = np.clip(cont_delta, -1.5, 1.5)   

        new_cont_norm = current_cont_norm + cont_delta

        new_cont_norm = np.clip(new_cont_norm, 
                                current_cont_norm * 0.1,   # 最小不低于原值的 10%
                                current_cont_norm * 10.0)  # 最大不超过原值的 10 倍

        # 反归一化 → 得到新的物理值
        if self.state_scaler_fitted:
            new_cont_physical = self.state_scaler.inverse_transform(new_cont_norm).flatten()
        else:
            new_cont_physical = new_cont_norm.flatten()

        # 填回原始交错数组
        new_x[0:CAP_PARAM_DIM] = new_cont_physical[0:CAP_PARAM_DIM]
        new_x[TRANS_START::3] = new_cont_physical[CAP_PARAM_DIM:CAP_PARAM_DIM+NUM_TRANSISTORS] # Ws
        new_x[TRANS_START + 1::3] = new_cont_physical[CAP_PARAM_DIM+NUM_TRANSISTORS:]  # Ls

        # ==================== 离散动作（finger） ====================
        disc_fingers = action['disc_finger'].detach().cpu().numpy().flatten()
        
        disc_fingers = np.clip(disc_fingers, 1, 60).astype(int)   # 强制 1~60
        new_x[TRANS_START + 2::3] = disc_fingers
        # print(f"未修建的new_x:{new_x}")
        # ==================== 最终物理约束 clip ====================
        new_x = self.clip(new_x)  # 你的原始 clip 函数，防止超出 lb/ub

        # # 调试打印
        # print(f"cont_delta (norm space, clipped): {cont_delta}")
        # print(f"disc_fingers (final): {disc_fingers}")

        return new_x


    def select_action(self, state, add_entropy=True, entropy_coef=0.05, temp=1.0):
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
        finger_action = finger_idx + 1
        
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

        #以top_k个样本的平均值构建baseline,构造advantage
        scores_top = scores[top_indices]
        baseline = scores_top.mean().detach()
        advantages = (scores_top - baseline).detach()

        self.actor.zero_grad()
        _,log_prob,_ = self.select_action(
            states_top,
            add_entropy=False,
            entropy_coef=0.025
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




    # def warm_up_on_elite_samples(self,elite_samples,elite_rewards,epochs=4,lr_mult=2.0):
    #     """用精英样本预训练"""
    #     if len(elite_samples) < 3:
    #         print("精英样本太少，跳过预训练")
    #         return
        
    #     # 临时提高lr（快速热身）
    #     original_lr = self.actor_optimizer.param_groups[0]['lr']
    #     for g in self.actor_optimizer.param_groups:
    #         g['lr'] *= lr_mult
        
    #     print(f"预训练开始 | 样本数: {len(elite_samples)} | epochs: {epochs}")
        
    #     for epoch in range(epochs):
    #         elite_batch = random.sample(list(zip(elite_samples, elite_rewards)), 
    #                                     min(32, len(elite_samples)))  # 小batch
            
    #         for params, reward in elite_batch:
    #             state = prepare_state(params, self.embedding).unsqueeze(0)
                
    #             mu, log_std, logits = self.actor(state)

    #             target_mu = torch.zeros_like(mu) 
    #             loss_actor = F.mse_loss(mu, target_mu) + 0.1 * F.cross_entropy(logits.view(-1, 61), torch.tensor([4]*14))  # 示例finger=4
                

    #             value = self.critic(state).squeeze()
    #             loss_critic = F.mse_loss(value, torch.tensor([reward], device=state.device))
                
    #             total_loss = loss_actor + loss_critic
    #             self.actor_optimizer.zero_grad()
    #             self.critic_optimizer.zero_grad()
    #             total_loss.backward()
    #             self.actor_optimizer.step()
    #             self.critic_optimizer.step()
            
    #         print(f"  Epoch {epoch+1} | Avg Loss: {total_loss.item():.2f}")
        
    #     # 恢复lr
    #     for g in self.actor_optimizer.param_groups:
    #         g['lr'] = original_lr
    #     print("预训练完成！")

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
   
        batch_size = min(200,len(self.states))
        weights = np.array(self.rewards) + 35.0
        weights = np.clip(weights,1.0,None)
        weights = weights**1.6
        weights /= weights.sum()

        indices = np.random.choice(len(self.states),batch_size,replace=False,p=weights)

        batch_params = [self.states[i] for i in indices]
        batch_rewards = np.array([self.rewards[i] for i in indices])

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
        for _ in range(10):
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
        for i in range(10):

            self.step_count += 1

            self.actor_optimizer.zero_grad()
            # idx = np.random.randint(len(X_scaled))
            # state = X_scaled[idx:idx+1]
            action,log_prob,entropy_bonus = self.select_action(final_batch_states) 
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

            # select_action 返回 log_prob=[B,1]，adv=[B]；先压成一维再逐样本相乘，
            # 避免 [B,1]*[B] 广播成 [B,B]。熵项为标量时 reshape(-1)→[1]，仍按标量广播。
            log_prob = log_prob.reshape(-1)
            adv = adv.reshape(-1).detach()
            entropy_bonus = entropy_bonus.reshape(-1)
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
            print(f"采样策略：样本不足 {target_pool_size}，从全部 {len(self.states)} 个样本中选择起点。")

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
        K = 24  # 每个起点采样次数，你可以改成 8/16/32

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
            best_offset = int(np.argmax(scores_np[start:end]))
            best_index = start + best_offset
            new_candidates.append(all_candidates[best_index])

        print(f"✅ 成功生成 {len(new_candidates)} 个新的探索候选点（每个起点采样 {K} 次，用 Critic 选最优）。")
        return new_candidates
