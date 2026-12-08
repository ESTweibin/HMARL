"""多 PVT robust 聚合（与 Comparator / VCO / Foldedcascode 同形）。

仅依赖 numpy，便于不调用 Spectre / 不加载 torch 的数值测试。
"""
import numpy as np

# 与 A2C_Network_bandgap.REWARD_SIMULATION_FAILED 保持一致
REWARD_SIMULATION_FAILED = -50.0


def aggregate_robust_reward(rewards, variance_penalty):
    """聚合单角点 Reward 列表。

    r_bar = mean_c(r_c)
    sigma_r^2 = Var_c(r_c) / N   （np.var 默认 ddof=0；返回的 var 即方差/N）
    r_robust = r_bar - lambda * sigma_r^2

    失败角点的单角点 Reward（REWARD_SIMULATION_FAILED=-50）必须参与均值/方差/robust，
    不得过滤。

    Returns
    -------
    avg : float
    var : float
        表示方差/N（normalized_var），不是原始方差。
    robust : float
    """
    if len(rewards) == 0:
        avg = REWARD_SIMULATION_FAILED
        var = 0.0  # 方差/N
        robust = REWARD_SIMULATION_FAILED
    else:
        n = len(rewards)
        avg = float(np.mean(rewards))
        var = float(np.var(rewards) / max(1, n))  # var 表示 方差/N，非原始方差
        robust = float(avg - variance_penalty * var)
    return avg, var, robust
