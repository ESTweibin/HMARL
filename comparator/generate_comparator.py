def generate_initial_bounds_comparator():
    """
    生成 comparator 参数边界。
    不同模块赋予不同的搜索空间，避免RL在必定功耗超标的区域无效探索。
    第0维: 3.3V
    组1-8: [W, L, NF]
    最后: c0
    """
    bounds = []
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])  # 3.3V固定
    
    # 1. Input Pair (M8, M14) - 需要大跨导压热噪声，允许很大尺寸
    bounds.extend([[0.5e-6, 4.0e-6], [60e-9, 200e-9], [2, 16]])
    # 2. Tail (M0, M1) - 控制整体抽载电流，不可过大
    bounds.extend([[0.2e-6, 2.0e-6], [60e-9, 200e-9], [1, 8]])
    # 3. N-Latch (M15, M18) - 维持正反馈，适中尺寸
    bounds.extend([[0.2e-6, 2.0e-6], [60e-9, 200e-9], [1, 6]])
    # 4. P-Latch (M19, M20) - 维持正反馈，适中尺寸
    bounds.extend([[0.2e-6, 2.0e-6], [60e-9, 200e-9], [1, 6]])
    # 5. Reset PMOS (M9, M10, M13, M6) - 仅做电平复位，强制瘦身
    bounds.extend([[0.2e-6, 1.0e-6], [60e-9, 200e-9], [1, 4]])
    # 6. Load Switch (M21-M24) - 开关性质，强制瘦身
    bounds.extend([[0.2e-6, 1.0e-6], [60e-9, 200e-9], [1, 4]])
    # 7. Output NMOS (M2, M3) - 缓冲输出，削弱寄生电容
    bounds.extend([[0.2e-6, 1.0e-6], [60e-9, 200e-9], [1, 4]])
    # 8. Output PMOS (M4, M5) - 缓冲输出，削弱寄生电容
    bounds.extend([[0.2e-6, 1.0e-6], [60e-9, 200e-9], [1, 4]])
    
    # 9. Ideal Caps (c0) - 锁死在小电容，从硬件层面卡住动态功耗上限
    bounds.append([10e-15, 100e-15])
    return bounds


bounds = generate_initial_bounds_comparator()
print(bounds)