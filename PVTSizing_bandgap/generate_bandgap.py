def generate_initial_bounds_bandgap():
    """
    按优秀模板(global_wlf)细化的 bandgap 初始范围。
    维度格式保持不变：
    [VDD, R, K, (w0,l0,f0), ... , (w13,l13,f13)]
    """
    bounds = []

    # 固定 VDD
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])

    # R, K 围绕优秀模板值细化
    bounds.append([700.0, 1400.0])   # R around 1k
    bounds.append([5.0, 10.5])       # K around 7.63

    # 14组晶体管，严格按当前格式逐组给范围（W, L, F）
    # 参考模板:
    # 0:  2u,   2u,   5
    bounds.append([1.0e-6, 4.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([2, 10])

    # 1:  8u,   2u,  20
    bounds.append([4.0e-6, 16.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([8, 32])

    # 2:  1.2u, 2u,   3
    bounds.append([0.6e-6, 2.4e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([1, 8])

    # 3:  16u,  2u,  30
    bounds.append([8.0e-6, 24.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([12, 40])

    # 4:  32u,  2u,  32
    bounds.append([16.0e-6, 32.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([12, 40])

    # 5:  400n, 2u,   1
    bounds.append([0.4e-6, 1.2e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([1, 4])

    # 6:  4u,   2u,  10
    bounds.append([2.0e-6, 8.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([4, 20])

    # 7:  2.4u, 2u,   6
    bounds.append([1.2e-6, 4.8e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([2, 12])

    # 8:  8u,   2u,  20
    bounds.append([4.0e-6, 16.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([8, 32])

    # 9:  400n, 2u,   1
    bounds.append([0.4e-6, 1.2e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([1, 4])

    # 10: 400n, 280n, 1
    bounds.append([0.4e-6, 1.2e-6])
    bounds.append([0.28e-6, 0.8e-6])
    bounds.append([1, 4])

    # 11: 400n, 280n, 1
    bounds.append([0.4e-6, 1.2e-6])
    bounds.append([0.28e-6, 0.8e-6])
    bounds.append([1, 4])

    # 12: 8u,   2u,  20
    bounds.append([4.0e-6, 16.0e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([8, 32])

    # 13: 400n, 2u,   2
    bounds.append([0.4e-6, 1.2e-6])
    bounds.append([1.0e-6, 3.0e-6])
    bounds.append([1, 6])

    return bounds
