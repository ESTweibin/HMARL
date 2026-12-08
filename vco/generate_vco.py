def generate_initial_bounds_vco():
    """
    生成 VCO 电路的参数边界.
    总维度: 13*3 (Transistors: W, L, NF) = 39 维


    采样策略：
    1) 不再搜索 100n~120n，长度主搜 200n~280n 稳定区。
    2) Tune 管宽度和 fingers 保留较大自由度，但避免过激导致角点失效。
    3) 逻辑/门控单元小范围微调，优先维持启动稳定性。
    """
    bounds = []

    # [0-2] Grp 1 (MM13, INUHDV3, pch) -> W, L, NF
    bounds.append([2.0e-6, 5e-6])      # W: around 2.8u
    bounds.append([150e-9, 250e-9])      # L: around 220n
    bounds.append([1, 4])                # NF

    # [3-5] Grp 2 (MM12, INUHDV3, nch) -> W, L, NF
    bounds.append([2e-6, 5e-6])      # W: around 2.0u
    bounds.append([150e-9, 250e-9])      # L: around 220n
    bounds.append([1, 4])                # NF

    # [6-17] Grp 3-6 (Tune, nch) -> W, L, NF (4组)
    for _ in range(4):
        bounds.append([4.0e-6, 8.0e-6])      # W: around 6.5u
        bounds.append([150e-9, 250e-9])      # L: around 240n
        bounds.append([8, 15])               # NF: around 10

    # [18-26] Grp 7-9 (Tune, pch) -> W, L, NF (3组)
    for _ in range(3):
        bounds.append([5e-6, 15e-6])     # W: around 9.2u
        bounds.append([150e-9, 250e-9])      # L: around 240n
        bounds.append([10, 20])              # NF: around 16

    # [27-32] Grp 10-11 (CLKNAND2UHDV2, pch) -> W, L, NF (2组)
    for _ in range(2):
        bounds.append([1e-6, 5e-6])      # W: around 1.8u
        bounds.append([150e-9, 250e-9])      # L: around 220n
        bounds.append([1, 5])                # NF

    # [33-38] Grp 12-13 (CLKNAND2UHDV2, nch) -> W, L, NF (2组)
    for _ in range(2):
        bounds.append([300e-9, 2e-6])      # W: around 700n
        bounds.append([150e-9, 250e-9])      # L: around 220n
        bounds.append([1, 5])                # NF

    return bounds

if __name__ == "__main__":
    bounds = generate_initial_bounds_vco()
    print(f"Total dimensions (VCO): {len(bounds)}")
    print(bounds)
