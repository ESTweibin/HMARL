def generate_initial_bounds_gainboosting():
    """
    生成 Gain Boosting 电路的参数边界.
    总维度: 1 (VDD) + 2 (C_load) + 2 (C_comp_OP2) + 2 (C_comp_OP1)
           + 27*3 (Transistors w1..w27) = 88 维

    分组与最新网表 pvtf_gainboosting_opamp.scs 一致；
    结构按“逐组显式定义”，每组晶体管 W/L/NF 独立范围，便于后续按组微调。
    """
    bounds = []

    # [0] VDD
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])

    # [1-2] C_load (C1, C2) -> wc1, lc1
    bounds.append([15e-6, 180e-6])
    bounds.append([15e-6, 180e-6])

    # [3-4] C_comp_OP2 (C3, C4) -> wc2, lc2
    bounds.append([15e-6, 180e-6])
    bounds.append([15e-6, 180e-6])

    # [5-6] C_comp_OP1 (C5, C6) -> wc3, lc3
    bounds.append([15e-6, 180e-6])
    bounds.append([15e-6, 180e-6])

    # ---- Transistors: index start = 7 + 3*(grp-1), netlist id = grp ----

    # [7-9] Grp 1 (M13, M14, M17, M18) -> w1  主amp PMOS输入对
    bounds.append([5.0e-6, 14.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([4, 18])

    # [10-12] Grp 2 (M12, M16) -> w2  主amp输入尾共栅
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([3, 16])

    # [13-15] Grp 3 (M27, M28) -> w3  A2尾电流叠管
    bounds.append([16.0e-6, 38.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [16-18] Grp 4 (M5, M6) -> w4  偏置 Vb1
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [19-21] Grp 5 (M41, M42, M43, M44) -> w5  A1输入+Vcm1参考
    bounds.append([2.5e-6, 9.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([4, 16])

    # [22-24] Grp 6 (M57, M60) -> w6  CMFB感知
    bounds.append([6.0e-6, 20.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [25-27] Grp 7 (M58, M59) -> w7  CMFB参考
    bounds.append([4.0e-6, 14.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [28-30] Grp 8 (M61, M62, M63, M64) -> w8  CMFB NMOS叠管
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [31-33] Grp 9 (M1, M2, M9) -> w9  偏置 NMOS
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [34-36] Grp 10 (M19, M20) -> w10  主amp上支路(CMFB控)
    bounds.append([2.5e-6, 10.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [37-39] Grp 11 (M45, M46) -> w11  A1尾电流叠管
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [40-42] Grp 12 (M25, M26) -> w12  主amp折叠电流源
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 8])

    # [43-45] Grp 13 (M55, M56) -> w13  CMFB二极管负载
    bounds.append([18.0e-6, 42.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [46-48] Grp 14 (M37, M38) -> w14  A2输出共栅
    bounds.append([5.0e-6, 18.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [49-51] Grp 15 (M11, M15) -> w15  主amp输入尾电流源
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([3, 16])

    # [52-54] Grp 16 (M21, M22) -> w16  主amp PMOS共栅
    bounds.append([2.5e-6, 10.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [55-57] Grp 17 (M3, M4, M10) -> w17  偏置 Vb4
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [58-60] Grp 18 (M7, M8) -> w18  偏置 PMOS共栅
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [61-63] Grp 19 (M35, M36) -> w19  A2 PMOS共栅负载
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [64-66] Grp 20 (M49, M50) -> w20  A1 PMOS共栅负载
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [67-69] Grp 21 (M53, M54) -> w21  A1底部电流源
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [70-72] Grp 22 (M23, M24) -> w22  主amp NMOS共栅
    bounds.append([5.0e-6, 18.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [73-75] Grp 23 (M29, M30, M31, M32) -> w23  A2输入+Vcm2参考
    bounds.append([5.0e-6, 14.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([4, 18])

    # [76-78] Grp 24 (M47, M48) -> w24  A1 PMOS电流源 (由原w2拆出)
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([3, 16])

    # [79-81] Grp 25 (M33, M34) -> w25  A2 Vb1电流源 (由原w4拆出)
    bounds.append([3.5e-6, 12.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 10])

    # [82-84] Grp 26 (M39, M40) -> w26  A2底部电流源 (由原w8拆出)
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    # [85-87] Grp 27 (M51, M52) -> w27  A1输出NMOS共栅 (由原w9拆出)
    bounds.append([6.0e-6, 16.0e-6])
    bounds.append([1.6e-6, 2.6e-6])
    bounds.append([1, 6])

    return bounds


if __name__ == "__main__":
    bounds = generate_initial_bounds_gainboosting()
    print(f"Total dimensions (GainBoosting): {len(bounds)}")
    print(bounds)
