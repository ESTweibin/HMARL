def generate_initial_bounds_foldedcascode():
   
    """
    生成一个字符串“011”代表工艺，tt工艺角，3.3V,27°
    后面3*17代表每个晶体管的长，宽，finger
    """

    bounds = []
    bounds.append([3.3 - 1e-12, 3.3 + 1e-12])  # 3.3V为固定值

    # 按 pvtf_foldedcascode_yueshu_2.py:486-525 的 wlf_raw 收紧初始采样范围
    bounds.append([101.745e-15, 305.235e-15])  # C1: 203.49f +/-50%
    bounds.append([1.514e4, 4.542e4])          # R1: 30.28K +/-50%
    bounds.append([420.5, 1261.5])             # R2: 841 +/-50%

    # 1. M1 (w1, l1, f1)
    bounds.extend([[175e-9, 525e-9], [3.5e-6, 10.5e-6], [1, 2]])
    # 2. M2 (w2, l2, f2)
    bounds.extend([[250e-9, 750e-9], [250e-9, 750e-9], [1, 2]])
    # 3. M3 (w3, l3, f3)
    bounds.extend([[1.75e-6, 5.25e-6], [3.5e-6, 10.5e-6], [1, 2]])
    # 4. M4 (w4, l4, f4)
    bounds.extend([[500e-9, 1.5e-6], [1.0e-6, 3.0e-6], [1, 2]])
    # 5. M5 (w5, l5, f5)
    bounds.extend([[250e-9, 750e-9], [1.5e-6, 4.5e-6], [1, 2]])
    # 6. M6 (w6, l6, f6)
    bounds.extend([[250e-9, 750e-9], [500e-9, 1.5e-6], [1, 2]])
    # 7. M7 (w7, l7, f7)
    bounds.extend([[250e-9, 750e-9], [1.5e-6, 4.5e-6], [1, 2]])
    # 8. M8 (w8, l8, f8)
    bounds.extend([[1.5e-6, 4.5e-6], [0.9e-6, 2.7e-6], [2, 4]])
    # 9. M9 (w9, l9, f9)
    bounds.extend([[3.5e-6, 10.5e-6], [1.2e-6, 3.6e-6], [1, 3]])
    # 10. M10 (w10, l10, f10)
    bounds.extend([[1.2e-6, 3.6e-6], [300e-9, 900e-9], [2, 4]])
    # 11. M11 (w11, l11, f11)
    bounds.extend([[1.2e-6, 3.6e-6], [300e-9, 900e-9], [1, 2]])
    # 12. M12 (w12, l12, f12)
    bounds.extend([[300e-9, 900e-9], [60e-9, 180e-9], [1, 3]])
    # 13. M13 (w13, l13, f13)
    bounds.extend([[600e-9, 1.8e-6], [1.2e-6, 3.6e-6], [2, 4]])
    # 14. M14 (w14, l14, f14)
    bounds.extend([[900e-9, 2.7e-6], [300e-9, 900e-9], [8, 22]])
    # 15. M15 (w15, l15, f15)
    bounds.extend([[600e-9, 1.8e-6], [1.2e-6, 3.6e-6], [3, 9]])
    # 16. M16 (w16, l16, f16)
    bounds.extend([[300e-9, 900e-9], [300e-9, 900e-9], [2, 4]])
    # 17. M17 (w17, l17, f17)
    bounds.extend([[3.5e-6, 10.5e-6], [1.2e-6, 3.6e-6], [1, 3]])
    return bounds

bounds=generate_initial_bounds_foldedcascode()
print(bounds)