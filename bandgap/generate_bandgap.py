def generate_initial_bounds_bandgap():
    """
    生成一个字符串“011”代表工艺，tt工艺角，3.3V,27°
    后面3*14代表每个晶体管的长，宽，finger
    """
    bounds=[]
    bounds.append([3.3-1e-12,3.3+1e-12])  # 3.3V为固定值
    bounds.append([1e2,5e3])    # R: 网表默认1k
    bounds.append([1.0,20.0])   # K: 网表默认7.63
    for _ in range(14):
        bounds.append([0.4e-6,32e-6])   # W: 网表最小400n, 最大32u
        bounds.append([0.28e-6,10e-6])   # L: 网表最小280n, 最大2u
        bounds.append([1,40])           # F: 网表最小1, 最大40
    return bounds

bounds=generate_initial_bounds_bandgap()
print(bounds)