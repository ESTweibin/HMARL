
def generate_initial_bounds_foldedcascode():
   
    """
    生成一个字符串“011”代表工艺，tt工艺角，3.3V,27°
    后面3*17代表每个晶体管的长，宽，finger
    """

    bounds=[]
    bounds.append([3.3-1e-12,3.3+1e-12])  # 3.3V为固定值
    bounds.append([1e-14,1e-12])
    bounds.append([1e3,1e5])
    bounds.append([100.0,1000.0])
    for _ in range(17):
        bounds.append([0.2e-6,2e-5])
        bounds.append([0.2e-6,2e-5])
        bounds.append([1,30])
    return bounds

bounds=generate_initial_bounds_foldedcascode()
print(bounds)