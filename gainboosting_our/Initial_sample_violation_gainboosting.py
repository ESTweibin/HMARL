import numpy as np
import random
import math
import sys
import time
from sklearn.cluster import KMeans
from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit
simulate_function = pvtf_gainboosting_circuit

# 本模块 calculate_violation() 中的仿真仅用于 PVT 聚类，
# 不计入 Coordinator CSV 的 Simulation_Count（与 VCO/comparator 口径一致）。

#针对pvtf_gainboosting_circuit()
specs = {
    'Gain': {'min': 0, 'bound': 80, 'weight': 1},      
    'GBW': {'min': 1e-1, 'bound': 5, 'weight':1},      
    'PM': {'min': 10, 'bound': 60, 'weight': 1},       
    'Power': {'max': 5000, 'bound': 2500, 'weight': -1} 
}

#################### PVT映射(此类中不直接使用，由仿真文件处理) ########################
# CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
# VDD_MAP    = {0: 3.20, 1: 3.30, 2: 3.40}
# TEMP_MAP   = {0: -40,  1:  27}
#TEMP_MAP   = {0: -45,  1:  27,  2: 125}



class Initial_Sampling_With_Constraint_Violation:
    def __init__(self,dbx,seed,sample_size):
        self.dbx=dbx
        self.violation=[]
        self.PVT_Combination=[]    #5*3*3的PVT组合
        self.grouped_samples={}
        self.sample_size=sample_size   #sample_size表示每组需要多少个样本
        self.PVT_Combination=[]    #存储所有PVT组合
        self.random_gen=random.Random(seed)
        self.seed = seed
    
    
    def generate_PVT_conbination(self):
        for i in range(5):
            for j in range(3):
                for k in range(3):
                    xyz=f"{i}{j}{k}"
                    self.PVT_Combination.append(xyz)
    
    
    def split_into_groups(self):    
        if not self.PVT_Combination:
            raise ValueError("请先调用generate_PVT_conbination生成PVT组合")

        #（每组需要sample-size个样本）
        required_group=len(self.PVT_Combination)
        for pvt in self.PVT_Combination:
            samples=self.random_gen.sample(self.dbx,self.sample_size)
            self.grouped_samples[pvt]=samples


    def calculate_violation(self):
        #检查分组是否完成
        if not self.grouped_samples:
            raise ValueError("先调用spilt_into_groups完成样本分组")

        spec_order = list(specs.keys())  # ['Gain', 'GBW', 'PM', 'Power']

        for pvt,samples in self.grouped_samples.items():
            average_violation=0.0   #每个PVT组合的平均违反
            total_violation=0.0     #每个PVT组合对应的10个样本的总违反
            for s in samples:
                # 兼容两类样本格式：
                # 1) 旧格式：直接是参数列表
                # 2) 新格式：{"x": [...], "tier": "...", "seed_weight": ...}
                if isinstance(s, dict):
                    sample_x = s.get("x", None)
                else:
                    sample_x = s

                if sample_x is None:
                    print(f"跳过无效样本: {s}")
                    continue

                results=simulate_function(pvt,sample_x)   #注意要替换不同的pvt
                print(f"results:{results}")
                #逐个样本计算指标的违例值
                for idx,spec_name in enumerate(spec_order):
                    actual=results[idx]
                    bound=specs[spec_name]['bound']

                    if spec_name in ["Gain","GBW","PM"]:  #三个约束越大越好
                        indicator_violation=(min(actual,bound)-bound)/bound
                        indicator_violation=-indicator_violation   #取反为正
                
                    elif spec_name=="Power":   #Power越小越好
                        indicator_violation=(max(actual,bound)-bound)/bound
                        indicator_violation=indicator_violation   

                    print(f"{spec_name}的违例值：{indicator_violation}")
                    
                    total_violation+=indicator_violation
            
            average_violation=total_violation/self.sample_size
            print(f"当前PVT:{pvt} | 平均约束违反为：{average_violation}")
            self.violation.append(average_violation)   #self.violation记录每个PVT组合所拥有样本的平均违例值




    #使用 k_means-cluster按照约束的违反程度进行分组
    def Grouped_by_KMeans_Based_On_Violations(self):
        if not self.violation:
            raise ValueError("请先调用calculate_violation计算违例值")

        violation_with_info=[      #将Pvt，average,violations,对应下标进行绑定,创建结构体
            {
                'pvt':pvt,
                'violation':self.violation[i],
                'original_index':i
            }for i ,pvt in enumerate(self.PVT_Combination)
        ]
        
        sorted_violations=sorted(violation_with_info,key=lambda x:x['violation'])

        violation_values = np.array([v['violation'] for v in sorted_violations]).reshape(-1, 1)


        kmeans=KMeans(n_clusters=5,random_state=self.seed)  #5*9=45,这里并不是均匀的。
        cluster=kmeans.fit_predict(violation_values)
        cluster_centers=kmeans.cluster_centers_.flatten()  #聚类中心（降为1维数组）

        #整理分类结果，保存分类后的PVT组合及违例值
        grouped_result={}
        for cluster_id in range(5):
            cluster_members=[
                (sorted_violations[i]['pvt'],sorted_violations[i]['violation'])
                for i in range(len(sorted_violations))
                if cluster[i]==cluster_id
            ]
            grouped_result[f"cluster_{cluster_id}"]=cluster_members
    
        #整理聚类中心：以字典方式存储（ID:中心违例值）
        center_result={
            f"cluster_{i}":cluster_centers[i]
            for i in range(5)
        }

        return grouped_result,center_result
    
    def violation_optimizer(self):   #自动完成所有过程

        self.generate_PVT_conbination()
        self.split_into_groups()
        self.calculate_violation()
        grouped_result,center_result=self.Grouped_by_KMeans_Based_On_Violations()

        return grouped_result,center_result

#举个栗子~
# grouped_result = {
#     "cluster_0": [
#         ('012', 0.15),  # PVT组合 '012'，其违例值为 0.15
#         ('014', 0.12)   # PVT组合 '014'，其违例值为 0.12
#     ],
#     "cluster_1": [
#         ('023', 0.35),  # PVT组合 '023'，其违例值为 0.35
#         ('054', 0.40)   # PVT组合 '054'，其违例值为 0.40
#     ],
#     "cluster_2": [
#         ('111', 0.55),  # PVT组合 '111'，其违例值为 0.55
#         ('112', 0.60)   # PVT组合 '112'，其违例值为 0.60
#     ],
#     "cluster_3": [
#         ('205', 0.75),  # PVT组合 '205'，其违例值为 0.75
#         ('212', 0.78)   # PVT组合 '212'，其违例值为 0.78
#     ],
#     "cluster_4": [
#         ('301', 0.90),  # PVT组合 '301'，其违例值为 0.90
#         ('313', 0.92)   # PVT组合 '313'，其违例值为 0.92
#     ]
# }

                    
#center_result = {
#     "cluster_0": 0.135,  # cluster_0 的聚类中心违例值为 0.135
#     "cluster_1": 0.375,  # cluster_1 的聚类中心违例值为 0.375
#     "cluster_2": 0.575,  # cluster_2 的聚类中心违例值为 0.575
#     "cluster_3": 0.765,  # cluster_3 的聚类中心违例值为 0.765
#     "cluster_4": 0.905   # cluster_4 的聚类中心违例值为 0.905
# }




        



