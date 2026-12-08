import numpy as np
import random
import math
import sys
import time
from sklearn.cluster import KMeans
from A2C_Network_gainboosting import (
    SPECS,
    compute_fom_components,
    is_failed_result,
)
from simulation_tracker import run_spectre_simulation
from progress_recorder import record_progress

# 本模块 calculate_violation() 中的仿真计入 SimulationTracker（phase=pvt_clustering）。
# 正式约束唯一来源：A2C_Network_gainboosting.SPECS（含 PM 区间 [min, max]）
# 违例分量一律来自公共 compute_fom_components()（各 v_i clip 到 [0,1]，v_pm 同时处理上下限）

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

        for pvt,samples in self.grouped_samples.items():
            average_violation=0.0   #每个PVT组合的平均违反
            total_violation=0.0     #每个PVT组合对应的10个样本的总违反
            for s in samples:
                # 主流程返回普通设计向量；兼容旧缓存 dict({"x": ...})
                if isinstance(s, dict):
                    sample_x = s.get("x", None)
                else:
                    sample_x = s

                if sample_x is None:
                    print(f"跳过无效样本: {s}")
                    continue

                results = run_spectre_simulation(pvt, sample_x, phase="pvt_clustering")
                print(f"results:{results}")
                # 每次真实仿真写一行进度（含失败）；不改变聚类违例口径
                record_progress("pvt_clustering", [(pvt, results)])
                if is_failed_result(results):
                    # 失败样本按最大违例计入，避免污染聚类尺度
                    total_violation += 4.0
                    print(f"PVT={pvt} 仿真失败，按最大违例计入")
                    continue

                # 正式约束违例一律来自公共 FoM 分量（含 PM 区间）
                comps = compute_fom_components(results)
                sample_v = (
                    float(comps["v_gain"])
                    + float(comps["v_gbw"])
                    + float(comps["v_pm"])
                    + float(comps["v_power"])
                )
                print(
                    f"违例分量 | Gain:{comps['v_gain']:.4f} GBW:{comps['v_gbw']:.4f} "
                    f"PM:{comps['v_pm']:.4f} Power:{comps['v_power']:.4f} | sum={sample_v:.4f}"
                )
                total_violation += sample_v
            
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
