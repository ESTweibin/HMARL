import numpy as np
import random
import math
import sys
import time
from sklearn.cluster import KMeans
from pvtf_vco import pvtf_vco_circuit

simulate_function = pvtf_vco_circuit


# 针对 pvtf_vco_circuit()
# 指标顺序与 pvtf_vco.py 返回一致: [PhaseNoise(dBc/Hz), OutputSwing(Vpp), Power(mW)]
specs = {
    "PhaseNoise": {"bound": -90.0, "weight": -1},      # 目标: <= -90 dBc/Hz
    "OutputSwing": {"bound": 2.5, "weight": 1},        # 目标: >= 2.5 V
    "Power": {"bound": 3.0, "weight": -1},             # 目标: <= 3.0 mW
}


class Initial_Sampling_With_Constraint_Violation:
    def __init__(self, dbx, seed, sample_size):
        self.dbx = dbx
        self.violation = []
        self.PVT_Combination = []  # 5*3*2 的 PVT 组合
        self.grouped_samples = {}
        self.sample_size = sample_size  # 每组需要多少个样本
        self.PVT_Combination = []
        self.random_gen = random.Random(seed)
        self.seed = seed

    def generate_PVT_conbination(self):
        for i in range(5):
            for j in range(3):
                for k in range(2):
                    xyz = f"{i}{j}{k}"
                    self.PVT_Combination.append(xyz)

    def split_into_groups(self):
        if not self.PVT_Combination:
            raise ValueError("请先调用generate_PVT_conbination生成PVT组合")

        for pvt in self.PVT_Combination:
            samples = self.random_gen.sample(self.dbx, self.sample_size)
            self.grouped_samples[pvt] = samples

    def calculate_violation(self):
        if not self.grouped_samples:
            raise ValueError("先调用spilt_into_groups完成样本分组")

        spec_order = list(specs.keys())  # ['PhaseNoise', 'OutputSwing', 'Power']

        for pvt, samples in self.grouped_samples.items():
            average_violation = 0.0
            total_violation = 0.0
            for s in samples:
                results = simulate_function(pvt, s)
                print(f"results:{results}")

                for idx, spec_name in enumerate(spec_order):
                    actual = results[idx]

                    if spec_name in ["PhaseNoise", "Power"]:
                        # 越小越好：若 actual <= bound，则违例为0；否则按超标比例计
                        bound = specs[spec_name]["bound"]
                        denom = abs(bound) if abs(bound) > 1e-12 else 1.0
                        indicator_violation = max(actual - bound, 0.0) / denom
                    elif spec_name == "OutputSwing":
                        # 越大越好：若 actual >= bound，则违例为0；否则按不足比例计
                        bound = specs[spec_name]["bound"]
                        denom = abs(bound) if abs(bound) > 1e-12 else 1.0
                        indicator_violation = max(bound - actual, 0.0) / denom
                    else:
                        indicator_violation = 0.0

                    print(f"{spec_name}的违例值：{indicator_violation}")
                    total_violation += indicator_violation

            average_violation = total_violation / self.sample_size
            print(f"当前PVT:{pvt} | 平均约束违反为：{average_violation}")
            self.violation.append(average_violation)

    # 使用 k_means-cluster 按照约束的违反程度进行分组
    def Grouped_by_KMeans_Based_On_Violations(self):
        if not self.violation:
            raise ValueError("请先调用calculate_violation计算违例值")

        violation_with_info = [
            {
                "pvt": pvt,
                "violation": self.violation[i],
                "original_index": i,
            }
            for i, pvt in enumerate(self.PVT_Combination)
        ]

        sorted_violations = sorted(violation_with_info, key=lambda x: x["violation"])
        violation_values = np.array([v["violation"] for v in sorted_violations]).reshape(-1, 1)

        kmeans = KMeans(n_clusters=5, random_state=self.seed)
        cluster = kmeans.fit_predict(violation_values)
        cluster_centers = kmeans.cluster_centers_.flatten()

        grouped_result = {}
        for cluster_id in range(5):
            cluster_members = [
                (sorted_violations[i]["pvt"], sorted_violations[i]["violation"])
                for i in range(len(sorted_violations))
                if cluster[i] == cluster_id
            ]
            grouped_result[f"cluster_{cluster_id}"] = cluster_members

        center_result = {f"cluster_{i}": cluster_centers[i] for i in range(5)}

        return grouped_result, center_result

    def violation_optimizer(self):
        self.generate_PVT_conbination()
        self.split_into_groups()
        self.calculate_violation()
        grouped_result, center_result = self.Grouped_by_KMeans_Based_On_Violations()

        return grouped_result, center_result
