import numpy as np
import random
import math
import sys
import time
from sklearn.cluster import KMeans
from pvtf_comparator import pvtf_comparator_circuit_compat

simulate_function = pvtf_comparator_circuit_compat


# 针对 pvtf_comparator_circuit()
specs = {
    "Offset": {"max": 1500, "bound": 650, "weight": -1},
    "Power": {"max": 200, "bound": 50, "weight": -1},
    "InputNoise": {"max": 1000, "bound": 30, "weight": -1},
}


class Initial_Sampling_With_Constraint_Violation:
    def __init__(self, dbx, seed, sample_size):
        self.dbx = dbx
        self.violation = []
        self.PVT_Combination = []  # 5*3*3 的 PVT 组合
        self.grouped_samples = {}
        self.sample_size = sample_size  # 每组需要多少个样本
        self.PVT_Combination = []
        self.random_gen = random.Random(seed)
        self.seed = seed

    def generate_PVT_conbination(self):
        for i in range(5):
            for j in range(3):
                for k in range(3):
                    xyz = f"{i}{j}{k}"
                    self.PVT_Combination.append(xyz)

    def split_into_groups(self):
        if not self.PVT_Combination:
            raise ValueError("请先调用generate_PVT_conbination生成PVT组合")

        if not self.dbx:
            raise ValueError(
                "dbx 为空，无法进行 PVT 聚类。"
                "请检查初始采样是否失败（Spectre 环境、网表路径、仿真返回值等）。"
            )

        for pvt in self.PVT_Combination:
            if len(self.dbx) >= self.sample_size:
                samples = self.random_gen.sample(self.dbx, self.sample_size)
            else:
                samples = [self.random_gen.choice(self.dbx) for _ in range(self.sample_size)]
            self.grouped_samples[pvt] = samples

    def calculate_violation(self):
        if not self.grouped_samples:
            raise ValueError("先调用spilt_into_groups完成样本分组")

        spec_order = list(specs.keys())  # ['Offset', 'Power', 'InputNoise']

        for pvt, samples in self.grouped_samples.items():
            average_violation = 0.0
            total_violation = 0.0
            for s in samples:
                results = simulate_function(pvt, s)
                print(f"results:{results}")

                for idx, spec_name in enumerate(spec_order):
                    actual = results[idx]
                    bound = specs[spec_name]["bound"]

                    if spec_name in ["Offset", "Power", "InputNoise"]:
                        indicator_violation = (max(actual, bound) - bound) / bound
                    else:
                        indicator_violation = (min(actual, bound) - bound) / bound
                        indicator_violation = -indicator_violation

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
