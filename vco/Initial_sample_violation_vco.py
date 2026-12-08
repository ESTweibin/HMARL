import numpy as np
import random
from sklearn.cluster import KMeans
from A2C_Network_vco import compute_fom_components
from progress_recorder import record_progress
from simulation_tracker import (
    is_failed_result,
    run_spectre_simulation,
)

# 正式约束唯一来源：A2C_Network_vco.SPECS
# 指标顺序: [PhaseNoise(dBc/Hz), OutputSwing(Vpp), Power(mW)]
# 违例分量一律来自公共 compute_fom_components()（各 v_i clip 到 [0,1]）


class Initial_Sampling_With_Constraint_Violation:
    def __init__(self, dbx, seed, sample_size):
        self.dbx = dbx
        self.violation = []
        self.PVT_Combination = []  # 5*3*2 的 PVT 组合
        self.grouped_samples = {}
        self.sample_size = sample_size  # 每组需要多少个样本
        self.random_gen = random.Random(seed)
        self.seed = seed

    def generate_PVT_conbination(self):
        self.PVT_Combination = []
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

        for pvt, samples in self.grouped_samples.items():
            average_violation = 0.0
            total_violation = 0.0
            for s in samples:
                results = run_spectre_simulation(pvt, s, phase="pvt_clustering")
                print(f"results:{results}")
                record_progress("pvt_clustering", [(pvt, results)])
                if is_failed_result(results):
                    # 失败样本按最大违例计入，避免污染聚类尺度（已计入 attempted）
                    total_violation += 3.0
                    print(f"PVT={pvt} 仿真失败，按最大违例计入")
                    continue

                # 正式约束违例一律来自公共 FoM 分量
                comps = compute_fom_components(results)
                sample_v = (
                    float(comps["v_phase_noise"])
                    + float(comps["v_output_swing"])
                    + float(comps["v_power"])
                )
                print(
                    f"违例分量 | PhaseNoise:{comps['v_phase_noise']:.4f} "
                    f"OutputSwing:{comps['v_output_swing']:.4f} "
                    f"Power:{comps['v_power']:.4f} | sum={sample_v:.4f}"
                )
                total_violation += sample_v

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
