import numpy as np
import random
import math
from sklearn.cluster import KMeans
from simulation_tracker import (
    POWER_TARGET_UW,
    is_failed_result,
    run_spectre_simulation,
)
from progress_recorder import record_progress


# Power bound 使用统一 POWER_TARGET_UW；TC bound=10 为违例归一化参考，非最终合格约束
specs = {
    "TC": {"max": 50, "bound": 10, "weight": -1},
    "PM": {"min": 10, "bound": 55, "weight": 1},
    "PSRR": {"min": 10, "bound": 60, "weight": 1},
    "Power": {"max": 2500, "bound": POWER_TARGET_UW, "weight": -1},
}

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 3.2, 1: 3.3, 2: 3.4}
TEMP_MAP = {1: 27}


class Initial_Sampling_With_Constraint_Violation:
    def __init__(
        self,
        dbx,
        seed,
        sample_size,
        n_clusters=5,
        n_init=10,
        random_state=None,
    ):
        self.dbx = dbx
        self.violation = []
        self.PVT_Combination = []
        self.grouped_samples = {}
        self.sample_size = int(sample_size)
        self.random_gen = random.Random(seed)
        self.seed = seed
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.random_state = int(seed if random_state is None else random_state)
        # 所有 PVT 共用的探针设计索引（一次抽取）
        self.probe_indices = []
        self.probe_samples = []

    def generate_PVT_conbination(self):
        """稳定顺序生成 5×3×1=15 个 PVT 角点。"""
        self.PVT_Combination = []
        for i in range(5):
            for j in range(3):
                for k in [1]:
                    self.PVT_Combination.append(f"{i}{j}{k}")

    def _extract_x(self, s):
        if isinstance(s, dict):
            return s.get("x", None)
        return s

    def _apply_pvt_vdd(self, sample_x, pvt):
        """按 PVT 中 VDD 角点覆盖样本第 0 维，避免保留初始采样固定 VDD 造成错位。"""
        x = list(sample_x)
        try:
            vdd_idx = int(str(pvt)[1])
            x[0] = float(VDD_MAP[vdd_idx])
        except Exception:
            pass
        return x

    def split_into_groups(self):
        """公平探针：一次选出公共设计集合，所有 PVT 评估同一批设计。"""
        if not self.PVT_Combination:
            raise ValueError("请先调用 generate_PVT_conbination 生成 PVT 组合")
        if not self.dbx:
            raise ValueError("dbx 为空，无法进行 PVT 聚类分组")

        n = len(self.dbx)
        if n >= self.sample_size:
            self.probe_indices = self.random_gen.sample(range(n), self.sample_size)
        else:
            # 样本不足：有放回抽样也只生成一次公共索引集合
            self.probe_indices = [
                self.random_gen.randrange(n) for _ in range(self.sample_size)
            ]

        self.probe_samples = [self.dbx[i] for i in self.probe_indices]
        print(
            f"[pvt_clustering] 公共探针数量={len(self.probe_indices)} | "
            f"索引={self.probe_indices}"
        )

        for pvt in self.PVT_Combination:
            self.grouped_samples[pvt] = list(self.probe_samples)

    def calculate_violation(self):
        if not self.grouped_samples:
            raise ValueError("先调用 split_into_groups 完成样本分组")

        spec_order = list(specs.keys())
        self.violation = []

        for pvt, samples in self.grouped_samples.items():
            total_violation = 0.0
            valid_count = 0
            for s in samples:
                sample_x = self._extract_x(s)
                if sample_x is None:
                    print(f"跳过无效样本: {s}")
                    continue

                x_for_sim = self._apply_pvt_vdd(sample_x, pvt)
                results = run_spectre_simulation(pvt, x_for_sim, phase="pvt_clustering")
                print(f"results:{results}")
                # 每次真实单角点仿真都记录（含失败），不得因丢弃探针抹去
                record_progress("pvt_clustering", [(pvt, results)])

                if is_failed_result(results):
                    print(f"PVT={pvt} 仿真失败，跳过该探针（已计入 attempted）")
                    continue

                valid_count += 1
                for idx, spec_name in enumerate(spec_order):
                    actual = float(results[idx])
                    bound = float(specs[spec_name]["bound"])
                    if spec_name in ("PM", "PSRR"):
                        indicator_violation = (bound - min(actual, bound)) / bound
                    else:
                        indicator_violation = (max(actual, bound) - bound) / bound
                    print(f"{spec_name}的违例值：{indicator_violation}")
                    total_violation += indicator_violation

            # 用有效探针数归一；若全失败则记为大违例
            denom = valid_count if valid_count > 0 else 1
            average_violation = total_violation / denom
            if valid_count == 0:
                average_violation = 1e6
            print(
                f"当前PVT:{pvt} | 平均约束违反={average_violation} | "
                f"有效探针={valid_count}/{len(samples)}"
            )
            self.violation.append(average_violation)

    def Grouped_by_KMeans_Based_On_Violations(self):
        if not self.violation:
            raise ValueError("请先调用 calculate_violation 计算违例值")

        n_pvt = len(self.PVT_Combination)
        n_clusters = self.n_clusters
        if n_clusters < 1:
            raise ValueError(f"n_clusters 必须 >= 1，收到 {n_clusters}")
        if n_clusters > n_pvt:
            print(
                f"[pvt_clustering] n_clusters={n_clusters} > PVT数={n_pvt}，"
                f"自动调整为 {n_pvt}"
            )
            n_clusters = n_pvt
        self.n_clusters = n_clusters

        violation_with_info = [
            {
                "pvt": pvt,
                "violation": self.violation[i],
                "original_index": i,
            }
            for i, pvt in enumerate(self.PVT_Combination)
        ]
        sorted_violations = sorted(violation_with_info, key=lambda x: x["violation"])
        violation_values = np.array(
            [v["violation"] for v in sorted_violations]
        ).reshape(-1, 1)

        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
        )
        cluster = kmeans.fit_predict(violation_values)
        cluster_centers = kmeans.cluster_centers_.flatten()

        grouped_result = {}
        for cluster_id in range(n_clusters):
            cluster_members = [
                (sorted_violations[i]["pvt"], sorted_violations[i]["violation"])
                for i in range(len(sorted_violations))
                if cluster[i] == cluster_id
            ]
            grouped_result[f"cluster_{cluster_id}"] = cluster_members

        center_result = {
            f"cluster_{i}": float(cluster_centers[i]) for i in range(n_clusters)
        }
        print(
            f"[pvt_clustering] KMeans n_clusters={n_clusters} n_init={self.n_init} "
            f"random_state={self.random_state} | probe_indices={self.probe_indices}"
        )
        return grouped_result, center_result

    def violation_optimizer(self):
        self.generate_PVT_conbination()
        self.split_into_groups()
        self.calculate_violation()
        return self.Grouped_by_KMeans_Based_On_Violations()
