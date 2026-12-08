from dataclasses import dataclass
from typing import List


@dataclass
class RASNILConfig:
    # Paper-style budget (single main loop, stop by total simulation calls)
    max_simulations: int = 5000

    # Initialization
    n_init_hf: int = 20
    n_init_lf: int = 80

    # LF/HF branch
    population_size: int = 20
    eta_before_feasible: float = 0.2
    eta_after_feasible: float = 1.0 / 3.0

    # Self-adaptive retraining interval
    h_min: int = 20
    h_max: int = 100

    # HF nested selection
    lof_k: int = 10
    lof_weight_init: float = 1.0
    lof_decay: float = 0.9

    # Comparison-aligned feasibility gate (keep for fair baseline logging)
    gate_gain_min_db: float = 40.0
    gate_gbw_min_mhz: float = 5.0
    gate_pm_min_deg: float = 55.0
    gate_pm_max_deg: float = 120.0
    gate_power_max_uw: float = 550.0

    # PVT list: 5 process * 3 VDD * 2 temp = 30
    hf_xyz_list: List[str] = None
    lf_xyz: str = "010"  # tt, 3.3V, 27C

    # Reproducibility
    random_seed: int = 0

    def __post_init__(self):
        if self.hf_xyz_list is None:
            self.hf_xyz_list = [f"{x}{y}{z}" for x in range(5) for y in range(3) for z in range(2)]
