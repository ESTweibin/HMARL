from dataclasses import dataclass
from typing import List


@dataclass
class RASNILConfig:
    # Paper-style budget (single main loop, stop by total simulation calls)
    max_simulations: int = 3500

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

    # Bandgap feasibility gate (align with OUR/bandgap final CSV criteria)
    gate_tc_max: float = 30.0
    gate_pm_min_deg: float = 55.0
    gate_psrr_min_db: float = 60.0
    gate_power_max_uw: float = 1000.0

    # PVT list: 5 process * 3 VDD * 1 temp = 15
    hf_xyz_list: List[str] = None
    lf_xyz: str = "011"  # tt, 3.3V, 27C

    # Reproducibility
    random_seed: int = 0

    def __post_init__(self):
        if self.hf_xyz_list is None:
            self.hf_xyz_list = [f"{x}{y}1" for x in range(5) for y in range(3)]
