from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class RASNILConfig:
    # Circuit design space (must match generate_gainboosting / pvtf_gainboosting_opamp)
    # Layout: [0] VDD + [1:7] 3 capacitor pairs (W,L) + [7:88] 27*(W,L,NF) = 88-D
    n_design_dim: int = 88
    transistor_start_idx: int = 7
    n_transistor_groups: int = 27
    n_cap_params: int = 6  # indices [1..6]

    # Paper-style budget (single main loop, stop by total simulation calls)
    max_simulations: int = 10000

    # Initialization
    n_init_hf: int = 30
    n_init_lf: int = 120

    # LF/HF branch
    population_size: int = 20
    eta_before_feasible: float = 0.2
    eta_after_feasible: float = 1.0 / 3.0  # paper: raise η to 1/3 after true feasibility

    # Self-adaptive retraining interval
    h_min: int = 20
    h_max: int = 100

    # HF nested selection
    lof_k: int = 10
    lof_weight_init: float = 1.0
    lof_decay: float = 0.9

    # Final target constraints (unified for optimization + acceptance)
    gate_gain_min_db: float = 80.0
    gate_ugbw_min_mhz: float = 4.0
    gate_pm_min_deg: float = 50.0
    gate_pm_max_deg: float = 120.0  # reject phase-wrap / over-compensated false PM
    gate_power_max_uw: float = 3000.0

    # Stage-wise relaxed gates (by spice_call_count) — (gain, ugbw, pm_min, power)
    # PM upper bound always uses gate_pm_max_deg
    # stage-1: <=2000 calls, stage-2: <=3500 calls, stage-3: >3500 calls
    stage1_gate: Tuple[float, float, float, float] = (30.0, 0.5, 40.0, 4500.0)
    stage2_gate: Tuple[float, float, float, float] = (60.0, 2.0, 45.0, 3800.0)
    stage3_gate: Tuple[float, float, float, float] = (80.0, 4.0, 50.0, 3000.0)

    # Fidelity corner sets (fixed, reproducible — no random sampling)
    # LF: nominal TT / 3.3V / 27C
    # HF: paper-style 9 corners = TT × {VDD} × {Temp}
    # Full validation: all 5 process × 3 VDD × 3 Temp = 45
    lf_xyz: str = "111"
    lf_xyz_list: List[str] = None
    hf_xyz_list: List[str] = None
    full_xyz_list: List[str] = None

    # Reproducibility
    random_seed: int = 0

    def __post_init__(self):
        if self.lf_xyz_list is None:
            self.lf_xyz_list = [self.lf_xyz]
        if self.hf_xyz_list is None:
            # TT (process=1) × 3 VDD × 3 Temp
            self.hf_xyz_list = [f"1{y}{z}" for y in range(3) for z in range(3)]
        if self.full_xyz_list is None:
            self.full_xyz_list = [f"{x}{y}{z}" for x in range(5) for y in range(3) for z in range(3)]
