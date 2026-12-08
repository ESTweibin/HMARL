import csv
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from generate_gainboosting import generate_initial_bounds_gainboosting
from pvtf_gainboosting_opamp import pvtf_gainboosting_circuit
from rasnil_config import RASNILConfig
from rasnil_surrogate import HybridSurrogate
from rasnil_utils import (
    clip_to_bounds,
    denormalize,
    latin_hypercube,
    local_outlier_factor,
    many_objective_rank,
    normalize_minmax,
    round_discrete_dims,
)


@dataclass
class EvalRecord:
    x: np.ndarray
    objectives: np.ndarray  # [-gain, -ugbw, power, area]  (all minimize, worst-case)
    n_corners: int
    n_feasible_corners: int
    worst_violation: float
    pvt_y_pairs: List[Tuple[str, List[float]]]


def _simulate_one(x: np.ndarray, xyz: str):
    y = pvtf_gainboosting_circuit(xyz, x.tolist())
    return [float(y[0]), float(y[1]), float(y[2]), float(y[3])]


def _area_proxy(x: np.ndarray, transistor_start_idx: int = 7) -> float:
    # Area proxy over transistor params only: x[t0:] = 27 groups of [W, L, NF]
    tr = x[transistor_start_idx:]
    vals = np.maximum(tr.astype(float), 1e-18)
    return float(np.prod(vals) ** (1.0 / len(vals)))


def _worst_case_metrics(ys: np.ndarray) -> Tuple[float, float, float, float]:
    """Robust aggregation: worst Gain/UGBW/PM (min) and worst Power (max)."""
    gain = float(np.min(ys[:, 0]))
    ugbw = float(np.min(ys[:, 1]))
    pm = float(np.min(ys[:, 2]))
    power = float(np.max(ys[:, 3]))
    return gain, ugbw, pm, power


def _spec_tuple(cfg: RASNILConfig, gate: Optional[Tuple[float, float, float, float]] = None):
    if gate is None:
        return (
            cfg.gate_gain_min_db,
            cfg.gate_ugbw_min_mhz,
            cfg.gate_pm_min_deg,
            cfg.gate_pm_max_deg,
            cfg.gate_power_max_uw,
        )
    g_gain, g_ugbw, g_pm_min, g_power = gate
    return g_gain, g_ugbw, g_pm_min, cfg.gate_pm_max_deg, g_power


def _meets_spec_y(y, cfg: RASNILConfig, gate=None) -> bool:
    gain, ugbw, pm, power = [float(v) for v in y]
    if not all(np.isfinite(v) for v in (gain, ugbw, pm, power)):
        return False
    g_gain, g_ugbw, g_pm_min, g_pm_max, g_power = _spec_tuple(cfg, gate)
    return (
        gain >= g_gain
        and ugbw >= g_ugbw
        and g_pm_min <= pm <= g_pm_max
        and power <= g_power
    )


def _meets_gate(pvt_y_pairs, cfg: RASNILConfig, gate=None) -> bool:
    ys = [y for _, y in pvt_y_pairs]
    return len(ys) > 0 and all(_meets_spec_y(y, cfg, gate=gate) for y in ys)


def _corner_violation(y, cfg: RASNILConfig, gate=None) -> float:
    """Non-negative total violation vs unified specs (0 => feasible on this corner)."""
    gain, ugbw, pm, power = [float(v) for v in y]
    g_gain, g_ugbw, g_pm_min, g_pm_max, g_power = _spec_tuple(cfg, gate)
    if not all(np.isfinite(v) for v in (gain, ugbw, pm, power)):
        return 1e6
    v = 0.0
    v += max(0.0, g_gain - gain) / max(g_gain, 1e-12)
    v += max(0.0, g_ugbw - ugbw) / max(g_ugbw, 1e-12)
    v += max(0.0, g_pm_min - pm) / max(g_pm_min, 1e-12)
    v += max(0.0, pm - g_pm_max) / max(g_pm_max, 1e-12)
    v += max(0.0, power - g_power) / max(g_power, 1e-12)
    return float(v)


def _spec_score_single(y, cfg: RASNILConfig) -> float:
    """Progress score aligned to final gate 80/5/60~120/3000. 1.0 iff feasible."""
    if _meets_spec_y(y, cfg):
        return 1.0
    gain, ugbw, pm, power = [float(v) for v in y]
    if not all(np.isfinite(v) for v in (gain, ugbw, pm, power)) or ugbw <= 0.0 or power <= 0.0:
        return 0.0

    gain_term = np.clip(gain / cfg.gate_gain_min_db, 0.0, 1.0)
    ugbw_term = np.clip(ugbw / cfg.gate_ugbw_min_mhz, 0.0, 1.0)
    if pm < cfg.gate_pm_min_deg:
        pm_term = np.clip(pm / cfg.gate_pm_min_deg, 0.0, 1.0)
    elif pm > cfg.gate_pm_max_deg:
        pm_term = 0.0
    else:
        pm_term = 1.0
    power_term = np.clip(1.0 - max(0.0, power - cfg.gate_power_max_uw) / cfg.gate_power_max_uw, 0.0, 1.0)
    score = 0.35 * gain_term + 0.30 * ugbw_term + 0.20 * pm_term + 0.15 * power_term
    return float(np.clip(score, 0.0, 0.999999))


class RASNILRunner:
    def __init__(self, cfg: RASNILConfig, result_dir: str, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.bounds = generate_initial_bounds_gainboosting()
        self.n_dim = len(self.bounds)
        # gainboosting param layout (88-D):
        # x[0]=VDD, x[1:7]=3 capacitor pairs (W,L), x[7:88]=27 groups of [W,L,NF]
        # only NF dimensions are discrete
        if self.n_dim != cfg.n_design_dim:
            raise ValueError(
                f"Expected {cfg.n_design_dim}-D gainboosting bounds, got n_dim={self.n_dim}. "
                "Check generate_gainboosting.generate_initial_bounds_gainboosting()."
            )
        t0 = cfg.transistor_start_idx
        self.discrete_idx = [i for i in range(t0, self.n_dim) if (i - t0) % 3 == 2]

        self.D_lf: List[EvalRecord] = []
        self.D_hf: List[EvalRecord] = []

        self.surr_objs = [HybridSurrogate(seed + i) for i in range(4)]

        self.lof_weight = cfg.lof_weight_init
        self.H = cfg.h_min
        self.iters_since_full_retrain = 0

        self.spice_call_count = 0
        self.eval10_equiv_count = 0.0

        # Only set True after full-PVT (all process×V×T) meets final specs
        self.true_feasible_found = False

        self.overall_start_time = None
        self.best_spec_score = -np.inf
        self.best_median_power = float("inf")
        self.candidate_counter = -1

        os.makedirs(result_dir, exist_ok=True)
        self.result_dir = result_dir
        self.csv_path = os.path.join(result_dir, f"GAINBOOSTING_mymodel_seed_{seed}.csv")
        self.progress_csv_path = os.path.join(result_dir, f"GAINBOOSTING_progress_seed_{seed}.csv")
        self._init_progress_csv()

    def _init_progress_csv(self):
        with open(self.progress_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "Seed", "Simulation_Count", "Elapsed_seconds", "Stage", "Event", "Tag",
                "FeasibleCorners", "NCorners", "WorstViolation", "SpecScore", "BestSpecScore",
            ])

    def _append_progress_row(
        self, stage, event, tag="", feas_corners=None, n_corners=None, worst_viol=None, spec_score=None
    ):
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)
        if spec_score is not None:
            self.best_spec_score = max(self.best_spec_score, float(spec_score))
        with open(self.progress_csv_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                self.seed,
                int(self.spice_call_count),
                f"{elapsed:.2f}",
                stage,
                event,
                tag,
                "" if feas_corners is None else int(feas_corners),
                "" if n_corners is None else int(n_corners),
                "" if worst_viol is None else float(worst_viol),
                "" if spec_score is None else float(spec_score),
                "" if not np.isfinite(self.best_spec_score) else float(self.best_spec_score),
            ])

    def _add_sim_count(self, calls):
        self.spice_call_count += int(calls)
        self.eval10_equiv_count += calls / 10.0

    def _build_eval_record(self, x: np.ndarray, pvt_y_pairs: List[Tuple[str, List[float]]]) -> EvalRecord:
        ys = np.array([yy for _, yy in pvt_y_pairs], dtype=float)
        gain, ugbw, pm, power = _worst_case_metrics(ys)
        area = _area_proxy(x, self.cfg.transistor_start_idx)
        objs = np.array([-gain, -ugbw, power, area], dtype=float)

        n_corners = len(pvt_y_pairs)
        n_feas = sum(1 for _, y in pvt_y_pairs if _meets_spec_y(y, self.cfg))
        worst_viol = max(_corner_violation(y, self.cfg) for _, y in pvt_y_pairs)

        return EvalRecord(
            x=x.copy(),
            objectives=objs,
            n_corners=n_corners,
            n_feasible_corners=n_feas,
            worst_violation=float(worst_viol),
            pvt_y_pairs=pvt_y_pairs,
        )

    def _evaluate_lf(self, x: np.ndarray) -> EvalRecord:
        lf_list = self.cfg.lf_xyz_list if self.cfg.lf_xyz_list else [self.cfg.lf_xyz]
        pvt_y_pairs = [(xyz, _simulate_one(x, xyz)) for xyz in lf_list]
        self._add_sim_count(len(lf_list))

        rec = self._build_eval_record(x, pvt_y_pairs)
        ys = np.array([yy for _, yy in pvt_y_pairs], dtype=float)
        gain, ugbw, pm, power = _worst_case_metrics(ys)
        print(
            f"[LF-EVAL] corners={len(lf_list)} (fixed) | "
            f"worst_gain={gain:.4f}, worst_ugbw={ugbw:.4f}, worst_pm={pm:.4f}, worst_power={power:.4f} | "
            f"feas={rec.n_feasible_corners}/{rec.n_corners}, viol={rec.worst_violation:.4f}"
        )
        return rec

    def _evaluate_hf(self, x: np.ndarray) -> EvalRecord:
        """Fixed HF corner set (no random subset)."""
        hf_list = list(self.cfg.hf_xyz_list)
        pvt_y_pairs = [(xyz, _simulate_one(x, xyz)) for xyz in hf_list]
        self._add_sim_count(len(hf_list))

        rec = self._build_eval_record(x, pvt_y_pairs)
        ys = np.array([yy for _, yy in pvt_y_pairs], dtype=float)
        gain, ugbw, pm, power = _worst_case_metrics(ys)
        print(
            f"[HF-EVAL] corners={len(hf_list)} (fixed) | "
            f"worst_gain={gain:.4f}, worst_ugbw={ugbw:.4f}, worst_pm={pm:.4f}, worst_power={power:.4f} | "
            f"feas={rec.n_feasible_corners}/{rec.n_corners}, viol={rec.worst_violation:.4f}"
        )
        return rec

    def _simulate_all_pvt(self, x: np.ndarray):
        full_list = list(self.cfg.full_xyz_list)
        print(f"[FULL-PVT] start full validation on {len(full_list)} corners")
        pvt_y_pairs = [(xyz, _simulate_one(x, xyz)) for xyz in full_list]
        self._add_sim_count(len(full_list))
        print(f"[FULL-PVT] done | spice_calls={self.spice_call_count}")
        return pvt_y_pairs

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        ys = [y for _, y in pvt_y_pairs]
        median_power = float(np.median([y[3] for y in ys]))
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)

        if median_power < self.best_median_power:
            self.candidate_counter += 1
            self.best_median_power = median_power
            mode = "w" if self.candidate_counter == 0 else "a"
            with open(self.csv_path, mode, newline="") as f:
                w = csv.writer(f)
                if mode == "w":
                    w.writerow([
                        "Candidate_Index", "PVT", "Gain", "UGBW", "PM", "Power",
                        "Simulation_Count", "Running_Time_seconds", "best_median_power",
                    ])
                for pvt, y in pvt_y_pairs:
                    w.writerow([
                        self.candidate_counter,
                        pvt,
                        y[0], y[1], y[2], y[3],
                        self.spice_call_count,
                        f"{elapsed:.2f}",
                        self.best_median_power,
                    ])

    def _current_stage_gate(self):
        c = self.spice_call_count
        if c <= 2000:
            return self.cfg.stage1_gate
        if c <= 3500:
            return self.cfg.stage2_gate
        return self.cfg.stage3_gate

    def _maybe_full_pvt_and_log(self, rec: EvalRecord, tag: str, stage: int):
        stage_gate = self._current_stage_gate()
        if not _meets_gate(rec.pvt_y_pairs, self.cfg, gate=stage_gate):
            print(f"[GATE] {tag} failed at fidelity gate(stage={stage_gate}), skip full-PVT")
            self._append_progress_row(
                stage, "stage_gate_failed", tag=tag,
                feas_corners=rec.n_feasible_corners, n_corners=rec.n_corners,
                worst_viol=rec.worst_violation,
            )
            return False

        print(f"[GATE] {tag} passed fidelity gate(stage={stage_gate}), trigger full-PVT")
        full_pairs = self._simulate_all_pvt(rec.x)
        worst_score = min(_spec_score_single(y, self.cfg) for _, y in full_pairs)
        n_feas = sum(1 for _, y in full_pairs if _meets_spec_y(y, self.cfg))
        worst_viol = max(_corner_violation(y, self.cfg) for _, y in full_pairs)

        if _meets_gate(full_pairs, self.cfg, gate=None):
            print(
                f"[FULL-PVT] {tag} feasible on all corners | "
                f"feas={n_feas}/{len(full_pairs)}, worst_spec_score={worst_score:.4f}"
            )
            self.true_feasible_found = True
            self._append_progress_row(
                stage, "full_pvt_feasible", tag=tag,
                feas_corners=n_feas, n_corners=len(full_pairs),
                worst_viol=worst_viol, spec_score=worst_score,
            )
            self._save_good_candidate_to_csv(full_pairs, tag=tag)
            return True

        print(
            f"[FULL-PVT] {tag} failed on all corners | "
            f"feas={n_feas}/{len(full_pairs)}, worst_spec_score={worst_score:.4f}"
        )
        self._append_progress_row(
            stage, "full_pvt_failed", tag=tag,
            feas_corners=n_feas, n_corners=len(full_pairs),
            worst_viol=worst_viol, spec_score=worst_score,
        )
        return False

    def _fit_models_full(self):
        Xl = np.vstack([r.x for r in self.D_lf])
        Xh = np.vstack([r.x for r in self.D_hf])
        Yl = np.vstack([r.objectives for r in self.D_lf])
        Yh = np.vstack([r.objectives for r in self.D_hf])
        for i in range(4):
            self.surr_objs[i].fit_full(Xl, Yl[:, i], Xh, Yh[:, i])

    def _fit_models_incremental(self, rec: EvalRecord, fidelity: str):
        if fidelity == "lf":
            for i in range(4):
                self.surr_objs[i].update_lf_incremental(rec.x, rec.objectives[i])
        else:
            for i in range(4):
                self.surr_objs[i].update_hf_incremental(rec.x, rec.objectives[i])

    def _predict_objs(self, X):
        return np.column_stack([m.predict(X) for m in self.surr_objs])

    def _sample_initial(self):
        # Inject one known-good anchor (from pvtf_gainboosting_opamp wlf_raw, 88-D) to avoid cold-start drift.
        # Layout: [0] VDD, [1-6] caps, [7-87] 27×(W,L,NF) for w1..w27
        seed_anchor = np.array([
            3.3,
            # [1-2] C_load, [3-4] C_comp_OP2, [5-6] C_comp_OP1
            40e-6, 100e-6,
            40e-6, 45e-6,
            40e-6, 45e-6,
            # [7-9]   w1  (M13,M14,M17,M18)
            8.095e-6, 2.2e-6, 10,
            # [10-12] w2  (M12,M16)
            6.6e-6, 2.2e-6, 8,
            # [13-15] w3  (M27,M28)
            26.4e-6, 2.2e-6, 4,
            # [16-18] w4  (M5,M6)
            6.6e-6, 2.2e-6, 4,
            # [19-21] w5  (M41-M44)
            5e-6, 2.2e-6, 10,
            # [22-24] w6  (M57,M60)
            12.5e-6, 2.2e-6, 4,
            # [25-27] w7  (M58,M59)
            7.5e-6, 2.2e-6, 4,
            # [28-30] w8  (M61-M64)
            10.15e-6, 2.2e-6, 2,
            # [31-33] w9  (M1,M2,M9)
            10.15e-6, 2.2e-6, 1,
            # [34-36] w10 (M19,M20)
            5.1e-6, 2.2e-6, 4,
            # [37-39] w11 (M45,M46)
            10.15e-6, 2.2e-6, 4,
            # [40-42] w12 (M25,M26)
            10.15e-6, 2.2e-6, 3,
            # [43-45] w13 (M55,M56)
            30.4e-6, 2.2e-6, 1,
            # [46-48] w14 (M37,M38)
            10.92e-6, 2.2e-6, 1,
            # [49-51] w15 (M11,M15)
            6.6e-6, 2.2e-6, 8,
            # [52-54] w16 (M21,M22)
            5.1e-6, 2.2e-6, 4,
            # [55-57] w17 (M3,M4,M10)
            10.15e-6, 2.2e-6, 1,
            # [58-60] w18 (M7,M8)
            6.6e-6, 2.2e-6, 4,
            # [61-63] w19 (M35,M36)
            6.6e-6, 2.2e-6, 4,
            # [64-66] w20 (M49,M50)
            6.6e-6, 2.2e-6, 4,
            # [67-69] w21 (M53,M54)
            10.15e-6, 2.2e-6, 1,
            # [70-72] w22 (M23,M24)
            10.15e-6, 2.2e-6, 1,
            # [73-75] w23 (M29-M32)
            8.095e-6, 2.2e-6, 10,
            # [76-78] w24 (M47,M48)
            6.6e-6, 2.2e-6, 8,
            # [79-81] w25 (M33,M34)
            6.6e-6, 2.2e-6, 4,
            # [82-84] w26 (M39,M40)
            10.15e-6, 2.2e-6, 2,
            # [85-87] w27 (M51,M52)
            10.15e-6, 2.2e-6, 1,
        ], dtype=float)
        if seed_anchor.size != self.n_dim:
            raise ValueError(
                f"seed_anchor length {seed_anchor.size} != n_dim {self.n_dim}"
            )
        seed_anchor = clip_to_bounds(seed_anchor, self.bounds)
        seed_anchor = round_discrete_dims(seed_anchor, self.discrete_idx)
        self.D_hf.append(self._evaluate_hf(seed_anchor))
        self.D_lf.append(self._evaluate_lf(seed_anchor))

        # Local perturbation cluster around the anchor to form a high-quality seed neighborhood.
        perturb_count = min(12, max(8, self.cfg.n_init_lf // 10))
        n_cap_end = self.cfg.transistor_start_idx
        for _ in range(perturb_count):
            x = seed_anchor.copy()
            for i in range(self.n_dim):
                if i in self.discrete_idx:
                    continue
                lb, ub = self.bounds[i]
                span = ub - lb
                if i == 0:
                    continue
                rel = 0.08 if i < n_cap_end else 0.10
                delta = self.rng.normal(0.0, rel) * span * 0.5
                x[i] = np.clip(x[i] + delta, lb, ub)
            for i in self.discrete_idx:
                lb, ub = self.bounds[i]
                x[i] = int(np.clip(x[i] + self.rng.integers(-2, 3), lb, ub))
            x = round_discrete_dims(x, self.discrete_idx)
            self.D_hf.append(self._evaluate_hf(x))
            self.D_lf.append(self._evaluate_lf(x))

        U_h = latin_hypercube(self.cfg.n_init_hf, self.n_dim, self.rng)
        U_l = latin_hypercube(self.cfg.n_init_lf, self.n_dim, self.rng)

        for x in denormalize(U_h, self.bounds):
            x = round_discrete_dims(x, self.discrete_idx)
            self.D_hf.append(self._evaluate_hf(x))

        for x in denormalize(U_l, self.bounds):
            x = round_discrete_dims(x, self.discrete_idx)
            self.D_lf.append(self._evaluate_lf(x))

    def _de_mutation(self, X_parents):
        lam = len(X_parents)
        X_off = np.zeros_like(X_parents)
        span = np.asarray(self.bounds)[:, 1] - np.asarray(self.bounds)[:, 0]
        for i in range(lam):
            ids = self.rng.choice(lam, 3, replace=False)
            a, b1, c = X_parents[ids]
            mutant = a + 0.5 * (b1 - c)
            trial = np.where(self.rng.random(self.n_dim) < 0.9, mutant, X_parents[i])
            trial += self.rng.normal(0, 0.02, size=self.n_dim) * span
            trial = clip_to_bounds(trial, self.bounds)
            trial = round_discrete_dims(trial, self.discrete_idx)
            X_off[i] = trial
        return X_off

    def _select_lf_candidate(self):
        F = np.vstack([r.objectives for r in self.D_lf])
        rank, _, _, _ = many_objective_rank(F)
        idx = np.argsort(rank)[: self.cfg.population_size]
        parents = np.vstack([self.D_lf[i].x for i in idx])

        off = self._de_mutation(parents)

        if len(self.D_hf) > 0:
            F_ref = np.vstack([r.objectives for r in self.D_hf])
        else:
            F_ref = F
        _, ref_fronts, _, _ = many_objective_rank(F_ref)
        pf = F_ref[ref_fronts[0]] if len(ref_fronts) > 0 else F_ref

        mu_list = []
        sd_list = []
        for m in self.surr_objs:
            mu, sd = m.predict_with_std(off)
            mu_list.append(mu)
            sd_list.append(sd)
        MU = np.column_stack(mu_list)
        SD = np.column_stack(sd_list)

        from math import erf, sqrt, pi

        def _phi(z):
            return np.exp(-0.5 * z * z) / sqrt(2.0 * pi)

        def _Phi(z):
            return 0.5 * (1.0 + erf(z / sqrt(2.0)))

        eps = 1e-12
        scores = np.zeros(len(off), dtype=float)
        for i in range(len(off)):
            vals = []
            for p in pf:
                I = np.maximum(0.0, p - MU[i])
                z = I / np.maximum(SD[i], eps)
                Phi = np.array([_Phi(v) for v in z], dtype=float)
                phi = _phi(z)
                EI = I * Phi + SD[i] * phi
                vals.append(np.prod(np.maximum(EI, eps)))
            scores[i] = float(np.mean(vals)) if len(vals) > 0 else 0.0

        return off[int(np.argmax(scores))]

    def _select_hf_candidate(self):
        Xh = np.vstack([r.x for r in self.D_hf]) if self.D_hf else np.empty((0, self.n_dim))
        cand = []
        for r in self.D_lf:
            if len(Xh) == 0:
                cand.append(r)
                continue
            exists = np.any(np.all(np.isclose(Xh, r.x[None, :], atol=1e-18, rtol=0.0), axis=1))
            if not exists:
                cand.append(r)

        if not cand:
            u = self.rng.random(self.n_dim)
            x = denormalize(u[None, :], self.bounds)[0]
            return round_discrete_dims(x, self.discrete_idx)

        F = np.vstack([r.objectives for r in cand])
        nr, _, _, _ = many_objective_rank(F)
        inv_nr = 1.0 / np.maximum(nr.astype(float), 1.0)

        Xcand = np.vstack([r.x for r in cand])
        lof = local_outlier_factor(Xcand, Xh if len(Xh) > 0 else Xcand, k=self.cfg.lof_k)

        cs = normalize_minmax(inv_nr) + self.lof_weight * normalize_minmax(lof)
        return Xcand[int(np.argmax(cs))]

    def _compute_score_from_pairs(self, pvt_y_pairs, mode="worst"):
        if not pvt_y_pairs:
            return None
        vals = [_spec_score_single(y, self.cfg) for _, y in pvt_y_pairs]
        if mode == "mean":
            return float(np.mean(vals))
        return float(np.min(vals))

    def run(self):
        self.overall_start_time = time.time()
        self._append_progress_row(0, "run_start", tag="rasnil-pvt-aligned")
        print(
            f"[CONFIG] LF={self.cfg.lf_xyz_list} ({len(self.cfg.lf_xyz_list)} corners) | "
            f"HF={self.cfg.hf_xyz_list} ({len(self.cfg.hf_xyz_list)} corners) | "
            f"FULL={len(self.cfg.full_xyz_list)} corners | "
            f"eta={self.cfg.eta_before_feasible}->{self.cfg.eta_after_feasible} | "
            f"gate=Gain>={self.cfg.gate_gain_min_db}, UGBW>={self.cfg.gate_ugbw_min_mhz}, "
            f"{self.cfg.gate_pm_min_deg}<=PM<={self.cfg.gate_pm_max_deg}, "
            f"Power<={self.cfg.gate_power_max_uw}"
        )

        self._sample_initial()
        self._fit_models_full()

        iter_idx = 0
        while self.spice_call_count < self.cfg.max_simulations:
            iter_idx += 1

            # η only rises after true full-PVT feasibility (not HF-subset / init luck)
            eta = self.cfg.eta_after_feasible if self.true_feasible_found else self.cfg.eta_before_feasible

            u = self.rng.random()
            do_hf = u <= eta
            print(
                f"\n[ITER {iter_idx}] spice_calls={self.spice_call_count}/{self.cfg.max_simulations} | "
                f"HF_size={len(self.D_hf)} LF_size={len(self.D_lf)} | "
                f"true_feasible_found={self.true_feasible_found} | eta={eta:.4f} | u={u:.4f}"
            )

            if do_hf:
                print(f"[ITER {iter_idx}] branch=HF")
                x_new = self._select_hf_candidate()
                rec = self._evaluate_hf(x_new)
                self.D_hf.append(rec)
                fidelity = "hf"
                stage = 2
            else:
                print(f"[ITER {iter_idx}] branch=LF")
                x_new = self._select_lf_candidate()
                rec = self._evaluate_lf(x_new)
                self.D_lf.append(rec)
                fidelity = "lf"
                stage = 1

            print(
                f"[ITER {iter_idx}] rec summary | feas={rec.n_feasible_corners}/{rec.n_corners}, "
                f"viol={rec.worst_violation:.4f}, "
                f"obj=[{rec.objectives[0]:.4f}, {rec.objectives[1]:.4f}, "
                f"{rec.objectives[2]:.4f}, {rec.objectives[3]:.6f}]"
            )

            spec_score = self._compute_score_from_pairs(rec.pvt_y_pairs, mode="worst")
            print(f"[ITER {iter_idx}] spec_score(worst)={spec_score:.4f} | spice_calls={self.spice_call_count}")

            self._append_progress_row(
                stage, "candidate_evaluated", tag=f"iter_{iter_idx}",
                feas_corners=rec.n_feasible_corners, n_corners=rec.n_corners,
                worst_viol=rec.worst_violation, spec_score=spec_score,
            )
            found_feasible = self._maybe_full_pvt_and_log(rec, tag=f"[RASNIL|iter={iter_idx}]", stage=stage)
            if found_feasible:
                print(
                    f"[EARLY-STOP] seed={self.seed} found feasible full-PVT candidate "
                    f"at spice_calls={self.spice_call_count}"
                )
                break

            self.iters_since_full_retrain += 1
            if self.iters_since_full_retrain >= self.H:
                print(f"[ITER {iter_idx}] retrain=FULL | H={self.H} -> update")
                self._fit_models_full()
                self.iters_since_full_retrain = 0
                self.H = min(self.cfg.h_max, max(self.cfg.h_min, int(self.H * 1.2)))
                self.lof_weight *= self.cfg.lof_decay
                print(f"[ITER {iter_idx}] post-full | next_H={self.H}, lof_weight={self.lof_weight:.4f}")
            else:
                print(
                    f"[ITER {iter_idx}] retrain=INCREMENTAL | fidelity={fidelity} | "
                    f"since_full={self.iters_since_full_retrain}/{self.H}"
                )
                self._fit_models_incremental(rec, fidelity)

        self._append_progress_row(3, "run_done", tag="rasnil-pvt-aligned")
        self._dump_datasets()

    def _dump_datasets(self):
        def recs_to_df(recs):
            rows = []
            for r in recs:
                rows.append({
                    **{f"x_{i}": float(v) for i, v in enumerate(r.x)},
                    "obj_neg_gain": r.objectives[0],
                    "obj_neg_ugbw": r.objectives[1],
                    "obj_power": r.objectives[2],
                    "obj_area": r.objectives[3],
                    "n_corners": r.n_corners,
                    "n_feasible_corners": r.n_feasible_corners,
                    "worst_violation": r.worst_violation,
                })
            return pd.DataFrame(rows)

        recs_to_df(self.D_lf).to_csv(os.path.join(self.result_dir, "lf_dataset.csv"), index=False)
        recs_to_df(self.D_hf).to_csv(os.path.join(self.result_dir, "hf_dataset.csv"), index=False)
