import csv
import os
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from generate_foldedcascode import generate_initial_bounds_foldedcascode
from pvtf_foldedcascode_yueshu_2 import pvtf_foldedcascode_circuit_compat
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
    objectives: np.ndarray  # [-gain, -gbw, power, area]
    reward_mean: float
    reward_var: float
    robust: float
    pvt_y_pairs: List[Tuple[str, List[float]]]


def _simulate_one(x: np.ndarray, xyz: str):
    y = pvtf_foldedcascode_circuit_compat(xyz, x.tolist())
    return [float(y[0]), float(y[1]), float(y[2]), float(y[3])]


def _area_proxy(x: np.ndarray) -> float:
    tr = x[4:]
    vals = np.maximum(tr.astype(float), 1e-18)
    return float(np.prod(vals) ** (1.0 / len(vals)))


def _compute_paper_score_single(y):
    """
    User-aligned score rule:
    - If constraints are satisfied, return 1.0 directly.
    - Else, return weighted normalized score in [0,1).

    Constraints: Gain>=40, GBW>=5, 55<=PM<=120, Power<=550
    """
    gain, gbw, pm, power = [float(v) for v in y]

    if gain >= 40.0 and gbw >= 5.0 and pm >= 55.0 and pm <= 120.0 and power <= 550.0:
        return 1.0

    eps = 1e-12
    gain_term = np.clip(gain / max(40.0, eps), 0.0, 1.0)
    gbw_term = np.clip(gbw / max(5.0, eps), 0.0, 1.0)

    if pm < 55.0:
        pm_term = np.clip(pm / 55.0, 0.0, 1.0)
    elif pm > 120.0:
        pm_term = np.clip(120.0 / max(pm, eps), 0.0, 1.0)
    else:
        pm_term = 1.0

    power_term = np.clip(550.0 / max(power, eps), 0.0, 1.0)

    score = 0.30 * gain_term + 0.25 * gbw_term + 0.20 * pm_term + 0.25 * power_term
    return float(np.clip(score, 0.0, 0.999999))


def _reward_single(y):
    return _compute_paper_score_single(y)


def _meets_gate(pvt_y_pairs, cfg: RASNILConfig):
    ys = [y for _, y in pvt_y_pairs]
    return len(ys) > 0 and all(
        (y[0] >= cfg.gate_gain_min_db and y[1] >= cfg.gate_gbw_min_mhz and y[2] >= cfg.gate_pm_min_deg and y[2] <= cfg.gate_pm_max_deg and y[3] <= cfg.gate_power_max_uw)
        for y in ys
    )


class RASNILRunner:
    def __init__(self, cfg: RASNILConfig, result_dir: str, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.bounds = generate_initial_bounds_foldedcascode()
        self.n_dim = len(self.bounds)
        self.discrete_idx = [i for i in range(4, self.n_dim) if (i - 4) % 3 == 2]

        self.D_lf: List[EvalRecord] = []
        self.D_hf: List[EvalRecord] = []

        self.surr_objs = [HybridSurrogate(seed + i) for i in range(4)]

        self.lof_weight = cfg.lof_weight_init
        self.H = cfg.h_min
        self.iters_since_full_retrain = 0

        self.spice_call_count = 0
        self.eval10_equiv_count = 0.0

        self.overall_start_time = None
        self.best_paper_score = -np.inf
        self.best_median_power = float("inf")
        self.candidate_counter = -1

        os.makedirs(result_dir, exist_ok=True)
        self.result_dir = result_dir
        self.csv_path = os.path.join(result_dir, f"FOLDCASCODE_mymodel_seed_{seed}.csv")
        self.progress_csv_path = os.path.join(result_dir, f"FOLDCASCODE_progress_seed_{seed}.csv")
        self._init_progress_csv()

    def _init_progress_csv(self):
        with open(self.progress_csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Seed", "Simulation_Count", "Elapsed_seconds", "Stage", "Event", "Tag", "Avg_Reward", "Var_Reward", "Robust", "PaperScore", "BestPaperScore"])

    def _append_progress_row(self, stage, event, tag="", avg=None, var=None, robust=None, paper_score=None):
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)
        if paper_score is not None:
            self.best_paper_score = max(self.best_paper_score, float(paper_score))
        with open(self.progress_csv_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                self.seed,
                int(self.spice_call_count),
                f"{elapsed:.2f}",
                stage,
                event,
                tag,
                "" if avg is None else float(avg),
                "" if var is None else float(var),
                "" if robust is None else float(robust),
                "" if paper_score is None else float(paper_score),
                "" if not np.isfinite(self.best_paper_score) else float(self.best_paper_score),
            ])

    def _add_sim_count(self, calls):
        self.spice_call_count += int(calls)
        self.eval10_equiv_count += calls / 10.0

    def _evaluate_lf(self, x: np.ndarray) -> EvalRecord:
        y = _simulate_one(x, self.cfg.lf_xyz)
        self._add_sim_count(1)
        pvt_y_pairs = [(self.cfg.lf_xyz, y)]
        rewards = [_reward_single(y)]
        avg = float(np.mean(rewards))
        var = float(np.var(rewards))
        robust = avg - 0.2 * var
        area = _area_proxy(x)
        objs = np.array([-y[0], -y[1], y[3], area], dtype=float)

        print(
            f"[LF-EVAL] xyz={self.cfg.lf_xyz} | "
            f"Gain={y[0]:.4f}, GBW={y[1]:.4f}, PM={y[2]:.4f}, Power={y[3]:.4f} | "
            f"avg={avg:.4f}, var={var:.6f}, robust={robust:.4f}"
        )

        return EvalRecord(x=x.copy(), objectives=objs, reward_mean=avg, reward_var=var, robust=robust, pvt_y_pairs=pvt_y_pairs)

    def _evaluate_hf_subset(self, x: np.ndarray, n_subset=10) -> EvalRecord:
        subset = self.rng.choice(self.cfg.hf_xyz_list, size=min(n_subset, len(self.cfg.hf_xyz_list)), replace=False).tolist()
        pvt_y_pairs = []
        for xyz in subset:
            pvt_y_pairs.append((xyz, _simulate_one(x, xyz)))
        self._add_sim_count(len(subset))

        rewards = [_reward_single(y) for _, y in pvt_y_pairs]
        avg = float(np.mean(rewards))
        var = float(np.var(rewards))
        robust = avg - 0.3 * var

        gain = min(y[0] for _, y in pvt_y_pairs)
        gbw = min(y[1] for _, y in pvt_y_pairs)
        pm = min(y[2] for _, y in pvt_y_pairs)
        power = max(y[3] for _, y in pvt_y_pairs)
        area = _area_proxy(x)
        objs = np.array([-gain, -gbw, power, area], dtype=float)

        print(
            f"[HF-EVAL] subset={len(subset)} corners | "
            f"worst_gain={gain:.4f}, worst_gbw={gbw:.4f}, worst_pm={pm:.4f}, worst_power={power:.4f} | "
            f"avg={avg:.4f}, var={var:.6f}, robust={robust:.4f}"
        )

        return EvalRecord(x=x.copy(), objectives=objs, reward_mean=avg, reward_var=var, robust=robust, pvt_y_pairs=pvt_y_pairs)

    def _simulate_all_pvt(self, x: np.ndarray):
        print(f"[FULL-PVT] start full validation on {len(self.cfg.hf_xyz_list)} corners")
        pvt_y_pairs = []
        for xyz in self.cfg.hf_xyz_list:
            pvt_y_pairs.append((xyz, _simulate_one(x, xyz)))
        self._add_sim_count(len(self.cfg.hf_xyz_list))
        print(f"[FULL-PVT] done | spice_calls={self.spice_call_count}")
        return pvt_y_pairs

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        ys = [y for _, y in pvt_y_pairs]
        median_power = float(np.median([y[3] for y in ys]))
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)
        self.candidate_counter += 1

        if median_power < self.best_median_power:
            self.best_median_power = median_power
            mode = "w" if self.candidate_counter == 0 else "a"
            with open(self.csv_path, mode, newline="") as f:
                w = csv.writer(f)
                if mode == "w":
                    w.writerow(["Candidate_Index", "PVT", "Gain", "GBW", "PM", "Power", "Simulation_Count", "Eval10_Equiv_Count", "Running_Time_seconds", "best_median_power"])
                for pvt, y in pvt_y_pairs:
                    w.writerow([
                        self.candidate_counter,
                        pvt,
                        y[0], y[1], y[2], y[3],
                        self.spice_call_count,
                        f"{self.eval10_equiv_count:.2f}",
                        f"{elapsed:.2f}",
                        self.best_median_power,
                    ])

    def _maybe_full_pvt_and_log(self, rec: EvalRecord, tag: str, stage: int):
        if not _meets_gate(rec.pvt_y_pairs, self.cfg):
            print(f"[GATE] {tag} failed at subset gate, skip full-PVT")
            self._append_progress_row(stage, "stage_gate_failed", tag=tag)
            return False

        print(f"[GATE] {tag} passed subset gate, trigger full-PVT")
        full_pairs = self._simulate_all_pvt(rec.x)
        worst_score = min(_compute_paper_score_single(y) for _, y in full_pairs)

        if _meets_gate(full_pairs, self.cfg):
            print(f"[FULL-PVT] {tag} feasible on all corners | worst_paper_score={worst_score:.4f}")
            self._append_progress_row(stage, "full_pvt_feasible", tag=tag, paper_score=worst_score)
            self._save_good_candidate_to_csv(full_pairs, tag=tag)
            return True
        else:
            print(f"[FULL-PVT] {tag} failed on all corners | worst_paper_score={worst_score:.4f}")
            self._append_progress_row(stage, "full_pvt_failed", tag=tag, paper_score=worst_score)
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
        U_h = latin_hypercube(self.cfg.n_init_hf, self.n_dim, self.rng)
        U_l = latin_hypercube(self.cfg.n_init_lf, self.n_dim, self.rng)

        for x in denormalize(U_h, self.bounds):
            x = round_discrete_dims(x, self.discrete_idx)
            self.D_hf.append(self._evaluate_hf_subset(x, n_subset=10))

        for x in denormalize(U_l, self.bounds):
            x = round_discrete_dims(x, self.discrete_idx)
            self.D_lf.append(self._evaluate_lf(x))

    def _de_mutation(self, X_parents):
        lam = len(X_parents)
        X_off = np.zeros_like(X_parents)
        b = np.asarray(self.bounds)
        span = b[:, 1] - b[:, 0]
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
        # paper-style many-objective ranking + offspring prescreen
        F = np.vstack([r.objectives for r in self.D_lf])
        rank, _, _, _ = many_objective_rank(F)
        idx = np.argsort(rank)[: self.cfg.population_size]
        parents = np.vstack([self.D_lf[i].x for i in idx])

        off = self._de_mutation(parents)
        O_pred = self._predict_objs(off)

        # lightweight EIM-like prescreen surrogate score
        conv = -np.sum(O_pred, axis=1)
        score = normalize_minmax(conv)
        return off[int(np.argmax(score))]

    def _select_hf_candidate(self):
        # paper nested-selection from D_lf \ D_hf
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

    def _compute_score_from_pairs(self, pvt_y_pairs, mode="mean"):
        if not pvt_y_pairs:
            return None
        vals = [_compute_paper_score_single(y) for _, y in pvt_y_pairs]
        if mode == "worst":
            return float(np.min(vals))
        return float(np.mean(vals))

    def run(self):
        self.overall_start_time = time.time()
        self._append_progress_row(0, "run_start", tag="rasnil-original")

        self._sample_initial()
        self._fit_models_full()

        # Single main loop (paper style), stop by simulation budget
        iter_idx = 0
        while self.spice_call_count < self.cfg.max_simulations:
            iter_idx += 1

            feasible_found = any(_meets_gate(r.pvt_y_pairs, self.cfg) for r in self.D_hf)
            eta = self.cfg.eta_after_feasible if feasible_found else self.cfg.eta_before_feasible

            u = self.rng.random()
            do_hf = u <= eta
            print(
                f"\n[ITER {iter_idx}] spice_calls={self.spice_call_count}/{self.cfg.max_simulations} | "
                f"HF_size={len(self.D_hf)} LF_size={len(self.D_lf)} | feasible_found={feasible_found} | eta={eta:.4f} | u={u:.4f}"
            )

            if do_hf:
                print(f"[ITER {iter_idx}] branch=HF")
                x_new = self._select_hf_candidate()
                rec = self._evaluate_hf_subset(x_new, n_subset=10)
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
                f"[ITER {iter_idx}] rec summary | avg={rec.reward_mean:.4f}, var={rec.reward_var:.6f}, "
                f"robust={rec.robust:.4f}, obj=[{rec.objectives[0]:.4f}, {rec.objectives[1]:.4f}, {rec.objectives[2]:.4f}, {rec.objectives[3]:.6f}]"
            )

            paper_score = self._compute_score_from_pairs(rec.pvt_y_pairs, mode="mean")
            print(f"[ITER {iter_idx}] paper_score(mean_subset)={paper_score:.4f} | spice_calls={self.spice_call_count}")

            self._append_progress_row(stage, "candidate_evaluated", tag=f"iter_{iter_idx}", avg=rec.reward_mean, var=rec.reward_var, robust=rec.robust, paper_score=paper_score)
            found_feasible = self._maybe_full_pvt_and_log(rec, tag=f"[RASNIL|iter={iter_idx}]", stage=stage)
            if found_feasible:
                print(f"[EARLY-STOP] seed={self.seed} found feasible full-PVT candidate at spice_calls={self.spice_call_count}")
                break

            # Self-adaptive retraining schedule: full every H, incremental otherwise
            self.iters_since_full_retrain += 1
            if self.iters_since_full_retrain >= self.H:
                print(f"[ITER {iter_idx}] retrain=FULL | H={self.H} -> update")
                self._fit_models_full()
                self.iters_since_full_retrain = 0
                self.H = min(self.cfg.h_max, max(self.cfg.h_min, int(self.H * 1.2)))
                self.lof_weight *= self.cfg.lof_decay
                print(f"[ITER {iter_idx}] post-full | next_H={self.H}, lof_weight={self.lof_weight:.4f}")
            else:
                print(f"[ITER {iter_idx}] retrain=INCREMENTAL | fidelity={fidelity} | since_full={self.iters_since_full_retrain}/{self.H}")
                self._fit_models_incremental(rec, fidelity)

        self._append_progress_row(3, "run_done", tag="rasnil-original")
        self._dump_datasets()

    def _dump_datasets(self):
        def recs_to_df(recs):
            rows = []
            for r in recs:
                rows.append({
                    **{f"x_{i}": float(v) for i, v in enumerate(r.x)},
                    "obj_neg_gain": r.objectives[0],
                    "obj_neg_gbw": r.objectives[1],
                    "obj_power": r.objectives[2],
                    "obj_area": r.objectives[3],
                    "avg_reward": r.reward_mean,
                    "var_reward": r.reward_var,
                    "robust": r.robust,
                })
            return pd.DataFrame(rows)

        recs_to_df(self.D_lf).to_csv(os.path.join(self.result_dir, "lf_dataset.csv"), index=False)
        recs_to_df(self.D_hf).to_csv(os.path.join(self.result_dir, "hf_dataset.csv"), index=False)
