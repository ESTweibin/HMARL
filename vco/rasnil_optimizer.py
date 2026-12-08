import csv
import io
import os
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from generate_vco import generate_initial_bounds_vco
from pvtf_vco import pvtf_vco_circuit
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
    objectives: np.ndarray  # [phase_noise, -swing, power]  (all minimize)
    reward_mean: float
    reward_var: float
    robust: float
    pvt_y_pairs: List[Tuple[str, List[float]]]


def _simulate_one(x: np.ndarray, xyz: str):
    # Silence simulator-side stdout/stderr to keep logs clean.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        y = pvtf_vco_circuit(xyz, x.tolist())
    return [float(y[0]), float(y[1]), float(y[2])]


def _compute_paper_score_single(y):
    pn, swing, power = [float(v) for v in y]
    if (not np.isfinite(pn)) or (not np.isfinite(swing)) or (not np.isfinite(power)):
        return 0.0
    if swing <= 0.0 or power <= 0.0:
        return 0.0

    if pn <= -95.0 and swing >= 0.30 and power <= 6.0:
        return 1.0

    pn_term = np.exp(-max(0.0, pn - (-95.0)) / 10.0)
    swing_term = np.exp(-max(0.0, 0.30 - swing) / 0.15)
    power_term = np.exp(-max(0.0, power - 6.0) / 3.0)
    score = 0.40 * pn_term + 0.35 * swing_term + 0.25 * power_term
    return float(np.clip(score, 0.0, 0.999999))


def _reward_single(y):
    pn, swing, power = [float(v) for v in y]
    if (not np.isfinite(pn)) or (not np.isfinite(swing)) or (not np.isfinite(power)):
        return -1.0
    if swing <= 0.0 or power <= 0.0:
        return -1.0

    if pn <= -95.0 and swing >= 0.30 and power <= 6.0:
        return 1.0

    if pn > -70.0:
        return -0.8
    if swing < 0.05:
        return -0.7
    if power > 15.0:
        return -0.6

    pn_term = np.exp(-max(0.0, pn - (-95.0)) / 8.0)
    swing_term = np.exp(-max(0.0, 0.30 - swing) / 0.10)
    power_term = np.exp(-max(0.0, power - 6.0) / 2.0)
    score = 0.45 * pn_term + 0.35 * swing_term + 0.20 * power_term
    return float(np.clip(score, -1.0, 0.95))


def _meets_gate(pvt_y_pairs, cfg: RASNILConfig):
    ys = [y for _, y in pvt_y_pairs]
    return len(ys) > 0 and all(
        (y[0] <= cfg.gate_phase_noise_max_db and y[1] >= cfg.gate_swing_min_vpp and y[2] <= cfg.gate_power_max_mw)
        for y in ys
    )


class RASNILRunner:
    def __init__(self, cfg: RASNILConfig, result_dir: str, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.bounds = generate_initial_bounds_vco()
        self.n_dim = len(self.bounds)
        self.discrete_idx = [i for i in range(0, self.n_dim) if i % 3 == 2]

        self.D_lf: List[EvalRecord] = []
        self.D_hf: List[EvalRecord] = []

        self.surr_objs = [HybridSurrogate(seed + i) for i in range(3)]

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
        self.csv_path = os.path.join(result_dir, f"VCO_mymodel_seed_{seed}.csv")
        self.progress_csv_path = os.path.join(result_dir, f"VCO_progress_seed_{seed}.csv")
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
        objs = np.array([y[0], -y[1], y[2]], dtype=float)

        print(
            f"[LF-EVAL] xyz={self.cfg.lf_xyz} | "
            f"PN={y[0]:.4f}, Swing={y[1]:.4f}, Power={y[2]:.4f} | "
            f"avg={avg:.4f}, var={var:.6f}, robust={robust:.4f}"
        )

        return EvalRecord(x=x.copy(), objectives=objs, reward_mean=avg, reward_var=var, robust=robust, pvt_y_pairs=pvt_y_pairs)

    def _evaluate_hf_subset(self, x: np.ndarray, n_subset=None) -> EvalRecord:
        if n_subset is None:
            n_subset = self.cfg.hf_subset_size
        subset = self.rng.choice(self.cfg.hf_xyz_list, size=min(n_subset, len(self.cfg.hf_xyz_list)), replace=False).tolist()
        pvt_y_pairs = []
        for xyz in subset:
            pvt_y_pairs.append((xyz, _simulate_one(x, xyz)))
        self._add_sim_count(len(subset))

        rewards = [_reward_single(y) for _, y in pvt_y_pairs]
        avg = float(np.mean(rewards))
        var = float(np.var(rewards))
        robust = avg - 0.3 * var

        pn = max(y[0] for _, y in pvt_y_pairs)
        swing = min(y[1] for _, y in pvt_y_pairs)
        power = max(y[2] for _, y in pvt_y_pairs)
        objs = np.array([pn, -swing, power], dtype=float)

        print(
            f"[HF-EVAL] subset={len(subset)} corners | "
            f"worst_pn={pn:.4f}, worst_swing={swing:.4f}, worst_power={power:.4f} | "
            f"avg={avg:.4f}, var={var:.6f}, robust={robust:.4f}"
        )

        return EvalRecord(x=x.copy(), objectives=objs, reward_mean=avg, reward_var=var, robust=robust, pvt_y_pairs=pvt_y_pairs)

    def _simulate_all_pvt(self, x: np.ndarray):
        pvt_y_pairs = []
        for xyz in self.cfg.hf_xyz_list:
            pvt_y_pairs.append((xyz, _simulate_one(x, xyz)))
        self._add_sim_count(len(self.cfg.hf_xyz_list))
        return pvt_y_pairs

    def _save_good_candidate_to_csv(self, pvt_y_pairs, tag=""):
        ys = [y for _, y in pvt_y_pairs]
        median_power = float(np.median([y[2] for y in ys]))
        elapsed = 0.0 if self.overall_start_time is None else (time.time() - self.overall_start_time)

        if median_power < self.best_median_power:
            self.candidate_counter += 1
            self.best_median_power = median_power
            mode = "w" if self.candidate_counter == 0 else "a"
            with open(self.csv_path, mode, newline="") as f:
                w = csv.writer(f)
                if mode == "w":
                    w.writerow(["Candidate_Index", "PVT", "PhaseNoise", "Swing", "Power", "Simulation_Count", "Running_Time_seconds", "best_median_power"])
                for pvt, y in pvt_y_pairs:
                    w.writerow([
                        self.candidate_counter,
                        pvt,
                        y[0], y[1], y[2],
                        self.spice_call_count,
                        f"{elapsed:.2f}",
                        self.best_median_power,
                    ])

    def _maybe_full_pvt_and_log(self, rec: EvalRecord, tag: str, stage: int):
        if not _meets_gate(rec.pvt_y_pairs, self.cfg):
            self._append_progress_row(stage, "stage_gate_failed", tag=tag)
            return False

        full_pairs = self._simulate_all_pvt(rec.x)
        worst_score = min(_compute_paper_score_single(y) for _, y in full_pairs)

        if _meets_gate(full_pairs, self.cfg):
            self._append_progress_row(stage, "full_pvt_feasible", tag=tag, paper_score=worst_score)
            self._save_good_candidate_to_csv(full_pairs, tag=tag)
            return True
        self._append_progress_row(stage, "full_pvt_failed", tag=tag, paper_score=worst_score)
        return False

    def _fit_models_full(self):
        Xl = np.vstack([r.x for r in self.D_lf])
        Xh = np.vstack([r.x for r in self.D_hf])
        Yl = np.vstack([r.objectives for r in self.D_lf])
        Yh = np.vstack([r.objectives for r in self.D_hf])
        for i in range(3):
            self.surr_objs[i].fit_full(Xl, Yl[:, i], Xh, Yh[:, i])

    def _fit_models_incremental(self, rec: EvalRecord, fidelity: str):
        if fidelity == "lf":
            for i in range(3):
                self.surr_objs[i].update_lf_incremental(rec.x, rec.objectives[i])
        else:
            for i in range(3):
                self.surr_objs[i].update_hf_incremental(rec.x, rec.objectives[i])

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

        from math import erf, sqrt, pi

        def _phi(z):
            return np.exp(-0.5 * z * z) / sqrt(2.0 * pi)

        def _Phi(z):
            return 0.5 * (1.0 + erf(z / sqrt(2.0)))

        mu_list, sd_list = [], []
        for m in self.surr_objs:
            mu, sd = m.predict_with_std(off)
            mu_list.append(mu)
            sd_list.append(sd)
        MU = np.column_stack(mu_list)
        SD = np.column_stack(sd_list)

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

        print("[RUN] init sampling start")
        self._sample_initial()
        print(
            f"[RUN] init sampling done | HF={len(self.D_hf)}, LF={len(self.D_lf)}, "
            f"sim_count={self.spice_call_count}"
        )

        self._fit_models_full()
        print("[RUN] full surrogate fit done (initial)")

        iter_idx = 0
        while self.spice_call_count < self.cfg.max_simulations:
            iter_idx += 1
            feasible_found = any(_meets_gate(r.pvt_y_pairs, self.cfg) for r in self.D_hf)
            eta = self.cfg.eta_after_feasible if feasible_found else self.cfg.eta_before_feasible

            u = self.rng.random()
            do_hf = u <= eta
            branch = "HF" if do_hf else "LF"
            print(
                f"[ITER-{iter_idx:04d}] choose={branch} | eta={eta:.3f}, u={u:.3f}, "
                f"feasible_found={feasible_found}, sim_count={self.spice_call_count}"
            )

            if do_hf:
                x_new = self._select_hf_candidate()
                rec = self._evaluate_hf_subset(x_new, n_subset=10)
                self.D_hf.append(rec)
                fidelity = "hf"
                stage = 2
            else:
                x_new = self._select_lf_candidate()
                rec = self._evaluate_lf(x_new)
                self.D_lf.append(rec)
                fidelity = "lf"
                stage = 1

            paper_score = self._compute_score_from_pairs(rec.pvt_y_pairs, mode="mean")
            print(
                f"[ITER-{iter_idx:04d}] result | stage={stage}, fidelity={fidelity.upper()}, "
                f"avg={rec.reward_mean:.4f}, var={rec.reward_var:.6f}, robust={rec.robust:.4f}, "
                f"paper_mean={paper_score if paper_score is not None else float('nan'):.4f}, "
                f"sim_count={self.spice_call_count}"
            )
            self._append_progress_row(stage, "candidate_evaluated", tag=f"iter_{iter_idx}", avg=rec.reward_mean, var=rec.reward_var, robust=rec.robust, paper_score=paper_score)
            found_feasible = self._maybe_full_pvt_and_log(rec, tag=f"[RASNIL|iter={iter_idx}]", stage=stage)
            print(f"[ITER-{iter_idx:04d}] gate/full-pvt -> {'PASS' if found_feasible else 'CONTINUE'}")
            if found_feasible:
                break

            self.iters_since_full_retrain += 1
            if self.iters_since_full_retrain >= self.H:
                self._fit_models_full()
                self.iters_since_full_retrain = 0
                self.H = min(self.cfg.h_max, max(self.cfg.h_min, int(self.H * 1.2)))
                self.lof_weight *= self.cfg.lof_decay
                print(
                    f"[ITER-{iter_idx:04d}] surrogate=FULL_REFIT | next_H={self.H}, "
                    f"lof_weight={self.lof_weight:.4f}"
                )
            else:
                self._fit_models_incremental(rec, fidelity)
                print(
                    f"[ITER-{iter_idx:04d}] surrogate=INCR_UPDATE({fidelity.upper()}) | "
                    f"iters_since_full_retrain={self.iters_since_full_retrain}/{self.H}"
                )

        self._append_progress_row(3, "run_done", tag="rasnil-original")
        print(
            f"[RUN] done | final_sim_count={self.spice_call_count}, "
            f"eval10_equiv={self.eval10_equiv_count:.2f}, best_paper_score={self.best_paper_score:.4f}"
        )
        self._dump_datasets()

    def _dump_datasets(self):
        def recs_to_df(recs):
            rows = []
            for r in recs:
                rows.append({
                    **{f"x_{i}": float(v) for i, v in enumerate(r.x)},
                    "obj_phase_noise": r.objectives[0],
                    "obj_neg_swing": r.objectives[1],
                    "obj_power": r.objectives[2],
                    "avg_reward": r.reward_mean,
                    "var_reward": r.reward_var,
                    "robust": r.robust,
                })
            return pd.DataFrame(rows)

        recs_to_df(self.D_lf).to_csv(os.path.join(self.result_dir, "lf_dataset.csv"), index=False)
        recs_to_df(self.D_hf).to_csv(os.path.join(self.result_dir, "hf_dataset.csv"), index=False)
