from __future__ import annotations

import os
import sys
import csv
import time
import json
import random
import pickle
import atexit
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# ============================================================
# 0) USER CONFIG (Comparator)
# ============================================================
NUM_TRANSISTORS = 8
FINGER_RANGE = [1, 20]
perf_names = ["Input_Noise", "Offset", "Power"]  # all minimize

# constraints from GLOVA_comparator.py
cons_tight = {"Input_Noise": (25.0, 1), "Offset": (650.0, 1), "Power": (40.0, 1)}

CORNER_MAP = {0: "tt_lib", 1: "ss_lib", 2: "ff_lib", 3: "sf_lib", 4: "fs_lib"}
VDD_MAP = {0: 3.20, 1: 3.30, 2: 3.40}
TEMP_MAP = {0: -40, 1: 27, 2: 125}
ALL_PVT_STRINGS = [f"{ci}{vi}{ti}" for ci in CORNER_MAP for vi in VDD_MAP for ti in TEMP_MAP]  # 45
TYPICAL_C_STR = "011"

SAVE_DIRECTORY = "/home/wjfan/Yingbang_test/mymodel/comparator/PPAAS_results_5.27"
SEED_LIST = list(range(10))

MAX_STEPS = 3500
BATCH_SIZE = 128
REPLAY_CAP = 200000
GAMMA = 0.99
TAU = 0.005
LR = 2e-4
WARMUP_STEPS = 300
VERIFY_EVERY = 50
LOG_EVERY = 10
DELTA_SCALE = 0.08
SKIP_FAIL_POWER_MARGIN = 1.25
SKIP_FAIL_TTL_STEPS = 12

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 1e-12

SEED = 0
RESULT_FILE_CSV = ""
FULLPVT_FILE_CSV = ""
BEST_FOM_FILE_CSV = ""
SUMMARY_FILE_CSV = ""
CKPT_FILE = ""
_BEST_FOM: Optional[float] = None

# ============================================================
# 1) bounds from generate_comparator.py (26D)
# [VDD, (W,L,NF)*8, c0]
# ============================================================
def generate_initial_bounds_comparator() -> List[List[float]]:
    bounds: List[List[float]] = [[3.3 - 1e-12, 3.3 + 1e-12]]
    for _ in range(8):
        bounds.append([0.2e-6, 3.0e-6])
        bounds.append([60e-9, 200e-9])
        bounds.append([1, 20])
    bounds.append([5e-15, 500e-15])
    return bounds


def bounds_xvar() -> Tuple[np.ndarray, np.ndarray, List[int]]:
    bounds = generate_initial_bounds_comparator()
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    disc = [3 + 3 * i for i in range(NUM_TRANSISTORS)]
    return lb, ub, disc


LB, UB, DISCRETE_IDXS = bounds_xvar()
TOTAL_VAR_DIM = int(LB.shape[0])


def clip_round_discrete(xvar: np.ndarray) -> np.ndarray:
    x = np.asarray(xvar, dtype=float).copy()
    was_1d = x.ndim == 1
    if was_1d:
        x = x[None, :]
    x = np.clip(x, LB, UB)
    for idx in DISCRETE_IDXS:
        x[:, idx] = np.round(x[:, idx])
        x[:, idx] = np.clip(x[:, idx], FINGER_RANGE[0], FINGER_RANGE[1])
    return x.reshape(-1) if was_1d else x


def u_from_xvar(xvar: np.ndarray) -> np.ndarray:
    u = (xvar - LB) / (UB - LB + EPS)
    return np.clip(u, 0.0, 1.0).astype(np.float32)


def xvar_from_u(u: np.ndarray) -> np.ndarray:
    x = np.asarray(u, dtype=np.float32) * (UB - LB + EPS) + LB
    return clip_round_discrete(x).astype(np.float32)


# ============================================================
# 2) simulator wrapper from pvtf_comparator.py
# ============================================================
def _try_import_real_sim():
    try:
        module_dir = os.path.dirname(os.path.abspath(__file__))
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
        from pvtf_comparator import pvtf_comparator_circuit_compat  # type: ignore
        return pvtf_comparator_circuit_compat
    except Exception as e:
        print("[WARN] import pvtf_comparator failed:", repr(e))
        return None


_REAL_SIM = _try_import_real_sim()


def sim_metrics(c_str: str, xvar: np.ndarray) -> np.ndarray:
    if _REAL_SIM is None:
        raise RuntimeError("_REAL_SIM is None, check pvtf_comparator.py")
    x = clip_round_discrete(np.asarray(xvar, dtype=float).reshape(-1))
    out = _REAL_SIM(c_str, x)
    arr = np.asarray(out, dtype=float).reshape(-1)
    if arr.shape[0] < 3:
        raise ValueError(f"sim output <3: {out}")
    # pvtf_comparator returns [Input_Noise, Offset, Power]
    y = arr[:3]
    if not np.all(np.isfinite(y)):
        raise ValueError(f"non-finite y: {y}")
    return y


# ============================================================
# 3) reward/feasible/FOM from GLOVA_comparator.py
# ============================================================
def compute_reward_from_y(y: np.ndarray, constraints: Dict[str, Tuple[float, int]]) -> float:
    r_prime = 0.0
    for k, (target, direction) in constraints.items():
        metric_value = float(y[perf_names.index(k)])
        if direction == 1:
            Fi, ci = metric_value, float(target)
        else:
            Fi, ci = -metric_value, -float(target)
        fi = (ci - Fi) / (abs(ci) + abs(Fi) + EPS)
        r_prime += min(float(fi), 0.0)
    return 0.2 if r_prime >= 0.0 else float(r_prime)


def is_feasible(y: np.ndarray) -> bool:
    return compute_reward_from_y(y, cons_tight) >= 0.2 - 1e-12


def _exp_penalty(value: float, target: float, scale: float) -> float:
    return float(np.exp(-max(0.0, value - target) / max(scale, EPS)))


def compute_fom_from_y(y: np.ndarray) -> float:
    # from GLOVA_comparator.py calc_fom
    noise, offset, power = map(float, np.asarray(y, dtype=float).reshape(-1)[:3])
    t_offset = _exp_penalty(offset, 650.0, 650.0)
    t_power = _exp_penalty(power, 40.0, 40.0)
    t_noise = _exp_penalty(noise, 200.0, 200.0)
    score = 0.40 * t_offset + 0.30 * t_power + 0.30 * t_noise
    return float(np.clip(score, 0.0, 1.0))


# ============================================================
# 4) logging
# ============================================================
CSV_COLUMNS = ["step", "stage", "corner", "Input_Noise", "Offset", "Power", "reward", "feasible", "sim_count", "runtime"]
FULL_COLUMNS = ["verify_step", "corner", "Input_Noise", "Offset", "Power", "reward", "feasible", "sim_count", "runtime"]
BEST_FOM_COLUMNS = ["seed", "stage", "step", "corner", "Input_Noise", "Offset", "Power", "FOM", "best_FOM", "sim_count", "runtime"]

_ROWS: List[Dict[str, Any]] = []
_FULL_ROWS: List[Dict[str, Any]] = []


def ensure_paths():
    global RESULT_FILE_CSV, FULLPVT_FILE_CSV, BEST_FOM_FILE_CSV, SUMMARY_FILE_CSV, CKPT_FILE
    os.makedirs(SAVE_DIRECTORY, exist_ok=True)
    RESULT_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_comparator_seed_{SEED}.csv")
    FULLPVT_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_comparator_seed_{SEED}_fullpvt_pass.csv")
    BEST_FOM_FILE_CSV = os.path.join(SAVE_DIRECTORY, f"PPAAS_comparator_best_FOM_seed_{SEED}.csv")
    SUMMARY_FILE_CSV = os.path.join(SAVE_DIRECTORY, "PPAAS_comparator_summary_10seeds.csv")
    CKPT_FILE = os.path.join(SAVE_DIRECTORY, f"PPAAS_comparator_ckpt_seed_{SEED}.pkl")


def append_best_fom(stage: str, step: int, corner: str, y: np.ndarray, sim_count: int, runtime: float):
    global _BEST_FOM
    fom = compute_fom_from_y(y)
    if _BEST_FOM is None or fom > _BEST_FOM:
        _BEST_FOM = float(fom)
        file_exists = os.path.exists(BEST_FOM_FILE_CSV)
        with open(BEST_FOM_FILE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BEST_FOM_COLUMNS)
            if not file_exists:
                w.writeheader()
            w.writerow({
                "seed": SEED, "stage": stage, "step": step, "corner": corner,
                "Input_Noise": float(y[0]), "Offset": float(y[1]), "Power": float(y[2]),
                "FOM": float(fom), "best_FOM": float(_BEST_FOM), "sim_count": int(sim_count), "runtime": float(runtime)
            })


def flush_csv():
    if _ROWS:
        ex = os.path.exists(RESULT_FILE_CSV)
        with open(RESULT_FILE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if not ex:
                w.writeheader()
            w.writerows(_ROWS)
        _ROWS.clear()
    if _FULL_ROWS:
        ex = os.path.exists(FULLPVT_FILE_CSV)
        with open(FULLPVT_FILE_CSV, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FULL_COLUMNS)
            if not ex:
                w.writeheader()
            w.writerows(_FULL_ROWS)
        _FULL_ROWS.clear()


atexit.register(flush_csv)


# ============================================================
# 5) RL
# ============================================================
class ReplayBuffer:
    def __init__(self, cap: int, s_dim: int, a_dim: int):
        self.cap = cap
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((cap, s_dim), np.float32)
        self.a = np.zeros((cap, a_dim), np.float32)
        self.r = np.zeros((cap, 1), np.float32)
        self.s2 = np.zeros((cap, s_dim), np.float32)
        self.d = np.zeros((cap, 1), np.float32)

    def add(self, s, a, r, s2, d):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n: int):
        idx = np.random.randint(0, self.size, size=n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, out_dim))

    def forward(self, x):
        return self.net(x)


class Policy(nn.Module):
    def __init__(self, in_dim: int, a_dim: int):
        super().__init__()
        self.body = MLP(in_dim, 256)
        self.mu = nn.Linear(256, a_dim)
        self.log_std = nn.Linear(256, a_dim)

    def forward(self, x):
        x = x.float()
        h = self.body(x)
        mu = self.mu(h)
        log_std = torch.clamp(self.log_std(h), -5, 1)
        return mu, torch.exp(log_std)

    def sample(self, x):
        mu, std = self.forward(x)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a = torch.sigmoid(z)
        logp = dist.log_prob(z) - torch.log(a * (1 - a) + 1e-6)
        return a, logp.sum(dim=-1, keepdim=True)


class QNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.q = MLP(in_dim, 1)

    def forward(self, x):
        return self.q(x)


@dataclass
class StepResult:
    y: np.ndarray
    r: float
    worst_corner: str
    sim_added: int


class Agent:
    def __init__(self):
        self.s_dim = TOTAL_VAR_DIM
        self.a_dim = TOTAL_VAR_DIM
        self.pi = Policy(self.s_dim, self.a_dim).to(DEVICE)
        self.q1 = QNet(self.s_dim + self.a_dim).to(DEVICE)
        self.q2 = QNet(self.s_dim + self.a_dim).to(DEVICE)
        self.tq1 = QNet(self.s_dim + self.a_dim).to(DEVICE)
        self.tq2 = QNet(self.s_dim + self.a_dim).to(DEVICE)
        self.tq1.load_state_dict(self.q1.state_dict())
        self.tq2.load_state_dict(self.q2.state_dict())

        self.opt_pi = optim.Adam(self.pi.parameters(), lr=LR)
        self.opt_q1 = optim.Adam(self.q1.parameters(), lr=LR)
        self.opt_q2 = optim.Adam(self.q2.parameters(), lr=LR)

        self.alpha = 0.2
        self.replay = ReplayBuffer(REPLAY_CAP, self.s_dim, self.a_dim)
        self.sim_count = 0
        self.t0 = time.time()
        self.u = np.full((TOTAL_VAR_DIM,), 0.5, dtype=np.float32)
        self.last_corner_r = {cs: 0.2 for cs in ALL_PVT_STRINGS}
        self.skip_fail_cache: Dict[str, bool] = {}
        self.skip_fail_ttl: Dict[str, int] = {}

    def _log(self, step: int, stage: str, corner: str, y: np.ndarray, r: float):
        _ROWS.append({"step": step, "stage": stage, "corner": corner,
                      "Input_Noise": float(y[0]), "Offset": float(y[1]), "Power": float(y[2]),
                      "reward": float(r), "feasible": int(is_feasible(y)),
                      "sim_count": int(self.sim_count), "runtime": float(time.time() - self.t0)})

    def _update(self):
        if self.replay.size < BATCH_SIZE:
            return
        s, a, r, s2, d = self.replay.sample(BATCH_SIZE)
        s = torch.tensor(s, dtype=torch.float32, device=DEVICE)
        a = torch.tensor(a, dtype=torch.float32, device=DEVICE)
        r = torch.tensor(r, dtype=torch.float32, device=DEVICE)
        s2 = torch.tensor(s2, dtype=torch.float32, device=DEVICE)
        d = torch.tensor(d, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            a2, logp2 = self.pi.sample(s2)
            y = r + (1 - d) * GAMMA * (torch.min(self.tq1(torch.cat([s2, a2], -1)), self.tq2(torch.cat([s2, a2], -1))) - self.alpha * logp2)

        q1 = self.q1(torch.cat([s, a], -1))
        q2 = self.q2(torch.cat([s, a], -1))
        lq1 = ((q1 - y) ** 2).mean()
        lq2 = ((q2 - y) ** 2).mean()
        self.opt_q1.zero_grad(); lq1.backward(); self.opt_q1.step()
        self.opt_q2.zero_grad(); lq2.backward(); self.opt_q2.step()

        a_pi, logp = self.pi.sample(s)
        q_pi = torch.min(self.q1(torch.cat([s, a_pi], -1)), self.q2(torch.cat([s, a_pi], -1)))
        lpi = (self.alpha * logp - q_pi).mean()
        self.opt_pi.zero_grad(); lpi.backward(); self.opt_pi.step()

        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.tq1.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)
            for p, tp in zip(self.q2.parameters(), self.tq2.parameters()):
                tp.data.mul_(1 - TAU).add_(TAU * p.data)

    def _select_worst_corner(self) -> str:
        return min(ALL_PVT_STRINGS, key=lambda c: self.last_corner_r[c])

    def _evaluate_candidate(self, step: int, u_new: np.ndarray) -> StepResult:
        x = xvar_from_u(u_new)

        for c in list(self.skip_fail_ttl.keys()):
            self.skip_fail_ttl[c] -= 1
            if self.skip_fail_ttl[c] <= 0:
                self.skip_fail_ttl.pop(c, None)
                self.skip_fail_cache[c] = False

        corners = sorted(ALL_PVT_STRINGS, key=lambda c: self.last_corner_r[c])

        worst_r = 0.2
        worst_y = None
        worst_c = corners[0]
        sim_added = 0

        for c in corners:
            if self.skip_fail_cache.get(c, False):
                continue

            y = sim_metrics(c, x)
            sim_added += 1
            self.sim_count += 1
            r = compute_reward_from_y(y, cons_tight)
            self.last_corner_r[c] = r
            append_best_fom("train", step, c, y, self.sim_count, time.time() - self.t0)

            if r < worst_r:
                worst_r, worst_y, worst_c = r, y, c

            if r < 0.2 - 1e-12:
                if float(y[2]) > cons_tight["Power"][0] * SKIP_FAIL_POWER_MARGIN:
                    self.skip_fail_cache[c] = True
                    self.skip_fail_ttl[c] = SKIP_FAIL_TTL_STEPS
                break
            else:
                self.skip_fail_cache[c] = False
                self.skip_fail_ttl.pop(c, None)

        if worst_y is None:
            c = self._select_worst_corner()
            y = sim_metrics(c, x)
            sim_added += 1
            self.sim_count += 1
            r = compute_reward_from_y(y, cons_tight)
            self.last_corner_r[c] = r
            append_best_fom("train", step, c, y, self.sim_count, time.time() - self.t0)
            worst_y, worst_r, worst_c = y, r, c

        self._log(step, "train", worst_c, worst_y, worst_r)
        return StepResult(y=worst_y, r=float(worst_r), worst_corner=worst_c, sim_added=sim_added)

    def verify_full_pvt(self, step: int, u_design: np.ndarray) -> bool:
        x = xvar_from_u(u_design)
        for c in ALL_PVT_STRINGS:
            y = sim_metrics(c, x)
            self.sim_count += 1
            r = compute_reward_from_y(y, cons_tight)
            self.last_corner_r[c] = r
            self._log(-1, "verify", c, y, r)
            append_best_fom("verify", step, c, y, self.sim_count, time.time() - self.t0)
            row = {"verify_step": step, "corner": c, "Input_Noise": float(y[0]), "Offset": float(y[1]), "Power": float(y[2]),
                   "reward": float(r), "feasible": int(is_feasible(y)), "sim_count": int(self.sim_count), "runtime": float(time.time()-self.t0)}
            _FULL_ROWS.append(row)
            if r < 0.2 - 1e-12:
                print(f"[VERIFY] fail step={step} corner={c} r={r:.6f}")
                return False
        print(f"[VERIFY] pass step={step}")
        return True

    def run(self):
        best_r = -1e9
        best_u = self.u.copy()
        for step in range(1, MAX_STEPS + 1):
            s = self.u.copy()
            with torch.no_grad():
                a, _ = self.pi.sample(torch.tensor(s[None, :], dtype=torch.float32, device=DEVICE))
            a = a.cpu().numpy().reshape(-1)
            a = np.clip(a + np.random.normal(0, 0.08, size=a.shape), 0.0, 1.0)
            a = a * 2 - 1
            u_new = np.clip(s + DELTA_SCALE * a, 0.0, 1.0)

            res = self._evaluate_candidate(step, u_new)

            d = 1.0 if res.r >= 0.2 - 1e-12 else 0.0
            self.replay.add(s, u_new, res.r, u_new, d)
            if step > WARMUP_STEPS:
                self._update()
            self.u = u_new

            if res.r > best_r:
                best_r = res.r
                best_u = u_new.copy()

            if step % LOG_EVERY == 0:
                flush_csv()
                elapsed = time.time() - self.t0
                print(f"[PPAAS-CMP] step={step}/{MAX_STEPS} r={res.r:.4f} best_r={best_r:.4f} sim={self.sim_count} elapsed={elapsed:.1f}s")

            if step % VERIFY_EVERY == 0 and best_r >= 0.2 - 1e-12:
                print(f"[VERIFY] trigger step={step} best_r={best_r:.6f}")
                if self.verify_full_pvt(step, best_u):
                    flush_csv()
                    self.save_ckpt(step, best_u, best_r, True)
                    print(f"[PPAAS-CMP] success on all {len(ALL_PVT_STRINGS)} corners")
                    return

            if step % 100 == 0:
                self.save_ckpt(step, best_u, best_r, False)

        flush_csv()
        self.save_ckpt(MAX_STEPS, best_u, best_r, False)

    def save_ckpt(self, step: int, best_u: np.ndarray, best_r: float, done: bool):
        with open(CKPT_FILE, "wb") as f:
            pickle.dump({"step": step, "best_u": best_u, "best_r": best_r, "sim_count": self.sim_count, "done": done}, f)


def run_one_seed(seed: int) -> Dict[str, Any]:
    global SEED, _BEST_FOM
    SEED = int(seed)
    _BEST_FOM = None
    _ROWS.clear(); _FULL_ROWS.clear()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ensure_paths()

    print("=" * 80)
    print(f"[PPAAS-CMP] Start seed={SEED}")
    print("SAVE_DIRECTORY:", SAVE_DIRECTORY)
    print("BEST_FOM_FILE_CSV:", BEST_FOM_FILE_CSV)
    print("DEVICE:", DEVICE)
    print("PVT corners:", len(ALL_PVT_STRINGS))

    t0 = time.time()
    agent = Agent()
    agent.run()
    flush_csv()

    runtime = float(time.time() - t0)
    best_r = None
    best_train_feasible = 0
    try:
        with open(RESULT_FILE_CSV, "r", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            train_rows = [r for r in rows if r.get("stage") == "train"]
            if train_rows:
                best_r = max(float(r["reward"]) for r in train_rows)
                best_train_feasible = max(int(r["feasible"]) for r in train_rows)
    except Exception:
        pass

    fullpvt_pass = os.path.exists(FULLPVT_FILE_CSV) and os.path.getsize(FULLPVT_FILE_CSV) > 0

    out = {
        "seed": SEED,
        "runtime_sec": runtime,
        "sim_count": int(agent.sim_count),
        "best_train_reward": float(best_r) if best_r is not None else "",
        "best_FOM": float(_BEST_FOM) if _BEST_FOM is not None else "",
        "has_train_feasible": int(best_train_feasible),
        "fullpvt_pass": int(fullpvt_pass),
        "train_csv": RESULT_FILE_CSV,
        "fullpvt_pass_csv": FULLPVT_FILE_CSV,
        "best_fom_csv": BEST_FOM_FILE_CSV,
        "ckpt": CKPT_FILE,
    }
    print(
        f"[PPAAS-CMP] Done seed={SEED} | sim={out['sim_count']} | best_r={out['best_train_reward']} "
        f"| best_FOM={out['best_FOM']} | fullpvt_pass={out['fullpvt_pass']}"
    )
    return out


def write_summary(summary_rows: List[Dict[str, Any]]):
    if not summary_rows:
        return
    ensure_paths()
    cols = [
        "seed", "runtime_sec", "sim_count", "best_train_reward",
        "best_FOM", "has_train_feasible", "fullpvt_pass",
        "train_csv", "fullpvt_pass_csv", "best_fom_csv", "ckpt",
    ]
    with open(SUMMARY_FILE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)


def main():
    ensure_paths()
    print("[PPAAS-CMP] Batch run seeds:", SEED_LIST)

    summary_rows: List[Dict[str, Any]] = []
    for s in SEED_LIST:
        row = run_one_seed(int(s))
        summary_rows.append(row)

    write_summary(summary_rows)

    n = len(summary_rows)
    n_pass = sum(int(r["fullpvt_pass"]) for r in summary_rows)
    n_train_feas = sum(int(r["has_train_feasible"]) for r in summary_rows)
    print("=" * 80)
    print(f"[PPAAS-CMP] Batch done: {n} seeds")
    print(f"[PPAAS-CMP] Train-feasible seeds: {n_train_feas}/{n}")
    print(f"[PPAAS-CMP] Full-PVT pass seeds: {n_pass}/{n}")
    print("[PPAAS-CMP] Summary CSV:", SUMMARY_FILE_CSV)


if __name__ == "__main__":
    main()
