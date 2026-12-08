"""
Generic RASNIL helpers. Design-space dimension is owned by the circuit
(generate_gainboosting / RASNILConfig.n_design_dim); these utilities take n_dims
as arguments and do not hard-code gainboosting layout.
"""
import numpy as np
from typing import List, Tuple


def latin_hypercube(n_samples: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    x = np.zeros((n_samples, n_dims), dtype=float)
    for j in range(n_dims):
        perm = rng.permutation(n_samples)
        x[:, j] = (perm + rng.random(n_samples)) / n_samples
    return x


def denormalize(unit_x: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    b = np.asarray(bounds, dtype=float)
    lo, hi = b[:, 0], b[:, 1]
    return lo + unit_x * (hi - lo)


def clip_to_bounds(x: np.ndarray, bounds: List[Tuple[float, float]]) -> np.ndarray:
    b = np.asarray(bounds, dtype=float)
    return np.clip(x, b[:, 0], b[:, 1])


def round_discrete_dims(x: np.ndarray, discrete_idx: List[int]) -> np.ndarray:
    y = np.array(x, copy=True)
    for i in discrete_idx:
        y[i] = np.round(y[i])
    return y


def normalize_minmax(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    mn = np.min(arr)
    mx = np.max(arr)
    if mx - mn < 1e-12:
        return np.zeros_like(arr)
    return (arr - mn) / (mx - mn)


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return np.all(a <= b) and np.any(a < b)


def fast_nondominated_sort(F: np.ndarray):
    n = len(F)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    rank = np.zeros(n, dtype=int)
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            rank[p] = 1
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 2
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    if len(fronts[-1]) == 0:
        fronts.pop()
    return rank, fronts


def local_outlier_factor(X: np.ndarray, ref_X: np.ndarray, k: int = 10) -> np.ndarray:
    # Lightweight LOF-like score (distance-ratio based), sufficient for ranking use.
    if len(ref_X) < max(3, k + 1):
        return np.ones(len(X))

    k = min(k, len(ref_X) - 1)
    scores = np.zeros(len(X), dtype=float)

    # precompute ref k-dist mean
    ref_dmat = np.sqrt(((ref_X[:, None, :] - ref_X[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(ref_dmat, np.inf)
    ref_kmean = np.mean(np.partition(ref_dmat, k - 1, axis=1)[:, :k], axis=1)

    for i, x in enumerate(X):
        d = np.sqrt(((ref_X - x) ** 2).sum(axis=1))
        nn_idx = np.argpartition(d, k)[:k]
        my = np.mean(d[nn_idx]) + 1e-12
        nei = np.mean(ref_kmean[nn_idx]) + 1e-12
        scores[i] = my / nei
    return scores


def many_objective_rank(F: np.ndarray):
    # Paper-inspired general many-objective ranking via Ic/Id then NS sort in 2D.
    # all minimize
    f_norm = np.zeros_like(F, dtype=float)
    for j in range(F.shape[1]):
        col = F[:, j]
        mn, mx = np.min(col), np.max(col)
        if mx - mn < 1e-12:
            f_norm[:, j] = 0.0
        else:
            f_norm[:, j] = (col - mn) / (mx - mn)

    ic = np.sum(f_norm, axis=1)

    n = len(F)
    idv = np.zeros(n, dtype=float)
    for i in range(n):
        x = f_norm[i]
        best = np.inf
        for j in range(n):
            if i == j:
                continue
            y = f_norm[j]
            d = np.sqrt(np.sum(np.minimum(0.0, x - y) ** 2))
            if d < best:
                best = d
        idv[i] = 1.0 / (best + 1.0)

    reduced = np.column_stack([ic, idv])
    rank, fronts = fast_nondominated_sort(reduced)
    return rank, fronts, ic, idv
