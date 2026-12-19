"""Levinson-Durbin `O(N^2)` Exact Toeplitz & Yule-Walker Solver Simulator and Benchmark
(`frontier-opt-r12-levinson-durbin-toeplitz-o-n2`).

Implements:
1. SPD symmetric Toeplitz autocorrelation generator (`make_spd_toeplitz_first_row`).
2. Dense `O(N^3)` Cholesky / `np.linalg.solve` baseline (`dense_toeplitz_solve`).
3. Durbin `O(N^2)` Yule-Walker AR linear prediction solver (`durbin_yule_walker`),
   returning prediction coefficients, reflection (PARCOR) coefficients `k_m`, and
   monotonically contracting prediction-error variances `E_m`.
4. General Levinson `O(N^2)` solver (`levinson_solve`) for arbitrary RHS `b` in `T x = b`.
5. Trench / Gohberg-Semencul `O(N^2)` exact Toeplitz inverse (`trench_toeplitz_inverse`).
6. Graveyard failure modes: forgetting persymmetry reversal `J` and non-SPD zero-pivot breakdown.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. SPD Symmetric Toeplitz Generator & Dense Baseline
# ---------------------------------------------------------------------------

def make_spd_toeplitz_first_row(n: int) -> np.ndarray:
    """Generate a guaranteed-SPD symmetric Toeplitz autocorrelation sequence `r[0..n-1]`
    (damped cosine AR(2) + exponential mixture + white-noise floor).
    """
    k = np.arange(n, dtype=np.float64)
    r = 0.55 * (0.88 ** k) * np.cos(0.35 * k) + 0.20 * (0.70 ** k)
    r[0] += 0.25  # Strict positive spectral floor -> guaranteed SPD for all n
    return r


def build_dense_toeplitz(r: np.ndarray) -> np.ndarray:
    """Materialize full `N x N` symmetric Toeplitz matrix `T[i, j] = r[|i - j|]` (`O(N^2)` memory)."""
    n = len(r)
    idx = np.arange(n)
    return r[np.abs(idx[:, None] - idx[None, :])]


def dense_toeplitz_solve(r: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a) Naive `O(N^3)` dense solve baseline (materializes `T` + LU/Cholesky solve)."""
    t_mat = build_dense_toeplitz(r)
    return np.linalg.solve(t_mat, b)


# ---------------------------------------------------------------------------
# 2. Durbin O(N^2) Yule-Walker AR Solver
# ---------------------------------------------------------------------------

def durbin_yule_walker(r: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(b) Durbin `O(N^2)` exact Yule-Walker solver for `T_m a = -[r_1, ..., r_m]^T`.

    Given `r[0..m]` (length `m + 1`), solves the order-`m` Yule-Walker system where
    `T_m` has first row `r[0..m-1]`.
    Returns `(a, k_parcor, err_vars)` where:
      - `a`: length-`m` AR prediction vector satisfying `T_m @ a == -r[1:m+1]`
      - `k_parcor`: length-`m` reflection (PARCOR) coefficients `k_1..k_m`
      - `err_vars`: length-`(m+1)` prediction-error variances `E_0..E_m` with `E_j = E_{j-1}(1 - k_j^2)`
    """
    m_order = len(r) - 1
    assert m_order >= 1 and r[0] > 0.0
    a = np.zeros(m_order, dtype=np.float64)
    k_parcor = np.zeros(m_order, dtype=np.float64)
    err_vars = np.zeros(m_order + 1, dtype=np.float64)
    err_vars[0] = float(r[0])

    # Order 1
    k1 = -r[1] / err_vars[0]
    a[0] = k1
    k_parcor[0] = k1
    err_vars[1] = err_vars[0] * (1.0 - k1 * k1)

    # Orders 2..m_order using persymmetry `J` (slice reversal `[::-1]`)
    for j in range(1, m_order):
        # num = r[j+1] + dot(a[:j], r[j:0:-1])
        num = r[j + 1] + float(np.dot(a[:j], r[j:0:-1]))
        kj = -num / err_vars[j]
        if err_vars[j] == 0.0:
            raise ZeroDivisionError(f"Zero pivot E_{j} = 0 in Durbin recursion")
        # In-place persymmetric update: a[:j] = a[:j] + kj * a[j-1::-1]
        a_prev = a[:j].copy()
        a[:j] = a_prev + kj * a_prev[::-1]
        a[j] = kj
        k_parcor[j] = kj
        err_vars[j + 1] = err_vars[j] * (1.0 - kj * kj)

    return a, k_parcor, err_vars


# ---------------------------------------------------------------------------
# 3. General Levinson O(N^2) Solver for Arbitrary RHS `b`
# ---------------------------------------------------------------------------

def levinson_solve(r: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(c) General Levinson `O(N^2)` exact solver for `T_N x = b` with arbitrary RHS `b`.

    Uses `O(N)` working memory (`a`, `x`) and `~2 N^2` FLOPs.
    Returns `(x, k_parcor, err_vars)`.
    """
    n = len(r)
    assert len(b) == n and n >= 1
    if r[0] == 0.0:
        raise ZeroDivisionError("Zero leading diagonal r[0] = 0")

    x = np.zeros(n, dtype=np.float64)
    a = np.zeros(max(1, n - 1), dtype=np.float64)
    k_parcor = np.zeros(max(1, n - 1), dtype=np.float64)
    err_vars = np.zeros(n, dtype=np.float64)

    x[0] = b[0] / r[0]
    err_vars[0] = float(r[0])

    for m in range(1, n):
        # 1. Advance Durbin auxiliary vector `a` from order `m-1` to order `m`
        if m == 1:
            km = -r[1] / err_vars[0]
            a[0] = km
        else:
            num = r[m] + float(np.dot(a[: m - 1], r[m - 1 : 0 : -1]))
            if err_vars[m - 1] == 0.0:
                raise ZeroDivisionError(f"Zero pivot E_{m - 1} = 0 in Levinson recursion")
            km = -num / err_vars[m - 1]
            a_prev = a[: m - 1].copy()
            a[: m - 1] = a_prev + km * a_prev[::-1]
            a[m - 1] = km
        k_parcor[m - 1] = km
        err_vars[m] = err_vars[m - 1] * (1.0 - km * km)
        if err_vars[m] == 0.0:
            raise ZeroDivisionError(f"Zero pivot E_{m} = 0 in Levinson recursion")

        # 2. Persymmetric update of general solution `x` from order `m` to `m + 1`
        mu = (b[m] - float(np.dot(x[:m], r[m:0:-1]))) / err_vars[m]
        x[:m] = x[:m] + mu * a[m - 1 :: -1]
        x[m] = mu

    return x, k_parcor, err_vars


def levinson_solve_broken_no_reversal(r: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Graveyard baseline: omits index reversal `J` (`a[:m]` instead of `a[m-1::-1]`)."""
    n = len(r)
    x = np.zeros(n, dtype=np.float64)
    a = np.zeros(max(1, n - 1), dtype=np.float64)
    e = float(r[0])
    x[0] = b[0] / r[0]
    for m in range(1, n):
        if m == 1:
            km = -r[1] / e
            a[0] = km
        else:
            num = r[m] + float(np.dot(a[: m - 1], r[m - 1 : 0 : -1]))
            km = -num / e
            a_prev = a[: m - 1].copy()
            a[: m - 1] = a_prev + km * a_prev  # BUG: missing reversal `J`!
            a[m - 1] = km
        e = e * (1.0 - km * km)
        mu = (b[m] - float(np.dot(x[:m], r[m:0:-1]))) / e
        x[:m] = x[:m] + mu * a[:m]  # BUG: missing reversal `J`!
        x[m] = mu
    return x


def trench_toeplitz_inverse(r: np.ndarray) -> np.ndarray:
    """Exact Trench / Gohberg-Semencul `O(N^2)` inverse of symmetric SPD Toeplitz `T_N`
    constructed directly from the Durbin order-`(N-1)` vector `a` and final variance `E_{N-1}`:
        `T^{-1} = (1 / E_{N-1}) * (L_1 L_1^T - L_2 L_2^T)`
    where `L_1` is lower-triangular Toeplitz with first col `[1, a_0, ..., a_{N-2}]`
    and `L_2` is strictly lower-triangular Toeplitz with first col `[0, a_{N-2}, ..., a_0]`.
    """
    n = len(r)
    if n == 1:
        return np.array([[1.0 / r[0]]], dtype=np.float64)
    a, _, err_vars = durbin_yule_walker(r)
    e_final = err_vars[-1]
    c1 = np.concatenate([[1.0], a])
    c2 = np.concatenate([[0.0], a[::-1]])
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    l1 = np.where(diff >= 0, c1[np.maximum(diff, 0)], 0.0)
    l2 = np.where(diff >= 0, c2[np.maximum(diff, 0)], 0.0)
    return (l1 @ l1.T - l2 @ l2.T) / e_final


# ---------------------------------------------------------------------------
# 4. Scaling Benchmark (N = 128, 512, 1024, 2048)
# ---------------------------------------------------------------------------

@dataclass
class ToeplitzBenchRow:
    n: int
    durbin_err: float
    levinson_err: float
    max_abs_parcor: float
    err_var_monotone: bool
    dense_ms: float
    levinson_ms: float
    durbin_ms: float
    speedup_levinson_vs_dense: float
    speedup_durbin_vs_dense: float
    flop_reduction_dense_vs_levinson: float
    mem_reduction_dense_vs_levinson: float


def run_scaling_benchmark(
    sizes: Tuple[int, ...] = (128, 512, 1024, 2048),
    seed: int = 42,
) -> Dict[int, ToeplitzBenchRow]:
    """Compare Dense `O(N^3)` vs Durbin & Levinson `O(N^2)` across `N = 128..2048`."""
    rng = np.random.default_rng(seed)
    results: Dict[int, ToeplitzBenchRow] = {}

    for n in sizes:
        r_full = make_spd_toeplitz_first_row(n + 1)
        r = r_full[:n]
        b = rng.standard_normal(n).astype(np.float64)

        # Warmup & exactness check
        x_dense = dense_toeplitz_solve(r, b)
        x_lev, k_lev, e_lev = levinson_solve(r, b)
        a_durb, k_durb, e_durb = durbin_yule_walker(r_full)

        # Check Durbin against dense Yule-Walker solution `T_n a = -r_full[1:n+1]`
        t_mat = build_dense_toeplitz(r)
        durbin_res = float(np.max(np.abs(t_mat @ a_durb + r_full[1 : n + 1])))
        levinson_err = float(np.max(np.abs(x_lev - x_dense)))
        max_parcor = float(np.max(np.abs(k_durb)))
        monotone = bool(np.all(np.diff(e_durb) <= 0.0) and np.all(e_durb > 0.0))

        # Timing (min of 2-3 reps)
        def _time_ms(fn, reps: int = 2) -> float:
            best = float("inf")
            for _ in range(reps):
                t0 = time.perf_counter()
                fn()
                best = min(best, (time.perf_counter() - t0) * 1e3)
            return best

        dense_ms = _time_ms(lambda: dense_toeplitz_solve(r, b), reps=2)
        lev_ms = _time_ms(lambda: levinson_solve(r, b), reps=2)
        durb_ms = _time_ms(lambda: durbin_yule_walker(r_full), reps=2)

        # Analytical FLOPs: Dense LU/Cholesky ~ (2/3) N^3 vs Levinson ~ 2 N^2
        flop_red = ((2.0 / 3.0) * (n**3)) / (2.0 * (n**2))
        # Working memory: Dense N^2 floats vs Levinson ~ 3 N floats
        mem_red = (n**2) / (3.0 * n)

        results[n] = ToeplitzBenchRow(
            n=n,
            durbin_err=durbin_res,
            levinson_err=levinson_err,
            max_abs_parcor=max_parcor,
            err_var_monotone=monotone,
            dense_ms=dense_ms,
            levinson_ms=lev_ms,
            durbin_ms=durb_ms,
            speedup_levinson_vs_dense=dense_ms / max(lev_ms, 1e-6),
            speedup_durbin_vs_dense=dense_ms / max(durb_ms, 1e-6),
            flop_reduction_dense_vs_levinson=flop_red,
            mem_reduction_dense_vs_levinson=mem_red,
        )

    return results


if __name__ == "__main__":
    print(
        f"{'N':>5} | {'DurbRes':>9} | {'LevErr':>9} | {'max|k|':>7} | "
        f"{'Dense(ms)':>9} | {'Lev(ms)':>8} | {'Durb(ms)':>8} | {'Speedup':>7} | {'FLOP_red':>8} | {'Mem_red':>7}"
    )
    for r in run_scaling_benchmark().values():
        print(
            f"{r.n:5d} | {r.durbin_err:9.2e} | {r.levinson_err:9.2e} | {r.max_abs_parcor:7.4f} | "
            f"{r.dense_ms:9.2f} | {r.levinson_ms:8.2f} | {r.durbin_ms:8.2f} | "
            f"{r.speedup_levinson_vs_dense:6.2f}x | {r.flop_reduction_dense_vs_levinson:7.1f}x | "
            f"{r.mem_reduction_dense_vs_levinson:6.1f}x"
        )
