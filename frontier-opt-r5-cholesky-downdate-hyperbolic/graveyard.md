# Graveyard: Rejected Naive Cholesky Update/Downdate Designs (`frontier-opt-r5-cholesky-downdate-hyperbolic`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds (`sim.py`, FP64).

## 1. Full $O(N^3 / 3)$ Cholesky Refactorization Inside Sliding-Window Loops
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Recompute `np.linalg.cholesky(A ± x x^T)` from scratch on every online Kalman / GP / sliding-window covariance step.
- **`breaks_at`:** Performs `N^3 / 3` FLOPs vs `2 N^2` (`N/6×` excess work — Lean 4 Theorems 9 & 10). At `N = 512`, burns **`44.739M`** vs **`0.524M`** FLOPs (`85.33×` waste); at `N = 1024`, burns **`357.914M`** vs **`2.097M`** FLOPs (**`170.67×` waste**), and is **`2.60×`** slower in wall time even against an uncompiled Python loop!
- **`salvage`:** Full `np.linalg.cholesky` is needed only once at initialization or as a periodic re-orthogonalization fallback after near-singular downdates.
- **`closeness`:** Beats uncompiled Python loops only at tiny sizes (`N <= 128`) where LAPACK C dispatch beats Python interpreter overhead.

## 2. Unguarded Hyperbolic Downdate Without SPD Pivot Check (`L_kk^2 - x_k^2 <= 0`)
- **`kind`:** `counterexample`
- **`strategy`:** Compute `r = sqrt(lkk^2 - vk^2)` directly without checking `diff > eps * lkk^2`.
- **`breaks_at`:** Any non-SPD downdate (`||L^{-1} x||_2 >= 1`, e.g., `x = 3 * 1` on `N=64` SPD matrix) produces `diff <= 0`, raising `ValueError: math domain error` / silent `NaN` corruption across all downstream columns. Formalized in Lean 4 Theorem 8 (`0 < l^2 - x^2 ↔ x^2 < l^2`).
- **`salvage`:** Guarding every pivot with `diff <= eps * lkk * lkk` cleanly raises `NonPositiveDefiniteError` before corrupting `L`.
- **`closeness`:** Safe only when `||L^{-1} x||_2 < 1` is guaranteed analytically (e.g., exact removal of a previously added rank-1 outer product `x x^T`).

## 3. Hyperbolic Downdate Near the Singularity Boundary (`||L^{-1} x||_2 → 1^-`)
- **`kind`:** `known_barrier`
- **`strategy`:** Apply hyperbolic rotations `ch = lkk / r, sh = vk / r` when `A - x x^T` is nearly singular (`||L^{-1} x||_2 = sqrt(1 - 1e-12)`).
- **`breaks_at`:** Hyperbolic rotation norms `ch, sh ≈ 10^6` are non-orthogonal (`ch^2 + sh^2 >> 1`), amplifying roundoff error by `~10^4×` (`4.275e-11` vs `2.96e-15` at `N = 64`), whereas orthogonal Givens updates have `c^2 + s^2 = 1` (Lean 4 Theorem 3) and never amplify error.
- **`salvage`:** Monitor `max(ch)` during downdates; if `ch > 1e4`, trigger a one-time exact orthogonal refactorization (or mixed Chambers/Stewart downdate).
- **`closeness`:** Machine-precision accurate (`< 1e-13`) whenever `||L^{-1} x||_2 <= 0.999` (`ch <= 22`).

## 4. Uncompiled Python Loop Dispatch at Tiny Matrix Sizes (`N <= 128`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Expect immediate Python wall-time speedup over C/LAPACK `np.linalg.cholesky` at `N = 64..128` via a pure-Python `for k in range(n)` loop.
- **`breaks_at`:** At `N = 64`, despite `10.67×` fewer FLOPs (`0.087M -> 0.008M`), Python per-iteration slice overhead yields **`0.09×`** wall-clock speed (`0.80×` at `N = 128`); wall-clock crossover into `> 1×` speedup occurs at **`N >= 256`** (`1.35×` @ 256, `2.38×` @ 512, `2.60×` @ 1024).
- **`salvage`:** Compiling the exact same `O(N^2)` Givens/hyperbolic inner loop in C/Cython/Numba or BLAS `drot` unlocks the full `10.67×–170.67×` speedup down to `N = 16`.
- **`closeness`:** Pure-Python NumPy beats LAPACK outright for `N >= 256`.
