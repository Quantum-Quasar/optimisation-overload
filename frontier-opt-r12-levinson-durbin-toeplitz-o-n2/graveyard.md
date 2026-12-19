# Graveyard — Rejected & Broken Toeplitz Solver Approaches

Every failure mode below was verified directly in `sim.py` (`seed = 42`) and formally bounded in `proofs.lean`.

## 1. `[NOT PROMISING]` Naive Dense `O(N^3)` LU / Cholesky Factorization (`np.linalg.solve`)
- **Idea:** Materialize the full $N \times N$ symmetric Toeplitz matrix $T_{ij} = r_{|i-j|}$ and call a general dense solver.
- **Why it fails:** Ignores shift-invariance and persymmetry ($J T J = T$), wasting $\frac{2}{3} N^3$ FLOPs and $O(N^2)$ memory when the entire system is uniquely determined by $N$ scalars `r[0..N-1]`.
- **`breaks_at`:** Asymptotically dominated for all **$N \ge 4$** (`levinson_flop_dominance_over_dense` in `proofs.lean`) and visibly crushed on CPU past $N \ge 512$:
  - `N = 512`: `16.58 ms` vs. Levinson `7.03 ms` (`2.36×` slower, `170.7×` more FLOPs & memory).
  - `N = 1024`: `76.96 ms` vs. Levinson `19.36 ms` (`3.98×` slower, `341.3×` more FLOPs & memory).
  - `N = 2048`: `348.94 ms` vs. Levinson `20.38 ms` (**`17.12×` slower**, **`682.7×`** more FLOPs & memory).

## 2. `[NOT PROMISING]` Unpivoted Levinson-Durbin on Non-SPD Toeplitz Systems with Singular Principal Submatrices
- **Idea:** Apply classical Levinson-Durbin directly to an indefinite or rank-deficient Toeplitz matrix without look-ahead pivoting.
- **Why it fails:** When any leading principal submatrix $T_m$ is singular (e.g., `r = [1.0, 1.0, 0.5, 0.2]`, where $T_2 = \begin{bmatrix}1 & 1 \\ 1 & 1\end{bmatrix}$ gives $k_1 = -1$), the prediction-error variance hits $E_m = E_{m-1}(1 - k_m^2) = 0$, causing immediate division-by-zero breakdown (even if the full $T_N$ is nonsingular!).
- **`breaks_at`:** Breaks immediately whenever any **$|k_m| = 1$** (violating the Schur-Cohn condition `|k_m| < 1` proved in `durbin_error_strictly_positive`): raises `ZeroDivisionError` at step `m = 1` on `r = [1.0, 1.0, 0.5, 0.2]`.

## 3. `[NOT PROMISING]` Forgetting Persymmetry Index Reversal `J` (`a[:m]` instead of `a[m-1::-1]`)
- **Idea:** Update order-$m$ prediction vector $a$ and general solution $x$ using unreversed $a$ instead of the exchange-reversed $J a = a[::-1]$.
- **Why it fails:** The Levinson cancellation $T_m (J a) + r_{m:1} = J(T_m a + r_{1:m}) = 0$ relies strictly on persymmetry $J T_m J = T_m$ (`toeplitz_persymmetric` in `proofs.lean`). Omitting `J` breaks cancellation on every step $m \ge 2$, corrupting both $a^{(m)}$ and $x^{(m+1)}$.
- **`breaks_at`:** Breaks at **$N \ge 3$**: on `N = 64`, `levinson_solve_broken_no_reversal` yields a massive residual **`> 0.1`** vs. **`6.22e-15`** for exact persymmetric Levinson.
