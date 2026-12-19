# Falsification Graveyard: Rejected Naive Inverse-Update Designs (`Woodbury / Sherman-Morrison`)

---

## 1. `[NOT PROMISING]` Naive Full Matrix Re-Inversion (`np.linalg.inv(A + U @ C @ V)`)

- **Design:** Recompute the $N \times N$ LU factorization and full inverse from scratch on every rank-$k$ update (`2 N^3` FLOPs).
- **Failure Mode:** Cubic $O(N^3)$ scaling wastes $>99\%$ of compute re-inverting the unchanged $(N - k)$-dimensional subspace.
- **Exact Quantitative Failure (`breaks_at` all $N \ge 64, k \ll N$):**
  - At $N = 512, k = 1$: **`111.56 ms`** vs. Woodbury **`1.19 ms`** (**`93.75x`** slower wall-clock, **`170.4x`** more FLOPs).
  - At $N = 1024, k = 1$: **`136.13 ms`** vs. Woodbury **`5.27 ms`** (**`25.85x`** slower wall-clock, **`341.1x`** more FLOPs; **`511.5x`** more FLOPs vs. symmetric SPD Woodbury).
  - Online RLS stream ($N = 512$, 20 sequential rank-1 updates): **`1,907.71 ms`** vs. Woodbury **`84.38 ms`** (**`22.61x`** slower).

---

## 2. `[NOT PROMISING]` Woodbury Applied When Rank Approaches Full Dimension ($k \ge N / 4$)

- **Design:** Apply the general Woodbury formula when the update rank $k$ is no longer low-rank (e.g., $k = N / 4$ or $k = N / 2$).
- **Failure Mode:** General Woodbury costs $6 N^2 k + 4 N k^2 + 2 k^3$ FLOPs vs. $2 N^3$ for full LU inversion. By Lean Theorem 10 (`woodbury_exact_flop_dominance`), strict FLOP dominance holds for $6k \le N$; once $k = N / 3$, Woodbury exceeds $2 N^3$ (`2.52 N^3` FLOPs — **`1.26x` more FLOPs** than direct inversion) and at $k = N / 2$ costs **`4.25 N^3` FLOPs** (**`2.12x` slower**).
- **Threshold (`breaks_at` $k / N \ge 0.28$):** Always switch to direct LU/Cholesky factorization when $k \ge 0.25 N$.

---

## 3. `[NOT PROMISING]` Explicit Capacitance Matrix Inversion (`inv(K) @ Z`) Under Ill-Conditioned $C$

- **Design:** Form `K_inv = np.linalg.inv(np.linalg.inv(C) + V @ Y)` and multiply `K_inv @ Z` instead of solving the linear system `np.linalg.solve(K, Z)` (or using the $C$-free form when $C$ is singular/near-singular).
- **Failure Mode:** Explicitly inverting $C$ and $K$ squares the condition-number sensitivity when $C$ is ill-conditioned ($\kappa(C) \ge 10^{12}$) or singular ($\det(C) = 0$, where $C^{-1}$ does not exist even though $A + U C V$ is well-conditioned!).
- **Resolution:** Use `np.linalg.solve(K, Z)` for invertible $C$, and factor singular/semi-definite $C = L R$ into $U' = U L, V' = R V$ with $C' = I$ so `C^{-1}` is never formed.

---

## 4. `[NOT PROMISING]` Unchecked Subtraction Updates Near Singularity ($1 + v^T A^{-1} u \approx 0$)

- **Design:** Apply unconstrained negative rank-1 downdates ($A - u v^T$) without checking capacitance denominator $|1 + v^T A^{-1} u|$.
- **Failure Mode:** When $1 + v^T A^{-1} u \to 0$, $A + u v^T$ approaches singularity (`det(A + u v^T) = det(A) * (1 + v^T A^{-1} u)` by the matrix determinant lemma), causing catastrophic floating-point cancellation and loss of positive-definiteness in RLS/covariance trackers.
- **Resolution:** Monitor the capacitance determinant / minimum singular value of $K$ (or enforce SPD downdate damping / periodic Cholesky refactorization when $\sigma_{\min}(K) < 10^{-8}$).
