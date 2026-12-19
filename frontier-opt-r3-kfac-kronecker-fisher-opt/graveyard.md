# Graveyard: Rejected & Naive Second-Order Preconditioning Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_kfac_kronecker.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Unscaled Coupled Newton-Schulz (`scale=False`)
- **Idea:** Run coupled Newton-Schulz $T_k = \frac{1}{2}(3I - Z_k Y_k)$, $Y_{k+1} = Y_k T_k$, $Z_{k+1} = T_k Z_k$ directly on the unnormalized empirical Fisher factor $M$ to save the Frobenius norm reduction $\|M\|_F$.
- **Exact Failure Mode (`breaks_at`):**
  The scalar map $f(x) = \frac{1}{4} x (3 - x)^2$ has three distinct failure regimes outside $(0, 3)$:
  - $\lambda_{\max}(M) = 3.0$: **Zero-matrix collapse** ($T_0 = 0 \implies Z_k = 0$ forever, residual stalls at $1.0$).
  - $\lambda_{\max}(M) \in (3, 5)$ (e.g. `4.0`): **Sign-flip catastrophe** ($T_0 < 0 \implies Z_k \to -M^{-1/2}$). Worse than divergence: the residual $\|I - Z_k Y_k\|_F \to 0$ silently while the preconditioner flips the sign along that eigenmode, converting gradient descent into **gradient ascent**.
  - $\lambda_{\max}(M) > 5.0$ (e.g. `5.5`): **Super-exponential blowup** to `inf`/`NaN` within 5 iterations.
- **Fix:** Normalize $M_0 = M / \|M\|_F$ so $\lambda(M_0) \in (0, 1]$, strictly inside the monotone quadratic convergence basin, and rescale $M^{-1/2} = \|M\|_F^{-1/2} Z_k$.

---

## 2. `[NOT PROMISING]` Materialized Full Kronecker Fisher (`np.kron(A, B)`)
- **Idea:** Materialize $F = A \otimes B \in \mathbb{R}^{d^2 \times d^2}$ and apply standard Cholesky or `eigh` to avoid deriving Kronecker-vectorization algebra.
- **Exact Failure Mode (`breaks_at`):**
  - Memory scales as $8 d^4$ bytes (FP64): `762.94 MB` at $d=100$, **`32.00 GB`** at $d=256$ (single layer exceeds an entire V100/A10 GPU!), `512 GB` at $d=512$, and `8.0 TB` at $d=1024$.
  - FLOPs scale as $O(d^6)$: at $d=256$, materialized K-FAC requires **`1,198,537.1x`** more FLOPs than factored `cho_solve`, and materialized `eigh` requires **`943,718.4x`** more FLOPs than Coupled Newton-Schulz.
- **Fix:** Never form $A \otimes B$; apply `(A ⊗ B)^{-1} vec(G) = vec(B^{-1} G A^{-1})` directly in $O(d^3)$ FLOPs and $O(d^2)$ memory.

---

## 3. `[NOT PROMISING]` Undamped Rank-1 / Mini-Batch Empirical Fisher ($\lambda = 0$)
- **Idea:** Invert the raw unregularized activation outer product $A = \frac{1}{N} X X^T$ without Tikhonov damping $\lambda I$ to stay "unbiased."
- **Exact Failure Mode (`breaks_at`):**
  Whenever batch size $N < d$ (or a single sample $N = 1$, where $\operatorname{rank}(x x^T) = 1$), $A$ is rank-deficient ($\kappa(A) = \infty$), causing immediate `LinAlgError` in Cholesky factorization and zero-eigenvalue blowup in $A^{-1/2}$.
- **Fix:** Apply Tikhonov damping $A_\lambda = A + \lambda I$, $B_\lambda = B + \lambda I$ ($\lambda > 0$), guaranteeing strict SPD factors with bounded condition number $\kappa \le 1 + \|A\|_2 / \lambda$.

---

## 4. `[NOT PROMISING]` Hard-Truncated Low-Iteration Newton-Schulz ($K \le 4$)
- **Idea:** Cap Coupled Newton-Schulz at $K = 4$ iterations unconditionally to minimize GEMM count.
- **Exact Failure Mode (`breaks_at`):**
  At $d = 32$ with realistic decaying Fisher spectra ($\lambda_{\text{damp}} = 0.05$), $K = 4$ leaves a massive preconditioner error of **`1.38e+01`** (completely distorting the update direction). Because convergence is quadratic once near the basin, running just $K = 8$ drops error to `1.34e-04`, and $K = 12$ reaches machine precision **`1.72e-13`** (an 11-order-of-magnitude gain for only 8 extra GEMMs).
- **Fix:** Use residual-gated stopping ($\|I - Z_k Y_k\|_F < \text{tol}$), which terminates automatically in `10–13` iterations across `d = 8..256`.
