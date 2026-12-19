# Graveyard: Rejected & Naive Kernel Attention Designs

All failure modes below are quantitatively reproduced by `sim.py` and asserted in `test_nystrom_attn.py` / `verify.py`.

---

## 1. `[NOT PROMISING]` Uniform / Strided Landmark Selection on Clustered + Needle Tokens
- **Idea:** Pick $m$ landmarks via uniform striding `np.linspace(0, N-1, m)` (or uniform random sampling) to avoid running Pivoted Cholesky.
- **Exact Failure Mode (`breaks_at`):**
  On $N = 1024$ tokens with 8 dense semantic clusters + 12 rare needle/outlier tokens, uniform striding misses the rare outlier tokens even at $m = 64$. Because those tokens have near-zero kernel similarity to the background clusters, their attention output rows collapse, stalling relative output error at **`6.706e-01` (67.1% error!)** from $m=16$ all the way to $m=64$.
- **Fix:** Matrix-free Pivoted Cholesky greedily selects the maximum residual diagonal $p_t = \arg\max_i d_i$, capturing all 12 outlier modes + all 8 clusters by $m = 24$ and achieving **`1.580e-02` error at $m=64$ (`42.5x` error reduction)**.

---

## 2. `[NOT PROMISING]` Unscaled Newton-Schulz Pseudoinverse (`scale=False`)
- **Idea:** Initialize $Z_0 = I$ directly in $Z_{k+1} = Z_k (2 I - W Z_k)$ without normalizing by $\|W\|_F^2$.
- **Exact Failure Mode (`breaks_at`):**
  Because the residual evolves as $r_{k+1} = r_k^2$ where $r_0 = 1 - \sigma(W Z_0)$, convergence requires $|1 - \sigma(W Z_0)| < 1 \iff 0 < \sigma(W Z_0) < 2$.
  - $\sigma_{\max}(W) \le 1.9$: converges.
  - **$\sigma_{\max}(W) \ge 2.0$** (verified at `2.05` and `4.0`): $|r_0| > 1$ triggers super-exponential blowup to `inf`/`NaN` within 6 iterations.
- **Fix:** Initialize $Z_0 = W^\top / \|W\|_F^2$, guaranteeing $\sigma_{\max}(W Z_0) = \sigma_{\max}(W)^2 / \|W\|_F^2 \le 1 < 2$ unconditionally.

---

## 3. `[NOT PROMISING]` Hard-Truncated Low-Iteration Pseudoinverse ($K \le 8$)
- **Idea:** Cap Newton-Schulz pseudoinverse at $K = 4$ or $K = 8$ iterations to minimize $O(m^3)$ GEMMs.
- **Exact Failure Mode (`breaks_at`):**
  On the $m = 32$ pivoted landmark Gram matrix $W$, truncating at $K = 4$ leaves **`97.8%` relative error (`9.78e-01`)** and $K = 8$ still leaves **`81.5%` error (`8.15e-01`)** because the smallest eigenvalues of $W$ are still in the linear-doubling warm-up phase. Running to $K = 20$ enters the quadratic-convergence cliff and hits **`1.66e-15` (machine precision)**.
- **Fix:** Gate termination on the Moore-Penrose residual $\|W Z W - W\|_F / \|W\|_F < 10^{-12}$, which completes in ~20 tiny $m \times m$ GEMMs.

---

## 4. `[NOT PROMISING]` Naive Materialized $N \times N$ Attention Matrix
- **Idea:** Compute and store the full $N \times N$ kernel matrix $K$ directly.
- **Exact Failure Mode (`breaks_at`):**
  Memory grows as $8 N^2$ bytes (FP64): `128.00 MB` at $N=4096$ (`1,402.4 ms` on CPU vs `32.2 ms` for Pivoted Nyström — **`43.6x` slower**), `512.00 MB` at $N=8192$ (`127.0x` more memory than Nyström's `4.03 MB`), and `128 GB` per head at $N = 131072$ (instant GPU OOM).
- **Fix:** Never materialize $K \in \mathbb{R}^{N \times N}$; evaluate single columns during Pivoted Cholesky and apply $C (W^+ (C^\top V))$ in $O(N m d + m^3)$ FLOPs and $O(N m)$ memory.
