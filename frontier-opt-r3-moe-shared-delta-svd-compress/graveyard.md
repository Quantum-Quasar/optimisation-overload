# Graveyard: Rejected Naive MoE Factorization Designs

Four naive designs evaluated and quantitatively rejected during development of `SharedBase-DeltaSVD`.

## 1. Unscaled Shared Base Under Non-Unit Routing Gates (`assume_unit_gate_sum=True` on Sigmoid Routing)
- **Design:** Always compute `x @ W_base + sum_{e in top-k} g_e ((x @ U_e) @ V_e^T)` without multiplying `x @ W_base` by `s = sum_{e in top-k} g_e`.
- **Why it fails:** While exact for top-$k$ softmax routing ($\sum_e g_e = 1$, Theorem 2), modern routers using sigmoid gating (e.g., DeepSeek-V3 style unnormalized top-$k$ affinity scores) or noisy top-$k$ with $\sum_e g_e \neq 1$ break distributive factoring.
- **Quantitative failure (`sim.py`, $E=16, k=4, d=128, r=16$):**
  - Proper scaled factoring (`s * (x @ W_base) + ...`): `max_abs_err = 9.77e-15` (exact FP64).
  - Unscaled bug (`(x @ W_base) + ...`): `max_abs_err = 8.284`, **`rel_l2_err = 59.51%`** — complete output corruption.

## 2. Over-Large Delta Rank Violating the FLOP/HBM Crossover (`r >= r_max`)
- **Design:** Choose a high delta rank $r$ (e.g., $r = 1280$ at $d_{\text{in}} = d_{\text{out}} = 4096, k = 2$) to maximize per-expert expressivity while keeping the shared-base architecture.
- **Why it fails:** Theorem 5 & Theorem 6 prove that factored top-$k$ MoE beats dense MoE in FLOPs and active decode HBM traffic **if and only if** $k r (d_{\text{in}} + d_{\text{out}}) < (k - 1) d_{\text{in}} d_{\text{out}}$, i.e., $r < r_{\max} = \frac{(k-1) d_{\text{in}} d_{\text{out}}}{k (d_{\text{in}} + d_{\text{out}})}$. For $k=2, d=4096$, $r_{\max} = 1024$.
- **Quantitative failure (`sim.py`, $E=16, k=2, d=4096, r=1280$):**
  - FLOP reduction: **`-12.50%`** (slower than dense, `0.889x` speedup).
  - Active decode HBM bandwidth: **`72.0 MB` vs `64.0 MB` dense** (`-12.50%` regression), even though total parameter compression is still `1.455x`.

## 3. Naive Independent Per-Expert SVD (No Shared-Base Subtraction)
- **Design:** Compress each expert matrix independently via truncated rank-$r$ SVD ($W_e \approx U_e V_e^\top$) without extracting $W_{\text{base}}$.
- **Why it fails:** Pretrained/upcycled MoE experts share a high-energy, full-rank common subspace $W_{\text{shared}}$. Independent low-rank SVD wastes all $r$ singular components trying to reconstruct the full-rank shared base instead of the low-rank task specialization $\Delta_e = W_e - W_{\text{base}}$.
- **Quantitative failure (`sim.py`, $E=16, k=4, d=256$, correlated experts with true delta rank 16):**
  - At $r=16$: Naive Independent SVD suffers **`83.40%` relative Frobenius error**, **`84.61%` output rel-L2 error**, and **`0.549` cosine similarity**.
  - At the exact same delta rank $r=16$, `SharedBase-DeltaSVD` achieves **`9.40%` relative Frobenius error**, **`9.34%` output rel-L2 error**, and **`0.9957` cosine similarity** (an **8.9×** error reduction) while still delivering **5.333×** parameter compression and **62.50%** FLOP/HBM reduction.

## 4. Arbitrary Anchor Expert as Shared Base (`W_base = W_0` Instead of Mean Base)
- **Design:** Avoid computing the cross-expert mean and simply set $W_{\text{base}} = W_0$, factoring $\Delta_e = W_e - W_0$ for $e \ge 1$.
- **Why it fails:** By Theorem 10 (`mean_base_minimizes_frobenius_two`), the empirical mean $\bar{W} = \frac{1}{E}\sum_e W_e$ uniquely minimizes total residual energy $\sum_e \|W_e - W_{\text{base}}\|_F^2$. Anchoring on $W_0$ injects $-\Delta_0$ into every other expert's delta, inflating residual Frobenius norm by up to $\sqrt{2}\times$ and doubling truncated error in the practical low-rank regime $r \le r_{\text{true}}$.
- **Quantitative failure (`sim.py`, $E=16, k=4, d=256$):**
  - At $r=8$: `W_base = W_0` yields `27.07%` Frobenius error and `22.13%` output rel-L2 error vs `15.94%` and `11.84%` for mean base (**1.87×** worse output error).
  - At $r=16$: `W_base = W_0` yields `17.56%` Frobenius error and `13.91%` output rel-L2 error vs `9.40%` and `9.34%` for mean base (**1.87×** worse Frobenius error).
