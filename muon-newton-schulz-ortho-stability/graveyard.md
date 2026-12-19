# Falsification Graveyard: Rejected Newton-Schulz Orthogonalization Designs

Every rejected design below was empirically tested in `sim.py` and verified in `verify.py` / `test_ns5_muon.py`. Do not revive these approaches without changing their exact `breaks_at` threshold.

---

## 1. Unnormalized Newton-Schulz Iteration (`unnormalized_ns`, skipping $\|G\|_F$ Pre-Normalization)
- **`kind`:** `counterexample`
- **`strategy`:** Apply Muon quintic `(3.4445, -4.7750, 2.0315)` or Cubic NS directly to raw momentum matrices $G$ without dividing by $\|G\|_F + \varepsilon$ to save a Frobenius norm reduction.
- **`breaks_at`:** Diverges immediately whenever $\sigma_{\max}(G) > \sqrt{3} \approx 1.732$ (proved in Lean 4 Theorem 8 for $s \ge 3$). At `scale = 10.0`, **100% of condition numbers** $\kappa \in \{10, 10^2, 10^3, 10^4, 10^5\}$ explode to **`Inf / NaN`** within 5 steps.
- **`salvage`:** Single-pass Frobenius pre-normalization $X_0 = G / (\|G\|_F + 10^{-7})$ guarantees $\sigma_{\max}(X_0) \le 1 < \sqrt{3}$ identically (Lean 4 Theorem 7) at negligible $O(mn)$ cost.
- **`closeness`:** Never skip pre-normalization unless spectral norm $\sigma_{\max}(G) \le 1$ is enforced by construction.

## 2. Standard 5-Step Cubic Newton-Schulz (`cubic_ns_fp32`, $p_3(\sigma) = 1.5\sigma - 0.5\sigma^3$)
- **`kind`:** `known_barrier`
- **`strategy`:** Use classic cubic Newton-Schulz (1 GEMM pair fewer per step than quintic) for 5 iterations on ill-conditioned Transformer momentum matrices.
- **`breaks_at`:** Because origin slope is only $p_3'(0) = 1.5$ ($1.5^5 = 7.59\times$ amplification vs Muon's $3.4445^5 = 485\times$, a **`63.9x` deficit**), Cubic NS fails to lift small singular values even at $\kappa = 10$ (`57.8%` in `[0.5, 1.25]`, `PolarErr = 0.4839`). At $\kappa = 10^3$, only **`26.6%`** of singular values reach the band (`SV_median = 0.1064`, `PolarErr = 0.7837`); at $\kappa = 10^5$, it collapses to **`18.8%`** (`SV_median = 0.0133`, `PolarErr = 0.8637`).
- **`salvage`:** Exact fixed point at $\sigma = 1$ with quadratic convergence near $1$ (Lean 4 Theorems 1 & 3).
- **`closeness`:** Requires `15–25` iterations to match 5-step `NS5-MuonOrtho` on $\kappa = 10^3\text{--}10^5$ (`3x–5x` more wall-clock GEMMs).

## 3. Unscaled FP16 Intermediate Arithmetic (`fp16_ns5_unscaled`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Run Quintic Newton-Schulz intermediate GEMMs ($A = X X^T, A^2$) in IEEE FP16 (`max = 65,504`, 5-bit exponent) instead of BF16 (8-bit exponent, `max = 3.39e38`) to exploit FP16 Tensor Cores.
- **`breaks_at`:** FP16's narrow exponent range overflows `65,504` on $A^2 = (X X^T)^2$ whenever $\|X\|_2 > 4.0$ (since $\sigma^4$ grows quartically!) — exploding to **`Inf / NaN` across 100% of tested $\kappa \in \{10 \dots 10^5\}$**. Even with Frobenius normalization, small singular values below $2^{-14} \approx 6.1\times 10^{-5}$ underflow FP16 normal range in $A^2$.
- **`salvage`:** BF16 delivers the exact same **`2.0x` bandwidth halving** vs FP32 (Lean 4 Theorem 10) while retaining FP32's 8-bit exponent range, keeping BF16-vs-FP32 drift at **`1.71%` ($\kappa=10$) – `2.95%` ($\kappa=100$)** with zero overflows across $\kappa = 10\text{--}10^5$.
- **`closeness`:** FP16 is viable only with explicit per-step dynamic loss/norm scaling and $\kappa < 10^2$.

## 4. Exact-Taylor Quintic NS (`exact_quintic_fp32`, `(1.875, -1.25, 0.375)`) Without Muon Slope Acceleration
- **`kind`:** `regime_inversion`
- **`strategy`:** Use the textbook exact-Taylor quintic polynomial `(15/8, -10/8, 3/8)` for all 5 iterations to maintain exact fixed-point convergence to $\sigma = 1$.
- **`breaks_at`:** Despite cubic local convergence near $\sigma = 1$ (Lean 4 Theorem 4), its origin slope `1.875` ($1.875^5 = 23.2\times$) is `20.9x` weaker than Muon's `3.4445` ($485\times$). Above $\kappa = 10^2$, it drops to **`59.4%` in-band** (`PolarErr = 0.5094` vs Muon `100.0%` / `0.1949`), **`42.2%`** at $\kappa = 10^3$, and **`28.1%`** at $\kappa = 10^5$ (`SV_median = 0.0407` vs Muon `0.6825`).
- **`salvage`:** Using 1 step of Exact Quintic **as a final step-5 polish** after 4 Muon steps (`ns5_muon_polish_bf16`) combines Muon's rapid lift with cubic local convergence, cutting polar error by **`6.9x`** at $\kappa = 10$ (`0.1954 -> 0.0283`) and **`3.7x`** at $\kappa = 100$ (`0.1949 -> 0.0528`) at the exact same 5-step FLOP cost!
- **`closeness`:** Pure Exact Quintic wins only when matrices are already well-conditioned ($\kappa \le 10$).
