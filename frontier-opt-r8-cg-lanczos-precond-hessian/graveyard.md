# Graveyard — Rejected & Failed Second-Order Newton Solver Designs

Each entry documents a concrete failure mode quantified against **Matrix-Free Jacobi-Preconditioned HVP-CG (PCG)** and **Steihaug-CG** on regularized neural-like Hessian systems (`H = diag(1..2500) + U diag(w) U^T`, `rank = 32`).

---

## 1. `[NOT PROMISING]` Explicit Dense Hessian Assembly + Cholesky Factorization (`O(d^2)` RAM, `O(d^3)` FLOPs)

- **Design:** Materialize the full Hessian `H ∈ R^{d × d}` and factorize `H = L L^T` via dense Cholesky.
- **Why it fails:** Memory scales quadratically (`2 * 8 * d^2` bytes for `H` and `L` in FP64) and compute scales cubically (`O(d^3)`). Even at tiny `d = 2,048`, dense Cholesky already consumes **64 MB** and **1,190.3 ms** vs PCG's **96 KB** and **2.23 ms** (**682.7×** memory blowup, **534.1×** slowdown).
- **Quantitative `breaks_at` threshold:** Breaks immediately at moderate neural scales:
  - At `d = 100,000` (a single tiny MLP layer), `H` + `L` requires **160 GB** of FP64 RAM (instant OOM on an 80 GB H100 GPU) and `~3.3 × 10^14` FLOPs!
  - At `d = 10,000,000` (10M parameters), dense Hessian assembly requires **1.6 PB** of RAM — physically impossible on any cluster, whereas matrix-free PCG uses **`480 MB`** (`6 * d * 8` bytes).

---

## 2. `[NOT PROMISING]` Unpreconditioned Matrix-Free CG on High-`κ` Multi-Scale Spectra

- **Design:** Run standard matrix-free HVP-CG directly on `H x = g` without diagonal/Jacobi preconditioning when layer or feature curvature scales span `3–4` orders of magnitude (`κ(H) ≈ 1,500`).
- **Why it fails:** CG iteration complexity scales as `O(sqrt(κ(H)) * log(1/ε))`. Without preconditioning, extreme diagonal curvature heterogeneity drags out Krylov convergence and wastes hundreds of expensive backward-pass HVPs.
- **Quantitative `breaks_at` threshold:** Breaks when `κ(H) >= 1,000` with diagonal scale heterogeneity:
  - At `d = 1,024`, unpreconditioned CG requires **600 iterations** (`21.71 ms`) vs Jacobi-PCG's **75 iterations** (`1.39 ms`) — an **8.00×** Krylov iteration penalty (`κ = 1,452.7 → 120.6`).
  - At `d = 2,048`, unpreconditioned CG requires **636 iterations** (`17.53 ms`) vs Jacobi-PCG's **70 iterations** (`2.23 ms`) — a **9.09×** iteration penalty (`κ = 1,528.5 → 107.6`).

---

## 3. `[NOT PROMISING]` Standard (Untruncated) CG on Non-Convex / Indefinite Neural Hessians

- **Design:** Apply standard SPD Conjugate Gradient (`α_k = r_k^T r_k / (p_k^T H p_k)`) directly to a non-convex neural loss landscape containing saddle points or negative eigenvalues (`λ_min < 0`).
- **Why it fails:** As soon as CG encounters a direction with `p_k^T H p_k <= 0`, dividing by `p_k^T H p_k` either produces a **negative step `α_k < 0`** (moving *uphill* toward a saddle/maximum!) or explodes via division-by-zero (`NaN`/`Inf`).
- **Quantitative `breaks_at` threshold:** Breaks immediately at the first negative curvature direction (`p^T H p <= 0`, `λ_min < 0`). On our `d = 256` indefinite test system (`make_indefinite_system`), negative curvature triggers on **iteration 2**. Standard CG aborts or ascends, whereas **Steihaug-CG** (`steihaug_cg_trust_region`, formally justified by `steihaug_negative_curvature_descent` in `proofs.lean`) truncates cleanly to the trust-region boundary (`||x|| = 5.0`) and achieves strict quadratic model descent **`Q(x) = -297.74`** (`< 0`).
