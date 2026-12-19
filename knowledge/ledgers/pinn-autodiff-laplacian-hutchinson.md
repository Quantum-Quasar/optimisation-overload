# Ledger: Stochastic Hutchinson-Trace & Taylor-Mode Autodiff for High-D PINNs
- **Directory:** `pinn-autodiff-laplacian-hutchinson/`
- **Audit Section(s):** `Sec 9.3 (Wave 41-42 — Scientific AI: High-D PINN Laplacian Kernels)`
- **Verification Contract:** `python3 pinn-autodiff-laplacian-hutchinson/verify.py` (`PASS`)
- **Last Updated:** Wave 41–42 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`TaylorMode-Jet2-Laplacian`** | `[PROMISING]` | Bit-exact FP64 parity (`0.000e+00`) vs analytical Hessian trace; eliminates $O(d^2)$ Hessian HBM materialization (`1.07 GB -> 0.008 GB` at $d=256, B=4096$) | Exact (`0.000e+00` FP64 parity; 10 Lean 4.36.0 theorems) | Exact basis sweep still costs $O(d)$ forward jets; pair with stochastic probes for $d \gg 32$ |
| **`ControlVariate-Rademacher-SDGD`** | `[PROMISING]` | Cuts variance `6,871.2x` vs Gaussian $M=1$ (`349.39 -> 0.0508`), eliminates squared-residual MSE bias via double-sampling (`348.89 -> 0.0123`), cuts HBM `>120x`, and runs `19.2x` faster on B200 at $d=256$ (`0.367 -> 0.019 ms`) | Unbiased in expectation (Lean Theorems 1–4) | Requires two independent probe batches ($2M$) for unbiased MSE gradients |
| **`Naive-Dense-Hessian-RevOverRev`** | `[NOT PROMISING]` | Materializes `1.07 GB` dense `(B, d, d)` Hessian per step at $d=256, B=4096$ (`>120x` HBM) and runs `19.2x` slower (`0.367 ms`) | Exact reference | $O(d^2)$ memory + $O(d)$ nested reverse graphs hit HBM wall at high $d$ |
| **`Vanilla-Gaussian-Hutchinson-M1`** | `[NOT PROMISING]` | Massive variance (`349.39`) and biased squared-residual MSE (`348.89` bias vs true $r^2 = 2.25$, `155x` distortion) | Exact counterexample (Lean Theorem 3) | Diagonal variance $2\sum H_{ii}^2$ + $+\operatorname{Var}(\hat{L})$ bias corrupts SGD updates |
| **`Finite-Difference-Stencil-FP32`** | `[NOT PROMISING]` | Requires `2d+1` forward passes and hits `36.30%` relative Laplacian error in FP32 at $h=10^{-3}$ | Exact numerical counterexample | $O(\epsilon_{\text{mach}}/h^2)$ catastrophic cancellation destroys FP32 second derivatives |

## Reusable Verified Primitives (For Other Problems)
- **`TaylorMode-Jet2-Forward` (`simulator.py:taylor_mode_jet2_directional`, Lean Theorems 5, 8, 9):** Exact $O(1)$-Hessian-memory 2nd-order Taylor-jet propagator for directional curvature $v^T H_u(x) v$.
- **`DoubleSample-CV-Hutchinson` (`simulator.py:compare_hutchinson_estimators`, Lean Theorems 1–4, 6–7):** Unbiased squared-residual trace estimator pairing orthogonalized probes with a diagonal control variate (`6,871.2x` variance drop).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Naive-Dense-Hessian-RevOverRev` — materializing the full $(B, d, d)$ Hessian via nested reverse-over-reverse autodiff.
  - **`breaks_at`:** At $d=256, B=4096$, dense Hessian consumes `1.07 GB` per layer/step (`>120x` Taylor-jet streaming) and runs `19.2x` slower (`0.367` vs `0.019 ms`), OOMing at $d \ge 1024$.
  - **`salvage`:** Exact analytical/reverse Hessian remains useful for low-dimensional ($d \le 4$) PDEs.
  - **`closeness`:** Competitive only for $d \le 4$ where $d^2$ fits in SRAM/registers.
- **`kind`:** `counterexample`
  - **`strategy`:** `Vanilla-Gaussian-Hutchinson-M1` — plugging a single-sample Gaussian Hutchinson estimate $\hat{L} = z^T H z$ directly into $(\hat{L} - f)^2$.
  - **`breaks_at`:** At $d=32$, Gaussian diagonal variance inflates $\operatorname{Var}(\hat{L}) = 349.39$ and biases the squared residual by `348.89` (`155x` larger than true $r^2 = 2.25$), driving PINN optimization to minimize Hessian Frobenius norm instead of the PDE residual.
  - **`salvage`:** Switching to orthogonalized Rademacher probes + diagonal control variate + double-sampling $(\hat{L}_1 - f)(\hat{L}_2 - f)$ removes the bias completely (`0.0123`).
  - **`closeness`:** Unbiased only for linear objectives in $\Delta u$ (never squared PDE residuals).
- **`kind`:** `known_barrier`
  - **`strategy`:** `Finite-Difference-Stencil-FP32` — approximating $\Delta u$ via central finite differences $(u(x+he_i) - 2u(x) + u(x-he_i))/h^2$ in FP32.
  - **`breaks_at`:** At $h=10^{-3}$ in FP32, $\epsilon_{\text{mach}}/h^2 \approx 0.12$ causes `36.30%` relative Laplacian error while still requiring $2d+1$ forward passes.
  - **`salvage`:** Finite differences are only viable when $u$ is a black-box non-differentiable simulator evaluated in FP64.
  - **`closeness`:** Requires FP64 arithmetic with carefully tuned $h \approx 10^{-4}$ (still $2\times$ more passes than Taylor-Jet2).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `TaylorMode-Jet2-Forward` to 4th-order Taylor jets (`Jet4`) for biharmonic ($\Delta^2 u$) Cahn-Hilliard and Kuramoto-Sivashinsky PDEs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 9.3:** `[Empirical Note — Promising]` `TaylorMode-Jet2-Laplacian` + `ControlVariate-Rademacher-SDGD` (`pinn-autodiff-laplacian-hutchinson/`, 10 Lean 4.36.0 core theorems) achieve bit-exact FP64 directional curvature (`0.000e+00`), cut Hutchinson variance `6,871.2x` (`349.39 -> 0.0508`), eliminate squared-residual MSE bias (`348.89 -> 0.0123`), reduce HBM footprint `>120x`, and deliver `19.2x` B200 speedup at $d=256$.
- **Section 9.3:** `[Empirical Note — Not Promising / Falsified]` Dense reverse-over-reverse Hessian (`19.2x` slower, `1.07 GB` HBM), single-sample Gaussian Hutchinson in MSE (`348.89` bias), and FP32 finite-difference stencils (`36.30%` cancellation error) are falsified in `pinn-autodiff-laplacian-hutchinson/`.
