# Formal Proofs: `batch-size-critical-noise-scale`

All 9 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, 0 `sorry`, 0 custom axioms) in `batch-size-critical-noise-scale/proofs.lean`.

## 1. McCandlish Critical Batch Size & Sample-Efficiency Cliff
Under the McCandlish et al. (2018) trade-off $(S/S_{\min} - 1)(E/E_{\min} - 1) = 1$ governed by $B_{\text{noise}} = \text{tr}(\Sigma) / \|G\|^2$:
- **Exact Factor-2 Symmetry (`critical_batch_exact_factor_two`, `mccandlish_tradeoff_product`):** At $B = B_{\text{noise}}$, both steps and total examples are exactly $2\times$ their theoretical minima ($S = 2 S_{\min}, E = 2 E_{\min}$).
- **Sample-Efficiency Cliff (`past_cliff_9x_token_waste`):** When $B \ge 8 B_{\text{noise}}$, total tokens satisfy $E / E_{\min} = 1 + B / B_{\text{noise}} \ge 9$, burning compute with diminishing step reduction (`18,432` examples for `MegaBatch-Past-Cliff` vs `2,528` for Algo 1 = **7.29x waste**).
- **Throughput Starvation (`below_cliff_9x_step_explosion`, `larger_batch_amortizes_comm_latency`):** When $8 B \le B_{\text{noise}}$, sequential steps explode ($\ge 9 S_{\min}$) while fixed communication/launch latency $c > 0$ is unamortized (`2.7555 s` for `TinyBatch` vs `0.2768 s` for Algo 2 = **9.95x slower**).

## 2. Exact Two-Scale Online GNS Estimator & Controller Safety
- **Zero-Overhead Noise Cancellation (`two_scale_gns_cancels_noise`, `two_scale_gns_recovers_variance`):** Splitting each batch $B$ into two halves $B/2$ yields $\|G_{B/2}\|^2$ and $\|G_B\|^2$ at zero extra backward compute; the linear combination $2\|G_B\|^2 - \|G_{B/2}\|^2$ cancels $\text{tr}(\Sigma)$ identically in expectation, while $\|G_{B/2}\|^2 - \|G_B\|^2$ isolates $\text{tr}(\Sigma)/B$.
- **Monotonicity & Clamping Safety (`dynamic_batch_monotone_in_gns`, `controller_clamping_bounds`):** As $B_{\text{noise}}(t)$ grows during training, the dynamic controller scales $B(t)$ monotonically while strictly respecting $[B_{\min}, B_{\max}]$.
