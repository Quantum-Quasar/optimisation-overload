# Ledger: Error-Feedback PowerSGD v2 + Top-K Sparsification for 100GbE WAN Training
- **Directory:** `async-grad-compress-powersgd-v2/`
- **Audit Section(s):** `Wave 36 — Geo-Distributed 100GbE WAN Gradient Compression`
- **Verification Contract:** `python3 async-grad-compress-powersgd-v2/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `A1: EF21-PowerSGD-v2-HybridTopK` | `[PROMISING]` | **56.14x** compression; **8.39x** faster than F1 (42.64% MFU); matches exact GD (`7.7150` vs `7.7145`), $\delta=0.474$ vs `0.321` | Approx compressor; exact EF conservation (`2.84e-13`) | Requires $r \ge 8$ and $0.5\%$ residual Top-$K$ for outlier spikes |
| `A2: Async-Pipelined-Delayed-EF-WAN` | `[PROMISING]` | **156.91 ms** step (**15.04x** vs F1, **1.79x** vs A1); **76.48% MFU** on 100GbE WAN; convergent (`10.5876` loss) | Bounded staleness $\tau=1$ | Breaks if staleness $\tau > 8$ or step size is not staleness-damped |
| `F1: Uncompressed FP16 WAN AllReduce` | `[NOT PROMISING]` | **2360.0 ms** step (`2240 ms` comm vs `120 ms` compute); **5.08% MFU** | Yes | Bandwidth wall on 100GbE (12.5 GB/s) for 14 GB FP16 gradients |
| `F2: Memoryless PowerSGD (No EF)` | `[NOT PROMISING]` | Stalls at **63.1715** loss (**8.19x** worse than A1) | No (biased) | Permanent residual bias prevents convergence on $\kappa=100$ + outliers |

## Reusable Verified Primitives (For Other Problems)
- **`Multiplicative Hybrid Contraction Composition`**: $\delta_{\text{hybrid}} = 1 - (1-\delta_{\text{lr}})(1-\delta_{\text{topk}}) > \delta_{\text{lr}}$ (`proofs.lean::hybrid_contraction_strictly_improves`). Lives in `async-grad-compress-powersgd-v2/simulator.py::hybrid_powersgd_v2_topk`.
- **`Exact Telescoping Error-Feedback Conservation`**: $\sum c_t + e_T = \sum g_t + e_0$ (`proofs.lean::ef_residual_conservation_two_step_telescope`). Lives in `async-grad-compress-powersgd-v2/simulator.py::run_optimization_convergence_benchmark`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Uncompressed synchronous FP16 AllReduce (`F1`) over 100GbE geo-distributed WAN.
  - **`breaks_at`:** 7B+ models (14 GB FP16 gradients) over 100GbE (12.5 GB/s, 40 ms RTT): comm takes `2240 ms` vs `120 ms` compute, collapsing MFU to `5.08%`.
  - **`salvage`:** Exact dense gradient baseline for convergence parity auditing.
  - **`closeness`:** Viable only on $\ge 1.6\text{ Tbps}$ intra-DC InfiniBand/NVLink fabrics, or with $\ge 50\times$ gradient compression.
- **`kind`:** `counterexample`
  - **`strategy`:** Memoryless PowerSGD / Top-$K$ compression without Error Feedback (`F2`).
  - **`breaks_at`:** Ill-conditioned curvature $\kappa \ge 50$ with heavy-tailed sparse outlier coordinates at $>16\times$ compression; stalls at `63.1715` loss (`8.19x` higher than A1).
  - **`salvage`:** 2-step warm-started orthogonal QR PowerSGD kernel is directly reusable once wrapped in Error Feedback.
  - **`closeness`:** Works only on isotropic ($\kappa \approx 1$) purely low-rank objectives with no outlier coordinates.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `A2: Async-Pipelined-Delayed-EF-WAN` with DiLoCo outer-step momentum across 32 geo-distributed 100GbE sites.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 36 (WAN Gradient Compression):** `[Empirical Note — Promising]` EF21 PowerSGD v2 + 0.5% residual Top-K + $\tau=1$ async pipelining achieves 56.14x compression, 15.04x speedup, and 76.48% MFU on 100GbE WAN with exact EF conservation (9 Lean 4 theorems). `[Empirical Note — Not Promising]` Memoryless PowerSGD stalls at 8.19x higher loss on $\kappa=100$ + outliers.
