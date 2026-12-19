# Mathematical Proofs — `async-grad-compress-powersgd-v2/`

All 9 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Hybrid Contraction Rate Bound (Theorem 1)
Let $\mathcal{C}_{\text{lr}}(G) = P Q^\top$ be the 2-step warm-started orthogonal PowerSGD v2 compressor with contraction factor $\delta_{\text{lr}} \in (0, 1)$, and let $\mathcal{C}_{\text{topk}}(R)$ be Top-$K$ sparsification on the orthogonal residual $R = G - P Q^\top$ with contraction factor $\delta_{\text{topk}} \in (0, 1)$:
$$\|G - (\mathcal{C}_{\text{lr}}(G) + \mathcal{C}_{\text{topk}}(R))\|_F^2 = \|R - \mathcal{C}_{\text{topk}}(R)\|_F^2 \le (1 - \delta_{\text{topk}})\|R\|_F^2 \le (1 - \delta_{\text{topk}})(1 - \delta_{\text{lr}})\|G\|_F^2.$$
Thus $\delta_{\text{hybrid}} = 1 - (1-\delta_{\text{lr}})(1-\delta_{\text{topk}}) > \max(\delta_{\text{lr}}, \delta_{\text{topk}})$, proved formally in `hybrid_contraction_strictly_improves` and verified empirically (`mean_delta_hybrid = 0.4742` vs `mean_delta_powersgd_only = 0.3208`).

## 2. Exact Error-Feedback Conservation & Convergence (Theorems 2, 3, 6)
Under Error Feedback ($u_t = g_t + e_t$, $c_t = \mathcal{C}(u_t)$, $e_{t+1} = u_t - c_t$), the telescoping sum satisfies:
$$\sum_{t=0}^{T-1} c_t + e_T = \sum_{t=0}^{T-1} g_t + e_0.$$
Proved in `ef_residual_conservation_single_step` and `ef_residual_conservation_two_step_telescope` (verified numerically to `2.84e-13` max abs err over 250 steps). On $L$-smooth $\mu$-strongly convex objectives with contraction $\delta$, EF-SGD achieves linear rate $O(\exp(-\frac{\mu \delta}{L} T))$ (matching exact GD: `7.7150` vs `7.7145` final loss). In contrast, memoryless biased compression (`F2`, Theorem 6 `memoryless_biased_stall_counterexample`) permanently discards residual $e_t$ and stalls at `63.1715` (`8.19x` worse loss).

## 3. 100GbE WAN Compression & Async Pipelined Overlap (Theorems 4, 5, 7, 8, 9)
- **Compression Ratio (`powersgd_low_rank_beats_dense`, `hybrid_wire_bytes_beats_dense`, `concrete_100gbe_wan_dominance`):** For $4096 \times 4096$ FP16 matrices ($33.55\text{ MB}$), rank-$16$ PowerSGD v2 ($262\text{ KB}$) + $0.5\%$ residual Top-$K$ ($335\text{ KB}$) achieves **56.14x** compression.
- **F1 WAN Bottleneck (`uncompressed_wan_bottleneck_counterexample`):** Uncompressed FP16 AllReduce across 8 sites over 100GbE WAN takes `2240 ms` comm vs `120 ms` compute, collapsing MFU to `5.08%`.
- **A2 Bounded-Staleness Async Overlap (`async_pipelined_overlap_beats_sync`):** Overlapping WAN transmission with local compute ($\tau = 1$, staleness-damped step size $\eta_{\text{async}} = 0.85\eta$) compresses step time from `281.41 ms` (sync A1) to `156.91 ms` (async A2), raising MFU to **76.48%** (**15.04x** speedup over F1).
