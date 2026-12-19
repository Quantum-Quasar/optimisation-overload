# Graveyard: Failed & Rejected Optimization Composition Strategies

All quantitative failure modes below are deterministically verified by `sim.py` under `Q_max = 1.50%` quality SLO and `B_pcie = 48.0 GB/s` PCIe Gen5 root-complex bandwidth cap.

---

## 1. Naive Additive Stacking ("Enable Everything")
- **Strategy**: Assume individually Pareto-optimal optimizations compose multiplicatively ($\rho = 1.0$) and enable all 8 optimizations simultaneously.
- **Breaks at**: Combining conflicting PCIe/quality subsystems (`all 8 opts`). Naive additive prediction promises `62.80x`, but actual speedup collapses to `10.49x` ($\rho = 0.568$) — **`3.09x` slower** than the conflict-aware 6-opt optimum (`32.46x`) — while violating both SLOs simultaneously (`quality_loss = 3.20% > 1.50%` and `pcie_bw = 72.0 > 48.0 GB/s`).
- **Salvage**: Drop `SparseAttn-TopK` and `MoE-PCIe-Offload` via the exact conflict-matrix branch-and-bound optimizer (`33 / 256` nodes visited) to reach `32.46x` feasible speedup ($\rho = 1.067$, `Q = 1.22%`, `PCIe = 34.0 GB/s`).

## 2. Shared-Fabric Contention Pair (`Disagg-PrefillDecode + MoE-PCIe-Offload`)
- **Strategy**: Co-deploy disaggregated prefill/decode KV transfer (`34.0 GB/s` NIC/PCIe) alongside layer-ahead MoE expert offloading (`38.0 GB/s` host-to-GPU PCIe) on a single PCIe Gen5 root complex (`48.0 GB/s` cap).
- **Breaks at**: `b_1 + b_2 = 72.0 GB/s > 48.0 GB/s` (`1.50x` link oversubscription, Lean Theorem 10). Pairwise interaction drops to `I = -0.58` ($\rho = 0.256$), yielding `1.22x` composed speedup — **strictly worse** than running `Disagg-PrefillDecode` alone (`1.52x`, strictly Pareto-dominated per Lean Theorem 4).
- **Salvage**: Use dedicated GPUDirect RDMA/NVLink for KV transfer on an isolated fabric, or substitute `FP4-WeightQuant + AsymKIVI-INT2` (`0.0 GB/s` host PCIe) to fit MoE experts in HBM instead of offloading.

## 3. Pairwise-Only Feasibility Checking (`FP4-WeightQuant + AsymKIVI-INT2 + SparseAttn-TopK`)
- **Strategy**: Validate only pairwise combinations (`Q <= 1.50%` for every pair) and assume any clique of feasible pairs is feasible.
- **Breaks at**: Third-order compound quantization + top-k block-recall error coupling (`E3 = +0.55%`, `T3 = -0.18`). Every pair individually passes (`FP4+KIVI = 1.22%`, `FP4+Sparse = 1.13%`, `KIVI+Sparse = 1.50%`), yet the triple explodes to **`2.90%` quality loss** (`1.93x` over the `1.50%` SLO) and drops from `3.39x` pairwise-quadratic prediction to `2.83x` actual speedup. A second pairwise-blind trap occurs on `EAGLE3-SpecDec + AsymKIVI-INT2 + SparseAttn-TopK` (`1.65% > 1.50%`).
- **Salvage**: Include explicit third-order coupling terms `(T3, E3)` in the subset evaluator and prune infeasible branches monotonically during branch-and-bound search.

## 4. Unaligned-Draft `FP4-WeightQuant + EAGLE3-SpecDec`
- **Strategy**: Pair an FP16/BF16 speculative draft model directly with an aggressively quantized FP4 target model without recalibrating/distilling the draft head on quantized target logits.
- **Breaks at**: Draft-target acceptance rate dropping below **`alpha* = 0.55`** (at draft length $\gamma = 5$, verification overhead `2.05x`). At `alpha = 0.50`, expected tokens per verify step fall to `1.969 < 2.05`, reducing composed speedup (`1.896x`) below `FP4-WeightQuant` alone (`1.974x`, negative synergy).
- **Salvage**: Distill or temperature-calibrate the EAGLE-3 draft head against the FP4 target distribution to keep `alpha >= 0.70`, restoring super-additive synergy (`4.67x` vs `4.31x` naive, $\rho = 1.055$).
