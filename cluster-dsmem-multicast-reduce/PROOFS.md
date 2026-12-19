# Formal Proofs: Thread-Block Cluster DSMEM Multicast Reduction (`cluster-dsmem-multicast-reduce`)

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Summary of Theorems

1. **`dsmem_cuts_hbm_traffic_4x_vs_atomic`**: For `splitK = 4`, in-cluster DSMEM cuts split-K HBM traffic by exactly `4x` vs global `atomicAdd`.
2. **`dsmem_cuts_hbm_traffic_9x_vs_two_kernel`**: For `splitK = 4`, in-cluster DSMEM cuts split-K HBM traffic by exactly `9x` vs two-kernel workspace reduction (`4W + 4R + 1W = 9`).
3. **`tma_multicast_cuts_input_reads_4x`**: TMA multicast across 4 cluster CTAs cuts input broadcast reads by `4x`.
4. **`cluster4_zero_sm_quantization_h100_b200`**: Cluster size `C = 4` evenly divides both H100 (`132 % 4 = 0`) and B200 (`148 % 4 = 0`) SMs.
5. **`cluster16_wastes_4_sms_h100_b200`**: Dead End D3 (`C = 16`) leaves 4 SMs permanently idle on both H100 (`132 % 16 = 4`) and B200 (`148 % 16 = 4`).
6. **`atomic_l2_rmw_8x_dsmem`**: Global `atomicAdd` L2 read-modify-write traffic is `8x` higher than DSMEM single write for `splitK = 4`.
7. **`dsmem_strictly_saves_hbm_any_splitk`**: For all `splitK >= 2`, `DSMEM < atomicAdd < twoKernel` strictly in HBM bytes.
8. **`cluster4_tree_depth_two`**: Binary tree reduction over 4 cluster ranks completes in exact depth `2`.
9. **`ring_overlap_le_serial`**: Overlapped DSMEM ring reduction never exceeds serialized compute + DSMEM transfer.
10. **`splitk4_tree_sum_exact`**: Associative split-K tree reduction `(p0 + p1) + (p2 + p3)` equals sequential sum.
