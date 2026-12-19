# Formal Proofs: TMA Async Bulk Tensor Circular-Pipeline Depth (`tma-async-bulk-tensor-prefetch`)

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Summary of Theorems

1. **`little_law_zero_stall`**: If circular pipeline depth $S \ge 1$ satisfies $S \cdot T_{\text{MMA}} \ge L_{\text{HBM}}$, then $\lfloor L_{\text{HBM}} / S \rfloor \le T_{\text{MMA}}$.
2. **`little_law_achieves_peak_mma`**: Under $S \cdot T_{\text{MMA}} \ge L_{\text{HBM}}$, steady-state cycle time collapses to pure Tensor Core compute $T_{\text{MMA}}$.
3. **`h100_fp8_6stage_feasible_and_hides_latency`**: Concrete H100 FP8 $128\times 128\times 64$ tile (`16 KB/stage`) with $S=6$ uses `96 KB <= 212 KB` usable SMEM and hides `412`-cycle HBM+TMA latency (`6 * 96 = 576 >= 412`).
4. **`double_buffer_fails_h100_fp8`**: Dead End D2 ($S=2$ double buffering) leaves $412 - 192 = 220$ cycles of exposed HBM stall per K-tile on H100 FP8.
5. **`overprovisioned_10stage_overflows_smem`**: Dead End D3 ($S=10$ on BF16 $64\times 256\times 64$, `40 KB/stage`) requires `400 KB > 228 KB` SMEM, forcing spill/occupancy collapse.
6. **`circular_ring_index_in_bounds`**: Modular ring-buffer indexing `k % s` is unconditionally in-bounds for all $s > 0$.
7. **`asymmetric_ring_saves_smem`**: Decoupled $(S_A, S_B)$ ring with $S_A < S_B$ strictly reduces SMEM footprint vs symmetric $(S_B, S_B)$ while preserving depth on the larger operand.
8. **`single_stage_strictly_slower_than_mma`**: Synchronous $S=1$ exposes full $L_{\text{HBM}} > 0$ every iteration.
9. **`smem_monotone_in_stages`**: SMEM usage is monotonically non-decreasing in stage depth $S$.
10. **`b200_fp4_7stage_feasible_and_hides_latency`**: Concrete B200 FP4 $128\times 256\times 128$ (`24 KB/stage`) with $S=7$ uses `168 KB <= 212 KB` SMEM and hides `432`-cycle HBM3e latency (`7 * 80 = 560 >= 432`).
