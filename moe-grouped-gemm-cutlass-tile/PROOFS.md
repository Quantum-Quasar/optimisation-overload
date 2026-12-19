# Formal Proofs: CUTLASS Grouped GEMM Dynamic Tile-Size Selection for Skewed MoE Expert Token Counts

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms)** in `proofs.lean`.

## Key Mathematical Results

1. **Exact Tile Padding Bounds (`tile_padded_rows_ge_actual`, `tile_padding_bounded_by_bm`):**
   For any expert token count $M$ and tile height $B_M > 0$, $\lceil M / B_M \rceil B_M \ge M$ and the wasted rows satisfy $0 \le \lceil M / B_M \rceil B_M - M < B_M$.
2. **Large-Tile Pathology on Tail Experts (`bm128_waste_ge_3x_for_m_le_32`):**
   For any cold expert with $0 < M \le 32$, static $B_M = 128$ wastes at least $3M$ MMA rows ($\ge 75\%$ wasted FLOPs).
3. **Small-Tile Weight-Bandwidth Blowup (`halving_bm_doubles_weight_reads`):**
   Halving $B_M$ doubles the number of $M$-tiles $\lceil M / B_M \rceil$, forcing the $K \times N$ expert weight matrix to be re-read $2\times$ more often from HBM/L2 on hot experts.
4. **Dynamic Tile Dominance (`dynamic_tile_selector_dominates_static`, `roofline_time_ge_compute_and_mem`):**
   Selecting $B_M^*(e) = \arg\min_{B_M \in \{16,32,64,128\}} \max(t_{\text{compute}}(M_e, B_M), t_{\text{mem}}(M_e, B_M))$ provably dominates both static $B_M = 128$ and static $B_M = 16$ pointwise for every expert $e$.
5. **Wave Quantization & Grouped Launch Bounds (`wave_quantization_overhead_lt_sms`, `splitk_preserves_total_k_work`, `grouped_launch_beats_sequential`):**
   Split-K preserves exact $K$-dimension FLOPs while filling idle SM waves, and grouped persistent dispatch saves $(E - 1)$ kernel launch overheads compared to sequential per-expert launches.
