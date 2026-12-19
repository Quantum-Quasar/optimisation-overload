# Mathematical Proofs: `pipeline-1f1b-interleaved-mem`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Activation Memory & Bubble Trade-off
- **GPipe vs 1F1B**: GPipe holds $M$ in-flight microbatches in memory simultaneously, whereas 1F1B caps in-flight microbatches at $P$ (`one_f_one_b_strictly_beats_gpipe_mem`), yielding an exact $4\times$ reduction for $M=32, P=8$ (`m32_p8_4x_activation_mem_reduction`).
- **$v$-Chunk Interleaved 1F1B**: Splitting each stage into $v$ virtual chunks reduces the homogeneous pipeline bubble fraction from $\frac{P-1}{M+P-1}$ to $\frac{P-1}{vM+P-1}$ (`interleaved_v_cuts_bubble_denominator`, `p4_m16_v4_bubble_below_5pct`).

## 2. Heterogeneous Stage Bottleneck & P2P Comm Wall
- **Heterogeneous lower bound**: Under non-uniform layer compute times (heavy embedding/LM-head or straggler layers), steady-state makespan is lower-bounded by $M \cdot t_{\max}$ where $t_{\max}$ is the bottleneck stage load. Exact DP painter's partitioning minimizes $t_{\max}$ (`hetero_dp_balancing_cuts_makespan_lb`), strictly lowering makespan and bubble time (`lower_makespan_cuts_bubble_time`).
- **Over-chunking P2P wall**: P2P activation handoffs scale as $2M(vP - 1)$ (`p2p_handoffs_increase_with_v`, `overchunk_v8_quadruples_p2p_boundaries`); excessive $v$ causes P2P latency to outweigh saved bubble time.
