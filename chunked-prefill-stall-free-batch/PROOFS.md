# Proofs: Chunked Prefill Token-Budget Sizing (`chunked-prefill-stall-free-batch`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Token Conservation & Stall-Free SLO Bounds
- **Theorems (`chunk_sum_conservation`, `slo_budget_guarantees_no_stall`, `headroom_protects_jitter`, `causal_chunk_prefix_monotone`)**: Partitioning $L$ tokens into chunks of size $C$ plus remainder conserves all $L$ tokens exactly; capping planned step latency at $\text{SLO} - \text{jitter}$ guarantees zero stalls even under worst-case jitter.

## 2. Roofline Coupling & Dead-End Failure Mechanisms
- **Theorems (`unchunked_violates_slo`, `smaller_chunk_strictly_reduces_step_time`, `weight_read_overhead_scales_with_chunks`, `max_chunk_decreases_with_decode_load`)**: Proves why D1 (`Unchunked`) breaks ITL SLOs, why D2 (`Tiny-Chunk-64`) explodes total HBM weight reads linearly in chunk count $k$, and why D3 (`Static-Chunk-2048`) fails as active decode latency $d_2 \ge d_1$ shrinks remaining SLO budget.

## 3. Piggyback Amortization & SRPT Optimality
- **Theorems (`piggyback_amortizes_weight_load`, `srpt_reduces_total_ttft`)**: Co-executing decode and prefill chunks saves one full model-weight HBM load ($W < 2W$), and scheduling shorter remaining prefills first strictly minimizes total TTFT across queued prompts.
