# Proofs: Live KV-Cache Migration across Autoscaled Replicas (`kv-cache-migration-live-autoscal`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Zero-Abort & Exact KV State Conservation
- **Theorems (`zero_token_loss_conservation`, `zero_aborts_invariant`, `multi_round_total_bytes_bounded`)**: Pre-copying $L_{\text{pre}}$ tokens and transferring $L_{\Delta}$ newly generated tokens at cutover preserves exact sequence length with `0` aborted in-flight requests and strictly bounded multi-round transfer volume.

## 2. Iterative Pre-Copy Convergence & Cutover Dominance
- **Theorems (`precopy_pause_strictly_less_than_stw`, `convergence_condition_exact`, `divergence_when_gen_exceeds_net`)**: Proves that iterative pre-copy converges iff decode generation rate $r_{\text{gen}} < r_{\text{net}}$ (RDMA link rate), and strictly beats Stop-The-World (D2) whenever final dirty delta $L_{\Delta} < L_{\text{total}}$.

## 3. Bandwidth Pacing, Hybrid Crossover & Drain Savings
- **Theorems (`paced_bw_preserves_decode_slo`, `drain_time_reduction_vs_wait`, `idle_gpu_seconds_saved`, `crossover_recompute_beats_rdma_when_small`)**: Proves co-located ITL SLO safety under paced bandwidth, strict GPU-second savings vs Drain-Only (D3), and hybrid recompute crossover dominance on tiny contexts.
