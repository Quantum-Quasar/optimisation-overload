# Proofs: EAGLE-3 Multi-Layer Feature Fusion (`speculative-eagle3-feature-fuse`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Lossless Speculative Verification Exactness
- **Theorems (`lossless_rejection_exact_mass`, `expected_accepted_ge_one`)**: Proves that the accepted mass $\min(p, q)$ plus residual mass $p - \min(p, q)$ equals $p$ identically (zero distribution drift, `TVD = 0`), and every verification cycle emits at least 1 token.

## 2. TriLayer vs All-Layer Projection Bandwidth Bounds
- **Theorems (`trilayer_fusion_smaller_than_alllayer`, `alllayer_80_exceeds_26x_trilayer`, `trilayer_overhead_bounded`)**: Proves that fusing 3 target layers (`3 * d`) is strictly narrower than concatenating all $L \ge 4$ layers ($>26\times$ narrower on an 80-layer 70B model), explaining why Dead End D2 (`AllLayer-Concat`) suffers projection bandwidth collapse.

## 3. Adaptive Depth & Break-Even Optimality
- **Theorems (`adaptive_depth_never_exceeds_max_k`, `higher_acceptance_strictly_improves_yield`, `wasted_tail_steps_add_pure_latency`, `speedup_condition_exact`, `draft_step_break_even`)**: Proves why halting early at $k \le K$ eliminates pure-latency wasted tail steps (D3 `Fixed-Deep-K12`) and characterizes the exact break-even condition for net autoregressive speedup.
