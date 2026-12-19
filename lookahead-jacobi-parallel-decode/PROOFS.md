# Proofs: Lookahead / Jacobi Parallel Decoding (`lookahead-jacobi-parallel-decode`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Exact Greedy Equivalence & Finite Termination
- **Theorem (`exact_prefix_zero_mismatches`)**: Because every verification step accepts only the longest contiguous prefix matching the exact target oracle $\arg\max_v P(v \mid y_{<t})$ plus 1 verified bonus token, the accumulated mismatch count remains identically $0$.
- **Theorem (`step_strict_progress`, `lossless_termination_steps`)**: Every step commits $k \ge 1$ exact tokens, guaranteeing strict monotone progress (`rem - k < rem`) and termination in at most $L$ steps.

## 2. Roofline Memory-Bound Hiding & 2x–3x Speedup
- **Theorem (`verify_hidden_below_ridge`, `parallel_step_reduction`, `speedup_over_2x_memory_bound`)**: On memory-bandwidth-bound GPUs (H100 ridge $\approx 295$ tokens, B200 ridge $\approx 281$ tokens), verifying $V_{\text{tok}} \le R_{\text{ridge}}$ tokens in parallel leaves step latency flat at the HBM weight-load floor. Accepting $k \ge 2.2$ tokens/step on structured code yields $> 2\times$ lossless throughput speedup with zero draft-model parameters.

## 3. Prefix-Trie Deduplication & Adaptive Window Control
- **Theorem (`trie_dedup_strict_savings`)**: Merging overlapping candidate $N$-grams into a prefix trie strictly reduces verification tokens by `shared > 0`.
- **Theorem (`adaptive_window_reduces_waste`)**: Shrinking $(W, G)$ when EMA acceptance drops on high-entropy prose strictly reduces wasted verification FLOPs.

## 4. Falsified Dead Ends
- **Theorem (`oversized_pool_erases_gain`)**: Verifying $V_{\text{tok}} > 3 R_{\text{ridge}}$ pushes step latency $> 3\times$ above AR, erasing lookahead step savings (D2).
- **Theorem (`lossy_accept_breaks_exactness`)**: Accepting unverified tokens above a confidence threshold accumulates strictly positive mismatches (D3).
