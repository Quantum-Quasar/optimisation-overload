# Proofs: Fused GPU Radix-Select Top-K / Top-P / Min-P Sampling (`top-p-min-p-gpu-radix-sampling`)

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`proofs.lean`, `Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. HBM Traffic Reduction vs Full-Vocabulary Sort
- **Theorems (`single_pass_18x_less_hbm_than_full_sort`, `two_pass_9x_less_hbm_than_full_sort`, `dual_pivot_halves_radix_reads`)**: Single-pass `DualPivot-AdaptiveRadix` reads `4V` bytes (18x less than 4-pass 32-bit sort's `72V` bytes), while 2-pass `FusedRadix-TopPMinP` reads `8V` bytes (9x less).
- **Theorem (`survivor_sort_negligible`)**: Sorting the compacted survivor set ($S \le 256$) takes negligible work compared to $V \ge 128256$.

## 2. Exactness of Radix Bucketing, Min-P, and Top-P
- **Theorems (`radix_bucket_monotone`, `histogram_conservation`, `min_p_preserves_argmax`, `top_p_prefix_necessity`)**: Order-preserving IEEE-754 bit-flipping preserves bucket monotonicity, conserves total vocabulary count, guarantees the argmax token is never pruned by Min-P, and includes the exact minimal Top-P nucleus prefix (`0` token-set mismatches, `TVD < 1e-12`).

## 3. Falsified Dead Ends
- **Theorem (`fixed_top64_drops_nucleus_tokens`)**: Hard-truncating to Top-64 drops `N_nuc - 64 > 0` valid nucleus tokens whenever the Top-P nucleus exceeds 64 (D2).
- **Theorem (`smem_beats_global_atomic`)**: SMEM privatization strictly outperforms unprivatized global-memory atomic histograms under contention factor `>= 5x` (D3).
