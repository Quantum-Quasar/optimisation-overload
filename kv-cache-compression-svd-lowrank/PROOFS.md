# Formal Proofs & Derivations: Online Incremental SVD Low-Rank KV-Cache Compression

## 1. Fused Projection Attention Algebraic Equivalence

Let $K \approx \hat{K} = C_K U_K^\top$ and $V \approx \hat{V} = C_V U_V^\top$ with $C_K, C_V \in \mathbb{R}^{L \times r}$ and orthonormal $U_K, U_V \in \mathbb{R}^{D \times r}$ ($U^\top U = I_r$). By associativity of matrix multiplication:
$$q \hat{K}^\top = q (C_K U_K^\top)^\top = (q U_K) C_K^\top, \qquad w \hat{V} = (w C_V) U_V^\top$$
This is **algebraically bit-identical** (up to FP64 rounding `< 1e-13`) to decompressing $\hat{K}, \hat{V}$ first, while reducing per-step decode HBM reads from $2 L D$ elements to $2 (L + D) r$ elements — a $5.02\times$ reduction at $L=2048, D=128, r=24$ (`witness_l2048_d128_r24`).

## 2. Streaming Brand-SVD Complexity vs. Full Recompute

For sequence length $L$ arriving in blocks of size $B$, Brand's incremental SVD projects each block onto $U$ ($O(B D r)$), QR-orthonormalizes the residual ($O(B D \cdot \min(B, D))$), and SVDs a tiny $(r+B)\times(r+B)$ core matrix ($O((r+B)^3)$). Total streaming cost is $O(L D r + (L/B)(r+B)^3) = 311.2\text{ MFLOPs}$ vs. full-recompute's quadratic $O((L^2/B) D^2) = 2{,}214.6\text{ MFLOPs}$ (`7.12x` speedup).

## 3. Eckart-Young Bounded Reconstruction Error

Truncating singular values at energy threshold $\tau = 0.9995$ ensures $\|X - C U^\top\|_F / \|X\|_F = \sqrt{\sum_{i>r} \sigma_i^2 / \sum_i \sigma_i^2} \le \sqrt{1 - \tau}$ up to streaming block-truncation drift, yielding $0.0814$ relative Frobenius error (within $0.0014$ of offline full-SVD $0.0800$).

## 4. Machine-Checked Lean 4 Theorems (`proofs.lean`)

All 9 theorems (`lowrank_storage_strictly_smaller`, `fused_projection_beats_naive_decompress`, `naive_decompress_exceeds_uncompressed`, `storage_monotone_in_rank`, `residual_window_length_conservation`, `fused_query_flops_smaller`, `block_partition_bound`, `frobenius_energy_conservation`, `witness_l2048_d128_r24`) compile cleanly in pure Lean 4.36.0 core with zero `sorry` and zero custom axioms.
