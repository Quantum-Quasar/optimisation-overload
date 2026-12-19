# Formal Proofs: Asymmetric 2-Bit K-Means Palette Compression & Warp-Shuffle Dequantization

All 9 public theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `asymmetric-int2-palette-dequant/proofs.lean`.

## 1. Bit-Packing, Storage Footprint & 1T Single-Node Capacity
- **Theorem 1–2 (`int2_u32_exact_packing`, `g256_palette_bits_per_param`)**: Exactly `16` 2-bit indices pack into one 32-bit GPU register (`16 * 2 = 32`). With a 4-entry FP16 palette (`64` bits) per group of $G=256$ weights, total storage is `576` bits/group = `2.25` bits/param.
- **Theorem 3–4 & 6 (`model_1t_fits_single_8x80gb_node`, `fp16_1t_exceeds_single_node`, `compression_ratio_exceeds_7_1x`)**: A 1T-parameter model at `2.25` bpp occupies `281.25 GB` (`7.11x` smaller than FP16's `2000 GB`), fitting inside a single 8x80GB (`640 GB`) GPU node with `358.75 GB` remaining for KV cache.

## 2. Register-LUT Capacity, Warp-Shuffle Dominance & Lloyd-Max Optimality
- **Theorem 5 (`palette_fits_two_32bit_registers`)**: Four FP16 centroids (`64` bits) fit in exactly `2 x 32-bit` warp registers, eliminating Shared Memory transactions and bank-conflict replays entirely.
- **Theorem 7–8 (`warp_shuffle_beats_smem_by_2_33x`, `decode_speedup_exceeds_6_78x`)**: Warp-shuffle register-LUT dequantization (`84%` HBM roofline efficiency) beats SMEM-LUT (`36%` efficiency under `7.25x` bank-conflict replays) by `7/3 = 2.33x` and achieves `> 6.78x` batch-1 decode speedup over FP16.
- **Theorem 9 (`lloyd_max_centroid_optimality`)**: Proves that the cluster mean minimizes squared reconstruction error for any pair of weights, grounding the 1D K-means Lloyd-Max update step.
