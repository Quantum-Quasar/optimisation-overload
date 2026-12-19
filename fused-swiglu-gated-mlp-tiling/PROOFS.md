# Formal Proofs: Register-Tiled Fused SwiGLU Gated MLP (`fused-swiglu-gated-mlp-tiling`)

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Summary of Theorems

1. **`swiglu_4d_shared_x_cuts_act_hbm_over_13x`**: For a $4d$ SwiGLU MLP ($H = 4X$), Shared-X register-tiled fusion cuts activation HBM traffic from `27 * X` to `2 * X` (`13.5x` reduction).
2. **`fused_strictly_saves_act_hbm_vs_unfused`**: For any $H > 0$, register-tiled fusion strictly lowers activation HBM bytes vs unfused 4-step SwiGLU.
3. **`shared_x_strictly_beats_partial_fusion`**: Eliminating the final $2H$ intermediate round-trip strictly beats partial Gate+Up-only fusion.
4. **`shared_x_beats_dual_stream`**: Single-load Shared-X projection reduces activation HBM by `33.3%` (`2X < 3X`) vs DualStream.
5. **`unfused_3x_intermediate_passes_vs_partial`**: Unfused D1 performs `6H` intermediate passes vs `2H` for partial fusion D2.
6. **`regtiled_bf128_fits_228kb_smem`**: Double-buffered $128 \times 128$ BF16 tile + $X$ tile uses `80 KB <= 228 KB` SMEM (`0` overflow).
7. **`full_dff_staging_overflows_228kb_smem`**: Dead End D3 (staging full $d_{\text{ff}}=14336$ for $M=128$ BF16) requires `3.67 MB >> 228 KB` SMEM.
8. **`down_proj_tiled_sum_associative`**: Tiled additive accumulation of $W_{\text{down}}$ across $d_{\text{ff}}$ chunks is exact and associative.
9. **`total_hbm_strictly_reduced`**: Total HBM bytes (weights + activations) are strictly reduced for all $H > 0$.
10. **`llama3_8b_eliminates_704mb_intermediate_hbm`**: Concrete Llama-3 8B ($T=4096, d_{\text{ff}}=14336$, BF16) eliminates `704,643,072 B` (`~672 MiB`) of intermediate HBM traffic per layer.
