# Formal Proofs: NaViT Native-Resolution Patch Packing & Block-Diagonal Attention

All 10 theorems are machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Summary of Proven Theorems

1. **`two_seq_block_diag_exact_savings`**: Exact cross-image attention pairs eliminated by block-diagonal masking: $(a + b)^2 = a^2 + b^2 + 2ab$.
2. **`two_seq_block_diag_strict_savings`**: For any two non-empty images ($a > 0, b > 0$), block-diagonal attention strictly reduces quadratic work ($a^2 + b^2 < (a+b)^2$).
3. **`sum_sq_le_sq_sum`**: Non-strict upper bound $a^2 + b^2 \le (a+b)^2$ for all $a, b \in \mathbb{N}$.
4. **`padded_batch_ge_block_diag2`**: Fixed-length padded batching ($2m^2$) always upper-bounds native block-diagonal work ($n_1^2 + n_2^2$) whenever $n_1, n_2 \le m$.
5. **`heterogeneous_padded_wastes_over_74pct`**: Concrete 4-image heterogeneous batch ($3 \times 64$ patches + $1 \times 576$ patches) proves fixed-length padding wastes $> 74\%$ of attention FLOPs compared to native-resolution block-diagonal attention.
6. **`pack_slack_conservation`**: Capacity slack conservation invariant $C - (u + n) = (C - u) - n$ when $u + n \le C$.
7. **`token_conservation_two_packs`**: Exact token conservation across packs.
8. **`unmasked_concat_leakage_positive`**: Proves the cross-image leakage surface $2ab > 0$ for all non-empty packed images, formally establishing why Dead End D2 (`Unmasked-Concat-Pack`) always corrupts representations.
9. **`quad_balanced_pack_reduces_straggler`**: Proves `NaViT-QuadBalanced-Pack` reduces max per-pack quadratic straggler work by $> 1.88\times$ on `[512, 512, 128, 128]` ($278,528$ vs $524,288$).
10. **`patch_grid_monotone`**: Native-resolution patch grid count $h \cdot w$ is monotone in height and width.
