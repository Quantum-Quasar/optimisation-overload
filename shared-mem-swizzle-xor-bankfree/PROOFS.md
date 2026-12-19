# Formal Proofs: XOR-Swizzle Shared-Memory Address Permutation (`shared-mem-swizzle-xor-bankfree`)

All 10 theorems (plus `swizzle128_involutive`) are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Summary of Theorems

1. **`swizzle128_row_injective`**: For every fixed row `r : Fin 8`, `SWIZZLE_128B` is injective across chunk columns (`0`-way bank conflicts on horizontal accesses).
2. **`swizzle128_col_injective`**: For every fixed column `c : Fin 8`, `SWIZZLE_128B` is injective across rows (`0`-way bank conflicts on vertical/transposed `ldmatrix` loads).
3. **`swizzle128_row_surjective`**: Horizontal accesses cover all 8 4-bank groups (all 32 banks).
4. **`swizzle128_col_surjective`**: Vertical accesses cover all 8 4-bank groups (all 32 banks).
5. **`chunk_swizzle_preserves_16b_alignment`**: Chunk-level (`M = 4`) swizzling preserves exact 16-byte vector alignment unconditionally.
6. **`zero_padding_beats_plus16_padding`**: XOR swizzling uses strictly less SMEM than `+16B` static padding (`0%` vs `12.5%+` overhead).
7. **`plus16_padding_breaks_128b_tma_alignment`**: Dead End D2 (`144B` padded stride) breaks Hopper/Blackwell 128-byte TMA alignment.
8. **`unswizzled_128b_collides_all_rows`**: Dead End D1 (unswizzled 128B row-major) maps all 8 rows of any column to the exact same 4 banks (`8`-way conflict).
9. **`swizzle64_col_bankfree`**: `SWIZZLE_64B` (`B = 2`) combined with 64B half-bank offset is provably injective across all 8 rows (`0`-way conflicts).
10. **`swizzle96_fp4_col_bankfree`**: Multi-stride GF(2) swizzle for non-power-of-2 96B (`6`-chunk) FP4 tiles is provably injective across all 8 rows (`0`-way bank conflicts).
