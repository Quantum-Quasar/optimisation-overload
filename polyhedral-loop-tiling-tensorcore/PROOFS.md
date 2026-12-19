# Formal Proofs: Polyhedral Loop-Nest Tiling & Bank-Conflict-Free XOR-Swizzled SMEM Layout

All 10 core theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Bijective GF(2) XOR Swizzle (`xor_swizzle_involutive`, `xor_swizzle_injective`)
Let $c \in \{0, \dots, 2^s - 1\}$ index 16-byte (4-bank) vectorized chunks in a TMA swizzle atom of width $2^s \times 16\text{B}$ ($s=3$ for `SWIZZLE_128B`, $s=2$ for `SWIZZLE_64B`). Define $\phi_r(c) = c \oplus m(r)$ where $m(r) = r \bmod 8$ (128B) or $(r \gg 1) \bmod 4$ (64B). Because XOR is associative and self-cancelling over $\mathbb{F}_2^s$:
$$\phi_r(\phi_r(c)) = (c \oplus m(r)) \oplus m(r) = c \oplus 0 = c.$$
Hence $\phi_r$ is involutive and injective on $\{0, \dots, 2^s-1\}$, guaranteeing a collision-free bijection with **0 extra SMEM bytes** (`xor_swizzle_zero_smem_overhead`).

## 2. Zero Bank Conflicts vs Power-of-Two Aliasing (`power_of_two_stride_full_conflict`, `xor128_column0_distinct_banks`, `xor128_any_col_distinct_banks`)
On a 32-bank (4B/bank = 128B cycle) shared memory:
- Without swizzle, a 128B row stride places column 0 of every row $r$ at bank $(r \cdot 32) \bmod 32 = 0$, causing an 8-way conflict on an 8-row `ldmatrix` warp load.
- Under `SWIZZLE_128B`, for any fixed column $c < 8$ and any two rows $r_1, r_2 < 8$, the starting bank is $((c \oplus r_i) \cdot 4) \bmod 32 = 4(c \oplus r_i)$. Equality of banks implies $c \oplus r_1 = c \oplus r_2 \implies r_1 = r_2$, so all 8 rows map to 8 distinct 4-bank groups (**1.0x conflict-free**).

## 3. Irregular Shape Padding & Wave Quantization (`irregular_m77_bm128_waste`, `smaller_tile_reduces_irregular_waste`, `hopper_132sm_wave_quantization_cliff`)
- For tall-skinny $M = 77$, fixing $B_M = 128$ wastes $128 - 77 = 51$ rows ($39.84\%$ waste), whereas $B_M = 32$ reduces waste to $96 - 77 = 19$ rows.
- On H100 ($N_{\text{SM}} = 132$), crossing from $132$ CTAs to $133$ CTAs jumps from $\lceil 132/132 \rceil = 1$ wave to $\lceil 133/132 \rceil = 2$ waves (a $2\times$ wave-quantization cliff).

## 4. SMEM Padding Stage-Drop Penalty (`smem_padding_drops_pipeline_stages`)
Adding `+16B` padding per row to break bank conflicts inflates stage footprint (e.g., $56\text{ KB} \to 70\text{ KB}$ drops max pipeline stages in $228\text{ KB}$ SMEM from $4$ to $3$) and breaks 128B TMA bulk alignment, whereas XOR swizzle adds `0` bytes.
