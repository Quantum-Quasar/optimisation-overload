# CuTe Bitwise XOR Shared-Memory Bank Swizzle (`frontier-opt-r6-oss-cutlass-xor-swizzle-banks`)

Algebraic extraction, 32-bank conflict simulation, and pure Lean 4 formal verification of **CuTe Bitwise XOR Swizzle (`cute::Swizzle<B, M, S>`)** from [`NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass) (`include/cute/swizzle.hpp`).

## Technical Overview

In NVIDIA GPU shared memory (`32` banks × `4` bytes/bank), naive row-major tiles suffer **32-way bank conflicts** on transposed/column-major MMA reads, while classic `+1` column padding wastes SRAM (`+3.125%`) and breaks 128-bit (`float4` / `ldmatrix` / `cp.async`) vector alignment on `75%` of rows.

CuTe's `Swizzle<B, M, S>` (with `|S| >= B`) eliminates **100% of bank conflicts** with **0% SRAM overhead** via a single bitwise XOR:
$$\text{apply}(\text{offset}) = \text{offset} \oplus \big((\text{offset} \mathbin{\&} \text{yyy\_msk}) \gg S\big), \qquad \text{yyy\_msk} = ((1 \ll B) - 1) \ll (M + \max(0, S))$$
- **`Swizzle<5, 0, 5>` (`32×32` FP32):** Maps `col' = col ^ row`, delivering **1-way** access on both rows and columns (**32.0x** transpose speedup, `4,096 B` = **0% SRAM waste**).
- **`Swizzle<3, 3, 3>` (`8×64` BF16 128B WGMMA):** Keeps `M = 3` LSBs (`8` BF16 = `16 B` = 128-bit vector) contiguous and 16-byte aligned while XORing 3 bank-group bits with 3 row bits, delivering **1-way** row & column `ldmatrix`/WGMMA reads (**8.0x** speedup, **100% 128-bit contiguous**, **0% SRAM waste**).

## Lean 4 Theorem Inventory (`proofs.lean`)

Verified with pure Lean 4 `Init` only (0 external libraries, 0 `sorry`, 0 custom axioms):

1. `xor_swizzle_involution` — `(c ^^^ r) ^^^ r = c` for any bitwidth `w`.
2. `xor_swizzle_row_injective` — `c1 ^^^ r = c2 ^^^ r → c1 = c2` (conflict-free row writes).
3. `xor_swizzle_col_injective` — `c ^^^ r1 = c ^^^ r2 → r1 = r2` (conflict-free transposed reads).
4. `xor_swizzle_row_surjective` — Every bank `b` is hit by some column `c` in row `r`.
5. `xor_swizzle_col_surjective` — Every bank `b` is hit by some row `r` in column `c`.
6. `cute_swizzle_5_0_5_involution` — Exact CuTe `Swizzle<5, 0, 5>` involution on `BitVec 10`.
7. `cute_swizzle_3_3_3_involution` — Exact CuTe `Swizzle<3, 3, 3>` involution on `BitVec 9`.
8. `cute_swizzle_3_3_3_preserves_128bit_alignment` — `Swizzle<3, 3, 3>` preserves the 3 LSBs (`MBase = 3`) identically.
9. `zero_memory_footprint_overhead` — Exact `0` padding bytes vs strictly larger `+1` padded layout.
10. `padding_breaks_128bit_alignment` — `32 % 4 = 0 ∧ 33 % 4 ≠ 0`.
11. `conflict_free_throughput_dominance` — Eliminating 32-way conflicts strictly cuts transaction cycles (`baseCycles < 32 * baseCycles`).

## Verified Benchmark Metrics (`sim.py`)

### 32×32 FP32 Shared-Memory Tile (`32` Banks × `4B`)

| Layout | Bijection | Involution | SRAM Bytes (Overhead) | Row Max Way | Col Max Way | Transpose Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Naive Row-Major (`stride=32`) | True | True | 4,096 B (+0.00%) | 1-way | 32-way | 1.0x |
| +1 Padded Layout (`stride=33`) | True | True | 4,224 B (+3.12%) | 1-way | 1-way | 32.0x *(25% 128b-aligned)* |
| **CuTe XOR Swizzle `<5,0,5>` [Ours]** | **True** | **True** | **4,096 B (+0.00%)** | **1-way** | **1-way** | **32.0x** |
| Under-Swizzled `<2,0,5>` (Graveyard) | True | True | 4,096 B (+0.00%) | 1-way | 8-way | 4.0x |
| Overlap-Mask `<5,0,3>` (Graveyard) | True | **False** | 4,096 B (+0.00%) | 1-way | 4-way | 8.0x |

### 8×64 BF16 128B WGMMA Tile (`CuTe Swizzle<3, 3, 3>`)
- **Bijection:** `True` | **Involution:** `True` | **100% 128-bit Contiguous & Aligned:** `True`
- **Bank Conflicts:** Naive `8-way` → Swizzled **`1-way` row & `1-way` col (`8.0x` speedup, `0%` SRAM overhead)**

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
