# Falsification Graveyard — `frontier-opt-r9-morton-zorder-hilbert-cache`

Documented failed/naive designs with exact quantitative failure modes.

## 1. Naive Row-Major Column-Stride Thrashing & Power-of-2 Conflict Misses
- **Failure Mode:** In a 4-way set-associative L1 cache with `S = 16` sets and line size `B = 8` FP64 elements (`S * B = 128`), accessing a column `(r, c)` of a power-of-2 row-major matrix (`N = 128` or `256`) maps EVERY row `r` to the **exact same cache set** (`row_major_power2_stride_conflict` proven in `proofs.lean`), evicting all 4 ways after just 4 rows!
- **Quantitative Impact:** Verified in `sim.py`:
  - **Transpose (`N = 64, 128, 256`):** Row-major suffers **`4.50×` more L1 misses** (`73,728` vs `16,384` cold-miss floor at `N = 256`).
  - **GEMM (`N = 64`):** Naive row-major suffers **`267,648` L1 misses** vs `7,360` (Morton, **36.37× fewer**) and `7,168` (Hilbert, **37.34× fewer**).
- **Salvage:** Store matrices in Morton Z-order or Hilbert layout so every `2^k × 2^k` block is strictly contiguous (`[base, base + 4^k - 1]`), eliminating power-of-2 set-conflict thrashing.

## 2. Bit-by-Bit Serial Loop Morton Indexing vs SWAR Magic-Bits / PDEP
- **Failure Mode:** Computing Morton indices via a 16-iteration bit-by-bit loop (`for i in range(16): ...`) incurs serial loop branch and shift overhead on every element access, negating cache-miss savings on small kernels.
- **Quantitative Impact:** Verified in `sim.py`: SWAR parallel-bit-deposit (`_part1by1_swar`, 4 mask-shift stages) is **`5.2×–9.5×` faster** than the bit-by-bit loop in Python (and compiles to a single `PDEP` BMI2 instruction on x86-64).
- **Salvage:** Always use SWAR magic-bit masks (or hardware `PDEP`/`PEXT`) or operate directly on contiguous quadrant views (`A_m[0:q]`, `A_m[q:2q]`, ...) with zero per-element indexing!

## 3. Space-Filling Curve Overhead Below L1 Row-Buffer Capacity (`3*N < L1`)
- **Failure Mode:** On 2D 5-point stencils when 3 full rows fit inside L1 (`N = 64`: `192 < 512` elems; `N = 128`: `384 < 512` elems), row-major already hits the exact cold-miss floor (`512` / `2,048` misses), whereas Morton/Hilbert touch cross-block boundary halos (`648` / `2,816`, `~1.27×–1.38×` more misses).
- **Quantitative Impact:** Crossover flips sharply at `N = 256` (`3 * 256 = 768 > 512` L1), where row-major explodes to **`24,384` misses** while Morton (`11,712`) and Hilbert (`11,704`) deliver **`2.08×` fewer misses**.
- **Salvage:** Use space-filling curve layouts whenever working-set width exceeds `L1 / 3` (all large-matrix HPC/ML workloads) or for any multi-orientation kernel (transpose, GEMM, triangular solve).

## 4. Morton Diagonal Quadrant Jumps vs Hilbert Unit-Step Locality
- **Failure Mode:** Morton Z-order jumps diagonally across quadrant boundaries with Manhattan distance up to `|dx| + |dy| = N` (`64` on a `64×64` grid), whereas Hilbert maintains strict unit-step adjacency `|dx| + |dy| = 1` everywhere.
- **Quantitative Impact:** On `N = 64` GEMM, Hilbert edges out Morton (`7,168` vs `7,360` misses, `-192` misses); however, Morton's `O(1)` bit-interleaving (`morton_quadrant_split`) makes zero-copy recursive 4-quadrant slicing trivial without coordinate tables.
