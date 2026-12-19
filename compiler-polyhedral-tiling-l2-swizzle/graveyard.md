# Graveyard: Rejected / Failed Designs (`L2Swizzle-TileOpt`)

Every rejected design below was empirically traced on the 50 MiB H100 L2 LRU simulator (`sim.py`) and backed by formal bounds in `proofs.lean`.

## 1. Unswizzled Row-Major CTA Rasterization (`row_major`, `G = 1`)
- **Failure Mode:** Full-matrix `B` eviction between every `M`-tile row whenever `N * K * 2 > 50 MiB`.
- **Quantitative Threshold (`breaks_at`):**
  - On `wide_vocab_4096x16384` (`B = 256 MiB > 50 MiB` L2): L2 hit rate collapses to **`65.90%`**, HBM DRAM traffic explodes to **`4,318.0 MB`** (`9.64×` compulsory amplification — **`3.18×` worse** than `L2Swizzle-TileOpt`'s `1,356.0 MB`), and latency degrades from `1.619 ms` to `1.669 ms`.
  - On `massive_12288`: L2 hit rate drops to **`74.81%`** and DRAM traffic hits **`7,252.0 MB`** (`10.79×` amplification — **`2.61×` worse** than `L2Swizzle-TileOpt`'s `2,780.0 MB`).
- **Salvage:** Only acceptable when the entire `B` matrix fits inside L2 (`N * K * 2 <= 40 MiB`), e.g. small-`N` decode projections.

## 2. Unswizzled Column-Major CTA Rasterization (`col_major`)
- **Failure Mode:** Mirror-image `A`-matrix eviction between every `N`-tile column whenever `M * K * 2 > 50 MiB`.
- **Quantitative Threshold (`breaks_at`):**
  - On `tall_prefill_16384x4096` (`A = 256 MiB > 50 MiB` L2): L2 hit rate collapses to **`65.90%`**, DRAM traffic explodes to **`4,318.0 MB`** (`9.64×` amplification — **`3.24×` worse** than `L2Swizzle-TileOpt`'s `1,333.4 MB`), and latency degrades to `1.669 ms`.
  - On `massive_12288`: L2 hit rate drops to **`74.57%`**, DRAM traffic hits **`7,320.0 MB`** (`2.63×` worse than `L2Swizzle-TileOpt`).
- **Salvage:** Works only for wide-and-short GEMMs where `A` fits entirely in L2 (`M * K * 2 <= 40 MiB`).

## 3. Naive Oversized Swizzle Group Width (`naive_oversized_g`, `G * BM * K * 2 > 50 MiB`)
- **Failure Mode:** Group working-set L2 capacity thrashing (formalized in `proofs.lean:h100_l2_50mib_capacity_threshold` and `oversized_swizzle_thrashing_penalty`).
- **Quantitative Threshold (`breaks_at`):** Choosing `G` larger than `L2_cap / (BM * K * 2)` causes the `G` active `A`-row strips to evict each other on every `N`-column step:
  - On `tall_prefill_16384x4096` (`BM=256`, `G=24` -> `96 MiB > 50 MiB` L2): L2 hit rate degrades to **`85.60%`** and DRAM traffic jumps to **`1,898.0 MB`** — **worse than plain row-major (`1,464.0 MB`)** and `1.42×` worse than `L2Swizzle-TileOpt` (`G*=8`, `1,333.4 MB`).
  - On `massive_12288` (`G=37` -> `74 MiB > 50 MiB` L2): DRAM traffic increases by `+656.0 MB` (`3,436.0 MB` vs `2,780.0 MB` for `G*=14`).
- **Salvage:** Serpentine 2D swizzling itself is optimal once `G` is strictly capped by `choose_optimal_group_m` (`G * BM * K * 2 + 2 * BN * K * 2 <= 0.72 * L2_cap`).

## 4. Skinny Rectangular Tiles (`32 × 512`) vs. Square-Balanced Tiles (`128 × 128`)
- **Failure Mode:** Perimeter-to-area bandwidth blowup (formalized in `proofs.lean:strict_perimeter_penalty_nonsquare`).
- **Quantitative Threshold (`breaks_at`):** At identical tile area (`16,384` elements), `(BM=32, BN=512)` has **`2.125×`** larger perimeter (`544` vs `256`), cutting tile arithmetic intensity from **`64.00`** to **`30.12` FLOPs/byte** and inflating `8192×8192×8192` HBM DRAM traffic **`1.91×`** (`935.25 MB -> 1,786.88 MB`).
- **Salvage:** Only justified when problem dimensions themselves are extremely skinny (`M <= 32`, e.g., small-batch GEMV/decode).
