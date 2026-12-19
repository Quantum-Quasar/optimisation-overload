# Graveyard: Rejected Memory-Hierarchy & GEMM Tiling Designs

This file documents three classic I/O failure modes exposed by the Hong-Kung lower bound and our exact LRU tall-cache simulator (`N = 64, B = 4`, across `M = 64, 256, 1024, 4096`).

## 1. `[NOT PROMISING]` Naive Triple-Loop `ijk` GEMM (`O(N^3 / B)` I/O Blowup)
- **Idea:** Rely on hardware LRU caching without blocking or recursive decomposition.
- **Exact Failure Mode:** Scanning `B` column-wise evicts every cache line before reuse. Across `M = 64..4096`, Naive incurs **`328,704`** line transfers at `M = 256` (**`19.04x` worse** than cache-oblivious `17,264`) and **`67,584`** at `M = 4096` (**`15.53x` worse** than cache-oblivious `4,352`).
- **Breaks At:** Any `N` where `3 * N^2 > M` (fails to exploit the `Omega(sqrt(M))` surface-to-volume reuse guaranteed by Loomis-Whitney).

## 2. `[NOT PROMISING]` Fixed-Tile Blocking (`b = 16` Thrashing & `b = 4` Under-Utilization)
- **Idea:** Hand-tune a single static tile size `b` for one cache level (e.g., L2) and ignore other levels (L1 / L3).
- **Exact Failure Mode:**
  - **Oversized tile (`b = 16`, working set `3 * 16^2 = 768`):** When `M = 64` or `M = 256` (`M < 3 * b^2`, Lean Theorem 17), all 3 tiles thrash continuously — `73,728` line transfers (**`2.14x` worse** than cache-oblivious at `M = 64` and **`4.27x` worse** at `M = 256`).
  - **Undersized tile (`b = 4`, working set `3 * 4^2 = 48`):** Fits in `M = 64`, but leaves `> 98%` of `M = 4096` idle — `18,432` transfers vs cache-oblivious `4,352` (**`4.24x` worse** at `M = 4096`).
- **Breaks At:** Multi-level memory hierarchies (L1/L2/L3/HBM) where no single fixed `b` can satisfy `3 * b^2 <= M_i` and `b = Theta(sqrt(M_i))` simultaneously.

## 3. `[NOT PROMISING]` Ignoring Cache-Line Granularity (`B = 1` Scalar Transfers)
- **Idea:** Model or access matrices element-by-element without spatial contiguity along cache lines of width `B`.
- **Exact Failure Mode:** Losing spatial locality across `B = 4` element cache lines inflates line transfers by **`4.00x`** (`b1_vs_b4_cache_line_granularity_x = 4.00x`), forfeiting the entire `1/B` factor in the Hong-Kung bound `Q = Theta(N^3 / (B * sqrt(M)))`.
