# Graveyard — Memory-Hierarchy Failure Modes & Ablation Bottlenecks

### 1. Naive Row-Major Triple-Loop L2 Cache Thrashing
- **Hypothesis:** Run standard `(i, j, k)` row-major GEMM and rely on hardware L2 prefetching to hide DRAM latency.
- **Observed Failure:** Scanning `B[k, j]` down a column strides by `N * 8` bytes per inner-loop step (`2,048` bytes at `N = 256`), pulling an entire 64-byte cache line for a single 8-byte FP64 element and evicting previously loaded lines before reuse. At `N = 256`, Naive Row-Major suffers **2,121,472 L2 misses** vs **73,728** for Compounded All-3 (**28.8× excess HBM traffic**).
- **Exact `breaks_at`:** Any matrix where `N^2 * 8 > L2_size` (`N >= 128` for a 64 KB L2) collapses to `O(N^3)` HBM cache-line traffic instead of the Hong-Kung `O(N^3 / sqrt(M))` lower bound.

### 2. Unswizzled 32-Way Shared-Memory Bank Serialization
- **Hypothesis:** Tile GEMM with GotoBLAS 5-loop GEPP and stage `32 × 32` panels directly into shared memory without bank swizzling.
- **Observed Failure:** When a 32-thread warp loads a transposed `32 × 32` column `S[0..31, c]` for outer-product microkernel accumulation, every thread hits bank `c mod 32`, triggering a **32-way bank conflict** (31 stall cycles per load, **507,904 total bank conflicts** and **524,288 SMEM cycles** at `N = 256`). Applying CuTe XOR swizzle `(r, c) -> (r, c ^ (r & 31))` drops conflicts to **0** and SMEM cycles to **16,384** (**exact 32.0× SMEM stall collapse**).
- **Exact `breaks_at`:** Any power-of-two shared-memory row stride divisible by `32` (`stride % 32 == 0`) causes full 32-way bank serialization on column-major warp loads.

### 3. Unpacked Row-Major Strided TLB Misses & L2 Conflict Misses
- **Hypothesis:** Use GotoBLAS 5-loop GEPP tiling directly on row-major HBM matrices without Morton Z-order macro-tile contiguity.
- **Observed Failure:** Even with `32 × 32` GEPP tiling, a row-major `32 × 32` panel spans `32` disjoint row segments separated by `N * 8` bytes, crossing up to `16` distinct 4 KB virtual pages per tile and inducing L2 set-associative conflict evictions. At `N = 256`, row-major `+GotoBLAS GEPP` incurs **17,408 TLB misses** and **81,920 L2 misses**, whereas Morton Z-order packs every `32 × 32` macro-tile into `128` contiguous 64-byte lines (`2` contiguous 4 KB pages), slashing TLB misses to **1,152** (**15.1× lower than row-major GotoBLAS, 924.4× lower than Naive**) and cutting L2 misses to **73,728**.
- **Exact `breaks_at`:** Whenever `tile_rows * (N * 8 / 4096) > TLB_entries / 2` (starting at `N >= 128` for a 16-entry TLB), strided row-major panels thrash the TLB while Morton quadrants stay pinned in 2 contiguous pages.
