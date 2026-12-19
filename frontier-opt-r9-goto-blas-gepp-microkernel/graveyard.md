# Falsification Graveyard — Rejected Naive Designs

All dead ends below were quantitatively verified in `sim.py` (`N = 2048` FP64 cache-hierarchy simulation; `N = 96` Python/NumPy wall-clock benchmark).

## 1. `[NOT PROMISING]` Naive Unblocked Triple-Loop `i-j-k` GEMM
- **Design**: Compute `C[i, j] += A[i, k] * B[k, j]` directly in `i-j-k` order without cache blocking or packing.
- **Failure Mode**: The inner `k`-loop walks down columns of row-major `B` with stride `N * 8 = 16,384 B` (4 full OS pages per step!), missing L1, L2, L3, and the 64-entry dTLB on **every single FMA**.
- **Measured Impact (`N = 2048`, FP64)**:
  - HBM traffic explodes to **`68.921 GB`** (`513.50×` above the Hong-Kung lower bound, **`108.1×` worse** than GotoBLAS 5-loop GEPP).
  - TLB misses hit **`8.59 × 10^9`** (`342,392×` worse than packed GotoBLAS).
  - Register arithmetic intensity is **`1.00` FLOP/load** (`8.0×` worse than `8×8` microkernel).
  - Python/NumPy wall-clock at `N = 96`: `330.10 ms` vs `0.143 ms` (**`2,310.5×` slower**).
- **`breaks_at`**: `N * elem_bytes >= 4096 B` (`N >= 512` for FP64).

## 2. `[NOT PROMISING]` Unpacked 3-Loop Cache Tiling (`bs = 64` Strided Sub-Blocks)
- **Design**: Block `i, j, k` into `64 × 64` tiles without copying panels into contiguous packed buffers.
- **Failure Mode**: Although HBM traffic drops from `68.92 GB` to `2.215 GB`, each unpacked `64 × 64` tile has row stride `16 KB >= 4 KB`, so its `64` rows span `64` distinct 4KB pages. Having `A`, `B`, and `C` tiles simultaneously active demands `3 × 64 = 192` TLB entries — overflowing the 64-entry L1 dTLB by `3×` and causing continuous TLB thrashing!
- **Measured Impact (`N = 2048`, FP64)**:
  - TLB misses remain at **`4,194,304`** (**`167.2×` worse** than contiguous packed GotoBLAS's `25,088`).
  - HBM traffic is still **`2.215 GB`** (`3.47×` worse than GotoBLAS's `0.638 GB`).
- **`breaks_at`**: Active unpacked tile rows `3 * bs > TLB_entries` (`bs > 21` on a 64-entry dTLB when `N >= 512`).

## 3. `[NOT PROMISING]` Suboptimal Rectangular `1 × n_r` (`1 × 8`) Register Microkernel
- **Design**: Use GotoBLAS 5-loop panel packing but accumulate only a `1 × 8` row-vector register tile instead of a square `8 × 8` outer-product tile.
- **Failure Mode**: By the AM-GM theorem (Lean 4 Theorems 6–7), arithmetic intensity `2 m_r n_r / (m_r + n_r)` collapses from `8.00` FLOPs/load (`8 × 8`) down to **`1.78` FLOPs/load** (`1 × 8`), forcing `B_micro` to be reloaded from L1/L2 `8×` more often per row of `A`.
- **Measured Impact (`N = 2048`, FP64)**:
  - L2-to-L1 traffic balloons from **`17.180 GB`** (`8×8`) to **`77.309 GB`** (`1×8`) — **`4.50×` more L1/L2 bandwidth wasted** for the exact same HBM footprint!
- **`breaks_at`**: Any high aspect ratio `max(m_r / n_r, n_r / m_r) > 2` (optimal strictly at `m_r = n_r`).
