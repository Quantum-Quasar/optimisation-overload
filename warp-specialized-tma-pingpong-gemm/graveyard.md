# Graveyard: Rejected Naive Hopper/Blackwell GEMM Schedules (`warp-specialized-tma-pingpong-gemm`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on H100-SXM5 (`228 KB` SMEM, `65,536` regs/SM, `989 TFLOPS`) and B200-SXM (`228 KB` SMEM + TMEM, `2250 TFLOPS`) with `128×128×64` BF16 tiles (`32 KB/stage + 18 KB` epilogue/barriers).

## 1. Over-Staged Circular Buffer (`OverStaged-Spill`, `S_buf = 8`)
- **`kind`:** `hardware_wall`
- **`strategy`:** Maximize TMA prefetch depth to `S_buf = 8` stages to guarantee latency hiding regardless of HBM stalls.
- **`breaks_at`:** Exceeds the `228 KB` per-SM SMEM ceiling at **`S_buf >= 7`** (`7 * 32 + 18 = 242 KB > 228 KB`; `S_buf = 8` demands **`274 KB`**). Forcing launch via local-memory fallback spills `64` regs/thread on H100 (`32` on B200), collapsing `8192³` throughput to **`370.6 TFLOPS`** (`37.5%` peak, **`-56.1%`** vs `TMAPingPong-GEMM(S=4)`) on H100 and **`646.5 TFLOPS`** (`28.7%` peak, **`-66.6%`** vs `TMAPingPong-GEMM(S=5)`) on B200. Formalized in Lean 4 Theorem 2 (`overstaged_buffer_overflows_smem`).
- **`salvage`:** Multi-stage circular TMA buffering works cleanly when capped at `S_max = floor((228 - 18) / 32) = 6` (`210 KB <= 228 KB`).
- **`closeness`:** Feasible only if `BK` is halved to `32` (`16 KB/stage`, allowing up to `S_buf = 13`) at the cost of doubling barrier frequency.

## 2. Synchronous Double-Buffered GEMM (`Sync-DoubleBuffer`, `S_buf = 2`, Uniform Regs)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Classic Ampere-style 2-stage `cp.async` double-buffering with uniform register allocation (`168` regs/thread across 384 threads) and serial post-mainloop epilogue.
- **`breaks_at`:** Fails on three fronts simultaneously: (a) `S_buf = 2` leaves only `1` stage in flight, exposing **`948.2`** TMA/load stall cycles/tile on H100 (`653.5` on B200); (b) uniform allocation leaves a `40` reg/thread deficit on Hopper (`208 - 168`), causing **`40` register spills/consumer thread**; (c) serial epilogue hides **`0.0%`** of epilogue cycles. Result on `8192³`: **`294.9 TFLOPS`** on H100 (**`2.86×`** slower than `TMAPingPong-GEMM`) and **`599.1 TFLOPS`** on B200 (**`3.23×`** slower). Formalized in Lean 4 Theorems 3, 5, and 8.
- **`salvage`:** Double-buffering suffices only when `T_tma <= T_mma` and consumer register footprint fits inside `168` regs/thread.
- **`closeness`:** Viable only on smaller tiles (`64×64×32`) or compute-heavy FP64 GEMMs where `T_mma >> T_tma`.

## 3. Naive Single-Buffered Blocking GEMM (`Naive-SingleBuffer`, `S_buf = 1`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Load 1 `32 KB` tile into SMEM (`50 KB` total SMEM), synchronize, execute `wgmma`, repeat.
- **`breaks_at`:** Zero pipeline depth (`S_buf - 1 = 0`) exposes **`1,512.4`** stall cycles/tile on H100 (`925.9` on B200), collapsing `8192³` throughput to **`225.1 TFLOPS`** (`22.8%` peak, **`3.75×`** slower) on H100 and **`465.0 TFLOPS`** (`20.7%` peak, **`4.17×`** slower) on B200. Formalized in Lean 4 Theorem 9 (`multistage_dominates_single_buffer`).
- **`salvage`:** Minimal `50 KB` SMEM footprint enables high CTA occupancy only for memory-bound non-GEMM elementwise kernels.
- **`closeness`:** Never competitive for Tensor Core GEMM on Hopper/Blackwell.

## 4. Ping-Pong Epilogue Overlap on Single-Wave Skinny-M Decode (`128×8192×8192`)
- **`kind`:** `gap`
- **`strategy`:** Rely on persistent 2-warpgroup ping-pong to hide epilogue latency across all GEMM shapes.
- **`breaks_at`:** At `M = 128, N = 8192`, total output tiles = `1 × 64 = 64 < 132` SMs (`tiles_per_sm = 1`), so each active SM executes only 1 output tile and has no second tile to ping-pong against: epilogue hiding collapses to **`0.0%`** and peak utilization drops to **`41.3%`** (`408.1 TFLOPS`) on H100 and **`36.1%`** (`812.5 TFLOPS`) on B200.
- **`salvage`:** Deep circular TMA buffering (`S=5` on H100, `S=6` on B200) still hides `100%` of K-loop TMA stalls (`3.67×–3.94×` over `Sync-DoubleBuffer`).
- **`closeness`:** Recovers full SM utilization via **Split-K / Stream-K** decomposition (partitioning `K = 8192` across idle SMs so `tiles_per_sm >= 2`).
