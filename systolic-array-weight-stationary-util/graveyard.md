# Graveyard: Rejected Fixed Systolic Array Architectures & Dataflows

Every rejected architecture below shares the exact same `65,536` MACs/cycle silicon budget (`256×256` total PEs) and was quantitatively falsified on tall-skinny decode (`B = 1..256`, `K = N = 4096`) and imbalanced 8-expert MoE grouped GEMMs (`B_e ∈ {4, 6, 8, 12, 16, 24, 32, 48}`).

## 1. Fixed Monolithic `256×256` Weight-Stationary (`fixed_256_ws`)
- **Failure Mode:** Severe tall-skinny temporal underutilization (`ws_small_batch_underutilization`) + long `2*S - 1 = 511`-cycle fill/drain ramp.
- **Breaks At:** Any decode batch or MoE expert token count `B < 256` (weight preload takes `S = 256` cycles regardless of `B`, pinning latency at `66,047 cycles`).
- **Quantitative Impact:** Utilization collapses to **`0.4%` at `B = 1`**, **`6.2%` at `B = 16`** (**14.14x slower** than `SysFlow-ArrayUtil`), **`24.8%` at `B = 64`** (**4.00x slower**), and **`7.3%` across 8-expert MoE** (**9.25x slower**: `528,376` vs `57,144 cycles`).
- **Salvage / Closeness:** Reaches `99.2%` utilization only at large dense prefill/training batches (`B >= 256`).

## 2. Fixed `4 × (128×128)` Output-Stationary (`fixed_128_os`)
- **Failure Mode:** Spatial row underutilization at `B < 128` + sharp spatial tile-quantization cliff at `B = 128 + delta` (`utilization_upper_bound_spatial`).
- **Breaks At:** Tall-skinny decode `B <= 32` (`ceil(B/128) = 1` wastes `>75%` of PE rows) and misaligned batches `B = 144` (`ceil(144/128) = 2` tiles, slashing utilization to `54.4%`).
- **Quantitative Impact:** **`7.26x slower`** than `SysFlow-ArrayUtil` at `B = 16` (`33,919` vs `4,671 cycles`, `12.1%` util), **`1.83x slower`** at `B = 144` (`67,711` vs `36,991 cycles`), and **`4.75x slower`** on 8-expert MoE (`271,352` vs `57,144 cycles`, `14.2%` util).
- **Salvage / Closeness:** Hits `96.8%` utilization only when `B` is an exact multiple of `128` (`B = 128, 256`).

## 3. Fixed Monolithic `256×256` Output-Stationary (`fixed_256_os`)
- **Failure Mode:** Worst-case spatial row quantization (`B / 256` utilization) with zero sub-array parallelism across `N` tiles.
- **Breaks At:** All `B < 256` and especially imbalanced MoE (`B_e ∈ [4, 48]`).
- **Quantitative Impact:** **`9.78x slower`** than `SysFlow-ArrayUtil` on 8-expert MoE (`559,096` vs `57,144 cycles`, **`6.9%` utilization**).
- **Salvage / Closeness:** Viable only for square large-batch training (`B = 256, 512, ...`).

## 4. Over-Partitioned `256 × (16×16)` Sub-Arrays (`over_partitioned_16_ws`)
- **Failure Mode:** Interconnect / SRAM-port fanout and cross-array partial-sum reduction tax (`~2.35x` cycle overhead per tile) erase the fine-grained tiling benefit.
- **Breaks At:** Partitioning past `S_sub = 64` down to `S_sub = 16` (`256` independent arrays requiring `16x` more SRAM read ports and reduction trees than `16 × 64×64`).
- **Quantitative Impact:** **`1.95x slower`** than `SysFlow-ArrayUtil` on 8-expert MoE (`111,282` vs `57,144 cycles`, `34.5%` util) and **`>2.3x slower`** at `B >= 64` (`38,799` vs `16,511 cycles`).
- **Salvage / Closeness:** Only beats monolithic `256×256` at tiny `B <= 16`; `16 × (64×64)` + OS batch-folding hits the architectural sweet spot without the `16×16` NoC/SRAM tax.
