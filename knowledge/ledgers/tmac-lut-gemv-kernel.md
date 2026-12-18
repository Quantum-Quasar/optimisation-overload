# Ledger: T-MAC / BitNet 1.58-bit & INT2/INT4 LUT-Based GEMV vs. Dequant-FMA Roofline
- **Directory:** `tmac-lut-gemv-kernel/`
- **Audit Section(s):** `Section 5.2`
- **Verification Contract:** `cd tmac-lut-gemv-kernel && python3 verify.py` (`PASS`, 20/20 LLM parity cases, `13.64 s`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **T-MAC Bit-Serial Transposed Split-Byte INT16 LUT (`BM=128`, `vpshufb`)** | `[PROMISING]` | `B=1` (`4096×4096`): **`13.17×`** (1-bit), **`5.82×`** (1.58b ternary), **`5.77×`** (INT2), **`3.28×`** (INT4) over Dequant-FMA; **`40.63×`–`54.43×`** (1-bit) and **`19.03×`–`27.65×`** (1.58b) over FP32 SIMD; LUT build = `1.71%–3.46%` at `M=11008` | Exact (`0` INT32 err; `<= 8.583e-6` vs FP32 across 20/20 shapes) | Eliminates weight unpacking + FP multiplies via 1-cycle `vpshufb` on constant 16-entry (`32 KiB`) L1d-resident LUTs reused across all bitplanes; dominates single-token decode (`B=1..8` on SIMD CPUs). |
| **Fast Single-Byte INT8 LUT (`tmac_lut_i8_exec_prebuilt`)** | `[MIXED]` | `4096×4096 B=1`: `137.20 µs` (1-bit) vs `106.92 µs` Split-I16; `220.10 µs` (1.58b) vs `228.26 µs` Split-I16; `463.55 µs` (INT4) vs `428.35 µs` Split-I16 | Approximate (`34.16–41.61 dB` SQNR vs FP32) | Halves LUT footprint (`16 KiB` vs `32 KiB` at `K=4096`, fitting `B<=3` in 48 KiB L1d), but float-to-INT8 `lrintf` build (`~38–44 µs` vs `~10.6 µs`) erases its inner-loop gain at `B=1` while losing exactness. |
| **High-Batch LUT-GEMV (`B >= 16–32` VNNI; `B >= 2–3` AMX / H100 TC)** | `[NOT PROMISING]` | `4096×4096` INT4: 2D-tiled Dequant-VNNI beats T-MAC by **`1.35×`** at `B=32` (`10539` vs `14225 µs`) and **`1.78×`** at `B=64` (`15890` vs `28304 µs`); analytical `B* = 2–3` on AMX-INT8 and H100 TC | Exact (`0` INT32 err) | LUT-GEMV scales linearly in $B$ (`~442 µs/tok` INT4) with zero 2D systolic activation reuse and spills 48 KiB L1d at `B >= 2` (`32 KiB/tok`), whereas 2D GEMM amortizes weight dequant across the batch (`~149.6 µs/tok`). |
| **Naive Un-Transposed Row-Major Weight Packing (1-bit LUT)** | `[NOT PROMISING]` | `4096×4096 B=1`: `1444.22 µs` vs Transposed T-MAC `94.89 µs` (**`15.22×` slowdown**) | Exact | Row-major packing forces scalar/scattered nibble extraction across `M` rows instead of contiguous `BM=128` bitplane loads into `vpshufb`. |
| **8-Bit / FP8 Direct 256-Entry LUT (`g=1`)** | `[NOT PROMISING]` | `4096×4096 B=1`: `47327.82 µs` vs AVX-512 VNNI INT8 `703.34 µs` (**`67.29×` slowdown**) | Exact | 256-entry table requires 16 `vpshufb` registers per group and `4096 KiB` (`4 MiB`) at `K=4096`, spilling 48 KiB L1d by `85×` and 2 MiB L2 by `2×`. |
| **1.58-Bit Base-3 Packing (5 trits/byte) Unpack-FMA & 243-Entry LUT** | `[NOT PROMISING]` | `4096×4096 B=1`: Base-3 Unpack-FMA `11064.72 µs` (**`51.25×` slowdown**) and 243-entry gather LUT `2187.92 µs` (**`10.13×` slowdown**) vs 2-bit Bit-Serial T-MAC `215.90 µs` | Exact (`4.77e-7` vs FP32) | Saving 20% storage (`1.6` vs `2.0` bits/weight) destroys SIMD throughput: modulo/div-by-3 unpacking stalls ALU pipelines and 243-entry tables (`777.41 KiB`) spill 48 KiB L1d by `16.2×`. |

## Reusable Verified Primitives (For Other Problems)
- **`Split-Byte INT16 Exact T-MAC LUT (`build_lut_i16_split` + `tmac_lut_i16_exec_prebuilt`)`**: Stores each 16-entry INT16 partial-sum table as two contiguous 16-byte vectors (`lo[16]`, `hi[16]`), enabling dual `vpshufb` + `vpunpcklbw/hbw` reconstruction into exact INT16/INT32 accumulators with **zero** quantization error (`0` INT32 mismatch across `K <= 11008`) and `~10.6 µs` integer-only build cost at `K=4096` (`tmac-lut-gemv-kernel/tmac_kernels.hpp`).
- **`BM=128 Bitplane-Transposed Nibble Packing (`pack_tmac_bitplanes`)`**: Packs weights per bitplane in `[M/BM, K/4, BM/2]` layout (two 4-bit nibbles per byte covering `BM=128` rows in AVX-512BW / `64` in AVX2), achieving `15.22×` speedup over row-major bit packing by mapping 1 contiguous 64-byte load directly to 128 parallel `vpshufb` lookups (`tmac-lut-gemv-kernel/tmac_kernels.hpp`).
- **`Analytical L1d-Aware Batch Crossover Model (`roofline_analysis.py`)`**: Closed-form model computing per-token LUT bytes (`32 KiB` Split-I16 / `16 KiB` Fast-I8 at `K=4096`), L1d-resident batch cap (`floor(L1d / lut_bytes)`), and exact regime crossover $B^*$ between bit-serial LUT-GEMV and 2D-tiled Dequant-GEMM across SIMD VNNI, AMX-INT8, and Tensor-Core GPUs (`tmac-lut-gemv-kernel/roofline_analysis.py`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Un-transposed row-major weight packing (`tmac_lut_naive_rowmajor_1bit`) feeding per-group 16-entry LUT lookups without offline bitplane transposition.
  - **`breaks_at`:** Inner accumulation loop on `4096×4096` (`B=1`) drops from `94.89 µs` to `1444.22 µs` (**`15.22×` slowdown**), because row-major nibble storage prevents broadcasting one 16-entry LUT register across 128 output rows simultaneously.
  - **`salvage`:** The 16-entry activation LUT itself is identical; offline repacking into `[M/128, K/4, 64]` bitplanes completely eliminates the bottleneck at zero inference cost.
  - **`closeness`:** Only viable if weights change dynamically every forward pass (e.g., activation-activation attention $QK^T$), where online transposition cost would have to be amortized across $M$.

- **`kind`:** `hardware_wall`
  - **`strategy`:** Direct 8-bit / FP8 256-entry lookup-table GEMV (`lut_8bit_256entry_gemv`, `g=1`) replacing multiply-accumulate with table gathers.
  - **`breaks_at`:** `2^8 = 256` entries exceeds the 16-byte SIMD `vpshufb` register width by `16×`, and at `K=4096` consumes `4096 KiB` (`4 MiB`), spilling 48 KiB L1d by `85×` and 2 MiB L2 by `2×` — yielding `47327.82 µs` vs AVX-512 VNNI INT8 `703.34 µs` (**`67.29×` slowdown**).
  - **`salvage`:** Bit-serial decomposition splits `b`-bit weights into `b` independent 1-bit passes over the *same* 16-entry LUT, keeping L1d footprint constant at `32 KiB` (`g=4`) — effective up to `b <= 4` (`3.28×` over Deq-FMA at `B=1`), though by `b=8` native INT8 VNNI (`703 µs`) still beats 8 bit-serial passes (`~850 µs`).
  - **`closeness`:** Would require dedicated hardware 256-entry SRAM LUT units (in-SRAM/near-memory PIM) rather than CPU SIMD `vpshufb`.

- **`kind`:** `regime_inversion`
  - **`strategy`:** Using T-MAC bit-serial LUT-GEMV for medium-to-large batch inference (`B >= 16–64`) or prefill on CPUs/GPUs with 2D matrix engines.
  - **`breaks_at`:** On Xeon AVX-512 (`4096×4096`, INT4), 2D-tiled Dequant-VNNI GEMM overtakes T-MAC Split-I16 between `B=16` (`1.20×` T-MAC win) and `B=32` (**`1.35×` VNNI win**: `10539.31` vs `14225.20 µs`), widening to **`1.78×`** at `B=64` (`15890.39` vs `28303.72 µs`). On AMX-INT8 and H100 SXM5 Tensor Cores, crossover collapses to **`B* = 2–3`** (`17×–65×` slower by `B=64`) due to `32 KiB/token` L1d spill at `B >= 2` and lack of 2D systolic activation reuse.
  - **`salvage`:** Hybrid runtime dispatcher: route `B < B*` (single-token decode / small speculative drafts) to T-MAC Split-I16 LUT-GEMV and `B >= B*` (prefill / large continuous batches) to 2D-tiled Dequant-VNNI / AMX / Tensor-Core GEMM.
  - **`closeness`:** Increasing `B*` on CPU requires K-tiling the LUT (`K_tile = 512–1024`) to keep multi-token LUTs L1d-resident, which still cannot match 2D AMX/TC systolic throughput once compute-bound.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Packing 1.58-bit ternary weights in dense Base-3 format (5 trits/byte, `3^5 = 243` states) via either Base-3 arithmetic unpack-FMA (`dequant_fma_ternary_base3_batched`) or a 243-entry direct gather LUT (`lut_ternary_base3_243_gemv`).
  - **`breaks_at`:** At `4096×4096` (`B=1`), Base-3 unpack-FMA runs in `11064.72 µs` (**`51.25×` slowdown**) and Base-3 243-entry gather LUT runs in `2187.92 µs` (**`10.13×` slowdown**, `777.41 KiB` table spilling 48 KiB L1d by `16.2×`) versus 2-bit bit-serial T-MAC (`215.90 µs`).
  - **`salvage`:** Store 1.58-bit ternary weights as 2 transposed 1-bit bitplanes (`pos`, `neg`) in RAM/L2 (using `2.0` bits/weight during compute) and only compress to Base-3 (`1.6` bits/weight) at rest on disk/network if storage capacity is strictly constrained.
  - **`closeness`:** Base-3 5-trit LUTs only become competitive on custom ASICs/FPGAs with dedicated 243-entry LUT SRAM banks or ternary-native arithmetic units.

## Open Frontier (Reductions & Next Subgoals)
- [ ] **K-Tiled Multi-Token LUT (`B=2..8`)**: Tile `K` into `K_tile = 1024` (`8 KiB/token`) so `B=4` Split-I16 LUTs stay strictly inside 48 KiB L1d without spilling, pushing the VNNI crossover $B^*$ higher for speculative decoding (`B=4..8`).
- [ ] **Multi-Core OpenMP Scaling & DRAM Bandwidth Roofline**: Measure 16–64 core Xeon scaling on `8192×8192` / `11008×4096` where T-MAC transitions from L2/vpshufb compute-bound to DRAM bandwidth-bound.
- [ ] **Hybrid T-MAC + AMX Dispatcher**: Benchmark dynamic runtime switching between AVX-512BW T-MAC (`B=1`) and Sapphire Rapids AMX-INT8 (`B >= 2`) inside a unified linear layer.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 5.2:** `[Empirical Note — Promising]` Real compiled C++20 `AVX-512BW` T-MAC Bit-Serial Transposed Split-Byte INT16 LUT kernels (`tmac-lut-gemv-kernel/`) achieve exact `0`-error integer parity (`<= 8.583e-6` vs FP32 across 20/20 LLM shapes up to `8192×8192`) and deliver **`13.17×`** (1-bit), **`5.82×`** (1.58-bit ternary), **`5.77×`** (INT2), and **`3.28×`** (INT4) speedups over Dequant-FMA at `B=1` (`4096×4096`), and **`40.63×`–`54.43×`** (1-bit) / **`19.03×`–`27.65×`** (1.58-bit) over FP32 SIMD, with LUT build amortized to `1.71%–3.46%` at `M=11008`. Split-Byte INT16 beats Fast Single-Byte INT8 on *both* accuracy (`0` error vs `34–41 dB` SQNR) and `B=1` wall-clock latency by avoiding `lrintf` LUT-build overhead.
- **Section 5.2:** `[Empirical Note — Not Promising / Regime Limit]` Four LUT pathways fail cleanly: (1) un-transposed row-major weight packing (`15.22×` slowdown), (2) 8-bit/FP8 direct 256-entry LUTs (`67.29×` slower than AVX-512 VNNI INT8 due to `4 MiB` L1d/L2 spill), (3) 1.58-bit Base-3 5-trit/byte packing (`51.25×` unpack-FMA / `10.13×` 243-entry LUT slowdown vs 2-bit bit-serial T-MAC), and (4) high-batch LUT-GEMV (2D-tiled Dequant-VNNI overtakes INT4 T-MAC by `1.35×` at `B=32` and `1.78×` at `B=64`; analytical crossover collapses to `B* = 2–3` on AMX-INT8 and H100 Tensor Cores).
