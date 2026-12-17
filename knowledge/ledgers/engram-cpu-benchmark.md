# Ledger: Engram CPU Benchmark — Weights-Free Locality, Coalescing & Reciprocal-Hash Optimization
- **Directory:** `engram-cpu-benchmark/`
- **Audit Section(s):** `Section 6`, `Section 8.1`
- **Verification Contract:** `make test` (`PASS` — 5 Loop-1 gates + 4 Loop-2 gates, 0 mismatches, 0-ULP FP32 parity)
- **Last Updated:** Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Loop 1 `V1_FastMod` / `V2_SIMD_FastMod` (64-by-32 Barrett)** | `[PROMISING]` | Pure ID calc: `80.84 ns/tok` (`3.09×` vs `divq` `250.16 ns/tok`, Loop 1); Loop 2 11-trial median: `168.52 ns/tok` (`2.51×`) scalar / `142.91 ns/tok` (`2.96×`) AVX-512 vs `422.32 ns/tok` `divq` | Yes (0 mismatches across 496,752 `(x, P)` pairs) | Eliminates `divq` latency across 48 heads/tok; scalar `mulq` competes closely with 4-`vpmuludq` AVX-512 emulation on Sapphire Rapids. |
| **Loop 1 `V4a_RowDedup` (Per-Row Open-Addressing Dedup)** | `[NOT PROMISING]` | `0.44×–0.95×` vs `V0` on L3-warm & low-locality workloads; probing `48 × B` row IDs costs `0.22–1.12 µs/tok` | Yes (bit-identical) | Directly confirms audit's falsification risk for naive per-row hashing; 16× too many probes vs order-level dedup. |
| **Loop 1 `V4b_NgramDedup` vs `V5_ZeroCopy_Dedup`** | `[PROMISING]` (high locality) / `[MIXED]` (uniform) | `V5` achieves **`1.60×` (`-37.6%`)** DRAM-cold `repeated_turn` (`B=32`, `0.983` vs `1.576 µs`) and **`1.53×` (`-34.8%`)** L3-warm (`B=8`), but regresses to **`0.82×–0.96×`** on 100%-unique `uniform_ctrl` | Yes (bit-identical via `inv_map` reconstruction) | Order-level dedup cuts probes 16× (`3B` vs `48B`) and `V5` eliminates duplicate `[B, 48, W]` output writes; requires adaptive gating to avoid indirection overhead on unique streams. |
| **Pathway A1: `A1_AVX512_IFMA` (`vpmadd52` Exact Modulo)** | `[PROMISING]` | **`57.93 ns/tok`** (`1.21 ns/head`, **`7.29×`** vs `divq` `422.32 ns/tok`, **`2.91×`** vs scalar Barrett) | Yes (0 mismatches across 497,232 pairs for $P < 2^{20}$) | 3 single-cycle `vpmadd52` instructions across 8 lanes; valid for all odd primes $P < 2^{20}$ (tables up to 12 GiB). |
| **Pathway A3/A4: `A3_Lemire32_Fold` / `A4_Pow2_Mixer`** | `[PROMISING]` (train-from-scratch only) | **`26.72 ns/tok`** (`15.81×` vs `divq`) for Lemire32 vs `27.13 ns/tok` (`15.57×`) for Pow2 | *No* (hash-changing; incompatible with pretrained checkpoints) | Lemire32 matches Pow2 bitmask speed while retaining prime table sizes; requires training from scratch. |
| **Pathway B: Fused FP32 Projection (`B2_FusedDir`, `B4_Adaptive`)** | `[PROMISING]` | **`1.15×–1.47×`** across all 3 traces (`6.271` vs `9.236 µs` on `zipf_prose B=8`; `8.554` vs `11.877 µs` on `uniform_ctrl B=32`, **0 regression**) | Yes (0-ULP `memcmp == 0` bit-identical FP32) | Collapses write traffic 24× (`12,288` $\to$ `512 B/tok`); `B4_Adaptive` routes 90–92% of low-locality steps to `B2_FusedDir`, eliminating `V5`'s uniform regression. |
| **Pathway C1/C2: 2 MiB HugePages + Layer-Interleaved Prefetch** | `[PROMISING]` | `C1` HugePages: **`1.09×`** on 1 GiB `uniform_ctrl` (`9.363` vs `10.227 µs`); `C2` Layer-Interleaved: **`1.04×–1.07×`** across traces | Yes (bit-identical) | Cuts 4 KiB dTLB misses on 1 GiB random access and hides L0↔L1 DRAM latency. |
| **Pathway C3/C4: Radix-Sort Gather & 2T OpenMP (VM)** | `[NOT PROMISING]` | `C3` RadixSort: **`0.90×–0.97×`** (`sort=1.24–1.25 µs`); `C4` OpenMP 2T: **`0.33×–0.37×`** (`33.59–37.04` vs `12.31 µs`) | Yes (bit-identical) | Sorting turns ascending reads into random scattered writes; 2-vCPU KVM spin-barrier exceeds `B=32` batch work. |
| **Pathway D: Count-Min Sketch Hot-Row Software Cache** | `[NOT PROMISING]` (local DRAM) | `D1` (32 KiB) / `D2` (128 KiB): **`0.51×–1.00×`** on `zipf_prose` (`<1%` hit), **`0.76×–0.86×`** on `repeated_turn` (`28–40%` hit) vs `B2_HW_L3_Ref` | Yes (0-ULP bit-identical) | 105 MiB hardware L3 beats software tag/CMS overhead on all 48 heads/tok; viable only over high-latency remote links (PCIe/CXL/NVMe `>500 ns`/miss). |

## Reusable Verified Primitives (For Other Problems)
- **Exact 64-by-32 AVX-512 IFMA Modulo (`engram_loop2.hpp`, `A1_AVX512_IFMA`)**: Precomputes $R = 2^{32} \bmod P$ and $M_{52} = \lfloor 2^{52}/P \rfloor$ to reduce 64-bit hashes modulo any prime $P < 2^{20}$ in 3 `vpmadd52` instructions across 8 lanes (`57.93 ns/tok`, 0 mismatches across 497,232 pairs).
- **Order-Level $n$-Gram Deduplication + Adaptive Locality Gate (`engram_core.hpp`, `engram_loop2.hpp`, `B4_Adaptive_Gate`)**: Cuts hash probes 16× (`3B` vs `48B`) and routes steps dynamically between zero-copy dedup (`V5`) and direct ZMM FMA fusion (`B2_FusedDir`) with 0-ULP FP32 parity.
- **LFB-Safe 2-Line Prefetch Discipline (`PF_DIST=6`)**: Restricting software prefetch to cache line 0 + midpoint avoids overflowing Sapphire Rapids' 16-entry Line Fill Buffer (LFB).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Per-table row-ID open-addressing deduplication (`V4a_RowDedup`, probing `48 × B` IDs per step).
  - **`breaks_at`:** `48 × B` probes cost `0.22–1.12 µs/tok`, yielding `0.44×–0.95×` net slowdown vs `V0` on L3-warm and low-locality traces.
  - **`salvage`:** Order-level deduplication (`V4b`/`V5`) over the 3 $n$-gram orders reduces probes 16× (`0.020–0.038 µs/tok`).
  - **`closeness`:** Already superseded by `V5` + `B4_Adaptive_Gate`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** 2-pass LSD radix-sort gather (`C3_RadixSort_Gather`) to exploit DRAM row-buffer locality.
  - **`breaks_at`:** Sorting costs `1.24–1.25 µs/tok` and converts sequential output writes into scattered writes, regressing `0.90×–0.97×` vs `V3`.
  - **`salvage`:** `C2_LayerInterleaved` prefetch achieves `1.04×–1.07×` without sorting or scattered writes.
  - **`closeness`:** Only viable if batch size $B \gg 1024$ and writes are fused into a bucketed reduction kernel.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Count-Min Sketch + L1/L2 software hot-row cache (`D1_CMS_K128`, `D2_CMS_K512`) over local DRAM.
  - **`breaks_at`:** Per-head CMS update + tag check overhead on 48 heads/tok loses to Sapphire Rapids' 105 MiB hardware L3 (`0.51×–0.86×` on `zipf_prose`/`repeated_turn`, `<1%` hit rate on heavy 4-gram Zipf tail).
  - **`salvage`:** Bit-exact `0-ULP` cache admission/lookup primitive in `engram_loop2.hpp`.
  - **`closeness`:** Becomes viable when backing tables reside behind a high-latency link (CXL/PCIe/NVMe at `>500 ns`/miss) rather than local DRAM + large L3.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Multi-threaded OpenMP batch parallelism (`C4a`/`C4b`, 2 threads) on small batch `B=32` inside a 2-vCPU KVM VM.
  - **`breaks_at`:** Spin-barrier and KVM vCPU scheduling overhead inflate latency from `12.308 µs` to `33.592–37.040 µs` (`0.33×–0.37×`).
  - **`salvage`:** Thread-safe hoisted parallel region (`C4b`) verified bit-identical to `B0`.
  - **`closeness`:** Requires bare-metal multi-core NUMA CPUs with larger batches ($B \ge 128$) and pinned cores.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Validate `A1_AVX512_IFMA` + `B4_Adaptive_Gate` + `C1_HugePages` on bare-metal multi-socket servers with `perf stat` (L3 misses, dTLB walk cycles, LFB stalls) and real BPE corpora (ShareGPT, The Stack).
- [ ] Measure `D1`/`D2` software hot-row cache under simulated CXL/NVMe `500–2000 ns` backing latency.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6 / Section 8.1 (Engram CPU/DRAM Lookup):** `[Empirical Note — Promising]` Loop 1–2 C++20 benchmarks (`engram-cpu-benchmark/`) prove exact `A1_AVX512_IFMA` (`vpmadd52`) cuts 48-head ID calculation **`7.29×`** (`57.93 ns/tok`, 0 mismatches across 497,232 pairs), and `B4_Adaptive_Gate` (fused ZMM FMA + order-level zero-copy dedup) delivers **`1.15×–1.47×`** end-to-end 0-ULP exact speedups with zero regression on 100%-unique streams (`V5` alone hits **`1.60×`** on high-locality `repeated_turn`).
- **Section 8.1 (Falsified Engram Sub-Pathways):** `[Empirical Note — Not Promising]` Naive per-row dedup (`V4a`, `0.44×–0.95×`), radix-sort gather (`C3`, `0.90×–0.97×`), and CMS software hot-row caching over local DRAM (`D1`/`D2`, `0.51×–0.86×` vs 105 MiB HW L3) are falsified on local DRAM; software hot-row caching requires remote `>500 ns` backing storage.
