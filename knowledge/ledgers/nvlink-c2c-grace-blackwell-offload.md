# Ledger: 900 GB/s NVLink-C2C Coherent Grace-Blackwell Offloading
- **Directory:** `nvlink-c2c-grace-blackwell-offload/`
- **Audit Section(s):** `Wave 53 — 900 GB/s NVLink-C2C Coherent Grace-Blackwell Offloading for Optimizer States & Cold MoE Experts`
- **Verification Contract:** `python3 nvlink-c2c-grace-blackwell-offload/verify.py` (`PASS`)
- **Last Updated:** Wave 53 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`C2C-Zipf-HotCold-MoE`** (Hot-in-HBM3e + Router-Prefetched Cold-in-LPDDR5X) | `[PROMISING]` | **`236.58 ms`** 16-layer MoE (**`1.71x`** vs F2 `404.76 ms`), **`4.00x`** HBM cut (`32.77` vs `131.07 GB`), `83.8%` hot tokens, `0.00e+00` relL2 | **Yes** (`0.00e+00` parity; 10 Lean 4 theorems) | Breaks at uniform routing (`alpha=0.0`) where hot compute drops to 25% and exposes C2C prefetch |
| **`C2C-Async-Chunk-AdamW`** (16-Chunk Full-Duplex 900 GB/s C2C Grace AdamW) | `[PROMISING]` | **`1038.57 ms`** 18B optimizer step (**`2.07x`** vs F1 PCIe `2153.60 ms`), **`0.0 GB`** HBM (`216.0 GB` on Grace LPDDR5X), `0.00e+00` relL2 | **Yes** (exact FP32 AdamW parity) | Breaks when local optimizer state exceeds 480 GB Grace LPDDR5X capacity |
| **`PCIe-Gen5-Naive-Offload`** (F1) | `[NOT PROMISING]` | `2153.60 ms` optimizer step (`1125.03 ms` pure PCIe transfer stall; `2.07x` slower than C2) | Yes | `64 GB/s` PCIe Gen5 x16 is `7.03x` slower than `450 GB/s` unidirectional NVLink-C2C (`c2c_beats_pcie5_by_7x`) |
| **`Demand-Paged-C2C-NoPrefetch`** (F2) | `[NOT PROMISING]` | `404.76 ms` 16-layer MoE (`18.31 ms/layer` serialized C2C fetch; `1.71x` slower than C1) | Yes | Unprefetched coherent demand fetch hits `512 GB/s` LPDDR5X wall (`15.6x` slower than HBM3e; `hbm3e_vs_lpddr5x_bandwidth_wall`) |

## Reusable Verified Primitives (For Other Problems)
- **`simulate_c2c_zipf_hotcold_moe` & `simulate_c2c_async_adamw` (`nvlink-c2c-grace-blackwell-offload/simulator.py`)**: Roofline-calibrated Grace-Blackwell superchip simulator for Zipfian hot-cold MoE prefetching and full-duplex chunk-pipelined Grace SVE2 AdamW.
- **`c2c_beats_pcie5_by_7x` & `hbm3e_vs_lpddr5x_bandwidth_wall` (`nvlink-c2c-grace-blackwell-offload/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of Grace-Blackwell interconnect dominance and hot-expert HBM pinning thresholds.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Standard PCIe Gen5 x16 host-pinned CPU offloading for 18B FP32 AdamW states (`PCIe-Gen5-Naive-Offload`).
  - **`breaks_at`:** `64 GB/s` unidirectional PCIe Gen5 x16 streaming `36 GB` BF16 gradients + `36 GB` BF16 weights (`1125.03 ms` wire stall, `2153.60 ms` total step — `2.07x` slower than 900 GB/s NVLink-C2C).
  - **`salvage`:** The 16-chunk CPU AdamW pipeline is directly reusable once moved onto coherent 900 GB/s NVLink-C2C (`C2C-Async-Chunk-AdamW`).
  - **`closeness`:** Viable only for very large gradient-accumulation steps (`>=16` microbatches) that amortize the `1.12 s` PCIe bounce over `>15 s` of GPU compute.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Unprefetched hardware coherent demand-paging of all 128 MoE experts from Grace LPDDR5X over NVLink-C2C (`Demand-Paged-C2C-NoPrefetch`).
  - **`breaks_at`:** Zipfian MoE routing (`alpha=1.2`) where `83.8%` of tokens hit top-32 experts; demand-fetching hot experts over `450 GB/s` C2C / `512 GB/s` LPDDR5X (`15.6x` slower than `8000 GB/s` HBM3e) serializes `18.31 ms/layer` (`404.76 ms` total, `1.71x` slower than hot-pinned prefetch).
  - **`salvage`:** Coherent NVLink-C2C works cleanly for the `96` cold experts once the top `32` hot experts are pinned in HBM3e and cold experts are router-prefetched (`C2C-Zipf-HotCold-MoE`).
  - **`closeness`:** Acceptable only for single-request latency-insensitive batch-1 decode where compute is already memory-bandwidth bound.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `C2C-Async-Chunk-AdamW` with `hierarchical-fsdp-hybrid-shard-opt/` to eliminate cross-rack FSDP sharding for 200B+ models on GB200 NVL72 racks.
- [ ] Combine `C2C-Zipf-HotCold-MoE` with dynamic online hot-set migration (LRU/exponential-decay expert counters) for shifting pretraining domain mixtures.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 53 (Grace-Blackwell 900 GB/s NVLink-C2C Offloading):** `[Empirical Note — Promising]` `C2C-Zipf-HotCold-MoE` cuts MoE HBM `4.00x` (`32.77` vs `131.07 GB`) and speeds up 16-layer MoE `1.71x` vs demand-paged C2C (`236.58` vs `404.76 ms`), while `C2C-Async-Chunk-AdamW` offloads `216.0 GB` FP32 AdamW state (`0.0 GB` HBM) `2.07x` faster than PCIe Gen5 (`1038.57` vs `2153.60 ms`, `0.00e+00` exact parity, 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` PCIe Gen5 offload stalls `1125 ms` on wire transfer, and unprefetched demand-paged C2C stalls `1.71x` on the LPDDR5X bandwidth wall.
