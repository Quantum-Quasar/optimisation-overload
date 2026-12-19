# Graveyard: Rejected Naive FSDP Scheduling Designs (`fsdp2-dtensor-comm-overlap-sched`)

All 4 entries below are falsified with exact quantitative `breaks_at` thresholds on H100 SXM5 (80 GB HBM3, 989 TFLOPS BF16, 44 GB/s inter-node NDR IB busbw).

## 1. Naive Full-Model Prefetching (`FSDP2-FullPrefetch`)
- **`kind`:** `hardware_wall`
- **`strategy`:** AllGather all `L * P` model parameters upfront before the forward pass to eliminate per-layer collective launch bubbles.
- **`breaks_at`:** Unsharded BF16 weight + grad footprint `2 * 2 * M` exceeds `80 GB` HBM3 as soon as `M > 20B` parameters. At **70B @ 64 H100s**, peak HBM hits **`309.85 GB`** (`3.87×` H100 capacity, OOM); at **405B @ 256 H100s**, peak HBM hits **`1,663.84 GB`** (`20.8×` capacity, OOM). Formalized in Lean 4 Theorem 9 (`full_prefetch_oom_certificate`).
- **`salvage`:** Upfront prefetching only for the first `k` parameters (`k = 1..4`) hides cold-start latency at `O(k * s_p)` HBM cost.
- **`closeness`:** Survives only on small models (`<= 7B`, `32.70 GB` peak HBM at 64 H100s) while still slower than `FSDP2-PrefetchOpt(k*=4)` (`1117.56` vs `1053.48 ms`).

## 2. Coarse Layer-Level FlatParameter Sharding (`FSDP1-FlatParam`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Concatenate all `P = 7` parameter tensors of a transformer block into one monolithic `FlatParameter`, double-buffer for 1-layer prefetch, and allocate a flat gradient buffer (`3 * S_layer * 1.08`).
- **`breaks_at`:** Transient parameter HBM scales with full layer size `3.24 * P * s_p` instead of `(k + 2) * s_p`, inflating transient HBM by **`5.67×`** on **405B @ 256 H100s** (`20.829` vs `3.673 GB`, pushing peak HBM `47.51 -> 64.66 GB`, `+17.15 GB`) and **`4.54×`** on **70B @ 64 H100s** (`5.670` vs `1.250 GB`). Full-layer cold-start/drain bubbles + 6% flat-buffer copy overhead also regress step time by **`+5.5% to +6.6%`** across all 7 configs. Formalized in Lean 4 Theorem 3 (`fsdp2_memory_strictly_dominates_fsdp1`).
- **`salvage`:** Collective coalescing reduces launch count when `N` is very large and individual tensors are tiny (`< 1 MB`), but per-parameter DTensor fusion is unnecessary at 7B–405B projection sizes.
- **`closeness`:** Competitive only on tiny hidden dimensions (`hidden_dim <= 1024`) where kernel-launch latency dominates bandwidth.

## 3. Unoverlapped Per-Parameter Sharding (`FSDP2-NoOverlap`, `k = 0`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Minimize transient HBM (`2 * s_p`) by executing AllGather and ReduceScatter synchronously on the default compute stream with zero prefetching.
- **`breaks_at`:** Exposes `100%` of collective communication on the critical path (`0.00%` hidden), inflating step time by **`+75.8%`** on **7B @ 64 H100s** (`1851.79` vs `1053.48 ms`), **`+71.6%`** on **70B @ 64 H100s** (`17746.74` vs `10340.90 ms`), and **`+33.4%`** on **405B @ 256 H100s** (`84730.00` vs `63537.38 ms`), collapsing achieved throughput from `332.7 -> 193.9 TFLOPS/GPU` on 70B. Formalized in Lean 4 Theorem 6 (`overlap_beats_no_overlap`).
- **`salvage`:** Exact minimal transient HBM floor (`2 * s_p`) serves as the fallback mode when remaining HBM headroom `< s_p`.
- **`closeness`:** Justifiable only when remaining HBM headroom cannot hold even `k = 1` prefetched parameter (`< 0.25 GB` on 70B, `< 0.92 GB` on 405B).

## 4. Fixed Deep Prefetching (`k = 4`) in Bandwidth-Bound 405B Regimes
- **`kind`:** `false_step`
- **`strategy`:** Hard-code `k = 4` prefetch depth across all model scales regardless of the bandwidth-compute crossover.
- **`breaks_at`:** On **405B @ 256 H100s** (`microbatch_tokens=4096`), inter-node AllGather bandwidth (`44 GB/s` IB) dominates per-parameter GEMM compute, so increasing depth from `k* = 2` to `k = 4` yields **`< 0.25%`** step-time gain while wasting **`+1.837 GB`** of HBM (`47.51 -> 49.34 GB`). Formalized in Lean 4 Theorem 8 (`beyond_min_hiding_depth_wastes_hbm`).
- **`salvage`:** `k = 4` remains optimal on startup-latency-sensitive `7B` and `70B @ 1024 H100s` configs; adaptive Pareto selection (`FSDP2-PrefetchOpt`) captures both regimes automatically.
- **`closeness`:** Beneficial only when startup latency `startup_ms / k` remains a non-trivial fraction (`>= 0.25%`) of step time and HBM headroom is abundant.
