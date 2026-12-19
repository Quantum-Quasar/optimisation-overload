# DeepSpeed ZeRO-3 Partitioned Parameter Gather-Compute-Release & Reduce-Scatter

**OSS Source Concept:** [`microsoft/DeepSpeed`](https://github.com/microsoft/DeepSpeed) ZeRO Stage 3 — eliminating `N_d`-way replication of model parameters, gradients, and AdamW optimizer states across `N_d` data-parallel ranks via on-demand layerwise `AllGather` → Compute → immediate Release + `ReduceScatter`, achieving exact `N_d×` persistent memory collapse with bit-exact equivalence to Replicated DDP and strictly **`1.5×`** DDP ring communication volume.

## Sharding Algebra

For a model with `Ψ` parameters trained with mixed-precision AdamW (`2B` FP16 params + `2B` FP16 grads + `12B` FP32 master/momentum/variance = `16Ψ` bytes):
- **Stage 0 (DDP):** `16Ψ` bytes/rank; Ring `AllReduce` = `2 · ((N_d - 1)/N_d) · Ψ` elems.
- **Stage 1 (ZeRO-1):** `(4 + 12/N_d) · Ψ` bytes/rank; `ReduceScatter + AllGather` = `1.0×` DDP comm.
- **Stage 2 (ZeRO-2):** `(2 + 14/N_d) · Ψ` bytes/rank; `ReduceScatter + AllGather` = `1.0×` DDP comm.
- **Stage 3 (ZeRO-3):** `(16/N_d) · Ψ` persistent bytes/rank (`N_d×` collapse!) + transient single-layer buffer `O(L_max)`; 2 `AllGather`s (fwd + bwd) + 1 `ReduceScatter` (grads) = `3 · ((N_d - 1)/N_d) · Ψ` elems (**exact `1.5×` DDP comm**, independent of `N_d`).

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`), verified via `/home/spark/.elan/bin/lean proofs.lean` (**14 main theorems**, 16 total verified `theorem` declarations):

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `zero3_exact_Nd_memory_collapse` | `N_d * memZero3 S = memDDP N_d S` (exact `N_d×` persistent memory collapse) |
| 2 | `zero1_exact_formula` | Cleared-denominator ZeRO-1 memory `(4 + 12/N_d) * Ψ` |
| 3 | `zero2_exact_formula` | Cleared-denominator ZeRO-2 memory `(2 + 14/N_d) * Ψ` |
| 4 | `zero_stage_memory_monotonicity` | Strict `memZero3 < memZero2 < memZero1 < memDDP` for `N_d ≥ 2, S > 0` |
| 5 | `zero3_cluster_redundancy_eliminated` | Eliminates exactly `(N_d - 1) · 16Ψ` bytes of redundant cluster memory |
| 6 | `zero3_comm_exact_1_5x_ddp` | `2 * commZero3 N_d S = 3 * commDDP N_d S` (exact `1.5×` DDP, independent of `N_d`) |
| 7 | `zero12_comm_equals_ddp` | ZeRO-1 and ZeRO-2 incur exact `1.0×` DDP communication |
| 8 | `zero3_comm_overhead_exact` | Exact ZeRO-3 comm overhead equals one `ringAllGather` (backward re-gather) |
| 9 | `allGather_map_commutes` | `AllGather` commutes with elementwise unary operations on shards |
| 10 | `allGather_shardZipOp_commutes` | `AllGather` commutes with shardwise binary updates (e.g., local AdamW) |
| 11 | `reduceScatter_allGather_eq_allReduce` | `AllGather(ReduceScatter(grads)) = AllReduce(grads)` |
| 12 | `zero3_step_exact_ddp_equivalence` | Full ZeRO-3 step (`ReduceScatter → local AdamW → AllGather`) = global DDP step |
| 13 | `zero3_layerwise_peak_beats_ddp` | Layerwise peak memory (including `4 * L_max` prefetch buffer) strictly beats DDP |
| 14 | `prefetch_overlap_latency_bound` | Async prefetch `max(t_comp, t_comm) < t_comp + t_comm` and hides comm when `t_comm ≤ t_comp` |

## Verified Benchmark Results (`sim.py`)

6-layer MLP with intentionally non-divisible widths (`129 → 257 → 257 → 257 → 257 → 131 → 65`, `Ψ = 274,706` params), 5 full AdamW steps:

| `N_d` | Stage | Persistent Mem (MB/rank) | Persistent Reduction | Peak Active Mem (MB/rank) | Peak Reduction | Comm Volume / Step | Comm vs DDP | 5-Step Param Diff | 5-Step Loss Diff |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Stage 0 (DDP) | 4.395 | 1.00× | 4.395 | 1.00× | 412,059.0 | 1.00× | — | — |
| 4 | Stage 1 (ZeRO-1) | 1.923 | 2.29× | — | — | 412,059.0 | 1.00× | — | — |
| 4 | Stage 2 (ZeRO-2) | 1.511 | 2.91× | — | — | 412,059.0 | 1.00× | — | — |
| 4 | **Stage 3 (ZeRO-3)** | **1.099** | **4.00×** | **1.364** | **3.22×** | **618,088.5** | **1.50×** | **`0.000e+00`** | **`0.000e+00`** |
| 8 | Stage 0 (DDP) | 4.395 | 1.00× | 4.395 | 1.00× | 480,735.5 | 1.00× | — | — |
| 8 | Stage 1 (ZeRO-1) | 1.511 | 2.91× | — | — | 480,735.5 | 1.00× | — | — |
| 8 | Stage 2 (ZeRO-2) | 1.030 | 4.27× | — | — | 480,735.5 | 1.00× | — | — |
| 8 | **Stage 3 (ZeRO-3)** | **0.549** | **8.00×** | **0.815** | **5.40×** | **721,103.2** | **1.50×** | **`0.000e+00`** | **`0.000e+00`** |

- **Async Prefetch Overlap:** Eliminates blocking `AllGather` stalls for a **`1.75×`** step-time speedup (`0.0673 ms → 0.0385 ms` at `N_d = 8`).
- **FP16 No-Master Ablation:** Pure FP16 updates at `lr = 1e-4` stall completely (`0.000000` movement vs `0.005001` with sharded FP32 master weights).

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r10-oss-deepspeed-zero-offload-ring/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r10-oss-deepspeed-zero-offload-ring/sim.py
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r10-oss-deepspeed-zero-offload-ring/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache frontier-opt-r10-oss-deepspeed-zero-offload-ring/
```
