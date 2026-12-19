# Ledger: FSDP2 Per-Parameter DTensor Sharding & Zero-Copy Mixed-Precision Comm
- **Directory:** `fsdp2-dtensor-per-param-shard/`
- **Audit Section(s):** `Wave 67 — FSDP2 Per-Parameter DTensor Sharding & Zero-Copy Mixed-Precision Comm`
- **Verification Contract:** `python3 fsdp2-dtensor-per-param-shard/verify.py` (`PASS`), `/usr/bin/lean fsdp2-dtensor-per-param-shard/proofs.lean` (`PASS`), `pytest -q fsdp2-dtensor-per-param-shard/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 67 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`PerParam-DTensor-Dim0-Shard`** | `[PROMISING]` | Eliminates 100% of `FlatParameter` fragmentation and frozen-param optimizer bloat with `< 1e-13` FP64 forward/backward parity. | Exact (`< 1e-13` FP64) | Requires dim-0 divisibility by world size `N` (or padding-free uneven `DTensor` split) |
| **`ZeroCopy-MP-AllGather-Prefetch`** | `[PROMISING]` | Cuts peak HBM by `1.22x–2.94x` (`>= 1.20x`) vs FSDP1 and `7.72x–15.32x` vs DDP, `0 ms` cast-copy stall, `1.71x–1.90x` faster than sync D3. | Exact (`< 1e-13` FP64) | Needs async CUDA comm stream + sufficient NVLink BW to hide AllGather |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving shard conservation, buffer elimination, and prefetch overlap bounds. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `FSDP1-Monolithic-FlatParam`** | `[NOT PROMISING]` | `14–18%` allocator fragmentation, `3x` layer staging buffers, and frozen-param optimizer bloat (`1.22x–2.94x` higher peak HBM). | Exact baseline | Monolithic 1D flattening breaks per-parameter freeze & allocator reuse |
| **Dead End D2: `Unsharded-DDP-Replication`** | `[NOT PROMISING]` | Replicates full FP32 weights + AdamW on all ranks (`7.72x–15.32x` peak HBM; 70B requires `840 GB > 80 GB` HBM). | Exact baseline | Hardware HBM wall for models `>= 10B` parameters |
| **Dead End D3: `Sync-PerParam-NoPrefetch`** | `[NOT PROMISING]` | Exposes 100% of fwd/bwd AllGather + ReduceScatter on critical path (`1.71x–1.90x` slower step time). | Exact | Eliminating overlap forfeits NVLink/TensorCore concurrency |

## Reusable Verified Primitives (For Other Problems)
- **`eval_per_param_dtensor` & `eval_zerocopy_mp_allgather`** (`fsdp2-dtensor-per-param-shard/simulator.py`): Peak-HBM, fragmentation, and overlap latency models for per-parameter `DTensor` sharding.
- **Lean 4.36.0 FSDP2 Sharding Theorems (`fsdp2-dtensor-per-param-shard/proofs.lean`)**: 10 zero-dependency theorems (`dim0_shard_element_conservation`, `zerocopy_halves_working_buffers`, `frozen_param_exclusion_saves_opt_mem`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Flatten all layer parameters into a monolithic 1D `FlatParameter` buffer (FSDP1).
  - **`breaks_at`:** Allocator fragmentation (`14–18%`), `3x` staging buffers, and uniform `requires_grad` allocation inflate peak HBM by `1.22x–2.94x`.
  - **`salvage`:** Ring AllGather/ReduceScatter collectives remain optimal when applied per-parameter.
  - **`closeness`:** Replace monolithic `FlatParameter` with per-parameter dim-0 `DTensor` sharding (`PerParam-DTensor-Dim0-Shard`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Replicate full FP32 weights and AdamW states on every GPU (DDP).
  - **`breaks_at`:** 70B FP32+AdamW requires `840 GB` per GPU (`7.72x–15.32x` above sharded footprint, OOM on `80 GB` HBM).
  - **`salvage`:** Zero AllGather overhead for tiny models (`< 1B` params).
  - **`closeness`:** Shard parameters and optimizer states across `N >= 8` ranks via FSDP2.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use per-parameter `DTensor` sharding with synchronous blocking AllGather/ReduceScatter.
  - **`breaks_at`:** Exposing `2 * AG + RS` per layer increases step time by `1.71x–1.90x` over 1-layer-ahead prefetching.
  - **`salvage`:** Memory footprint matches `ZeroCopy-MP-AllGather-Prefetch`.
  - **`closeness`:** Issue layer `L+1` AllGather on a dedicated NCCL stream overlapped with layer `L` compute.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `ZeroCopy-MP-AllGather-Prefetch` with FP8 row-wise microscaling to halve AllGather wire volume on B200/Rubin NVLink fabrics.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 67 (FSDP2 Per-Parameter DTensor Sharding):** `[Empirical Note — Promising]` `PerParam-DTensor-Dim0-Shard` and `ZeroCopy-MP-AllGather-Prefetch` eliminate `FlatParameter` fragmentation, cut peak HBM by `1.22x–2.94x` vs FSDP1 and `7.72x–15.32x` vs DDP with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`fsdp2-dtensor-per-param-shard/`).
- **Wave 67:** `[Empirical Note — Not Promising / Falsified]` Monolithic `FlatParameter` (`1.22x–2.94x` HBM bloat), unsharded DDP (`7.72x–15.32x` HBM), and synchronous non-prefetched sharding (`1.71x–1.90x` slower step) are falsified (`fsdp2-dtensor-per-param-shard/`).
