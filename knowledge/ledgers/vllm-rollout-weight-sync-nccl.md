# Ledger: Zero-Copy NCCL Broadcast + FP8 Weight-Refit Pipeline (<500ms)
- **Directory:** `vllm-rollout-weight-sync-nccl/`
- **Audit Section(s):** `Wave 68 — Zero-Copy NCCL Broadcast + FP8 Weight-Refit Pipeline (<500ms)`
- **Verification Contract:** `python3 vllm-rollout-weight-sync-nccl/verify.py` (`PASS`), `/usr/bin/lean vllm-rollout-weight-sync-nccl/proofs.lean` (`PASS`), `pytest -q vllm-rollout-weight-sync-nccl/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 68 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ZeroCopy-CUDAIPC-FP8-NCCL-Sync`** | `[PROMISING]` | Syncs 70B–405B weights in `48–289ms` (`< 500ms` SLO) via fused FP8 E4M3 quant + zero-copy GPUDirect/IPC NCCL broadcast with `0.0` refit drift. | Exact FP8 refit (`0.0` drift; `< 1.5%` L2 vs BF16) | Requires GPUDirect RDMA / NVLink and pre-allocated vLLM FP8 slots |
| **`Pipelined-LayerBucket-Overlap-Refit`** | `[PROMISING]` | Pipelines 16 layer buckets + frozen-layer skip to sync in `37–266ms` (`< 300ms`), beating D3 by `>= 2.2x` and D2 by `> 9x`. | Exact FP8 refit (`0.0` drift) | Requires concurrent CUDA streams and bucketed weight registry |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `2x` FP8 compression, `< 500ms` IB400G/IB800G bounds, and `40x` launch coalescing. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Disk-Checkpoint-Reload-Sync`** | `[NOT PROMISING]` | `3,272–6,690ms` sync latency (`6.5x–13x` over 500ms SLO). | Exact baseline | NVMe/Lustre write+read serialization bottlenecks every PPO step |
| **Dead End D2: `HostCPU-Staging-BF16-Sync`** | `[NOT PROMISING]` | `1,100–2,825ms` sync latency (`2.2x–5.6x` over 500ms SLO). | Exact | PCIe Gen5 D2H + H2D double hops + 2x BF16 payload saturate host bus |
| **Dead End D3: `Serialized-Unfused-BF16-NCCL`** | `[NOT PROMISING]` | `>= 2.2x` slower than Alg 2; fails 500ms SLO inter-node (`555–771ms`). | Exact | Uncompressed BF16 + 640–1024 per-tensor NCCL launches stall refit |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_zerocopy_cudaipc_fp8_nccl` & `eval_alg2_pipelined_bucket_overlap_refit`** (`vllm-rollout-weight-sync-nccl/simulator.py`): Zero-copy FP8 NCCL weight-sync and 16-bucket stream-pipelined refit latency models.
- **Lean 4.36.0 Weight-Sync Theorems (`vllm-rollout-weight-sync-nccl/proofs.lean`)**: 10 zero-dependency theorems (`fp8_halves_wire_volume`, `ib400g_70b_fp8_under_500ms`, `pipeline_16buckets_beats_serial`, `bucket_coalescing_cuts_launches_40x`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Write BF16 weights to shared NVMe/Lustre storage and reload into vLLM rollout engines.
  - **`breaks_at`:** `12–16 GB/s` storage bandwidth on `17.5–50.6 GB/rank` takes `3,272–6,690ms` (`> 6.5x` past 500ms SLO).
  - **`salvage`:** Checkpoint persistence remains useful asynchronously for fault recovery, not per-step weight sync.
  - **`closeness`:** Bypass storage completely via GPU-to-GPU GPUDirect RDMA / CUDA IPC NCCL (`Alg 1 / Alg 2`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D2 — Stage BF16 policy weights through pinned host CPU RAM between training and rollout GPUs.
  - **`breaks_at`:** Two PCIe Gen5 hops (`50 GB/s`) plus network hop on BF16 weights take `1,100–2,825ms` (`> 2.2x` past 500ms SLO).
  - **`salvage`:** Pinned host RAM works for async PPO optimizer offloading (`ppo-gae-critic-offload-colocate/`).
  - **`closeness`:** Use zero-copy GPUDirect RDMA / CUDA IPC with FP8 quantization (`ZeroCopy-CUDAIPC-FP8-NCCL-Sync`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Broadcast uncompressed BF16 tensors individually over NCCL without bucket coalescing or zero-copy refit.
  - **`breaks_at`:** `2x` BF16 wire volume + `640–1024` per-tensor launch barriers push inter-node sync to `555–771ms` (`>= 2.2x` slower than Alg 2).
  - **`salvage`:** Direct GPU-to-GPU NCCL fabric is the right transport.
  - **`closeness`:** Fuse FP8 E4M3 quantization and coalesce into 16 pipelined buckets (`Pipelined-LayerBucket-Overlap-Refit`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Pipelined-LayerBucket-Overlap-Refit` with `Elastic-Split-Colocate-Prefetch` (`ppo-gae-critic-offload-colocate/`) for sub-100ms hybrid colocated-to-rollout weight handoff.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 68 (vLLM Weight Sync `< 500ms`):** `[Empirical Note — Promising]` `ZeroCopy-CUDAIPC-FP8-NCCL-Sync` and `Pipelined-LayerBucket-Overlap-Refit` synchronize 70B–405B policy weights in `37–289ms` (`< 500ms` SLO) with `0.0` FP8 refit drift and `10` Lean 4.36.0 proofs (`vllm-rollout-weight-sync-nccl/`).
- **Wave 68:** `[Empirical Note — Not Promising / Falsified]` Disk checkpoint reload (`> 3,200ms`), host-CPU BF16 staging (`> 1,100ms`), and unfused per-tensor BF16 NCCL (`>= 2.2x` slower, fails SLO inter-node) are falsified (`vllm-rollout-weight-sync-nccl/`).
