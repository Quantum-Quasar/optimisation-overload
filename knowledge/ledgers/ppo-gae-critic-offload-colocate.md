# Ledger: Colocated vs Disaggregated Actor/Critic/Ref/RM Memory-Swapping Schedule
- **Directory:** `ppo-gae-critic-offload-colocate/`
- **Audit Section(s):** `Wave 68 — Colocated vs Disaggregated Actor/Critic/Ref/RM Memory-Swapping Schedule`
- **Verification Contract:** `python3 ppo-gae-critic-offload-colocate/verify.py` (`PASS`), `/usr/bin/lean ppo-gae-critic-offload-colocate/proofs.lean` (`PASS`), `pytest -q ppo-gae-critic-offload-colocate/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 68 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Hybrid-Colocate-AsyncSwap`** | `[PROMISING]` | Zero HBM OOM across all 70B–120B clusters (`50–106 GB` peak) while overlapping host$\leftrightarrow$GPU swaps with phase compute and preserving `< 1e-13` FP64 GAE/PPO parity. | Exact (`< 1e-13` FP64) | Requires pinned host DRAM and PCIe Gen5 / NVLink-C2C (`>= 50 GB/s`) |
| **`Elastic-Split-Colocate-Prefetch`** | `[PROMISING]` | Cuts PCIe swap traffic by `>= 60%` vs D3 via shared frozen base weights + layer-wise prefetch; `>= 1.35x` faster than D3 and `>= 2.0x` faster than feasible D2 with `0` OOM. | Exact (`< 1e-13` FP64) | Requires shared base architecture between Actor and Ref/RM (adapter delta `<= 4%`) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving D1 OOM, phase-aware feasibility, async overlap dominance, and 4-pool bubble penalty. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive-AllResident-Colocate`** | `[NOT PROMISING]` | `136.6–226.0 GB/GPU` peak HBM — immediate OOM on 80 GB, 141 GB, and 192 GB GPUs. | Exact baseline | 4 models + 2 optimizer shards + KV cache exceed single-GPU HBM |
| **Dead End D2: `Static-Disaggregated-4Pool`** | `[NOT PROMISING]` | `>= 2.0x` slower than Alg 2 (or OOM on 80 GB from reduced DP sharding) due to `> 50%` synchronous PPO phase bubbles. | Exact | Synchronous on-policy PPO barriers leave 3 of 4 pools idle each phase |
| **Dead End D3: `Sync-StopTheWorld-Offload`** | `[NOT PROMISING]` | Blocking full-model PCIe swaps add `35–65%` exposed stall (`>= 1.35x` slower than Alg 2). | Exact | Unoverlapped host$\leftrightarrow$GPU barriers stall compute cores |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_hybrid_colocate_async_swap` & `eval_alg2_elastic_split_colocate_prefetch`** (`ppo-gae-critic-offload-colocate/simulator.py`): Phase-aware HBM residency and async PCIe/C2C overlap models for multi-model RLHF/RLVR.
- **Lean 4.36.0 Colocation Theorems (`ppo-gae-critic-offload-colocate/proofs.lean`)**: 10 zero-dependency theorems (`phase_rollout_lt_naive`, `async_overlap_strictly_faster`, `shared_base_cuts_ref_rm_swap`, `static_4pool_strictly_slower`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Keep Actor, Critic, Ref, RM weights, optimizer states, and KV cache simultaneously resident in GPU HBM.
  - **`breaks_at`:** `4W + 2O + K + A = 136.6 GB > 80 GB` (H100) and `226.0 GB > 192 GB` (B200) for 70B–120B PPO.
  - **`salvage`:** Single-phase active working set fits comfortably in `<= 65%` of HBM.
  - **`closeness`:** Evict inactive phase states asynchronously to pinned host DRAM (`Hybrid-Colocate-AsyncSwap`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Statically partition GPUs into 4 isolated pools (Rollout, Ref/RM, Actor-Train, Critic-Train).
  - **`breaks_at`:** Synchronous on-policy PPO barriers force `> 50%` idle GPU-seconds (`>= 2.0x` slower step time) and shrink DP sharding per pool.
  - **`salvage`:** Disaggregation can work in deeply asynchronous off-policy RLVR (`tau >= 2` staleness).
  - **`closeness`:** Colocate all 4 phases on the full cluster (`Alg 1 / Alg 2`) for synchronous on-policy PPO.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Colocate with blocking stop-the-world PCIe offload barriers between every phase.
  - **`breaks_at`:** Full unoverlapped swap volume (`6W + 4O`) adds `35–65%` exposed stall (`>= 1.35x` slower than Alg 2).
  - **`salvage`:** Zero-OOM phase-aware memory footprint is preserved.
  - **`closeness`:** Double-buffer async prefetch and pin shared base weights (`Elastic-Split-Colocate-Prefetch`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Elastic-Split-Colocate-Prefetch` with `ZeroCopy-CUDAIPC-FP8-NCCL-Sync` (`vllm-rollout-weight-sync-nccl/`) for hybrid colocated-rollout clusters.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 68 (PPO/GAE Colocation & Offload):** `[Empirical Note — Promising]` `Hybrid-Colocate-AsyncSwap` and `Elastic-Split-Colocate-Prefetch` eliminate HBM OOM across 70B–120B PPO clusters, cut PCIe swap volume by `>= 60%`, and beat static 4-pool disaggregation by `>= 2.0x` and blocking offload by `>= 1.35x` with `< 1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`ppo-gae-critic-offload-colocate/`).
- **Wave 68:** `[Empirical Note — Not Promising / Falsified]` All-resident 4-model colocation (100% OOM), static 4-pool disaggregation (`>= 2.0x` bubble penalty), and blocking stop-the-world PCIe offload (`>= 1.35x` stall) are falsified (`ppo-gae-critic-offload-colocate/`).
