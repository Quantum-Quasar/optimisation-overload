# Ledger: GQA KV-Head Replication vs All-Gather Trade-Off When TP Degree Exceeds KV Heads
- **Directory:** `gqa-kv-head-replication-tp/`
- **Audit Section(s):** `Wave 74 — Attention Variants & State-Space Hybrids (GQA TP > H_kv)`
- **Verification Contract:** `python3 gqa-kv-head-replication-tp/verify.py` (`PASS`), `/usr/bin/lean gqa-kv-head-replication-tp/proofs.lean` (`PASS`), `pytest -q gqa-kv-head-replication-tp/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 74 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Subgroup-SeqShard-LSE-Merge-TP`** | `[PROMISING]` | Exact `R x` KV memory reduction (`2x` at TP16, `4x` at TP32); `16132x` less comm than D2 at `L=128K`; `1.66x–3.63x` faster than D1 and `8.78x–50.1x` faster than D2 at `L >= 32K`. | Exact (`4.44e-16` FP64) | Dominant for all `L > L_crit` or memory-bound batching |
| **`Adaptive-Dual-Regime-KV-Router`** | `[PROMISING]` | `0` OOMs; matches D1 at short context (`200 us` at `L=2K`) and routes to Alg1 above `L_crit` (`3851 us` at `32K`, `7070 us` at `128K`). | Exact (`4.44e-16` FP64) | Globally Pareto-optimal across all context lengths |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `R x` memory reduction, `>16000x` comm savings at 128K, and `R x` batch scaling. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive-Full-KV-Replication`** | `[NOT PROMISING]` | Replicates KV cache `R x` (`85.90 GB/rank` OOM at TP32 128K vs `40 GB` budget; `68.72 GB/rank` OOM at Qwen-GQA4 64K). | Exact | Fails at long context / high batch due to `R x` HBM explosion |
| **Dead End D2: `Unoverlapped-KV-AllGather-Every-Step`** | `[NOT PROMISING]` | Gathers `O(B * L * d)` KV bytes per layer (`4033x–16132x` more comm than Alg1), exploding latency to `354.5 ms` at 128K. | Exact | Interconnect bandwidth wall whenever `L >> G` |
| **Dead End D3: `Duplicate-KV-With-Redundant-Comm`** | `[NOT PROMISING]` | Pays both `R x` replicated KV memory AND subgroup collective overhead every layer. | Exact | Strictly dominated by D1 and Alg1 in every regime |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_subgroup_seqshard_lse` & `compute_crossover_seq_len`** (`gqa-kv-head-replication-tp/simulator.py`): Closed-form TP-subgroup KV sharding + LSE-merge latency/memory roofline and crossover calculator.
- **Lean 4.36.0 GQA-TP Theorems (`gqa-kv-head-replication-tp/proofs.lean`)**: 10 zero-dependency theorems (`seqshard_exact_R_mem_reduction`, `comm_seqshard_lt_kv_allgather`, `max_batch_scales_by_R`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Replicate each KV head `R = P / H_kv` times across TP ranks so attention runs with zero KV communication.
  - **`breaks_at`:** Exceeds `40 GB/rank` HBM KV budget at `L = 128K, B = 16, TP = 32` (`85.90 GB/rank` OOM) and `L = 64K, B = 32, H_kv = 4, TP = 16` (`68.72 GB/rank` OOM), and reads `R x` more HBM bytes than Alg1 for all `L > L_crit` (`~2.3K–13.1K`).
  - **`salvage`:** Still optimal when `L < L_crit` and KV memory utilization is `< 80%` (e.g., `200 us` at `L = 2K`).
  - **`closeness`:** Gate replication behind `Adaptive-Dual-Regime-KV-Router` (`L < L_crit` and capacity slack).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Shard KV cache `1/R` per rank to save memory, then AllGather the full KV cache across the `R`-rank subgroup before attention.
  - **`breaks_at`:** Communication scales as `O(B * L * d)` instead of `O(B * G * d)`, transmitting `4033x` more bytes at `L = 32K` and `16132x` more bytes at `L = 128K` (`354.5 ms` vs `7.07 ms` for Alg1).
  - **`salvage`:** `1/R` per-rank KV memory footprint is preserved.
  - **`closeness`:** Keep KV stationary on each rank and AllGather only `Q` + ReduceScatter `(O, LSE)` (`Subgroup-SeqShard-LSE-Merge-TP`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Replicate KV weights and KV cache across subgroup ranks while still issuing a per-step subgroup KV collective.
  - **`breaks_at`:** Strictly worse than D1 on latency (`+comm_latency_us` per layer) and strictly worse than Alg1 on both memory (`R x`) and long-context latency.
  - **`salvage`:** None beyond independent local KV projection computation.
  - **`closeness`:** Eliminate redundant subgroup KV sync when replicating, or adopt Alg1 sequence sharding.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Subgroup-SeqShard-LSE-Merge-TP` with ragged paged-KV load balancing when variable-length requests create uneven `L_b / R` shards.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 74 (GQA KV-Head Replication vs All-Gather under TP > H_kv):** `[Empirical Note — Promising]` `Subgroup-SeqShard-LSE-Merge-TP` and `Adaptive-Dual-Regime-KV-Router` achieve exact `R x` KV-memory reduction, `16132x` lower communication than full KV AllGather at `L = 128K`, `4.44e-16` FP64 parity, and `10` verified Lean 4.36.0 theorems (`gqa-kv-head-replication-tp/`).
- **Wave 74:** `[Empirical Note — Not Promising / Falsified]` Naive full KV replication (`R x` HBM OOM at `128K/TP32`), full-KV AllGather (`354.5 ms` interconnect stall), and duplicate-KV-with-redundant-comm are falsified (`gqa-kv-head-replication-tp/`).
