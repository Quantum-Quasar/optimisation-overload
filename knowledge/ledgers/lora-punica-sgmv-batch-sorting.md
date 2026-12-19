# Ledger: Punica SGMV Batched LoRA Kernel Sorting & Rank-Bucket Padding Overhead Minimization
- **Directory:** `lora-punica-sgmv-batch-sorting/`
- **Audit Section(s):** `Wave 76 — Punica SGMV Batched LoRA Kernel Sorting & Rank-Bucket Padding Overhead Minimization`
- **Verification Contract:** `python3 lora-punica-sgmv-batch-sorting/verify.py` (`PASS`), `/usr/bin/lean lora-punica-sgmv-batch-sorting/proofs.lean` (`PASS`), `pytest -q lora-punica-sgmv-batch-sorting/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 76 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Adapter-Sorted-SGMV-Coalesce`** | `[PROMISING]` | `150.5 us` (`64` coalesced segments vs `504`, `0.0%` padding, `154.1 MB` HBM): `3.28x` faster than D1, `2.00x` vs D2, `8.81x` vs D3. | Exact (`1.1e-15` FP64) | Eliminates redundant adapter weight reloads via O(B log B) sorting |
| **`DP-Rank-Bucket-SGMV-Opt`** | `[PROMISING]` | `128.0 us` via exact 1D DP 3-bucket partition `((4,), (8, 16), (32, 64))`: `-15.0%` vs Sorted-SGMV, `3.86x` vs D1, `2.35x` vs D2, `10.36x` vs D3. | Exact (`1.1e-15` FP64) | Balances HBM padding (`36.5%` vs `464.2%`) against kernel-launch overhead |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving segment coalescing, padding identity, DP dominance, and launch fusion. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Unsorted-PerToken-SGMV`** | `[NOT PROMISING]` | `493.6 us` (`504` fragmented segments, `1,318.5 MB` HBM weight reads — `8.56x` blowup). | Exact baseline | Interleaved arrival order reloads adapter weights per token |
| **Dead End D2: `Global-MaxRank-Pad-BMM`** | `[NOT PROMISING]` | `300.5 us` (`464.2%` padding overhead, `939.5 MB` HBM weight reads — `2.35x` slower than DP). | Exact baseline | Uniform padding to `r_max = 64` wastes bandwidth on `r = 4/8` adapters |
| **Dead End D3: `Sequential-PerAdapter-GEMM`** | `[NOT PROMISING]` | `1,326.0 us` (`64` launch pairs / layer — `10.36x` slower than DP-Rank-Bucket-SGMV-Opt). | Exact baseline | Kernel-launch storm dominates GPU execution for many small-batch adapters |

## Reusable Verified Primitives (For Other Problems)
- **`solve_dp_rank_buckets` & `verify_sorted_bucketed_sgmv_fp64_parity`** (`lora-punica-sgmv-batch-sorting/simulator.py`): Exact 1D DP rank-bucket partitioner and FP64 permutation/zero-padded SGMV parity verifier.
- **Lean 4.36.0 Batched LoRA SGMV Theorems (`lora-punica-sgmv-batch-sorting/proofs.lean`)**: 10 zero-dependency theorems (`coalescing_saves_weight_loads`, `two_bucket_beats_global_max_pad`, `sgmv_fused_saves_launches`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Run Punica SGMV directly on unsorted arrival-order batches.
  - **`breaks_at`:** Any multi-tenant batch where `U >= 16` interleaved adapters shatter `B = 512` tokens into `> 450` segments (`8.56x` HBM reload blowup, `493.6 us`).
  - **`salvage`:** The underlying SGMV kernel is fast once inputs are sorted by adapter ID.
  - **`closeness`:** Prepend a `4.5 us` GPU radix sort + inverse scatter permutation (`Adapter-Sorted-SGMV-Coalesce`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Pad all adapters uniformly to `r_max = 64` for a single batched launch.
  - **`breaks_at`:** Zipfian heterogeneous rank mixes where `>= 50%` of adapters have `r <= 8` (`464.2%` padding waste, `939.5 MB` HBM read, `300.5 us` vs `128.0 us`).
  - **`salvage`:** Single-bucket padding is competitive only when adapter weight volume is tiny (`< 10 MB` total) or ranks are homogeneous.
  - **`closeness`:** Partition ranks via exact 1D DP (`DP-Rank-Bucket-SGMV-Opt`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Launch sequential per-adapter GEMMs (`2 * U` launches per layer).
  - **`breaks_at`:** Concurrency `U >= 16` active adapters (`64` launch pairs = `1,280 us` launch overhead alone, `1,326.0 us` total).
  - **`salvage`:** Zero padding overhead (`0.0%`) and exact HBM minimum (`154.1 MB`).
  - **`closeness`:** Fuse adapters sharing rank buckets into Punica SGMV launches (`DP-Rank-Bucket-SGMV-Opt`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `DP-Rank-Bucket-SGMV-Opt` with chunked prefill (`chunked-prefill-stall-free-batch/`) so prefill chunks and decode tokens sharing an adapter coalesce into the same SGMV segment.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 76 (Punica SGMV Batched LoRA Sorting & Rank Bucketing):** `[Empirical Note — Promising]` `Adapter-Sorted-SGMV-Coalesce` (`150.5 us`, `64` vs `504` segments) and `DP-Rank-Bucket-SGMV-Opt` (`128.0 us`, 3-bucket DP optimum `((4,), (8, 16), (32, 64))`, `3.86x` vs Unsorted, `2.35x` vs MaxRank-Pad, `10.36x` vs Seq-GEMM, `1.1e-15` FP64 parity) with `10` Lean 4.36.0 proofs (`lora-punica-sgmv-batch-sorting/`).
- **Wave 76:** `[Empirical Note — Not Promising / Falsified]` `Unsorted-PerToken-SGMV` (`504` segments, `8.56x` HBM blowup), `Global-MaxRank-Pad-BMM` (`464.2%` padding), and `Sequential-PerAdapter-GEMM` (`1,326.0 us` launch storm) are falsified (`lora-punica-sgmv-batch-sorting/`).
