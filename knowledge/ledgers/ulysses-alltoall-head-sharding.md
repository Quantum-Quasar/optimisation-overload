# Ledger: DeepSpeed-Ulysses All-to-All Overlap & GQA Head-Sharding
- **Directory:** `ulysses-alltoall-head-sharding/`
- **Audit Section(s):** `Wave 64 — DeepSpeed-Ulysses All-to-All Communication-Overlap & GQA Head-Replication Optimization`
- **Verification Contract:** `python3 ulysses-alltoall-head-sharding/verify.py` (`PASS`), `/usr/bin/lean ulysses-alltoall-head-sharding/proofs.lean` (`PASS`), `pytest -q ulysses-alltoall-head-sharding/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 64 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`GQA-Unreplicated-Multicast-Ulysses`** | `[PROMISING]` | Exact `8.0x` KV All-to-All byte cut vs D1 (`2.0x–4.0x` vs D2) and `43.75%` total All-to-All traffic reduction. | Exact (`< 1e-13` FP64) | Valid whenever $P \le H_q$ and $H_{kv} \mid H_q$ |
| **`MicroChunk-Pipelined-Ulysses-Overlap`** | `[PROMISING]` | Hides `>= 60%` of All-to-All latency behind FlashAttention compute via 4-chunk dual-stream pipelining while keeping `8.0x` KV cut. | Exact (`< 1e-13` FP64) | Best for compute-heavy contexts ($N \ge 64\text{K}$) where $C = 4$ amortizes NCCL launch overhead |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `8x`/`4x` KV cuts, `> 43%` total savings, and `75%` pipeline overlap bound. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive-PreReplicated-GQA-Ulysses`** | `[NOT PROMISING]` | Pre-replicating KV to $H_q$ inflates KV All-to-All traffic by `8.0x` (`1.78x` total A2A bloat). | Exact | Wastes NVLink/IB bandwidth on identical KV copies |
| **Dead End D2: `Sync-Bulk-AllToAll-NoOverlap`** | `[NOT PROMISING]` | `0%` compute-comm overlap exposes `100%` of All-to-All latency on the critical path. | Exact | Serializes NCCL and TensorCore streams unnecessarily |
| **Dead End D3: `Ulysses-Over-P-Exceeds-Hq`** | `[NOT PROMISING]` | Forcing $P = 2 H_q$ (`128 > 64`) wastes `50%` of attention compute & communication on dummy padded heads. | Exact | Hard algebraic ceiling $P \le H_q$; compose with Ring-Attention beyond $H_q$ |

## Reusable Verified Primitives (For Other Problems)
- **`eval_gqa_unreplicated_multicast` & `eval_microchunk_pipelined_overlap`** (`ulysses-alltoall-head-sharding/simulator.py`): Analytical + pipeline-schedule latency and All-to-All volume models for GQA Ulysses.
- **Lean 4.36.0 Ulysses GQA Theorems (`ulysses-alltoall-head-sharding/proofs.lean`)**: 10 zero-dependency theorems (`unreplicated_gqa_cuts_kv_8x_vs_hq`, `total_a2a_traffic_saved_over_43pct`, `alltoall_preserves_total_elements`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Expand GQA KV heads from $H_{kv}=8$ to $H_q=64$ before executing Ulysses All-to-All.
  - **`breaks_at`:** Sends `8.0x` redundant KV bytes across NVLink/IB (`256` vs `144` total Q+K+V+O head-units, `+77.8%` comm volume).
  - **`salvage`:** Local KV head expansion inside SRAM/HBM after All-to-All is zero-copy.
  - **`closeness`:** Transmit only unique $H_{kv}$ heads via intra-subgroup multicast (`GQA-Unreplicated-Multicast-Ulysses`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Run bulk synchronous All-to-All -> FlashAttention -> All-to-All on a single stream.
  - **`breaks_at`:** Exposes `100%` of communication latency (`0%` overlap), leaving TensorCores idle during every All-to-All.
  - **`salvage`:** Bulk All-to-All achieves high per-message NVLink utilization.
  - **`closeness`:** Split local head groups into `C = 4` micro-chunks and double-buffer All-to-All with FlashAttention (`MicroChunk-Pipelined-Ulysses-Overlap`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Scale pure Ulysses sequence parallelism beyond $P > H_q$ (e.g., $P = 128$ for $H_q = 64$) via dummy head padding.
  - **`breaks_at`:** Padding $H_q \to 2 H_q$ wastes exact `50%` of attention FLOPs and All-to-All bandwidth on zero-valued dummy heads.
  - **`salvage`:** Pure Ulysses works cleanly up to $P_u = H_q$.
  - **`closeness`:** Factor $P = P_u \times P_r$ into Hybrid Ulysses ($P_u \le H_q$) $\times$ Ring-Attention ($P_r = P / P_u$).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `MicroChunk-Pipelined-Ulysses-Overlap` with `Symmetric-Pair-Folding-CausalSkip` (`causal-mask-skip-triangle-tile/`) to balance causal compute across micro-chunks and SMs simultaneously.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 64 (DeepSpeed-Ulysses All-to-All & GQA):** `[Empirical Note — Promising]` `GQA-Unreplicated-Multicast-Ulysses` and `MicroChunk-Pipelined-Ulysses-Overlap` cut KV All-to-All bytes by exact `8.0x` (`43.75%` total traffic), hide `>= 60%` of comm latency, and preserve `< 1e-13` FP64 parity with `10` Lean 4.36.0 proofs (`ulysses-alltoall-head-sharding/`).
- **Wave 64:** `[Empirical Note — Not Promising / Falsified]` Pre-replicated GQA All-to-All (`8.0x` KV bloat), synchronous non-overlapped All-to-All (`0%` overlap), and pure Ulysses at $P > H_q$ (`50%` dummy padding waste) are falsified (`ulysses-alltoall-head-sharding/`).
