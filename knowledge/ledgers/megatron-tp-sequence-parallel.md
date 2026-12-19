# Ledger: Megatron TP + Sequence Parallelism Activation Reduction & ReduceScatter Overlap
- **Directory:** `megatron-tp-sequence-parallel/`
- **Audit Section(s):** `Wave 77 — Large-Scale Distributed Training & Optimization`
- **Verification Contract:** `python3 megatron-tp-sequence-parallel/verify.py` (`PASS`), `/usr/bin/lean megatron-tp-sequence-parallel/proofs.lean` (`PASS`), `pytest -q megatron-tp-sequence-parallel/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 77 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Megatron-SP-Sharded-Activations`** | `[PROMISING]` | Cuts non-TP activations by exact `T` (`4x–8x`) and total activation HBM by `1.88x–3.06x` (`139.59 GB -> 45.63 GB` on 70B-16K) with `0%` extra comm volume and `0%` extra FLOPs. | Exact (`< 1e-13` FP64) | Requires `seq_len % T == 0`; exposes `60%` of RS+AG without chunked overlap |
| **`Async-Chunked-RS-GEMM-Overlap`** | `[PROMISING]` | Micro-chunking (`K=4`) hides `74.0%–74.8%` of exposed RS/AG latency (`3.84x–3.98x` less exposed comm vs D2), beating D1/D2 by `1.12x–1.24x` and D3 full recompute by `1.52x–1.70x`. | Exact (`< 1e-13` FP64) | Requires high-BW intra-node NVLink + concurrent SM/copy streams |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `RS + AG = AR` comm conservation, `T`-times LN activation reduction, `(K-1)/K` overlap hiding, and zero extra FLOPs. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Standard-TP-Replicated-LN`** | `[NOT PROMISING]` | Replicates LayerNorm/Dropout/Residual activations across all `T` ranks (`1.88x–3.06x` total activation HBM bloat; `139.59 GB` on 70B-16K). | Exact baseline | Unsharded `10 * b * s * h` non-TP region hits HBM wall at long context |
| **Dead End D2: `Blocking-SP-NoOverlap`** | `[NOT PROMISING]` | Exposes `100%` of ReduceScatter + AllGather collectives on critical path (`3.84x–3.98x` higher exposed comm, `1.12x–1.24x` slower step time). | Exact baseline | Serializes NVLink collectives behind GEMM |
| **Dead End D3: `Full-Activation-Recompute-Only`** | `[NOT PROMISING]` | Pays `+33.3%` extra compute FLOPs and `1.5x` collective volume (`1.52x–1.70x` slower step time). | Exact baseline | Trades massive compute/comm throughput for activation savings SP gets for free |

## Reusable Verified Primitives (For Other Problems)
- **`verify_tp_sp_numerical_parity` & `eval_async_chunked_rs_overlap`** (`megatron-tp-sequence-parallel/simulator.py`): Exact FP64 TP+SP forward/backward reference and `K`-chunk GEMM+RS overlap roofline model.
- **Lean 4.36.0 TP+SP Theorems (`megatron-tp-sequence-parallel/proofs.lean`)**: 10 zero-dependency theorems (`sp_comm_volume_conservation`, `tp8_sp_saves_7_of_8_ln_activations`, `chunked_rs_exact_hidden_latency`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Standard Megatron Tensor Parallelism with replicated LayerNorm/Dropout/Residual activations.
  - **`breaks_at`:** At `TP=8`, `16K–32K` sequence lengths, replicated non-TP activations reach `107.37 GB` (70B) and `676.46 GB` (405B), inflating total activation HBM by `3.06x`.
  - **`salvage`:** ColumnParallel/RowParallel weight sharding remains optimal for linear layers.
  - **`closeness`:** Replace AllReduce with ReduceScatter + AllGather (`Megatron-SP-Sharded-Activations`) to shard non-TP activations by `T` at `0%` extra comm volume.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Run Sequence Parallelism with synchronous blocking ReduceScatter/AllGather.
  - **`breaks_at`:** Exposes `94.60–3396.40 ms` of NVLink collectives (`3.84x–3.98x` worse than `K=4` chunked overlap), slowing step time by `1.12x–1.24x`.
  - **`salvage`:** Identical `3.06x` activation HBM reduction.
  - **`closeness`:** Split GEMM and RS/AG into `K=4` micro-chunks (`Async-Chunked-RS-GEMM-Overlap`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Use full activation recomputation instead of Sequence Parallelism.
  - **`breaks_at`:** Adds `+33.3%` compute FLOPs and `1.5x` AllReduce traffic, slowing step time by `1.52x–1.70x`.
  - **`salvage`:** Useful only as a last-resort layer on top of SP + selective attention recomputation when HBM is still exhausted.
  - **`closeness`:** Always enable SP first (`0%` FLOP overhead), then layer selective checkpointing only if needed.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Async-Chunked-RS-GEMM-Overlap` with `Zigzag-DoubleBuf-Overlap-Ring` (2D TP×CP mesh) to enable `1M`-token training of 405B models with minimal recomputation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 77 (Megatron TP + Sequence Parallelism):** `[Empirical Note — Promising]` `Megatron-SP-Sharded-Activations` and `Async-Chunked-RS-GEMM-Overlap` cut non-TP activations by exact `T` (`4x–8x`) and total activation HBM by `1.88x–3.06x` at `0%` extra comm/FLOPs while hiding `74.0%–74.8%` of exposed RS/AG latency (`1.52x–1.70x` faster than full recompute), backed by `<1e-13` FP64 parity and `10` Lean 4.36.0 proofs (`megatron-tp-sequence-parallel/`).
- **Wave 77:** `[Empirical Note — Not Promising / Falsified]` Standard TP with replicated LayerNorm (`3.06x` act bloat), blocking SP (`3.84x–3.98x` higher exposed comm), and full-recompute-only (`1.52x–1.70x` slowdown) are falsified (`megatron-tp-sequence-parallel/`).
