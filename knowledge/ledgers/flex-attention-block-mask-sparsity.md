# Ledger: FlexAttention Block-Sparse Mask Compression & Skipped-Tile FLOP Savings
- **Directory:** `flex-attention-block-mask-sparsity/`
- **Audit Section(s):** `Wave 74 — Attention Variants & State-Space Hybrids (FlexAttention BlockMask)`
- **Verification Contract:** `python3 flex-attention-block-mask-sparsity/verify.py` (`PASS`), `/usr/bin/lean flex-attention-block-mask-sparsity/proofs.lean` (`PASS`), `pytest -q flex-attention-block-mask-sparsity/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 74 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Dual-Stream-BCSR-FullPartial-BlockMask`** | `[PROMISING]` | Skips `49.7%–99.0%` FLOPs; `8082x–232613x` mask compression (`< 0.6 MB` vs `4295 MB` D1); `2.42x–114.82x` faster than D1 and `1.20x–1.22x` faster than D2. | Exact (`<= 8.88e-16` FP64) | Dominant across Causal, Sliding-Window, Doc-Packed, Prefix-LM |
| **`Adaptive-BlockSize-Granularity-Optimizer`** | `[PROMISING]` | Picks `B=128` on coarse masks and `B=64` on `W=512` / `D=512`, reaching `62.69x–124.40x` over D1 and `3.83x–4.00x` faster than D3 (`B=1024`). | Exact (`<= 8.88e-16` FP64) | Optimal tile granularity across both fine & coarse sparsity |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 3-way partition, `>99%` causal FULL tiles, `>8000x` BCSR compression, and `>=4x` coarse inflation. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dense-Elementwise-Mask-Materialization`** | `[NOT PROMISING]` | Allocates `1074–4295 MB` dense masks and wastes `49.7%–99.0%` FLOPs (`2.42x–124.40x` slower than Alg2). | Exact | Quadratic memory & FLOP wall |
| **Dead End D2: `Single-List-PartialOnly-BlockMask`** | `[NOT PROMISING]` | Runs element-wise `mask_mod` predicates on `> 90%–99%` unmasked `FULL` tiles, losing `18%–22%` throughput (`43.49 ms` vs `35.68 ms` on Causal-64K). | Exact | Missing `FULL` vs `PARTIAL` stream specialization |
| **Dead End D3: `Oversized-Coarse-BlockMask`** | `[NOT PROMISING]` | `B=1024` tiles inflate active FLOPs by `3.83x–4.00x` on `W=512` (`1.34 ms` vs `0.35 ms`) and `D=512` (`0.68 ms` vs `0.17 ms`). | Exact | Coarse tile boundary waste when `B > W, D` |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg1_dual_stream_bcsr` & `eval_alg2_adaptive_blocksize`** (`flex-attention-block-mask-sparsity/simulator.py`): Analytic 3-way tile classifier (`EMPTY`/`FULL`/`PARTIAL`), Dual-Stream BCSR cost model, and block-size granularity selector.
- **Lean 4.36.0 BlockMask Theorems (`flex-attention-block-mask-sparsity/proofs.lean`)**: 10 zero-dependency theorems (`three_way_tile_partition`, `causal_64k_bcsr_compression_gt_8000x`, `doc_packed_K_fold_reduction`, `coarse_block_inflates_work`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Materialize the dense `N x N` boolean mask and execute all `T^2` tiles.
  - **`breaks_at`:** Consumes `4295 MB` at `N = 64K` (`> 8000x` larger than BCSR) and wastes `93.8%` of FLOPs on `W=4096` sliding window and `99.0%` on `D=512` packed documents.
  - **`salvage`:** Dense `FULL` inner loop without masking is optimal for strictly unmasked interior tiles.
  - **`closeness`:** Compile `mask_mod` into `Dual-Stream-BCSR-FullPartial-BlockMask`.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Skip `EMPTY` tiles via BCSR but keep `FULL` and `PARTIAL` tiles in a single masked loop.
  - **`breaks_at`:** On Causal-64K (`99.6%` `FULL` tiles) and PrefixLM-64K, running per-element `mask_mod` predicates on `FULL` tiles forfeits `22%` throughput (`43.49 ms` vs `35.68 ms`).
  - **`salvage`:** `EMPTY` tile skipping still delivers the bulk of FLOP reduction.
  - **`closeness`:** Split active tiles into disjoint `full_kv_indices` (mask-free) and `partial_kv_indices` (masked) streams.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D3 — Use oversized `B = 1024` tiles to minimize BCSR metadata.
  - **`breaks_at`:** Whenever `B >= 2 * D` or `B >= 2 * W` (`W=512` or `D=512`), each coarse block covers `>= 4x` unnecessary elements, running `3.83x–4.00x` slower than Alg 2 (`B = 64`).
  - **`salvage`:** Negligible metadata loss only on smooth global causal/prefix-LM masks (`< 2%` slower than `B=128` on Causal-64K).
  - **`closeness`:** Select `B* in {32, 64, 128, 256}` adaptively per mask topology (`Adaptive-BlockSize-Granularity-Optimizer`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Dual-Stream-BCSR-FullPartial-BlockMask` with `LPT-Diagonal-Aware-WorkSteal-Sched` for ragged multi-document SM load balancing.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 74 (FlexAttention Block-Sparse Mask Compression):** `[Empirical Note — Promising]` `Dual-Stream-BCSR-FullPartial-BlockMask` and `Adaptive-BlockSize-Granularity-Optimizer` skip `49.7%–99.0%` FLOPs, compress mask metadata `8082x–232613x`, deliver `2.42x–124.40x` speedup over dense (`3.83x–4.00x` over coarse `B=1024`), preserve `<= 8.88e-16` FP64 parity across 4 topologies, and ship `10` verified Lean 4.36.0 theorems (`flex-attention-block-mask-sparsity/`).
- **Wave 74:** `[Empirical Note — Not Promising / Falsified]` Dense mask materialization (`4.29 GB` at 64K), single-list partial-only BCSR (`18%–22%` predicate loss), and oversized `B=1024` blocks (`3.83x–4.00x` boundary waste) are falsified (`flex-attention-block-mask-sparsity/`).
