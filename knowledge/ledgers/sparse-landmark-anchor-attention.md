# Ledger: Sparse Landmark-Anchor Two-Stage Coarse-to-Fine Attention
- **Directory:** `sparse-landmark-anchor-attention/`
- **Audit Section(s):** `Wave 64 — Sparse Landmark-Anchor Two-Stage Coarse-to-Fine Attention`
- **Verification Contract:** `python3 sparse-landmark-anchor-attention/verify.py` (`PASS`), `/usr/bin/lean sparse-landmark-anchor-attention/proofs.lean` (`PASS`), `pytest -q sparse-landmark-anchor-attention/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 64 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Dual-Anchor-Landmark-Coarse2Fine`** | `[PROMISING]` | `>= 99.5%` needle recall and `< 0.05` output L2 error at `17.07x` lower FLOPs (`< 4%` landmark KV overhead). | Approximate (`< 0.05` L2 err, exact when full-selected) | Excels on isolated single-token needles inside `B=64–256` blocks |
| **`Cauchy-Schwarz-Certified-Block-Pruner`** | `[PROMISING]` | `>= 99.5%` needle recall and `< 0.05` output L2 error at `18.29x` lower FLOPs with certified upper bound and `< 2%` landmark overhead. | Certified upper bound (`min_slack >= 0`) | Best when block key clusters have tight L2 radius $R_b$ |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `> 17x–18x` FLOP cuts at 16K–256K and certified pruning soundness. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Mean-Pool-Only-Landmark`** | `[NOT PROMISING]` | Recall collapses below `60%` due to `1/B` (`1/64`) needle signal dilution in the block mean. | Approximate (fails recall) | Isolated single-token needles vanish under mean pooling |
| **Dead End D2: `Fixed-Stride-16x-Subsampling`** | `[NOT PROMISING]` | Recall drops to `< 15%` (`~6.25%` expected) as `15/16` of tokens are blindly skipped. | Approximate (fails recall) | Content-agnostic striding cannot locate arbitrary needles |
| **Dead End D3: `Dense-Full-Attention-Baseline`** | `[NOT PROMISING]` | `100%` recall (`0.0` L2 err) but `1.0x` FLOPs (`17x–18x` more compute and HBM traffic). | Exact baseline | Quadratic compute/bandwidth wall on long contexts |

## Reusable Verified Primitives (For Other Problems)
- **`build_block_landmarks`** (`sparse-landmark-anchor-attention/simulator.py`): Single-pass computation of block means $\mu_b$, max-residual outlier keys $r_b$, and exact Cauchy-Schwarz radii $R_b$.
- **Lean 4.36.0 Sparse Landmark Theorems (`sparse-landmark-anchor-attention/proofs.lean`)**: 10 zero-dependency theorems (`dual_anchor_16k_exceeds_17x_flop_reduction`, `cauchy_schwarz_pruner_16k_exceeds_18x_flop_reduction`, `certified_pruning_never_drops_above_threshold`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Compress each `B=64` token block to its single mean key vector $\mu_b$ for Stage-1 coarse block selection.
  - **`breaks_at`:** A single salient needle among `63` zero-mean background tokens has its dot-product attenuated by `1/64`, collapsing needle recall below `60%`.
  - **`salvage`:** Block mean $\mu_b$ remains an essential baseline anchor when paired with either an outlier key $r_b$ or radius $R_b$.
  - **`closeness`:** Augment $\mu_b$ with either the max-residual outlier key (`Dual-Anchor-Landmark-Coarse2Fine`) or the exact block radius $R_b$ (`Cauchy-Schwarz-Certified-Block-Pruner`).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Subsample KV cache at fixed stride `16` to achieve `16x` lower FLOPs without landmark scoring.
  - **`breaks_at`:** Stride `16` skips `15/16` (`93.75%`) of token positions blindly, dropping arbitrary single-token needle recall below `15%` (`~6.25%` theoretical).
  - **`salvage`:** Strided reads give contiguous memory access patterns.
  - **`closeness`:** Replace blind striding with Stage-1 landmark scoring over `B=64` contiguous blocks.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D3 — Run dense full attention across all `N` tokens to guarantee `100%` needle recall.
  - **`breaks_at`:** Requires `17.07x–18.29x` more FLOPs and HBM KV reads than two-stage landmark attention at `N = 16K–256K`.
  - **`salvage`:** Dense attention remains optimal for the local window (`w = 2–8` blocks) and Stage-2 selected blocks.
  - **`closeness`:** Restrict dense attention to the Stage-2 top-$k$ + local window subset.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `Cauchy-Schwarz-Certified-Block-Pruner` with `Dual-Tier-Adaptive-PagePool` (`paged-attention-v3-block-size-opt/`) by storing $(\mu_b, R_b)$ inside each bulk `B=64` page header.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 64 (Sparse Landmark-Anchor Attention):** `[Empirical Note — Promising]` `Dual-Anchor-Landmark-Coarse2Fine` and `Cauchy-Schwarz-Certified-Block-Pruner` preserve `>= 99.5%` needle recall (`< 0.05` L2 err) at `17.07x–18.29x` lower FLOPs with `< 2%–4%` landmark KV overhead and `10` Lean 4.36.0 proofs (`sparse-landmark-anchor-attention/`).
- **Wave 64:** `[Empirical Note — Not Promising / Falsified]` Mean-pool-only landmarks (`< 60%` recall due to `1/64` dilution), fixed stride-16 subsampling (`< 15%` recall), and dense full attention (`17x–18x` wasted FLOPs) are falsified (`sparse-landmark-anchor-attention/`).
