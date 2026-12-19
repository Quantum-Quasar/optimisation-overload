# Ledger: Early-Layer Attention-Guided Visual Token Pruning (FastV)
- **Directory:** `vlm-visual-token-pruning-fastv/`
- **Audit Section(s):** `Wave 69 — Early-Layer Attention-Guided Visual Token Pruning (FastV)`
- **Verification Contract:** `python3 vlm-visual-token-pruning-fastv/verify.py` (`PASS`), `/usr/bin/lean vlm-visual-token-pruning-fastv/proofs.lean` (`PASS`), `pytest -q vlm-visual-token-pruning-fastv/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 69 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`FastV-EarlyAttn-Pruner`** | `[PROMISING]` | Cuts VLM prefill FLOPs by `64–70%` (`2.8x–3.3x` FLOPs speedup) at `K=2, R=0.25`; strictly satisfies certified L2 bound. | Bounded (`<1e-13` at `R=1.0`) | Pure top-k early attention can under-sample small peripheral objects |
| **`FastV-SpatialAnchor-Budgeted`** | `[PROMISING]` | Cuts VLM prefill FLOPs by `64–70%` while achieving `>= 0.90` small-object spatial grounding recall via 2D spatial-anchor reservation. | Bounded (`<1e-13` at `R=1.0`) | Works across 576–2304 visual tokens without extra FLOPs |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `(L-K)*(nFull-nPruned)` savings and `K=24` `<25%` cap. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `FullDense-NoPruning`** | `[NOT PROMISING]` | `0%` FLOPs reduction (`1.00x`); runs all 32 layers at full visual token count. | Exact baseline | Wastes `>65%` of prefill FLOPs on redundant background patches |
| **Dead End D2: `Layer0-RandomDrop-75pct`** | `[NOT PROMISING]` | Collapses small-object spatial grounding recall below `0.45`. | Lossy (unbounded) | Blind dropping before cross-modal fusion discards salient tokens |
| **Dead End D3: `LateLayer-K24-FastV`** | `[NOT PROMISING]` | Cuts `< 25%` of prefill FLOPs (only 8 of 32 layers pruned). | Bounded | Pruning too late leaves 75% of layers unoptimized |

## Reusable Verified Primitives (For Other Problems)
- **`_spatial_anchor_indices` + `_evaluate_pruned_attention`** (`vlm-visual-token-pruning-fastv/simulator.py`): Deterministic 2D spatial-anchor skeleton + certified L2 pruned-attention error bound `2*(1-mass_S)*max||V||_2`.
- **Lean 4.36.0 Early-Pruning Theorems (`vlm-visual-token-pruning-fastv/proofs.lean`)**: 10 zero-dependency theorems (`fastv_exact_savings`, `fastv_k2_saves_over_65pct`, `late_prune_k24_cannot_reach_25pct`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Drop 75% of visual tokens uniformly at random at Layer 0 before text-image cross-attention.
  - **`breaks_at`:** Small peripheral grounding targets (`4%` of image area) suffer `< 0.45` recall and unbounded attention output drift.
  - **`salvage`:** 75% token reduction is compute-feasible once guided by Layer-2 attention + spatial anchors.
  - **`closeness`:** Defer pruning to `K=2` and reserve 25% of kept budget for a 2D anchor grid (`FastV-SpatialAnchor-Budgeted`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Apply FastV attention pruning only at deep layer `K=24` (of 32) to be conservative.
  - **`breaks_at`:** At `K=24`, `75%` of layers have already executed at full $N_v$, capping total prefill FLOPs reduction strictly below `25%` (proven in `late_prune_k24_cannot_reach_25pct`).
  - **`salvage`:** Attention-score ranking logic is identical; only the trigger depth `K` must move early.
  - **`closeness`:** Move pruning depth to `K=2` (`>= 65%` FLOPs reduction).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `FastV-SpatialAnchor-Budgeted` with `AdaptiveStride-Tubelet-3DRoPE` (`video-temporal-patch-3d-rope/`) for long-video VLM prefill.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 69 (VLM FastV Visual Token Pruning):** `[Empirical Note — Promising]` `FastV-EarlyAttn-Pruner` and `FastV-SpatialAnchor-Budgeted` cut VLM prefill FLOPs by `64–70%` at `K=2, R=0.25` with `>= 0.90` spatial-grounding recall, certified L2 attention error bounds, and `10` Lean 4.36.0 proofs (`vlm-visual-token-pruning-fastv/`).
- **Wave 69:** `[Empirical Note — Not Promising / Falsified]` Layer-0 random 75% visual dropping (`< 0.45` grounding recall) and late-layer `K=24` pruning (`< 25%` FLOPs reduction) are falsified (`vlm-visual-token-pruning-fastv/`).
