# Ledger: Factorized 3D Spatiotemporal RoPE + Adaptive Tubelet Patching
- **Directory:** `video-temporal-patch-3d-rope/`
- **Audit Section(s):** `Wave 69 — Factorized 3D Spatiotemporal RoPE + Adaptive Tubelet Patching (1hr in 80GB HBM)`
- **Verification Contract:** `python3 video-temporal-patch-3d-rope/verify.py` (`PASS`), `/usr/bin/lean video-temporal-patch-3d-rope/proofs.lean` (`PASS`), `pytest -q video-temporal-patch-3d-rope/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 69 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Factorized3DRoPE-FixedTubelet`** | `[PROMISING]` | `16x` token compression via `4x2x2` tubelets; fits 1-hour 1–2 fps video in `43.7–55.5 GB <= 80 GB` HBM with `< 1e-12` 3D RoPE invariance. | Exact 3D RoPE (`<1e-12`) | Fixed temporal stride spends equal tokens on static and active segments |
| **`AdaptiveStride-Tubelet-3DRoPE`** | `[PROMISING]` | Fits 1-hour 1–2 fps video within `80 GB` HBM with `>= 95%` short-event recall and `0.0s` temporal distortion via physical-timestamp 3D RoPE. | Exact 3D RoPE (`<1e-12`) | Requires lightweight frame-difference motion saliency detector |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving 80GB HBM feasibility, 16x compression, and D1 OOM. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Naive1DRoPE-PerFrame-2D`** | `[NOT PROMISING]` | Requires `> 200 GB` HBM on 1-hour 1fps video (hard OOM on 80 GB HBM). | Exact baseline | `921,600+` visual tokens blow past single-GPU HBM capacity |
| **Dead End D2: `UniformCoarse-12s-Subsample`** | `[NOT PROMISING]` | Collapses 2-second burst-event recall below `0.40`. | Lossy | Uniform 12s stride leaves `> 80%` blind temporal windows |
| **Dead End D3: `NonFactorized-1DIndex-Adaptive`** | `[NOT PROMISING]` | Distorts physical time by `> 30s` MAE across adaptive-stride tubelets. | Inexact (warped time) | Sequential 1D indices erase variable-stride physical timestamps |

## Reusable Verified Primitives (For Other Problems)
- **`apply_factorized_3d_rope` + `estimate_hbm_gb`** (`video-temporal-patch-3d-rope/simulator.py`): Exact orthogonal `(d_t, d_h, d_w)` 3D RoPE operator and 14B VLM HBM footprint estimator.
- **Lean 4.36.0 3D-Tubelet HBM Theorems (`video-temporal-patch-3d-rope/proofs.lean`)**: 10 zero-dependency theorems (`fixed_tubelet_1hr_1fps_fits_45gb`, `naive_per_frame_1hr_oom_80gb`, `adaptive_beats_uniform_fine`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Feed per-frame 2D ViT patches (`256` tokens/frame) across a 1-hour video directly into a 14B VLM.
  - **`breaks_at`:** `3600` frames produce `921,600` tokens (`> 219 GB` HBM), hard-OOMing an 80 GB GPU (`naive_per_frame_1hr_oom_80gb`).
  - **`salvage`:** Standard 2D ViT patchification works per frame once merged into spatiotemporal tubelets.
  - **`closeness`:** Apply `4x2x2` or motion-adaptive tubelets (`>= 16x` token reduction, `< 60 GB` HBM).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Use adaptive temporal strides to save HBM, but feed sequential 1D token indices into RoPE.
  - **`breaks_at`:** Mixing `stride=2` (motion) and `stride=16` (static) warps sequential indices away from physical time by `> 30s` MAE.
  - **`salvage`:** Adaptive tubelet token selection is sound; only the rotary position argument needs physical timestamps.
  - **`closeness`:** Pass physical `(t_sec, y, x)` into `apply_factorized_3d_rope` (`0.0s` MAE, `< 1e-12` invariance).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AdaptiveStride-Tubelet-3DRoPE` with `FastV-SpatialAnchor-Budgeted` (`vlm-visual-token-pruning-fastv/`) for sub-25GB 1-hour video prefill.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 69 (Factorized 3D RoPE + Adaptive Tubelets for 1hr Video):** `[Empirical Note — Promising]` `Factorized3DRoPE-FixedTubelet` and `AdaptiveStride-Tubelet-3DRoPE` fit 1-hour 1–2 fps video within `80 GB` HBM (`< 60 GB`) with `< 1e-12` exact 3D RoPE invariance, `>= 95%` burst-event recall, `0.0s` temporal MAE, and `10` Lean 4.36.0 proofs (`video-temporal-patch-3d-rope/`).
- **Wave 69:** `[Empirical Note — Not Promising / Falsified]` Per-frame 2D patching (`> 200 GB` OOM), uniform 12s coarse subsampling (`< 0.40` event recall), and 1D-indexed adaptive tubelets (`> 30s` temporal MAE) are falsified (`video-temporal-patch-3d-rope/`).
