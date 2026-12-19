# Ledger: Fused Single-AllReduce Global Gradient-Norm Clipping vs Per-Layer Sync Overhead
- **Directory:** `grad-clip-global-norm-fused-allr/`
- **Audit Section(s):** `Wave 77 — Large-Scale Distributed Training & Optimization`
- **Verification Contract:** `python3 grad-clip-global-norm-fused-allr/verify.py` (`PASS`), `/usr/bin/lean grad-clip-global-norm-fused-allr/proofs.lean` (`PASS`), `pytest -q grad-clip-global-norm-fused-allr/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 77 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Fused-MultiTensor-SingleAllReduce-Clip`** | `[PROMISING]` | Collapses clipping to `2` fused kernels, `1` 8-byte scalar AllReduce, and `0` host syncs (`4.04–6.43 ms`), beating per-layer AllReduce D1 by `5.38x–23.33x`. | Exact (`0.00e+00` FP64) | Still exposes local HBM norm-read pass after backward completes |
| **`Async-Overlap-TwoStage-NormClip`** | `[PROMISING]` | Overlaps local norm scan with trailing backward ReduceScatter (`2.70–4.31 ms`, `0.66%–3.17%` of step), beating D1 by `8.05x–34.77x` and D2 by `5.22x–10.94x` with `1.000000` cosine parity. | Exact (`0.00e+00` FP64) | Requires device-side clip-coef tensor (zero `.item()` host branches) |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving rank/layer squared-norm associativity, exact `2*(L-1)` launch & `(L-1)*alpha` AllReduce savings, constant `8-byte` payload, and local-clip direction distortion. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `PerLayer-AllReduce-SyncClip`** | `[NOT PROMISING]` | Launches `L` AllReduces + `L` host syncs + `2L` kernels (`21.72–150.03 ms`, `21.6%–25.6%` of total step time; `8.05x–34.77x` slower than A2). | Exact baseline | `L`-fold $\alpha$ and host-sync storm (`L=291..1137`) |
| **Dead End D2: `Unfused-PerTensor-HostSync`** | `[NOT PROMISING]` | Launches `2L` separate kernels + `L` `.item()` host syncs (`14.09–47.19 ms`, `5.22x–10.94x` slower than A2). | Exact baseline | CPU-GPU pipeline bubbles on every parameter tensor |
| **Dead End D3: `Local-PerRank-Independent-Clip`** | `[NOT PROMISING]` | Skips global AllReduce (`0` collectives) but destroys global gradient direction under shard imbalance (`cosine_sim = 0.4029`, `rel_l2_err = 109.3%`). | Lossy (biased) | Non-uniform per-rank clip factors rotate the global gradient vector |

## Reusable Verified Primitives (For Other Problems)
- **`verify_global_clip_parity_and_local_distortion` & `eval_async_overlap_twostage`** (`grad-clip-global-norm-fused-allr/simulator.py`): Exact FP64 multi-rank gradient-clipping verifier and overlap latency model.
- **Lean 4.36.0 Gradient-Clip Theorems (`grad-clip-global-norm-fused-allr/proofs.lean`)**: 10 zero-dependency theorems (`squared_norm_rank_layer_commute`, `fused_beats_per_layer_allreduce`, `local_clip_distorts_global_direction`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Run per-tensor AllReduce and host-side clipping loop across all `L` parameter tensors.
  - **`breaks_at`:** At `L = 291–1137` tensors across `8–256` GPUs, `L` collectives + `L` host syncs consume `21.72–150.03 ms` (`21.6%–25.6%` of step time; `8.05x–34.77x` slower than A2).
  - **`salvage`:** Mathematically exact global norm.
  - **`closeness`:** Accumulate local squared norms into 1 device scalar and issue a single 8-byte AllReduce (`Fused-MultiTensor-SingleAllReduce-Clip` / `Async-Overlap-TwoStage-NormClip`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Launch `2L` individual norm/scale kernels with `L` `.item()` host syncs before a single reduction.
  - **`breaks_at`:** `L` host-device syncs + `2L` launches consume `14.09–47.19 ms` (`5.22x–10.94x` slower than A2).
  - **`salvage`:** Single global AllReduce.
  - **`closeness`:** Replace Python loop with fused multi-tensor `_foreach_norm` + device-side `clip_coef` scaling (`0` host syncs).
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Avoid the global AllReduce by clipping each rank's local shard independently against `max_norm / sqrt(N)`.
  - **`breaks_at`:** Under realistic shard norm imbalance (e.g., hot MoE expert or LM head on rank 0), independent per-rank scaling rotates the global gradient to `cosine_sim = 0.4029` (`109.3%` relative L2 error).
  - **`salvage`:** Zero collective count (`0` AllReduces), but unusable for exact optimization.
  - **`closeness`:** Never skip the 8-byte scalar AllReduce (`0.025–0.090 ms` is negligible vs `Async-Overlap-TwoStage-NormClip`'s exact parity).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse the post-AllReduce `clip_coef` scale directly into the fused AdamW multi-tensor kernel (`_foreach_adamw_with_clip`) to eliminate the remaining `2x` HBM read/write pass of gradient scaling.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 77 (Fused Single-AllReduce Gradient Clipping):** `[Empirical Note — Promising]` `Fused-MultiTensor-SingleAllReduce-Clip` and `Async-Overlap-TwoStage-NormClip` collapse global norm clipping to `1` 8-byte scalar AllReduce and `0` host syncs (`2.70–4.31 ms`, `0.66%–3.17%` of step), speeding up clipping by `8.05x–34.77x` vs per-layer AllReduce and `5.22x–10.94x` vs unfused host sync with `0.00e+00` FP64 parity and `10` Lean 4.36.0 proofs (`grad-clip-global-norm-fused-allr/`).
- **Wave 77:** `[Empirical Note — Not Promising / Falsified]` Per-layer AllReduce clipping (`21.6%–25.6%` step overhead), unfused per-tensor host sync (`5.22x–10.94x` slowdown), and local per-rank independent clipping (`cosine_sim = 0.4029`, `109.3%` L2 error) are falsified (`grad-clip-global-norm-fused-allr/`).
