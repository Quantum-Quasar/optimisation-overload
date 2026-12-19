# Ledger: Sparse Upcycling from Dense Checkpoints — Router Warm-Start & Expert Symmetry Breaking
- **Directory:** `moe-upcycling-dense-to-sparse/`
- **Audit Section(s):** `Wave 75 — Sparse Upcycling from Dense Checkpoints: Router Warm-Start & Expert Symmetry Breaking`
- **Verification Contract:** `python3 moe-upcycling-dense-to-sparse/verify.py` (`PASS`), `/usr/bin/lean moe-upcycling-dense-to-sparse/proofs.lean` (`PASS`), `pytest -q moe-upcycling-dense-to-sparse/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 75 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ZeroSum-Orthogonal-WarmStart-Upcycle`** | `[PROMISING]` | `< 5%` step-0 error (`< 1e-13` exact paired cancellation) and `>= 8%` loss reduction vs continued dense training. | Exact paired mean (`< 1e-13`) | Anti-symmetric perturbation + centroid warm-start breaks symmetry cleanly |
| **`ExactPreserve-CentroidWarmStart-Upcycle`** | `[PROMISING]` | Exact `< 1e-13` step-0 dense parity, 1-step gradient symmetry breaking (`cosine < 0.90`), `>= 8%` loss reduction vs dense. | Exact step-0 (`< 1e-13`) | Centroid router warm-start gives distinct per-expert gradients at step 1 without weight noise |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact convex preservation, anti-symmetric cancellation, symmetry trap invariance, 1-step breaking, and unnormalized shrinkage. | Exact (machine-checked) | Unconditional over exact integer & natural arithmetic |
| **Dead End D1: `Naive-Clone-ZeroRouter-SymmetryTrap`** | `[NOT PROMISING]` | Permanently locked at `cosine >= 0.99` with `> 1.18x` higher final loss than Alg 2. | Exact step-0 | Uniform zero router feeds identical gradients to all cloned experts |
| **Dead End D2: `LargeGaussian-Perturb-Upcycle`** | `[NOT PROMISING]` | Destroys step-0 dense function (`>= 90%` relative output error). | Lossy (corrupts checkpoint) | Uncorrelated weight noise breaks pretrained feature alignment |
| **Dead End D3: `Unnormalized-TopK-Scaling-Upcycle`** | `[NOT PROMISING]` | Shrinks step-0 output by `~k/E`, causing `>= 50%` step-0 relative error. | Lossy (scale mismatch) | Unrenormalized top-k softmax weights sum to `k/E < 1` |

## Reusable Verified Primitives (For Other Problems)
- **`_run_upcycle_method` & `verify_exact_step0_and_antisymmetry`** (`moe-upcycling-dense-to-sparse/simulator.py`): Exact step-0 preserving centroid-warm-start MoE upcycling routine.
- **Lean 4.36.0 Upcycling Theorems (`moe-upcycling-dense-to-sparse/proofs.lean`)**: `normalized_identical_experts_exact_parity`, `antisymmetric_perturbation_cancels_exact`, `identical_grad_preserves_symmetry_trap`, `distinct_router_grads_break_symmetry_one_step`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Clone dense MLP weights verbatim and initialize the MoE router to zeros.
  - **`breaks_at`:** Every expert receives identical uniform routing weights and identical gradients, locking pairwise expert cosine similarity at `>= 0.99` and wasting `(E-1)/E` of the upcycled parameters.
  - **`salvage`:** Exact dense cloning + renormalized top-k weights is retained in Alg 2.
  - **`closeness`:** Warm-start the router with activation cluster centroids (`ExactPreserve-CentroidWarmStart-Upcycle`) so gradients diverge on step 1.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Add `N(0, 0.30^2)` Gaussian noise to each cloned expert to break symmetry.
  - **`breaks_at`:** Induces `>= 90%` relative output error at step 0, causing an immediate loss spike that erases dense pretraining.
  - **`salvage`:** Symmetry breaking works if perturbations are zero-sum paired and tiny (`eps <= 0.015`).
  - **`closeness`:** Replace uncorrelated noise with `ExactPreserve-CentroidWarmStart-Upcycle` or `ZeroSum-Orthogonal-WarmStart-Upcycle`.
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Use raw `softmax(logits)[top_k]` gating weights without post-selection renormalization.
  - **`breaks_at`:** Output scales by `k / E` at step 0 (`>= 50%` relative error for `k=2, E=6..8`).
  - **`salvage`:** Top-k selection indices remain valid.
  - **`closeness`:** Always renormalize `gates = top_p / sum(top_p)` after top-k selection.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `ExactPreserve-CentroidWarmStart-Upcycle` to SwiGLU / Gated-MLP checkpoints with online k-means activation clustering over a 1M-token calibration pass.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 75 (Sparse Upcycling from Dense Checkpoints):** `[Empirical Note — Promising]` `ExactPreserve-CentroidWarmStart-Upcycle` achieves exact `< 1e-13` step-0 dense parity, 1-step gradient symmetry breaking (`cosine < 0.90`), `>= 8%` loss reduction vs dense, and `10` Lean 4.36.0 proofs (`moe-upcycling-dense-to-sparse/`).
- **Wave 75:** `[Empirical Note — Not Promising / Falsified]` Naive zero-router cloning (`cosine >= 0.99` symmetry trap), large Gaussian perturbation (`>= 90%` step-0 error), and unnormalized top-k scaling (`>= 50%` shrinkage error) are falsified (`moe-upcycling-dense-to-sparse/`).
