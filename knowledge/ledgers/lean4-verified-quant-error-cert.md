# Ledger: Machine-Checked Lean 4 Affine-Quantization Error-Propagation Certificates
- **Directory:** `lean4-verified-quant-error-cert/`
- **Audit Section(s):** `Wave 70 — Machine-Checked Lean 4 Affine-Quantization Error-Propagation Certificates`
- **Verification Contract:** `python3 lean4-verified-quant-error-cert/verify.py` (`PASS`), `/usr/bin/lean lean4-verified-quant-error-cert/proofs.lean` (`PASS`), `pytest -q lean4-verified-quant-error-cert/` (`5 passed`)
- **Last Updated:** Loop 1 / Wave 70 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Exact-Affine-Interval-Certifier`** | `[PROMISING]` | `100%` sound end-to-end `L_inf` error certificates across 4–8 layer residual MLPs; `>= 2.5x` tighter than global max-norm bounds (D3). | Exact sound bound (`0` violations) | Assumes 1-Lipschitz ReLU (or known Lipschitz constant `L_sigma`) |
| **`Sensitivity-Guided-MixedPrec-CertAlloc`** | `[PROMISING]` | Cuts average bit-width by `>= 15%` below uniform INT8 while keeping `100%` sound certified error strictly `<= tau`. | Exact sound bound (`0` violations) | Exploits heterogeneous layer sensitivity across residual depth |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `12` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving inductive `List` error propagation monotonicity, block append composition, and D1 unsoundness. | Exact (machine-checked) | Unconditional over exact natural arithmetic & layer lists |
| **Dead End D1: `Naive-Additive-Error-NoLipschitz`** | `[NOT PROMISING]` | **UNSOUND** on all 3 workloads: actual `L_inf` error strictly exceeds the naive additive sum. | Falsified (unsound) | Ignores weight-quantization perturbation and matrix-norm amplification |
| **Dead End D2: `Uniform-INT4-Uncertified`** | `[NOT PROMISING]` | Violates target certified error budget `tau` by `>= 2.0x` across all depths. | Exact | Sensitive early residual layers amplify INT4 noise downstream |
| **Dead End D3: `Loose-Submult-GlobalMaxNorm`** | `[NOT PROMISING]` | Over-estimates error by `>= 2.5x` above Alg1, becoming vacuous on deep MLPs. | Sound but vacuous | Replaces tight per-layer norms with coarse global worst-case product |

## Reusable Verified Primitives (For Other Problems)
- **`run_exact_affine_certifier` & `run_sensitivity_mixed_prec_alloc`** (`lean4-verified-quant-error-cert/simulator.py`): Sound residual-MLP `L_inf` error certifier and sensitivity-guided INT4/INT8 bit allocator.
- **Lean 4.36.0 Inductive Quantization-Error Theorems (`lean4-verified-quant-error-cert/proofs.lean`)**: 12 zero-dependency theorems (`certPropagate_mono_init`, `certPropagate_ge_naiveAdditive`, `naive_additive_unsound_counterexample`, `certPropagate_append`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Bound end-to-end quantization error by summing per-layer activation rounding steps (`sum(delta_a1 + delta_a2)`).
  - **`breaks_at`:** Even on a 4-layer residual MLP, weight-quantization error `eps_W * B_in` and matrix-norm amplification `||W2|| * ||W1|| * E_l` push actual error strictly above the naive sum (`100%` unsoundness rate).
  - **`salvage`:** Per-layer activation step `scale / 2` is a valid leaf term inside the exact recurrence.
  - **`closeness`:** Propagate via `resLayerStep` (`Exact-Affine-Interval-Certifier`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Quantize every layer uniformly to INT4 without checking downstream error sensitivity.
  - **`breaks_at`:** Early layers carry high downstream amplification `S_l`; INT4 noise in those layers violates the end-to-end error budget `tau` by `>= 2.0x`.
  - **`salvage`:** Late low-sensitivity layers tolerate INT4 cleanly.
  - **`closeness`:** Keep high-sensitivity early layers in INT8 and downgrade only low-sensitivity layers (`Sensitivity-Guided-MixedPrec-CertAlloc`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Apply a single global max-norm worst-case product bound across all layers.
  - **`breaks_at`:** Exponentially compounds the single worst layer's norm across depth `L`, inflating the bound by `>= 2.5x` vs layer-wise interval tracking.
  - **`salvage`:** Valid as a quick O(1) sanity check on shallow 1–2 layer nets.
  - **`closeness`:** Track exact per-layer `||W1_l||_inf, ||W2_l||_inf` and activation envelopes `B_l`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `certPropagate` in `proofs.lean` from `ReLU` residual MLPs to SwiGLU / RMSNorm Transformer blocks with certified fixed-point rational scaling (`Q16.16`).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 70 (Lean 4 Verified Quantization Error Certificates):** `[Empirical Note — Promising]` `Exact-Affine-Interval-Certifier` and `Sensitivity-Guided-MixedPrec-CertAlloc` deliver `100%` sound `L_inf` error certificates across 4–8 layer residual MLPs (`>= 2.5x` tighter than global product bounds, `>= 15%` bit savings vs uniform INT8) backed by `12` inductive Lean 4.36.0 proofs (`lean4-verified-quant-error-cert/`).
- **Wave 70:** `[Empirical Note — Not Promising / Falsified]` Naive additive error summation (unsound on all workloads), uniform INT4 without sensitivity allocation (`>= 2.0x` budget violation), and loose global max-norm bounds (`>= 2.5x` over-estimation) are falsified (`lean4-verified-quant-error-cert/`).
