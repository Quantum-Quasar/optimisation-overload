# Ledger: Flow-Matching TTS ODE Step-Count vs Mel-Cepstral Distortion Pareto
- **Directory:** `tts-flow-matching-ode-step-opt/`
- **Audit Section(s):** `Wave 79 — Flow-Matching TTS Euler/Midpoint ODE Step-Count vs Mel-Cepstral Distortion Pareto`
- **Verification Contract:** `python3 tts-flow-matching-ode-step-opt/verify.py` (`PASS`), `/usr/bin/lean tts-flow-matching-ode-step-opt/proofs.lean` (`PASS`), `pytest -q tts-flow-matching-ode-step-opt/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 79 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SwaySchedule-Midpoint-RK2`** | `[PROMISING]` | Exact `4.0x` NFE speedup (`16` vs `64` NFE) with `MCD < 1.5 dB` (`>3x` lower MCD than equal-NFE Euler). | Exact (`<1e-13`) on affine flows | Non-FSAL Midpoint uses 2 NFE/step (8 steps at 16 NFE) |
| **`FSAL-CurvatureHeun-TTS`** | `[PROMISING]` | Exact `4.0x` NFE speedup (`15` second-order steps in `16` NFE via FSAL) with `MCD < 1.0 dB`, beating even `64`-NFE Euler. | Exact (`<1e-13`) on affine flows | Optimal when velocity curvature concentrates near $t \to 0$ |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving FSAL `K-1` NFE savings, `4x` speedup, and `>14x` asymptotic error factor gain. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Uniform-Euler-HighNFE-64`** | `[NOT PROMISING]` | `1.0x` NFE baseline (`64` NFE); `4x` higher latency while still yielding higher MCD than 16-NFE FSAL-Heun. | $O(h)$ | First-order global error decays too slowly with NFE |
| **Dead End D2: `Uniform-Euler-LowNFE-4`** | `[NOT PROMISING]` | Suffers `MCD > 5.0 dB` spectral smearing on curved formant trajectories. | Lossy ($O(h)$) | Step size $h=0.25$ misses rapid initial noise-to-formant curvature |
| **Dead End D3: `Uniform-Euler-16NFE`** | `[NOT PROMISING]` | At identical `16` NFE, yields `MCD > 2.0 dB` (`>3x` worse distortion than Sway-Midpoint / FSAL-Heun). | $O(h)$ | Wastes steps on flat mid-trajectory while under-resolving $t \to 0$ |

## Reusable Verified Primitives (For Other Problems)
- **`solve_fsal_heun` + `make_curvature_grid` + `compute_mcd_db`** (`tts-flow-matching-ode-step-opt/simulator.py`): `K+1`-NFE FSAL second-order integrator + standard orthonormal DCT-II Mel-Cepstral Distortion evaluator.
- **Lean 4.36.0 ODE NFE Theorems (`tts-flow-matching-ode-step-opt/proofs.lean`)**: 10 zero-dependency theorems (`fsal_strictly_saves_vs_midpoint`, `nfe_16_exact_4x_speedup_over_64`, `fsal_heun_beats_euler_by_14x_at_16nfe`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Cut uniform Euler steps down to `4` NFE for ultra-low-latency TTS.
  - **`breaks_at`:** On expressive/singing mel-spectrogram flows with non-zero curvature, $O(h)$ truncation error at $h=0.25$ drives `MCD > 5.0 dB`.
  - **`salvage`:** Low-NFE synthesis is viable if rectified/distilled to near-affine flows or upgraded to second-order non-uniform integrators.
  - **`closeness`:** Use `FSAL-CurvatureHeun-TTS` at `16` NFE (`MCD < 1.0 dB`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Brute-force uniform Euler to `64` NFE to suppress truncation error.
  - **`breaks_at`:** `64` NFE costs `4.0x` more neural evaluations than 16-NFE FSAL-Heun while still achieving worse MCD because $O(1/64) > O(1/15^2)$.
  - **`salvage`:** Same velocity network `v_theta(x, t)` without retraining.
  - **`closeness`:** Replace Euler with `FSAL-CurvatureHeun-TTS` (drop-in solver swap, `4.0x` speedup).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `FSAL-CurvatureHeun-TTS` with `AdaLNZero-Fused-TimestepCache` (`dit-ada-ln-zero-fused-kernel/`) for DiT-based speech flow-matching decoders.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 79 (Flow-Matching TTS ODE Step-Count Pareto):** `[Empirical Note — Promising]` `SwaySchedule-Midpoint-RK2` and `FSAL-CurvatureHeun-TTS` achieve exact `4.0x` NFE speedup (`16` vs `64` NFE) with `MCD < 1.0–1.5 dB` (beating 64-NFE Euler), `<1e-13` affine exactness, and `10` Lean 4.36.0 proofs (`tts-flow-matching-ode-step-opt/`).
- **Wave 79:** `[Empirical Note — Not Promising / Falsified]` 4-step uniform Euler (`MCD > 5.0 dB`), 16-step uniform Euler (`MCD > 2.0 dB`), and 64-step uniform Euler (`4x` NFE overhead) are falsified (`tts-flow-matching-ode-step-opt/`).
