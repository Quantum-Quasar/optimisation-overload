# Ledger: Lean 4 Formal Verification of IEEE-754 Floating-Point & Convergence Bounds
- **Directory:** `lean4-ieee754-fp-bounds-dyadic/`
- **Audit Section(s):** Audit v2 Frontier #7 (Formal Verification of Numerical Floating-Point & Distributed Convergence in Lean 4)
- **Verification Contract:** `python3 lean4-ieee754-fp-bounds-dyadic/verify.py` (`PASS`, 0.84s CPU, 14/14 Lean 4 theorems, 10/10 pytest)
- **Last Updated:** Loop 2 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| Pure Lean 4 `Init` Formalization (`proofs.lean`) | `[PROMISING]` | 14 theorems compiled in 0.56s (0 Mathlib, 0 `sorry`, 0 custom axioms) | Exact (machine-checked) | Integer cross-multiplication models FP4/FP8/BF16/FP16/FP32 cleanly without external deps |
| Bit-Level Adversarial Rounding Validation | `[PROMISING]` | 0 normal & 0 subnormal bound violations across 48,000 samples (12,000/format) | Exact RTNE | Verified normal `<= u` and subnormal `<= 0.5*ulp_min` |
| Pairwise Tree & Kahan Summation vs Sequential BF16 | `[PROMISING]` | At `N=4096`, cuts BF16 dot-product error 647x (`8.35e-01` -> `1.29e-03`); eliminates const-1 stall (`512.0` vs `256.0`) | Exact `math.fsum` ref | `O(log2 n)` tree depth (`d=4..12`) vs `O(n)` sequential growth |
| Naive Sequential FP4-E2M1 / Low-Precision Accumulation (G1) | `[NOT PROMISING]` | Higham `gamma_n` diverges at `n=4` (FP4), `8` (E5M2), `16` (E4M3), `256` (BF16); FP4-Seq hits `99.9%` error at `N=4096` | Falsified | Denominator `1 - n*u = 0` at exact poles |
| Naive Sequential BF16 Constant-1 Summation Past `S=256` (G2) | `[NOT PROMISING]` | `bf16(256.0 + 1.0) = 256.0`; sum of 512 ones produces `256.0` (50.0% error) | Exact counterexample | `ulp(256)=2.0`, tie-to-even drops unit increment |
| Direct BF16 SGD Updates Without Master Weights / SR (G3) | `[NOT PROMISING]` | Downward half-ULP at `|w|=1.0` is `2^-9 = 0.001953125`; `eta_t = 0.1/t` stalls permanently at `t_stall=52` | Exact counterexample | Sub-half-ULP updates flush to exact zero under RTNE |
| Multiplicative `(1+delta)` Model for FP8-E4M3 Subnormals (G4) | `[NOT PROMISING]` | Below `min_normal = 2^-6`, 1,529/3,000 subnormals exceed `u=0.0625`; hits `100%` error below `2^-10` | Exact counterexample | Multiplicative bound requires an additive subnormal floor |

## Reusable Verified Primitives (For Other Problems)
- **`unitRoundoff_strict_mono` / `fp_format_roundoff_chain`**: Pure Lean 4 `Init` theorem proving strict unit-roundoff ordering across mantissa widths (`lean4-ieee754-fp-bounds-dyadic/proofs.lean`).
- **`higham_gamma_triangle_step` & `higham_gamma_pole_thresholds`**: Cross-multiplied Lean 4 induction lemma and exact pole table (`n=4, 8, 16, 256`) for Higham inner-product error growth (`lean4-ieee754-fp-bounds-dyadic/proofs.lean`).
- **`pairwise_gamma_lt_sequential_gamma`**: Machine-checked theorem proving pairwise tree summation (`gamma_{d+1}`) strictly dominates sequential (`gamma_n`) for `d+1 < n < D` (`lean4-ieee754-fp-bounds-dyadic/proofs.lean`).
- **`robbins_monro_noise_floor_mono` & `sgd_update_stagnation_persistent`**: Lean 4 inequalities bounding quantized-SGD steady-state variance and permanent sub-half-ULP stagnation (`lean4-ieee754-fp-bounds-dyadic/proofs.lean`).
- **Bit-exact RTNE format models**: `FP4_E2M1`, `FP8_E5M2`, `FP8_E4M3`, `BF16` with exact `Fraction` unit roundoff and `higham_gamma` (`lean4-ieee754-fp-bounds-dyadic/ieee754_formats.py`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Naive uncompensated sequential inner-product accumulation in FP4-E2M1 / FP8-E5M2 / FP8-E4M3 / BF16.
  - **`breaks_at`:** Exact Higham `gamma_n` poles `n=4` (FP4-E2M1), `n=8` (FP8-E5M2), `n=16` (FP8-E4M3), and `n=256` (BF16). Empirically, FP4-Seq hits `62.5%` relative error at `N=16` and `99.9%` at `N=4096`.
  - **`salvage`:** `higham_gamma_triangle_step` lemma and exact pole thresholds remain reusable for verifying compiler/kernel accumulator widths.
  - **`closeness`:** Valid only for tiny reduction lengths strictly below the pole (`n < 1/u`), or when accumulation is promoted to FP32 (`u = 2^-24`).
- **`kind`:** `counterexample`
  - **`strategy`:** Naive sequential BF16 summation of constant unit increments (`+1.0`).
  - **`breaks_at`:** Running sum `S = 256.0` (`ulp(256.0) = 2.0`), where `1.0 = 0.5 * ulp` rounds to even and stalls forever (`bf16(256.0 + 1.0) = 256.0`). Summing 512 ones yields `256.0`.
  - **`salvage`:** Exact Lean 4 proof `bf16_constant_one_stagnation` and exact `pairwise_sum` / `kahan_sum` recovery (`512.0`).
  - **`closeness`:** Eliminated by switching to pairwise tree summation, Kahan compensation, or an FP32 accumulator.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Direct BF16 SGD parameter updates with RTNE and Robbins-Monro decaying step size `eta_t = 0.1 / t`.
  - **`breaks_at`:** At power-of-two weight `|w| = 1.0`, downward half-ULP is `2^-9 = 0.001953125` (upward half-ULP is `2^-8`). Downward updates flush to exact zero starting at `t_stall = 52`, staying stalled for all `t' >= 52`.
  - **`salvage`:** Lean 4 persistence theorem `sgd_update_stagnation_persistent` and exact binade-boundary test.
  - **`closeness`:** Requires FP32 master weights or unbiased stochastic rounding (SR) to preserve expected update magnitude below half-ULP.
- **`kind`:** `counterexample`
  - **`strategy`:** Pure multiplicative `(1 + delta)` relative rounding error model with `|delta| <= u = 0.0625` applied to FP8-E4M3 tensors containing subnormals.
  - **`breaks_at`:** Below `min_normal = 2^-6 = 0.015625`, relative error violates `u` on 1,529/3,000 random subnormal samples and hits `100.0%` for `|x| < 0.5 * 2^-9 = 2^-10`.
  - **`salvage`:** Additive half-ULP floor `0.5 * ulp_min` holds with `0` violations across all 12,000 samples per format.
  - **`closeness`:** Holds only when inputs are strictly normalized (`min_normal <= |x| <= max_finite`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `proofs.lean` with exact IEEE-754 stochastic rounding unbiasedness (`E[SR(x)] = x`) and expected convergence rate under finite-precision variance.
- [ ] Connect Lean 4 `higham_gamma_pole_thresholds` to Triton/CUDA tensor-core group-accumulation widths (`K=16, 32, 64`) in downstream quantization labs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Audit v2 Frontier #7:** `[Empirical Note — Promising]` Pure Lean 4 `Init` formalization (`lean4-ieee754-fp-bounds-dyadic/proofs.lean`, 14 theorems, 0 Mathlib, 0 `sorry`) now machine-checks IEEE-754 rounding monotonicity, Higham `gamma_n` growth & exact poles (`n=4,8,16,256`), pairwise `O(log n)` tightening (647x lower BF16 error at `N=4096`), and quantized-SGD stagnation bounds; verified against 48,000 adversarial bit-level samples with 0 violations (`verify.py` PASS in 0.84s).
