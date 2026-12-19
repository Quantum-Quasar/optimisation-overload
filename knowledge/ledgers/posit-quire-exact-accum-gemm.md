# Ledger: Posit-8/16 + Quire Exact Fused Dot-Product Accumulation
- **Directory:** `posit-quire-exact-accum-gemm/`
- **Audit Section(s):** Wave 51 — Posit-8/16 + Quire Exact Fused Dot-Product Accumulation
- **Verification Contract:** `python3 posit-quire-exact-accum-gemm/verify.py` (`PASS`) + `/usr/bin/lean posit-quire-exact-accum-gemm/proofs.lean` (`PASS`, 10 theorems, 0 `sorry`) + `pytest -q posit-quire-exact-accum-gemm/` (`PASS`)
- **Last Updated:** Wave 51 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Posit16-Quire256-FusedDot`** (Posit(16,2) + 256-bit Quire) | `[PROMISING]` | **`0` exact accum err** (`3.9e-5` 1-round rel) vs `1.0016` (NoQuire) & `1.0017` (FP16); positive LayerNorm Var (`+1.4219`) at $\mu=1024$ where FP16 crashes (`-261376`). | Exact `Fraction` parity (`0` error) + 10 Lean 4.36.0 theorems. | Optimal for ill-conditioned attention logits & single-pass LayerNorm; requires 256-bit accumulator register per PE. |
| **`Posit8-Quire128-TaperedAttn`** (Block-Centered Posit(8,1) + 128-bit Quire) | `[PROMISING]` | Gaussian RMSE **`0.02668`** (`1.51x` better than FP8 E4M3 `0.04039`); outlier RMSE **`0.00594`** (`154.72x` better than Unscaled Posit8 `0.91832`). | Exact 128-bit Quire accum + Lean 4 golden-zone bit proof (`4f > 3f`). | Requires power-of-2 RMS block-scale centering to keep operands in $[0.25, 4.0]$. |
| **`Naive-Posit16-NoQuire-SeqAccum`** (Dead End D1) | `[NOT PROMISING]` | `1.0016` rel err on cancellation ($100\%$ signal wiped) and `-524288.0` negative LayerNorm variance. | Deterministic counterexample (`seed=2026`). | Tapered Posit encoding without a Quire still suffers full sequential rounding cancellation. |
| **`Unscaled-Posit8-OutlierTail-GEMM`** (Dead End D2) | `[NOT PROMISING]` | Outlier RMSE explodes to **`0.91832`** (`154.72x` worse than centered Posit8) because regime bits consume all fraction bits at $|x| \ge 256$. | Lean 4 `posit8_outlier_tail_zero_frac` proof (`0` fraction bits). | Breaks whenever activations contain uncentered $\pm 12\sigma$ outliers ($|x| > 64$). |

## Reusable Verified Primitives (For Other Problems)
- **`QuireAccumulator` (`posit-quire-exact-accum-gemm/simulator.py`)**: Exact fixed-point dyadic superaccumulator (`256-bit` for Posit16, `128-bit` for Posit8) guaranteeing associative, zero-cancellation FMA reduction with single final rounding.
- **`RMS Power-of-2 Tapered Centering` (`dot_posit8_quire128_centered`)**: Shift-only block scaling (`2^floor(log2(rms))`) that maps arbitrary-scale Transformer activations into Posit(8,1)'s 4-bit-mantissa golden zone.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Naive-Posit16-NoQuire-SeqAccum` — replace FP16 with Posit(16, 2) sequential FMAs without implementing the 256-bit Quire superaccumulator.
  - **`breaks_at`:** Condition number $\kappa \ge 10^5$ (e.g., $\pm 512 \times 128$ cancelling pairs + $O(0.06)$ residual) or shifted LayerNorm with $\mu = 1024$: relative error hits `1.0016` and single-pass variance goes negative (`-524288.0`), triggering `sqrt(var)` NaN crashes.
  - **`salvage`:** Posit(16, 2) still provides 11 fraction bits near 1.0 (1 bit more than FP16) for well-conditioned inner products.
  - **`closeness`:** Immediately fixed by attaching a 256-bit fixed-point Quire accumulator (`Posit16-Quire256-FusedDot`).

- **`kind`:** `regime_inversion`
  - **`strategy`:** `Unscaled-Posit8-OutlierTail-GEMM` — encode raw Transformer activations directly in Posit(8, 1) without block scaling.
  - **`breaks_at`:** Activation magnitudes $|x| \ge 64$ ($k \ge 3$) drop to $\le 1$ fraction bit and hit `0` fraction bits at $|x| \ge 256$, driving outlier dot-product RMSE to `0.91832` (far worse than FP8 E4M3).
  - **`salvage`:** The 128-bit Quire accumulation datapath remains exact; only the input scaling regime breaks.
  - **`closeness`:** Revived completely (`154.72x` RMSE drop) by power-of-2 RMS block-scale centering (`Posit8-Quire128-TaperedAttn`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `Posit8-Quire128-TaperedAttn` with online FlashAttention tile rescaling to eliminate intermediate softmax materialization.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 51 / Posit-Quire Exact GEMM:** `[Empirical Note — Promising]` `Posit16-Quire256-FusedDot` + `Posit8-Quire128-TaperedAttn` (`posit-quire-exact-accum-gemm/`) achieve `0` intermediate accumulation error on $\kappa \sim 10^6$ catastrophic cancellation (vs `1.0017` FP16), eliminate LayerNorm negative-variance NaN crashes at $\mu=1024$, and cut 8-bit Gaussian attention RMSE by `1.51x` vs FP8 E4M3 (10 Lean 4.36.0 theorems).
- **Wave 51 / Posit-Quire Exact GEMM:** `[Empirical Note — Not Promising / Falsified]` Sequential Posit16 without a Quire still suffers `100%` cancellation (`1.0016` rel err, `-524288` LayerNorm var), and unscaled Posit(8,1) collapses to `0` fraction bits at $|x| \ge 256$ (`0.91832` RMSE).
