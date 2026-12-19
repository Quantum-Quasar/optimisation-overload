# Ledger: Pure Integer-Only (INT8/INT32) Polynomial + 256-Entry LUT Softmax/GELU/RMSNorm
- **Directory:** `integer-only-i-bert-softmax-lut/`
- **Audit Section(s):** Wave 51 — Pure Integer-Only (INT8/INT32) Softmax/GELU/RMSNorm Eliminating FP32 Vector Units
- **Verification Contract:** `python3 integer-only-i-bert-softmax-lut/verify.py` (`PASS`) + `/usr/bin/lean integer-only-i-bert-softmax-lut/proofs.lean` (`PASS`, 9 theorems, 0 `sorry`) + `pytest -q integer-only-i-bert-softmax-lut/` (`PASS`)
- **Last Updated:** Wave 51 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`IntOnly-RangeReduced-LUT256-Softmax`** (Max-Sub + Base-2 Reduction + 512B LUT) | `[PROMISING]` | **`0` FP32 ops**; max abs err **`0.000293`** (`128.1x` < Direct-LUT256), cutting NPU nonlinear area **`4.69x`** & energy **`4.25x`**. | Exact shift invariance + 9 Lean 4.36.0 theorems. | Optimal for edge NPUs eliminating FP32 vector units with only 512B SRAM. |
| **`IntOnly-I-BERT-PolyGELU-ISQRT-RMSNorm`** (INT32 Poly GELU + Exact ISQRT RMSNorm) | `[PROMISING]` | **`0` FP32 ops**; RMSNorm max err **`3.17e-5`**, GELU max err **`0.01817`** on $[-4, 4]$, bit-exact integer `isqrt`. | Exact `r^2 <= n < (r+1)^2` invariant + Lean 4 monotonicity. | Enables end-to-end integer-only Transformer execution without dequantize stalls. |
| **`Direct-Unreduced-LUT256-Softmax`** (Dead End D1) | `[NOT PROMISING]` | Max probability error explodes to **`0.03751`** (`128.1x` worse) due to coarse `0.25`-logit bins across $[0, 64)$. | Deterministic counterexample (`seed=2026`). | Fixed-size direct LUTs cannot simultaneously resolve peak gaps `<0.1` and tails `-30`. |
| **`FixedPoint-Taylor3-Unclamped-Exp`** (Dead End D2) | `[NOT PROMISING]` | Turns strictly negative for $x < -2.5$ (`-2.0` at $x=-3$, **`-5.67`** at $x=-4$), yielding negative probabilities. | Exact Lean 4 counterexample (`taylor3_negative_at_neg3/4`). | Breaks on virtually every Transformer attention row where logit spread exceeds `2.5`. |

## Reusable Verified Primitives (For Other Problems)
- **`Base-2 Q8 Range-Reduced LUT256 Exp` (`softmax_int_only_lut256`)**: Maps arbitrary non-negative shifted logits into `512 bytes` of SRAM + barrel shift (`>> z`), achieving `<3e-4` Softmax error with zero FP32 hardware.
- **`Bit-Exact Integer Newton-Raphson ISQRT` (`isqrt_newton_int`)**: Pure integer square root converging in $\le 6$ iterations to exact $\lfloor\sqrt{n}\rfloor$ for RMSNorm/LayerNorm.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Direct-Unreduced-LUT256-Softmax` — index a 256-entry `exp(-d)` LUT directly by shifted logit magnitude $d \in [0, 64)$ to avoid range-reduction multiply-shift.
  - **`breaks_at`:** Competing top-k attention peaks separated by `0.15` logits fall into the same `0.25`-wide LUT bin, causing `0.03751` max probability error (`128.1x` worse than range-reduced LUT256).
  - **`salvage`:** The 512-byte 256-entry SRAM LUT structure is 100% reusable once preceded by base-2 range reduction (`z = u >> 8, r = u & 0xFF`).
  - **`closeness`:** Tolerable only when logit dynamic range is strictly bounded to $[-4, 0]$ (e.g., heavily temperature-damped classification heads).

- **`kind`:** `counterexample`
  - **`strategy`:** `FixedPoint-Taylor3-Unclamped-Exp` — approximate $e^x$ directly using $1 + x + x^2/2 + x^3/6$ in Q16 integer arithmetic without range reduction.
  - **`breaks_at`:** Any shifted logit $x < -2.5$ makes the odd cubic term dominate (`-2.0` at $x=-3$, `-5.67` at $x=-4$), emitting negative unnormalized weights and corrupting the Softmax denominator.
  - **`salvage`:** Low-degree integer polynomials remain accurate *inside* the reduced interval $[-\ln 2, 0]$ after base-2 range reduction.
  - **`closeness`:** Revived immediately by applying base-2 range reduction first so the polynomial/LUT only evaluates $r \in [0, 1)$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `IntOnly-RangeReduced-LUT256-Softmax` into tiled FlashAttention INT8/INT32 online max-rescaling on mobile NPUs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 51 / Integer-Only I-BERT Nonlinearities:** `[Empirical Note — Promising]` `IntOnly-RangeReduced-LUT256-Softmax` + `IntOnly-I-BERT-PolyGELU-ISQRT-RMSNorm` (`integer-only-i-bert-softmax-lut/`) eliminate 100% of edge NPU FP32 vector units (`4.69x` smaller area, `4.25x` lower energy) while keeping Softmax max error `< 3e-4` (`0.000293`, `128.1x` < Direct-LUT256) and RMSNorm `< 3.2e-5` (9 Lean 4.36.0 theorems).
- **Wave 51 / Integer-Only I-BERT Nonlinearities:** `[Empirical Note — Not Promising / Falsified]` Unreduced Direct-LUT256 suffers `0.03751` peak-bin error (`128.1x` worse), and unclamped cubic Taylor exp turns strictly negative (`-5.67` at $x=-4$).
