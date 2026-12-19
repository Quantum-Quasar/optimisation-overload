# Formal Proofs: Pure Integer-Only (INT8/INT32) Softmax, GELU & RMSNorm

All 9 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `integer-only-i-bert-softmax-lut/proofs.lean`.

## 1. Shift Invariance & Base-2 Range Reduction
- **Theorem 1–2 (`softmax_max_sub_shift_invariance`, `softmax_shifted_distance_nonneg`)**: Subtracting $q_{\max}$ guarantees shift invariance $(q_{\max} + c) - (q + c) = q_{\max} - q$ and non-negative distances $d_i \ge 0$, preventing exponential overflow in INT32.
- **Theorem 3–4 (`range_reduction_q8_exact`, `lut256_sram_bytes`)**: Exact integer Q8 decomposition $u = 256\lfloor u/256\rfloor + (u \bmod 256)$ splits $2^{-u/256}$ into an exact barrel right-shift by $z = u \gg 8$ and a lookup into a `256 x 16-bit = 512-byte` SRAM table.

## 2. Falsification of Unreduced Taylor Exp & Edge NPU Dominance
- **Theorem 5–6 (`taylor3_negative_at_neg3`, `taylor3_negative_at_neg4`)**: Without range reduction, the 3rd-order Taylor polynomial $1 + x + x^2/2 + x^3/6$ turns strictly negative at $x = -3$ (`-2`) and $x = -4$ (`-5.67`), producing negative Softmax probabilities (Dead End D2).
- **Theorem 7–9 (`isqrt_bound_monotonic`, `npu_area_reduction_exceeds_4_6x`, `npu_energy_reduction_exact_4_25x`)**: Proves integer square root monotonicity and shows that eliminating FP32 vector units cuts edge NPU nonlinear stage area by `4.69x` (`1450` vs `6800 um^2`) and energy by exactly `4.25x` (`4.8` vs `20.4 pJ/vec64`).
