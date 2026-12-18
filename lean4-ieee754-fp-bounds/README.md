# `lean4-ieee754-fp-bounds`: Mechanized Lean 4.36.0 Verification of Low-Precision Floating-Point Error Bounds & Stochastic Rounding

**Wave 16 — 2027+ Frontier #7:** Lifts formal verification in `optimisation-overload` from exact integer/natural arithmetic directly to **exact dyadic & IEEE-754/OCP floating-point semantics** (sign, exponent, mantissa, subnormals, unit roundoff $u = 2^{-p}$, stochastic rounding unbiasedness & variance optimality, Higham dot-product accumulation bounds, and E4M3/E5M2 dynamic-range separation) in **pure Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

---

## Problem Statement & Architecture

Low-precision AI training and inference rely on **FP32, BF16, FP8-E4M3FN, FP8-E5M2, and FP4-E2M1** formats where rounding bias, subnormal transitions, long inner-product accumulation drift, and dynamic-range clipping directly govern convergence. This lab pairs:

1. **`proofs.lean`** — A self-contained pure Lean 4.36.0 core formalization (`Init` only) defining `Dyadic`, `FPFormat`, and bit-level `decodeDyadic` with **18 machine-checked theorems** (`0 sorry`, `0` custom axioms).
2. **`fp_model.py`** — Bit-exact Python `fractions.Fraction` + NumPy codec mirroring `decodeDyadic` across all 528 exhaustive FP8/FP4 bit patterns plus BF16/FP32, Stochastic Rounding Monte Carlo engine, Higham dot-product simulator, and dead-end falsification benchmarks.
3. **`PROOFS.md`** — Human-readable mathematical derivations mapped 1-to-1 to the 18 Lean theorems.
4. **`verify.py` & `tests/test_fp_bounds.py`** — Deterministic `<3s` CPU verification suite invoking `/usr/bin/lean` and cross-checking every bound and counterexample.

---

## Headline Quantitative Results

| Check / Pathway | Verdict | Quantitative Result | Exact / Formal Guarantee |
| :--- | :---: | :--- | :--- |
| **Pure Lean 4.36.0 Core Proof Suite (`proofs.lean`)** | `[PROMISING]` | **18 theorems** compiled in `1.7–2.6s` (`Init` only, `0` Mathlib) | `0 sorry`, `0` custom axioms |
| **Exhaustive Bit-Pattern Audit (E4M3 / E5M2 / FP4 / BF16)** | `[PROMISING]` | **0/528 mismatches** (`254` E4M3, `248` E5M2, `16` FP4 finite); `max_norm_rel <= u` (`0.0588 <= 0.0625`, `0.1111 <= 0.125`, `0.2000 <= 0.25`) | Exact `Fraction` parity + Lean Theorems 1–6 |
| **Stochastic Rounding Unbiasedness & Variance** | `[PROMISING]` | 200k-sample MC bias `<= 8.7e-5`; emp. variance matches exact `(x-q0)(q1-x) <= Delta^2/4` within `2e-5` | Exact algebraic identities (Lean Theorems 8–12) |
| **FP32 vs BF16 Long Dot Products ($K = 4096$)** | `[PROMISING]` | FP32: **0.00%** pos-sum error, `2.50e-7` Gauss cond-rel (`<= gamma_4096 = 2.44e-4`, **37,880x** tighter than BF16) | Lean Theorems 13–14 (`65,536x` finer $u$) |
| **BF16 Accumulation on $K = 4096$ Inner Products** | `[NOT PROMISING]` | **93.75% error** (`256.0` vs `4096.0`) on positive sums; `9.47e-3` Gauss cond-rel (breaks down at $K = 256$) | Falsified + Lean Theorem 14 |
| **Deterministic RTNE Weight Updates ($|\eta g| < \Delta/2$)** | `[NOT PROMISING]` | **100.00% stagnation** (`0.0000` movement over 1,000 BF16 steps of `0.001`); SR reaches `2.0469` vs `2.0000` | Falsified + Lean Theorems 7 & 12 |
| **Naive Global Fixed-Point INT8 Scaling (5-Decade Tensor)** | `[NOT PROMISING]` | **52.17% underflow** (`100.00%` on `|x| < 0.1`) vs **0.00%** for FP8-E4M3 & FP8-E5M2 | Impossibility for any $c > 0$ when $R > 127$ (Lean Theorem 17) |

---

## Reproduction Commands

```bash
# 1. Machine-check all 18 Lean 4.36.0 core theorems
/usr/bin/lean lean4-ieee754-fp-bounds/proofs.lean

# 2. Run full deterministic verification suite (<3s CPU)
python3 lean4-ieee754-fp-bounds/verify.py

# 3. Run pytest unit & numerical-parity suite
pytest -q lean4-ieee754-fp-bounds/tests
```
