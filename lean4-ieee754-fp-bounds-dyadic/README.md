# `lean4-ieee754-fp-bounds-dyadic`

**Audit v2 Frontier #7** — Formal Verification of IEEE-754 Floating-Point Rounding Error Bounds & Distributed Convergence in Pure Lean 4 (`Init`).

This lab pairs **14 machine-checked pure Lean 4 `Init` theorems** (zero `import Mathlib`, zero `sorry`, zero custom axioms) with an exact bit-level Python/NumPy validator across **FP4-E2M1**, **FP8-E5M2**, **FP8-E4M3FN**, **BF16**, and **FP32**.

## Lean 4 Proof Corpus (`proofs.lean`)

All rational inequalities are formalized via exact integer/natural cross-multiplication with zero external dependencies:

1. `unitRoundoff_strict_mono` — `p1 < p2 -> 2^(p1+1) < 2^(p2+1)`.
2. `fp_format_roundoff_chain` — `u(FP32) < u(FP16) < u(BF16) < u(FP8-E4M3) < u(FP8-E5M2) < u(FP4-E2M1)`.
3. `half_ulp_rel_bound_normal` — Normal RTNE relative error `<= u = 1 / 2^(p+1)`.
4. `exact_ulp_step_doubles` — Exact ULP doubling across adjacent binades.
5. `subnormal_rel_error_exceeds_u` — Relative error exceeds `u` in the subnormal tail.
6. `higham_gamma_mono_n` — Monotonicity of Higham's `gamma_n = n*u / (1 - n*u)`.
7. `higham_gamma_triangle_step` — Core inner-product induction lemma `gamma_k + u + gamma_k*u <= gamma_{k+1}`.
8. `higham_gamma_pole_thresholds` — Exact poles `n * u = 1`: FP4 (`n=4`), E5M2 (`n=8`), E4M3 (`n=16`), BF16 (`n=256`).
9. `bf16_constant_one_stagnation` — Exact tie-to-even stagnation at `bf16(256 + 1) = 256`.
10. `pairwise_depth_lt_sequential_sweep` — Binary tree depth `d + 1 < N` for `N = 16, 64, 256, 1024, 4096`.
11. `pairwise_gamma_lt_sequential_gamma` — Strict tightening `gamma_{d+1} < gamma_n`.
12. `robbins_monro_noise_floor_mono` — Steady-state variance floor monotonicity in `eta`, gradient variance, and rounding noise `delta`.
13. `sgd_update_stagnation_persistent` — Permanent sub-half-ULP update flushing under `1/t` step decay.
14. `kahan_beats_naive_first_order` — Kahan `2u + n*u^2 <= n*u` for `n >= 4, u <= 1/4`.

## Key Empirical Results (`verify.py`, seed `20261218`)

- **Rounding Bounds (48,000 adversarial samples, 12,000/format):** `0` normal bound violations and `0` subnormal absolute half-ULP violations across FP4-E2M1 (`max_rel=0.199973 <= 0.250000`), FP8-E5M2 (`0.110956 <= 0.125000`), FP8-E4M3 (`0.058814 <= 0.062500`), and BF16 (`0.003879 <= 0.003906`).
- **Chained Dot Products (BF16 products, `N = 16..4096`):**

| N | Tree Depth `d` | BF16-Seq | BF16-Pair | BF16-Kahan | FP32-Acc | FP4-Seq | `gamma_pair` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4 | 6.83e-03 | 9.76e-04 | 9.76e-04 | 0.00e+00 | 6.25e-01 | 1.59e-02 |
| 64 | 6 | 1.00e-02 | 1.82e-03 | 1.82e-03 | 0.00e+00 | 9.02e-01 | 2.40e-02 |
| 256 | 8 | 1.35e-02 | 1.55e-03 | 1.55e-03 | 0.00e+00 | 9.77e-01 | 3.23e-02 |
| 1024 | 10 | 4.57e-01 | 9.16e-04 | 9.16e-04 | 0.00e+00 | 9.94e-01 | 4.07e-02 |
| 4096 | 12 | 8.35e-01 | 1.29e-03 | 1.29e-03 | 0.00e+00 | 9.99e-01 | 4.92e-02 |

- **Graveyard Dead Ends:** 4 `[NOT PROMISING]` thresholds verified with exact `breaks_at` numbers (Higham poles `n=4,8,16,256`, BF16 const-1 stagnation at `S=256.0`, BF16 SGD downward half-ULP stall at `t_stall=52`, and FP8-E4M3 subnormal relative-error blowup below `2^-6`).

## Reproduction

```bash
$HOME/.elan/bin/lean lean4-ieee754-fp-bounds-dyadic/proofs.lean
python3 lean4-ieee754-fp-bounds-dyadic/verify.py
python3 -m pytest lean4-ieee754-fp-bounds-dyadic/
```
