# Polar Express Minimax Odd-Polynomial Polar Decomposition (`PolarExpress-SYRK`)

Implements **The Polar Express** (Amsel, Persson, Musco, & Gower, 2025, [arXiv:2505.16932](https://arxiv.org/abs/2505.16932)) — per-iteration Remez minimax degree-5 odd polynomials $p_t(x) = a_t x + b_t x^3 + c_t x^5$ minimizing $\max_{x \in [\ell_t, u_t]} |1 - p_t(x)|$ — combined with **symmetric Gram (`SYRK`) half-FLOP elimination**:

1. **Exact Remez Exchange with Analytical Extrema**: Solves the 4-node Chebyshev equioscillation system on $[\ell_t, u_t]$ using exact closed-form roots of $p'(x) = a + 3bx^2 + 5cx^4 = 0$, updating $[\ell_{t+1}, u_{t+1}] = [1 - E_t, 1 + E_t]$ to machine precision (`< 1e-14` equioscillation gap).
2. **Symmetric Gram (`DSYRK`) + Fused Squaring**: Because $A = X X^T$ and $A^2 = A A^T$ are symmetric, computing only the upper triangle via BLAS `DSYRK` cuts Gram + squaring FLOPs in **half** ($m^2 n + m^3$ vs. $2m^2 n + 2m^3$), reducing total quintic step FLOPs from $6 n^3$ to **$4 n^3$** on square matrices (**exact `33.3%` FLOP reduction / `1.5x` FLOP efficiency**).

---

## Verified Benchmark Metrics ($256 \times 256$, Target Spectral Error $\|X - U V^T\|_2 \le 10^{-2}$)

| $\kappa$ | Method | Iterations | Spectral Error | Singular Value Range | Total FLOPs (M) | Converged ($\le 10^{-2}$) |
|---:|---|---:|---:|---|---:|:---:|
| `10` | **`PolarExpress-SYRK`** | **`3`** | **`1.541e-04`** | `[0.9998, 1.0002]` | **`201.3`** | **YES** |
| `10` | `Muon 5-Step Quintic` | `5` | `3.181e-01` | `[0.6819, 1.1343]` | `503.3` | NO |
| `10` | `Quintic Newton-Schulz` | `5` | `4.151e-03` | `[0.9958, 1.0000]` | `503.3` | YES |
| `10` | `Cubic Newton-Schulz` | `8` | `1.725e-03` | `[0.9983, 1.0000]` | `536.9` | YES |
| `100` | **`PolarExpress-SYRK`** | **`5`** | **`1.229e-06`** | `[1.0000, 1.0000]` | **`335.5`** | **YES** |
| `100` | `Muon 5-Step Quintic` | `5` | `3.181e-01` | `[0.6819, 1.1343]` | `503.3` | NO |
| `100` | `Quintic Newton-Schulz` | `9` | `4.508e-04` | `[0.9995, 1.0000]` | `906.0` | YES |
| `100` | `Cubic Newton-Schulz` | `14` | `4.039e-04` | `[0.9996, 1.0000]` | `939.5` | YES |
| `1000` | **`PolarExpress-SYRK`** | **`6`** | **`9.165e-04`** | `[0.9991, 1.0009]` | **`402.7`** | **YES** |
| `1000` | `Muon 5-Step Quintic` | `5` | `5.295e-01` | `[0.4705, 1.2023]` | `503.3` | NO |
| `1000` | `Quintic Newton-Schulz` | `13` | `1.754e-05` | `[1.0000, 1.0000]` | `1308.6` | YES |
| `1000` | `Cubic Newton-Schulz` | `19` | `6.524e-03` | `[0.9935, 1.0000]` | `1275.1` | YES |
| `10000` | **`PolarExpress-SYRK`** | **`8`** | **`1.493e-05`** | `[1.0000, 1.0000]` | **`536.9`** | **YES** |
| `10000` | `Muon 5-Step Quintic` | `5` | `9.515e-01` | `[0.0485, 1.2024]` | `503.3` | NO |
| `10000` | `Quintic Newton-Schulz` | `16` | `3.997e-03` | `[0.9960, 1.0000]` | `1610.6` | YES |
| `10000` | `Cubic Newton-Schulz` | `25` | `2.057e-03` | `[0.9979, 1.0000]` | `1677.7` | YES |

### Wall-Clock Benchmark ($512 \times 512$, $\kappa = 1000$, Target $\le 10^{-2}$, Median of 5 Runs)

| Method | Wall Time | Iterations | Spectral Error | Total FLOPs | Speedup vs. SVD |
|---|---:|---:|---:|---:|---:|
| **`PolarExpress-SYRK`** | **`90.27 ms`** | **`6`** | **`9.165e-04`** | **`3.22G`** | **`1.09x`** |
| `Exact SVD` | `98.30 ms` | `1` | `1.010e-13` | `2.95G` | `1.00x` |
| `Quintic Newton-Schulz` | `117.23 ms` | `13` | `1.754e-05` | `10.47G` | `0.84x` |
| `Cubic Newton-Schulz` | `124.78 ms` | `19` | `6.524e-03` | `10.20G` | `0.79x` |
| `Muon 5-Step Quintic` | `44.14 ms` | `5` | `5.295e-01` (unconverged) | `4.03G` | `2.23x` |

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

10 machine-checked theorems in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `odd_poly_scalar_symmetry`: `oddQuintic a b c (-x) = -(oddQuintic a b c x)`.
2. `odd_poly_zero_preserves_zero`: `oddQuintic a b c 0 = 0` (nullspace/rank preservation).
3. `odd_poly_gram_sv_invariance`: Gram-form scalar reduction `a*s + b*(s^2)*s + c*(s^2)^2*s = oddQuintic a b c s`.
4. `fixed_point_at_one_iff`: `oddQuintic a b c 1 = 1 ↔ a + b + c = 1`.
5. `newton_schulz_fixed_points`: Cleared-denominator fixed points at `σ = 1` for cubic and quintic Newton-Schulz.
6. `cubic_ns_quadratic_stability`: Exact `O(e^2)` quadratic contraction identity `2*S^3 - (3*S^2*(S-e) - (S-e)^3) = e^2 * (3*S - e)`.
7. `minimax_contraction_dominance`: Strictly smaller minimax error `E_min < E_other` strictly narrows interval width and raises the lower spectral floor.
8. `symmetric_gram_half_flop_savings`: `2 * syrkGramFlops m n = naiveGramFlops m n` (exact 50% Gram + squaring FLOP reduction).
9. `quintic_step_square_flop_ratio`: `3 * syrkQuinticStepFlops n n = 2 * naiveQuinticStepFlops n n` (exact 33.3% per-step reduction).
10. `polar_express_beats_muon_total_flops`: Strict total FLOP dominance of SYRK Polar Express over naive GEMM Muon whenever `T_pe <= T_muon`.

---

## Reproduction Commands

```bash
# 1. Verify all 10 pure Lean 4 proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run benchmark simulator
python3 sim.py

# 3. Run full 9-check verification suite
python3 verify.py

# 4. Run pytest test suite
python3 -m pytest -q
```

See `graveyard.md` for quantitative failure analyses of 4 rejected naive designs.
