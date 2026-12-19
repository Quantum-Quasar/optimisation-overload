# IEEE-754 Bit-Level Seed (Quake/Lomont) + Newton-Raphson & Halley Cubic-Convergence `1/sqrt(x)` for RMSNorm

Eliminates slow hardware `sqrt` + `div` SFU instructions in Transformer RMSNorm via IEEE-754 integer bit-reinterpretation `i = C - (i >> 1)` followed by division-free quadratic Newton-Raphson (`y * (1.5 - 0.5 * x * y^2)`) and cubic Halley (`y * (1.875 + u * (-1.25 + 0.375 * u))`, $u = x y^2$) refinements.

## Algebraic Error Laws (Formally Proved in `proofs.lean`)
For $y = \frac{1 + e}{\sqrt{x}}$ and $u = x y^2 = (1 + e)^2$:
- **Newton-Raphson (Quadratic):** $y_{\text{NR}} = \frac{1}{\sqrt{x}}\!\left(1 - \frac{3}{2} e^2 - \frac{1}{2} e^3\right)$ — zero $e$ term, monotone underestimation for $y \ge 0$.
- **Division-Free Halley (Cubic):** $y_{\text{Halley}} = \frac{1}{\sqrt{x}}\!\left(1 + \frac{5}{2} e^3 + \frac{15}{8} e^4 + \frac{3}{8} e^5\right)$ — zero $e$ and $e^2$ terms, zero divisions.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **14 theorems**):
1. `newton_fixed_point` — Exact fixed point at $e = 0$.
2. `newton_quadratic_error_identity` — $(1+e)(3 - (1+e)^2) = 2 - 3 e^2 - e^3$.
3. `newton_general_scale_error_identity` — General-scale Newton error identity over `Int`.
4. `newton_error_always_underestimates` — $e \ge -1 \implies y_{\text{NR}} \le 1/\sqrt{x}$.
5. `halley_fixed_point` — Exact Halley fixed point at $e = 0$.
6. `halley_cubic_error_identity` — $(1+e)(15 - 10(1+e)^2 + 3(1+e)^4) = 8 + 20 e^3 + 15 e^4 + 3 e^5$.
7. `halley_horner_equiv` — Exact Horner form `15 + u * (-10 + 3 * u)`.
8. `halley_beats_newton_at_lomont_seed` — Quantitative `> 300×` leading-term advantage at $|e| = 0.18\%$.
9. `ieee754_fp32_exponent_halving_negation` — Exact FP32 exponent halving & negation under `3*127*2^22 - (bits >> 1)`.
10. `ieee754_fp64_exponent_halving_negation` — Exact FP64 exponent halving & negation under `3*1023*2^51 - (bits >> 1)`.
11. `lomont_vs_quake_magic_constants` — Shared biased exponent `190` and `167`-ULP mantissa shift between `0x5f375a86` and `0x5f3759df`.
12. `zero_division_latency_dominance` — `0` SFU ops vs `2` (`sqrt + div`) and $> 2\times$ cycle reduction.
13. `rmsnorm_scale_associativity` — Algebraic RMSNorm scale associativity.
14. `rmsnorm_zero_div_token_savings` — `4,096 -> 0` SFU ops eliminated per `T = 2048` RMSNorm layer.

## Verified Metrics (`seed=2026`)

### 1. FP32 Accuracy Across 60 Decades `[1e-30, 1e30]` (200,000 log-spaced points)
| Method | Max Rel Err | Mean Rel Err | Max ULP |
| :--- | ---: | ---: | ---: |
| Quake III `0x5f3759df` + Newton-1 | `1.752e-03` (0.1752%) | `9.369e-04` | 28,389 |
| **Lomont `0x5f375a86` + Newton-1** | **`1.751e-03` (0.1751%)** | `9.375e-04` | 28,373 |
| **Lomont `0x5f375a86` + Halley-1** | **`1.007e-04`** (17.4× max) | **`4.533e-05` (20.7× mean)** | 1,575 |
| Lomont `0x5f375a86` + Newton-2 | `4.723e-06` | `1.827e-06` | 73 |
| **Lomont `0x5f375a86` + Halley-2** | **`2.090e-07` (`< 1e-6`)** | **`3.411e-08`** | **3** |

### 2. FP64 Accuracy Across 300 Decades `[1e-150, 1e150]` (`0x5fe6eb50c7b537a9`, 100,000 points)
- **Halley-2:** `2.543e-12` (vs. Newton-2 `4.597e-06` — **`1.8×10^6×` more accurate!**)
- **Halley-3:** **`4.522e-16`** (`max 4 ULP`, full FP64 machine precision in 3 steps vs. 4 steps for Newton `3.986e-16`)

### 3. Transformer RMSNorm (`tokens=2048, hidden=4096`)
- **Slow SFU Instructions Eliminated:** **`4,096 -> 0`** (`2,048 sqrt + 2,048 div` eliminated per layer)
- **FP32 Halley-2 Rel $L_2$ Error:** **`5.918e-08`** (`max_abs = 9.537e-07`)
- **FP64 Halley-3 Rel $L_2$ Error:** **`1.097e-16`** (`max_abs = 1.332e-15`)

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_rsqrt
/home/spark/.elan/bin/lean proofs.lean
```
