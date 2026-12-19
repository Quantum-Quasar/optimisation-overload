# Remez Minimax Polynomial & Rational Padé Approximation for GELU / SiLU / Exp

Self-contained frontier algorithmic optimization lab replacing expensive transcendental `erf(x)` / `exp(x)` calls and SRAM lookup tables in NPU/SIMD activation kernels with **Remez equioscillating minimax polynomials**, **even/odd symmetry FMA halving**, **$2^k$ range reduction**, and **Padé `[3/3]` rational approximants**.

## Core Algorithmic Insights

1. **Remez Equioscillation Exchange (`L_inf` Optimality)**: Solves the $(n+2) \times (n+2)$ alternating-error linear system $\sum_{j=0}^{n} c_j x_i^j + (-1)^i E = f(x_i)$ and exchanges nodes with refined extrema until all $n+2$ error peaks equalize (`max_err / min_extremum_err < 1.00001`), achieving **$16.9\times\text{–}33.5\times$** lower $L_\infty$ error than Taylor on `exp(r)` and **$>10^5\times$** lower error on `erf`/`GELU`.
2. **Exact Even/Odd Symmetry FMA Halving**: Because $\text{erf}(-x) = -\text{erf}(x)$ and $\tanh(-x) = -\tanh(x)$, both $\text{GELU}(x) - x/2 = \frac{x}{2}\text{erf}(x/\sqrt{2})$ and $\text{SiLU}(x) - x/2 = \frac{x}{2}\tanh(x/2)$ are **strictly even**. Evaluating $Q(u)$ in $u = x^2$ eliminates all odd-degree terms and cuts Horner FMAs in half ($m$ FMAs instead of $2m$).
3. **$2^k$ Range Reduction for `exp(x)`**: Decomposing $x = k \ln 2 + r$ ($k = \text{round}(x / \ln 2)$, $|r| \le \ln(2)/2$) shrinks the approximation domain from $[-20, 20]$ to $[-0.3466, 0.3466]$, collapsing required polynomial degree from **45** to **5 FMAs** (+ `ldexp` exponent shift) at **$1.067 \times 10^{-7}$** relative error.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — **zero `Mathlib`**, **zero `sorry`**, **zero custom axioms**), verified via `/home/spark/.elan/bin/lean proofs.lean` (**14 theorems**):

1. `dvp_positive_node_sign` — Positive de la Vallée-Poussin node sign inheritance ($e \ge E, r < E \Rightarrow e - r > 0$).
2. `dvp_negative_node_sign` — Negative de la Vallée-Poussin node sign inheritance ($e \le -E, -E < r \Rightarrow e - r < 0$).
3. `sign_change_implies_neg_product` — Opposite strict signs imply negative product ($a \cdot b < 0$).
4. `strict_alternating_sign_changes` — Any strictly alternating list of length $n+2$ has exactly $n+1$ sign changes.
5. `dvp_minimax_lower_bound_contradiction` — No degree-$\le n$ polynomial can beat the equioscillation floor $E$ ($n+1$ roots contradicts $\le n$ roots).
6. `neg_square_eq` — $(-x)^2 = x^2$.
7. `evalEvenPoly_even` — $P_{\text{even}}(-x) = P_{\text{even}}(x)$.
8. `evalOddPoly_odd` — $P_{\text{odd}}(-x) = -P_{\text{odd}}(x)$.
9. `activation_residual_is_even` — For any odd kernel $g$ (`erf`, `tanh`), $x \cdot g(x)$ is strictly even.
10. `horner_fma_count_exact` — Horner's rule on $d+1$ coefficients performs exactly $d$ FMAs.
11. `symmetry_fma_halving` — Even-symmetry Horner in $u = x^2$ halves FMA count from $2m$ to $m$.
12. `range_reduction_exact_decomp` — Exact $x = k L + r$ decomposition with $|r| \le L/2$.
13. `exp_range_reduction_homomorphism` — Multiplicative identity $E(k L + r) = 2^k \cdot E(r)$.
14. `range_reduction_monomial_contraction` — Interval shrinkage by factor $s$ contracts degree-$d$ tail monomials by $s^d$.

## Benchmark Results (`sim.py`)

| Target & Domain | Method (FMAs) | Remez / Padé $L_\infty$ | Chebyshev $L_\infty$ | Taylor $L_\infty$ | Gain vs Taylor | Equiosc. Ratio |
|---|---|---:|---:|---:|---:|---:|
| `exp(r)` on $[-\frac{\ln 2}{2}, \frac{\ln 2}{2}]$ | Remez deg=4 (4 FMAs) | $2.619 \times 10^{-6}$ | $2.695 \times 10^{-6}$ | $4.420 \times 10^{-5}$ | **16.9×** | `1.000000` |
| `exp(r)` on $[-\frac{\ln 2}{2}, \frac{\ln 2}{2}]$ | Remez deg=5 (5 FMAs) | **$7.558 \times 10^{-8}$** | $7.745 \times 10^{-8}$ | $2.531 \times 10^{-6}$ | **33.5×** | `1.000000` |
| `exp(r)` on $[-\frac{\ln 2}{2}, \frac{\ln 2}{2}]$ | Padé `[3/3]` (4 FMA + 1 div) | **$8.465 \times 10^{-9}$** | — | $1.245 \times 10^{-7}$ (deg=6) | **14.7×** | — |
| `exp(x)` on $[-20, 20]$ | $2^k \cdot P_5(r)$ (5 FMAs) | **$1.067 \times 10^{-7}$** (rel) | — | deg=45 needed | 9× fewer FMAs | `1.000000` |
| `erf(x)/x` on $u \in [0, 9]$ | Odd Remez deg=13 (6 FMAs) | $3.052 \times 10^{-4}$ | $3.711 \times 10^{-4}$ | $3.483 \times 10^{1}$ | **114,116×** | `1.000000` |
| `GELU(x)` on $[-10, 10]$ | 1-seg Even deg=20 (10 FMAs) | $2.707 \times 10^{-5}$ | $3.348 \times 10^{-5}$ | $5.851 \times 10^{3}$ | **$2.16 \times 10^8\times$** | `1.000000` |
| `GELU(x)` on $[-10, 10]$ | 2-seg Even deg=18 (9 FMAs) | **$4.919 \times 10^{-7}$** | — | — | $< 10^{-6}$ fp32 | `1.000000` |
| `SiLU(x)` on $[-20, 20]$ | Range-reduced Remez `exp` | **$2.268 \times 10^{-8}$** | — | — | $< 10^{-6}$ fp32 | `1.000000` |

## Reproducing

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
