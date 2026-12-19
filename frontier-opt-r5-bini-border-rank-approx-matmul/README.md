# `frontier-opt-r5-bini-border-rank-approx-matmul`

Exact formalization, implementation, and numerical error analysis of **Bini's (1979) 10-multiplication border-rank algorithm for $\langle 2, 2, 3 \rangle$** (breaking exact bilinear rank 11 down to border rank 10 vs naive 12), **cyclic $\langle 12, 12, 12 \rangle$ symmetrization** (`1,000` mults, $\omega \le \log_{12}(1000) \approx 2.77989 < \log_2(7) \approx 2.80735$), and **Richardson / antithetic $O(\varepsilon)$ error cancellation**.

## Verified Headline Metrics (seed `2026`)

| Algorithm | `2×2×3` Mults | `12×12×12` Mults | Exponent $\omega$ | `2×2×3` Rel Err (`ε=1e-2`) | `12×12×12` Rel Err (`ε=1e-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive $O(n^3)$ | 12 | 1,728 | 3.00000 | `0.00e+00` | `0.00e+00` |
| Exact Bilinear Rank-11 | 11 | 1,331 | 2.89495 | — | — |
| Strassen (1969) | — | — | 2.80735 | — | — |
| **Bini Border-Rank 10** | **10** (`-16.67%`) | **1,000** (`-42.13%`) | **2.77989** | `1.924e-02` ($O(\varepsilon)$) | `1.324e-03` ($O(\varepsilon)$) |
| **+ Richardson 2-pt** | — | — | — | **`2.300e-14`** | **`3.262e-06`** (`406×` lower) |
| **+ Antithetic $\pm\varepsilon$** | — | — | — | **`6.683e-15`** | **`1.283e-06`** (`1,032×` lower, $O(\varepsilon^2)$) |

- **Exact $O(\varepsilon)$ Linear Slope (`2×2×3`):** Error drops by `10.000×` per decade from `ε=1e-2` (`1.924e-2`) to `ε=1e-7` (`1.924e-7`).
- **Multi-Level $O(\varepsilon^2)$ Quadratic Cancellation (`12×12×12`):** Antithetic extrapolation drops `99.6×` from `ε=1e-2` (`1.278e-4`) to `ε=1e-3` (`1.283e-6`), before hitting the depth-3 `eps_mach / ε^3` roundoff wall at `ε=1e-4`.
- **Graveyard Probes:** FP64 `ε=1e-14` cancellation explodes to `5.11e-3`; FP32 `ε=1e-6` reaches `7.62e-2`.

## Lean 4 Formal Theorem Inventory (`proofs.lean`, pure `Init` only)

12 verified theorems (11 main theorems + 1 helper lemma; 0 `sorry`, 0 custom axioms, 0 Mathlib):
1. `bini_5mult_partial_2x2_exact_poly` — Exact polynomial-in-$\varepsilon$ identity for Bini's 5-product partial 2×2×2 ($a_{22}=0$).
2. `bini_10mult_2x2x3_exact_poly` — Exact polynomial-in-$\varepsilon$ identity proving all 6 entries of Bini's 10-mult `2×2×3` match exact matmul at $\varepsilon^0$ identically over `Int`.
3. `bini_rank_strict_hierarchy` — `10 < 11 < 12` and `10 * 6 = 5 * 12` (`-16.67%`).
4. `bini_cyclic_12x12_border_rank` — `10^3 = 1000 < 1728 = 12^3`.
5. `bini_exponent_strictly_beats_strassen` — Exact integer proof of $\log_{12}(1000) < 2.80 < \log_2(7) < 3$ (`1000^5 < 12^14 ∧ 2^14 < 7^5 ∧ 7 < 2^3`).
6. `bini_recursive_dominance_over_exact_rank` — `∀ k ≥ 1, 10^k < 11^k` (via `pow_strict_mono_base`).
7. `bini_recursive_dominance_over_naive` — `∀ k ≥ 1, 10^k < 12^k`.
8. `richardson_linear_error_exact_cancellation` — `2*(c + e*h) - (c + e*(2*h)) = c`.
9. `richardson_quadratic_order_cancellation` — `2*f(h) - f(2h) = c - 2*e_2*h^2` ($O(h) \to O(h^2)$).
10. `richardson_symmetric_antithetic_cancellation` — `f(+ε) + f(-ε) = 2*(c + e_2*ε^2)`.
11. `bini_partial_border_rank_savings` — `5 < 6` and `5 + 5 = 10 < 11 < 12`.

## Reproduction

```bash
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
