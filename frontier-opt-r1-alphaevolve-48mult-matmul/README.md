# `frontier-opt-r1-alphaevolve-48mult-matmul`

Exact formalization, verification, and Common Subexpression Elimination (CSE) analysis of **Google DeepMind's AlphaEvolve (2025) 48-multiplication 4×4 complex matrix multiplication algorithm** (the first characteristic-0 improvement over Strassen's 1969 rank-49 bound in 56 years) alongside **Strassen-Winograd 15-addition CSE**.

## Key Findings & Verified Metrics

| Algorithm | 4×4 Mults | 4×4 Adds (Raw → CSE) | Exponent $\omega$ | `n=4` Max Err | `n=16` Max Err | `n=4096` (`k=6`) Mults |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive $O(n^3)$ | 64 | 48 | 3.00000 | `8.88e-16` | `4.44e-15` | 68,719,476,736 |
| Strassen (1969) | 49 | 198 (18/2×2) | 2.80735 | `3.39e-15` | `4.53e-14` | 13,841,287,201 |
| **Winograd-CSE** | 49 | **165** (**15**/2×2, `-16.67%`) | 2.80735 | `2.90e-15` | `1.61e-13` | 13,841,287,201 |
| **AlphaEvolve-48** | **48** (`-25.0%` vs Naive) | 1,544 → **628** (`-59.33%` CSE) | **2.79248** | `3.66e-15` | `4.71e-14` | **12,230,590,464** (`-11.64%` vs Strassen) |

- **Exact Integer Tensor Certificate:** `(2U) ⊗ (2V) ⊗ (2W) == 8 · T_<4,4,4>` verified with zero floating-point error in exact `int64` Gaussian arithmetic (`alphaevolve_444_data.py`).
- **Greedy Pairwise CSE on AlphaEvolve `U, V, W`:** Reduces 4×4 complex additions from `1,544 → 628` (**-59.33%**: `U: 704→232`, `V: 344→156`, `W: 496→240`) with machine-precision parity (`3.66e-15` at `n=4`, `4.71e-14` at `n=16`, and `2.12e-15` relative error at $\kappa = 10^6$).
- **Asymptotic Crossovers:** AlphaEvolve-48 beats Naive and Strassen in pure multiplications immediately at `k = 1` (`n = 4`: `48 < 49 < 64`), and in total scalar ops (mults + CSE adds) beats Naive at `k = 9` (`n = 4^9`) and Winograd-CSE at `k = 60` (`n = 4^60`).

## Lean 4 Formal Theorem Inventory (`proofs.lean`, pure `Init` only)

12 verified theorems (11 main theorems + 1 helper lemma; 0 `sorry`, 0 custom axioms, 0 Mathlib):
1. `strassen_2x2_exact_identity` — Exact algebraic equivalence of 7-mult Strassen over `Int`.
2. `winograd_cse_2x2_exact_identity` — Exact algebraic equivalence of 15-add Strassen-Winograd-CSE over `Int`.
3. `winograd_cse_addition_reduction` — `15 < 18` per 2×2 block (`-3` adds) and `165 < 198` per 4×4 block (`-33` adds).
4. `bilinear_rank_strict_hierarchy` — `48 < 49 < 64` and exact 25% reduction (`48 * 4 = 3 * 64`).
5. `alphaevolve_beats_strassen_all_depths` — `∀ k ≥ 1, 48^k < 49^k` (via helper `pow_strict_mono_base`).
6. `alphaevolve_beats_naive_all_depths` — `∀ k ≥ 1, 48^k < 64^k`.
7. `asymptotic_exponent_strict_ordering` — Exact integer proof of $\log_4 48 < 2.80 < \log_2 7 < 3$ (`48^5 < 4^14 ∧ 2^14 < 7^5 ∧ 7 < 2^3`).
8. `complex_karatsuba_3m_exact` — Exact 3-real-mult complex multiplication identity over `Int`.
9. `winograd_recursive_adds_strictly_less_strassen` — `∀ k ≥ 1, winogradAdds k < strassenAdds k`.
10. `gaussian_half_int_scaling_exact` — `(2u)(2v)(2w) = 8(uvw)` exact integer scaling for $\frac{1}{2}\mathbb{Z}[i]$ tensors.
11. `cse_reuse_strictly_reduces_ops` — Shared subexpression used $u \ge 2$ times strictly saves $u - 1 \ge 1$ ops.

## Reproduction

```bash
python3 verify.py
python3 -m pytest -q
/home/spark/.elan/bin/lean proofs.lean
```
