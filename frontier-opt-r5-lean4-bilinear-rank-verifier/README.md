# Lean 4 Formal Bilinear Tensor Rank & Fast-Algorithm Certificate Checker

A pure Lean 4 (`Init`-only) machine-checked bilinear tensor rank verifier and automated Python Brent-equation certificate engine. Proves the universal Brent-equation soundness theorem (`brent_certificate_sound`) and Kronecker composition (`rank(T1 ⊗ T2) <= rank(T1) * rank(T2)`), certifying Gauss 3M, Karatsuba, Strassen 2×2, Winograd 2×2 (15 adds), and Kronecker 4×4 (rank 49 < 64).

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`**) defining `BilinearScheme m n p R`, `evalBilinear`, `evalTensor`, `tensorCoeff`, and **16 formally verified theorems**.
- `sim.py`: Automated Python Brent-equation verifier (`sum_r U_{r,i} V_{r,j} W_{r,k} == T_{i,j,k}`), Kronecker scheme composer, redundant rank-1 term detector, and graveyard diagnostics.
- `verify.py`: Standalone verification suite exiting `0`.
- `test_bilinear_rank_verifier.py`: 9 pytest unit & integration tests.
- `graveyard.md`: 3 rejected/unsafe bilinear decomposition pitfalls with exact quantitative thresholds.

## Lean 4 Theorem Inventory (16 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1–5 | `finSum_zero`, `finSum_add`, `finSum_mul_left`, `finSum_mul_right`, `finSum_comm` | Finite-sum linearity and Fubini swap over `Fin n` |
| 6 | `brent_certificate_sound` | Universal theorem: Brent equations `tensorCoeff s = T` imply `evalBilinear s x y = evalTensor T x y` for all `x, y` |
| 7–8 | `gauss3M_brent_certified`, `gauss3M_scheme_exact` | Exactness of Gauss 3M complex multiplication (Rank 3 vs naive 4) |
| 9–10 | `karatsuba_brent_certified`, `karatsuba_scheme_exact` | Exactness of Karatsuba degree-1 polynomial multiplication (Rank 3 vs naive 4) |
| 11–12 | `strassen_brent_certified`, `strassen_scheme_exact` | Exactness of Strassen 2×2 matrix multiplication (Rank 7 vs naive 8) |
| 13–14 | `winograd_brent_certified`, `winograd_scheme_exact` | Exactness of Winograd 2×2 matrix multiplication (Rank 7, 15 additions vs Strassen's 18) |
| 15 | `kronecker_composition_exact` | Kronecker composition: `rank(T1 ⊗ T2) <= rank(T1) * rank(T2)` |
| 16 | `matmul_4x4_rank_le_49` | `7 * 7 = 49 < 64` (23.4% multiply reduction for 4×4 MatMul) and `15 < 18` |

## Verified Bilinear Certificates (`sim.py`)
| Scheme | Rank | Naive Muls | Mul Cut | DAG Adds | Brent Exact | Int64 Max Err | FP64 Max Err |
|---|---:|---:|---:|---:|:---:|---:|---:|
| `gauss_3m_complex` | **3** | 4 | **25.00%** | 5 | `True` | `0` | `4.44e-16` |
| `karatsuba_deg1` | **3** | 4 | **25.00%** | 4 | `True` | `0` | `4.44e-16` |
| `strassen_2x2` | **7** | 8 | **12.50%** | 18 | `True` | `0` | `1.33e-15` |
| `winograd_2x2` | **7** | 8 | **12.50%** | **15** | `True` | `0` | `1.55e-15` |
| `strassen_4x4_kron` | **49** | 64 | **23.44%** | 198 | `True` | `0` | `4.00e-15` |
| `winograd_4x4_kron` | **49** | 64 | **23.44%** | **165** | `True` | `0` | `1.07e-14` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
