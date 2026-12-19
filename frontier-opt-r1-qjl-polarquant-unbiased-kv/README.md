# `frontier-opt-r1-qjl-polarquant-unbiased-kv` (`QJL` & `PolarQuant / TurboQuant`)

Zero-overhead, mathematically unbiased low-bit KV-cache quantization via **Quantized Johnson-Lindenstrauss (QJL)** 1-bit sign projections and **Two-Stage TurboQuant** (Randomized Hadamard / PolarQuant Lloyd-Max + 1-bit QJL residual correction), eliminating both quantization bias and per-block scale storage.

## Algorithmic Overview
- **Asymmetric 1-Bit QJL:** Stores `sign(S k)` (1 bit/coord) + single FP16 norm `||k||_2` (`14.22×` compression at `d=128`, zero per-block scales). Estimator $\sqrt{\frac{\pi}{2}}\frac{\|k\|_2}{d}\langle S q, \operatorname{sign}(S k)\rangle$ satisfies $\mathbb{E}[\widehat{\langle q, k\rangle}] = \langle q, k\rangle$ and $\operatorname{Var} \le \frac{\pi}{2d}\|q\|_2^2\|k\|_2^2$.
- **Two-Stage TurboQuant (`Hadamard + Lloyd-Max + QJL Residual`):**
  1. Rotate $q, k$ via orthonormal $O(d\log d)$ randomized Hadamard $R = HD$ ($\langle Rq, Rk\rangle = \langle q, k\rangle$ to `<1e-12`), making coordinates isotropic Gaussian and eliminating 10σ channel outliers.
  2. Quantize $\tilde{k} = Rk$ with 1-bit or 2-bit Gaussian-optimal Lloyd-Max $\hat{k}_1$ (single global norm, zero per-block scales).
  3. Apply unbiased 1-bit QJL to the residual $r = \tilde{k} - \hat{k}_1$. By exact decomposition $\langle \tilde{q}, \tilde{k}\rangle = \langle \tilde{q}, \hat{k}_1\rangle + \langle \tilde{q}, r\rangle$, TurboQuant remains **strictly unbiased** while cutting variance by **`2.87×` (2-bit)** and **`10.0×` (3-bit)** vs. pure 1-bit QJL.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)
10 pure Lean 4 `Init` theorems (`ZERO Mathlib`, `ZERO sorry`, `ZERO custom axioms`):
1. `hadamard2_inner_product_invariance` — Exact `<H_2 q, H_2 k> = 2 * <q, k>`.
2. `hadamard2_norm_sq_invariance` — Exact `||H_2 k||^2 = 2 * ||k||^2`.
3. `rademacher_sign_flip_invariance` — Exact `<D q, D k> = <q, k>` for $s_i^2 = 1$.
4. `randomized_hadamard_invariance` — Exact `<(H_2 o D) q, (H_2 o D) k> = 2 * <q, k>`.
5. `residual_decomposition_exact` — Exact `<q, k> = <q, kHat> + <q, k - kHat>`.
6. `sign_estimator_query_additivity` — Additivity of QJL estimator in query `q`.
7. `sign_estimator_query_scaling` — Scalar homogeneity of QJL estimator in query `q`.
8. `sign_bit_positive_scale_invariance` — `sgnBit(c * x) = sgnBit(x)` for `c > 0` (eliminating per-block scales).
9. `kv_bit_budget_compression` — Exact compression bounds (`>12×` at 1-bit, `>6×` at 2-bit for `d >= 64`; `16×`/`8×` asymptotic).
10. `residual_variance_strict_reduction` — Strict variance-bound reduction whenever `||r||^2 < ||k||^2`.

## Verified Headline Metrics (`sim.py`, `d = 128`, Outlier Keys)

### 1. Monte Carlo Unbiasedness & Variance Bound (1500 Trials)
| Method | True Dot | Mean Est | Rel Bias | Emp Var | Theory Bound | Residual Energy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive_1bit_uniform` | 19.69 | 1.20 | **93.90%** | 0.00 | 499.88 | 100.0% |
| `naive_2bit_uniform` | 19.69 | 24.97 | **26.81%** | 0.00 | 499.88 | 100.0% |
| `qjl_uncalibrated` | 19.69 | 15.34 | **22.10%** | 313.74 | 499.88 | 100.0% |
| `polar_lm_2bit_only` | 19.69 | 19.04 | 3.28% | 29.42 | 51.29 | 10.3% |
| **`qjl_1bit`** | 19.69 | 19.23 | **2.36%** *(0.8 SE)* | **492.82** | 499.88 | 100.0% |
| **`turboquant_2bit`** | 19.69 | 19.65 | **0.19%** *(0.1 SE)* | **171.45** *(2.87×↓)* | 170.12 | 34.0% |
| **`turboquant_3bit`** | 19.69 | 19.53 | **0.82%** *(0.9 SE)* | **49.20** *(10.0×↓)* | 51.29 | 10.3% |

### 2. KV-Cache Attention Accuracy & Memory Compression (`seq = 512`, `d = 128`, vs. FP16)
| Method | Eff. Bits/Coord | Compression | Logit RMSE | Attn Rel L2 | Attn Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `naive_1bit_uniform` | 1.125 | 14.22× | 0.8051 | 0.6269 | 0.7791 |
| `naive_2bit_uniform` | 2.250 | 7.11× | 0.7927 | 1.2628 | 0.6466 |
| `qjl_1bit` | 1.125 | **14.22×** | 1.2248 | 1.3642 | 0.5762 |
| **`turboquant_2bit`** | 2.250 | **7.11×** | **0.7239** | **0.7655** | **0.7902** |
| **`turboquant_3bit`** | 3.250 | **4.92×** | **0.4066** | **0.4328** | **0.9171** |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean frontier-opt-r1-qjl-polarquant-unbiased-kv/proofs.lean
python3 frontier-opt-r1-qjl-polarquant-unbiased-kv/verify.py
python3 -m pytest -q frontier-opt-r1-qjl-polarquant-unbiased-kv/
```
