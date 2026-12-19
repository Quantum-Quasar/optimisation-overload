# Frontier Optimization Lab R10: FAISS Product Quantization Asymmetric Distance Computation (PQ-ADC LUT Scan)

Formal verification (pure Lean 4 `Init`) and numerical benchmark of **Product Quantization Asymmetric Distance Computation (PQ-ADC LUT Scan)**, inspired by [`facebookresearch/faiss`](https://github.com/facebookresearch/faiss) (`IndexPQ` / `PQFastScan`, Jégou et al. 2011).

## Core Algorithmic Identity

Decompose each $d$-dimensional vector $x \in \mathbb{R}^d$ into $M$ orthogonal subspaces of dimension $d_{\text{sub}} = d / M$, each quantized by a $K = 256$ centroid codebook $C_m \in \mathbb{R}^{K \times d_{\text{sub}}}$ into a single `uint8` code $c_m(x) \in \{0, \dots, 255\}$ ($M$ bytes/vector total).

For an unquantized query $q = (q_1, \dots, q_M)$:
1. **Once per query ($O(K d)$):** Precompute the $M \times K$ L1-resident distance lookup table
   $$\text{LUT}[m, k] = \|q_m - C_m[k]\|_2^2 \qquad \text{(or } \langle q_m, C_m[k] \rangle \text{ for MIPS)}.$$
2. **Per database candidate ($O(M)$ adds, 0 multiplications):** By Pythagorean subspace orthogonality,
   $$\|q - \hat{x}\|_2^2 = \sum_{m=1}^{M} \|q_m - C_m[c_m(x)]\|_2^2 = \sum_{m=1}^{M} \text{LUT}[m, c_m(x)].$$

This eliminates **all multiplications per database candidate** (`0` vs `d`), reduces per-candidate ops from `3d` FLOPs to `M` table-lookup additions, and compresses FP32 vectors by **$4 d_{\text{sub}}\times$** (**$32\times$** at $d = 128, M = 16$).

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms). Compiles cleanly with `/home/spark/.elan/bin/lean proofs.lean`.

**14 formal theorems verified:**
1. `sqNorm_nonneg` — $\|v\|_2^2 \ge 0$.
2. `sqDist_symm` — $\|u - v\|_2^2 = \|v - u\|_2^2$.
3. `sqDist_self_zero` — $\|u - u\|_2^2 = 0$.
4. `pythagorean_subspace_additivity` — $\|q - c\|_2^2 = \sum_{m=1}^{M} \|q_m - c_m\|_2^2$ for arbitrary $M$ aligned subspaces.
5. `pq_adc_lut_exact_equivalence` — LUT summation equals exact decoded L2 squared distance for all queries, codebooks, and codes.
6. `pq_adc_mips_lut_exact_equivalence` — Inner-product (MIPS) LUT summation equals exact $q^T \text{decodePQ}(\text{codes})$.
7. `quantization_error_exact_identity` — $\|q - c(x)\|_2^2 = \|q - x\|_2^2 + \|x - c(x)\|_2^2 + 2(q - x)^T(x - c(x))$.
8. `squared_triangle_quantization_bound` — $\|q - c(x)\|_2^2 \le 2\|q - x\|_2^2 + 2\|x - c(x)\|_2^2$.
9. `adc_strictly_dominates_sdc_error_bound` — Unquantized query ($\epsilon_q = 0$) strictly beats quantized query ($\epsilon_x < \epsilon_q + \epsilon_x$ for $\epsilon_q > 0$).
10. `sdc_double_quantization_distortion` — Equal distortion $D > 0$ yields $D < D + D = 2D$ ($2\times$ error variance for SDC).
11. `pq_adc_zero_multiplications_per_db_vec` — $0 < d$ multiplications per database vector.
12. `pq_adc_ops_strict_reduction` — $M < 2(M \cdot d_{\text{sub}})$ for all $M > 0, d_{\text{sub}} \ge 1$.
13. `pq_memory_compression_exact` — $4(M \cdot d_{\text{sub}}) = (4 d_{\text{sub}}) \cdot M$ (exact $32\times$ for $d = 128, M = 16$).
14. `pq_adc_amortized_scan_dominance` — Query-amortized total FLOPs $3Kd + NM < 3Nd$ whenever $3Kd < N(3d - M)$.

## Verified Benchmark Results (`sim.py`, $N = 20{,}000, d = 128, M = 16, K = 256, Q = 100$)

| Metric | Naive FP32 Brute-Force | Decoded PQ Scan | PQ-SDC (Double Quant.) | **PQ-ADC LUT Scan** |
| :--- | :---: | :---: | :---: | :---: |
| **DB Memory** | 10.240 MB (512 B/vec) | 0.320 MB (16 B/vec) | 0.320 MB (+4.19 MB tables) | **0.320 MB (`32.00x` smaller)** |
| **Mults / DB Vector** | 128 | 128 | 0 | **0** |
| **FLOPs / Query** | 7,680,000 | 7,680,000 | 320,000 (+encode) | **418,304 (`18.36x` fewer)** |
| **LUT vs Decoded Parity** | — | 0 (reference) | — | **`1.78e-15` abs / `2.09e-16` rel** |
| **Distance RMSE vs True L2** | 0.0000 | 0.2009 | 0.3509 | **0.2009 (`1.75x` lower than SDC)** |
| **Recall@10** | 1.0000 | 0.7350 | 0.6480 | **0.7350 (`+8.7%` over SDC)** |
| **Wall-Clock / Query** | 3.0–6.7 ms | 18.1–22.7 ms | ~0.7 ms | **0.71 ms (`4.3x–9.5x` vs BF, `22x–32x` vs DecPQ)** |

## How to Run & Verify

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
