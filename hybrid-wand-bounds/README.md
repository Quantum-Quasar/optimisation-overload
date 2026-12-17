# Hybrid Block-Max WAND with Certified Dense Upper Bounds

**Research Track:** Problem 4 (*Tight Certified Upper Bounds for Exact Hybrid Sparse+Dense Top-$k$ Retrieval*, Section 8 of `docs/AI Compute Optimization Audit.md`).

This directory contains formal proofs (`PROOFS.md`), a Python reference engine + ablations (`hybrid_bmw.py`, `loop2_experiments.py`), an exhaustive exactness test suite (`test_exactness.py`), and a compiled **C++20 AVX-512** Hybrid BMW engine (`hybrid_bmw_cpp.cpp`) for exact full-corpus hybrid retrieval:

$$s(q, d) = \alpha \, s_{\text{sparse}}(q, d) + (1 - \alpha) \, s_{\text{dense}}(q, d), \qquad \alpha \in [0, 1].$$

---

## Headline Results (Loop 1 + Loop 2)

1. **Compiled C++20 AVX-512 Wall-Clock Speedups (Sapphire Rapids Xeon 8481C, 100.0% Exact Recall, 0 False Skips):**
   - **$N = 100\text{K}$, Correlated ($k=10$):** `min_env_int8+W` achieves **0.26–0.45 ms p50** vs. **18.2–31.7 ms** compiled AVX-512 brute-force (**40.2×–107.5× speedup**, **97.5%–99.6% skip rate**); `ball_meb_int8` (**2.12 B/doc**) reaches **0.24–0.65 ms (28.0×–115.8× speedup)**.
   - **$N = 100\text{K}$, Orthogonal (adversarial zero-MI sparse/dense):** `min_env_int8+W` achieves **0.41–0.58 ms p50** at $k=10$ (**40.1×–56.9× speedup**, **97.2%–99.4% skip rate**) and **0.81–1.70 ms p50** at $k=100$ (**13.8×–29.4× speedup**, **94.9%–98.5% skip rate**) — **refuting** the audit's $<20\%$ falsification risk.
2. **Certified INT8 Subspace + Bădoiu–Clarkson MEB 1-Center (`PROOFS.md`, Theorem 5 & Prop. 5.1):**
   - Quantizing $(c_B, V_B)$ to INT8 with Gram $\lambda_{\max}$ / Gershgorin correction $\gamma_B = 1/\hat{\lambda}_B$ cuts subspace metadata by **$3.7\times$** (**40.56 $\to$ 10.94 B/doc**, 2.1% of raw FP32 vectors) with **$<0.0001$** excess inflation and **0 violations**.
   - Replacing mean centroids with Bădoiu–Clarkson MEB 1-centers shrinks mean block radius $R_B$ by **15.5%** (`0.7551 -> 0.6380`) and cuts p95 ball excess by **33.9%** (`0.9824 -> 0.6495`) at **2.12 B/doc** in INT8.
3. **Dense-Guided Warm-Start ($W = \lceil k / B \rceil$) & SPLADE-Like Heavy-Tailed Postings:**
   - Pre-scoring the top-$W$ highest-$U_{\text{dense}}$ blocks cures late-$\theta$ warmup, boosting correlated $k=10$ skip rates by **+5.3%–5.5%** (to **97.2%–98.9%**) and boosting heavy-tailed SPLADE-like postings (~120 nnz/doc, 12 expanded query terms) from **69.5%–83.9%** to **93.7%–96.3%** (+12.5%–24.4%).
   - Regime limit proven (`PROOFS.md`, Theorem 6): warm-start requires $W \cdot B \ge k$ to initialize a finite $\theta_0$.
4. **Dead End Identified — Adaptive Per-Block Rank $r_g \in \{0, 2, 4, 8\}$ (`[NOT PROMISING]`):**
   - Variable per-block FP32 rank (avg $r=3.5$, 36.3 B/doc) yields worse p95 excess (`0.5847` vs. `0.5696` for fixed INT8 $r=4$ at 10.94 B/doc) and breaks uniform SIMD block evaluation.

---

## Certified Bounds Comparison ($N = 10\text{K}$, Co-Clustered, $m = 128$, $B = 64$)

| Bound | Formula / Mechanism (`PROOFS.md`) | Metadata | Mean Excess | P95 Excess | Violations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`trivial`** | $\|q\|_2 \max_{d \in B}\|v_d\|_2$ | 0.06 B/doc | 0.8310 | 1.0316 | 0 |
| **`ball_mean`** | $q^\top c_B + \|q\|_2 R_B$ (FP32 mean centroid) | 8.06 B/doc | 0.5926 | 0.9824 | 0 |
| **`cap`** | $\cos(\max(0, \theta_q - \theta_B))$ (Spherical Cap) | 8.12 B/doc | 0.5453 | 0.8304 | 0 |
| **`box`** | $q^\top c_B + \sum_{i=1}^m \max(q_i \underline{r}_{B,i}, q_i \overline{r}_{B,i})$ | 16.00 B/doc | 0.8452 | 1.0325 | 0 |
| **`ball_meb`** | Bădoiu–Clarkson 1-center MEB Ball (INT8: 2.12 B/doc) | 8.06 / 2.12 B/doc | 0.4748 | 0.6495 | 0 |
| **`subspace_fp32`** | Local rank-4 SVD box + $\|P_B^\perp q\|_2 R_{B,\perp}$ | 40.56 B/doc | 0.4967 | 0.5697 | 0 |
| **`subspace_int8`** | INT8 $(c_B, V_B)$ + certified $\gamma_B = 1/\lambda_{\max}(\tilde{G}_B)$ | **10.94 B/doc** | 0.4968 | 0.5696 | 0 |
| **`min_env_int8`** | $\min(U_{\text{ball,int8}}, U_{\text{sub,int8}}, U_{\text{triv}})$ | **11.06 B/doc** | **0.4652** | **0.5509** | **0** |
| **`subspace_adaptive`** | Variable FP32 $r_g \in \{0,2,4,8\}$ (avg 3.5) `[NOT PROMISING]` | 36.32 B/doc | 0.4903 | 0.5847 | 0 |

---

## C++20 AVX-512 Wall-Clock Results ($N = 100\text{K}$, $m = 128$, $B = 64$, 100.0% Exact Recall)

| Regime | $\alpha$ | $k$ | AVX-512 BF p50 | `trivial` p50 | `ball_meb_int8` p50 (Skip) | `min_env_int8+W` p50 (Skip) | Peak Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Correlated | 0.1 | 10 | 18.19 ms | 27.62 ms | 0.650 ms (91.9%) | **0.453 ms (97.5%)** | **40.2×** |
| Correlated | 0.3 | 10 | 20.12 ms | 6.20 ms | **0.364 ms (96.6%)** | 0.420 ms (98.4%) | **55.2×** |
| Correlated | 0.5 | 10 | 31.68 ms | 0.249 ms | **0.282 ms (97.3%)** | 0.323 ms (99.0%) | **112.3×** |
| Correlated | 0.9 | 10 | 28.29 ms | 0.252 ms | **0.244 ms (97.8%)** | 0.263 ms (99.6%) | **115.8×** |
| Correlated | 0.1 | 100 | 31.51 ms | 31.62 ms | 1.340 ms (88.7%) | **0.594 ms (96.4%)** | **53.0×** |
| Correlated | 0.5 | 100 | 24.01 ms | 0.362 ms | **0.310 ms (96.7%)** | 0.343 ms (97.8%) | **77.3×** |
| Orthogonal | 0.1 | 10 | 24.56 ms | 22.74 ms | 4.694 ms (88.8%) | **0.487 ms (97.2%)** | **50.4×** |
| Orthogonal | 0.5 | 10 | 23.36 ms | 8.17 ms | 0.643 ms (96.4%) | **0.543 ms (98.4%)** | **43.0×** |
| Orthogonal | 0.9 | 10 | 23.32 ms | 0.351 ms | **0.330 ms (99.4%)** | 0.410 ms (99.4%) | **70.7×** |
| Orthogonal | 0.1 | 100 | 23.36 ms | 23.83 ms | 7.386 ms (83.6%) | **0.818 ms (95.4%)** | **28.6×** |
| Orthogonal | 0.5 | 100 | 23.47 ms | 23.86 ms | 7.488 ms (84.2%) | **1.351 ms (94.9%)** | **17.4×** |

---

## Reproducing All Tests & Benchmarks

```bash
# 1. Exhaustive Python exactness & certification tests (30,240+ query checks, 0 false skips)
python3 test_exactness.py

# 2. Loop 1 Python benchmark (Correlated vs. Orthogonal, Unclustered vs. Co-Clustered)
python3 hybrid_bmw.py

# 3. Loop 2 Python ablations (Pathways B, C, D: INT8 Subspace, MEB, Warm-Start, Adaptive Rank, SPLADE)
python3 loop2_experiments.py

# 4. Loop 2 C++20 AVX-512 engine & N=10K/100K wall-clock benchmark (0 false skips)
g++ -O3 -march=native -std=c++20 -funroll-loops hybrid_bmw_cpp.cpp -o hybrid_bmw_cpp
./hybrid_bmw_cpp
```

---

## Next Steps for Loop 3

1. **Two-Stage Lazy Subspace Evaluation (`ball_meb_int8` $\to$ `subspace_int8`):** Evaluate only the 1-vector `ball_meb_int8` across all $M$ blocks upfront (~0.02 ms), and lazily evaluate the 4-vector `subspace_int8` refinement only on blocks that survive `ball_meb_int8`—combining `ball_meb_int8`'s 0.24 ms high-$\alpha$ speed with `min_env_int8+W`'s 0.45 ms low-$\alpha$ speed.
2. **Real BEIR / MS MARCO Validation ($N = 1\text{M}\text{--}8.8\text{M}$, $m = 768$, BM25/SPLADE + BGE/E5):** Validate INT8 MEB-Ball + Lazy Rank-4 Subspace + AVX-512 VNNI (`_mm512_dpbusd_epi32` with quantized query) at million-scale against FAISS IVF-Flat and PISA.
