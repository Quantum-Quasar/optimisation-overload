# Hybrid Block-Max WAND with Certified Dense Upper Bounds

**Research Track:** Problem 4 (*Tight Certified Upper Bounds for Exact Hybrid Sparse+Dense Top-$k$ Retrieval*, Section 8 of `docs/AI Compute Optimization Audit.md`).

This directory contains formal mathematical proofs (`PROOFS.md`), a runnable exact **Hybrid Block-Max WAND** engine (`hybrid_bmw.py`), and an exhaustive exactness & certification test suite (`test_exactness.py`) for exact full-corpus hybrid retrieval:

$$s(q, d) = \alpha \, s_{\text{sparse}}(q, d) + (1 - \alpha) \, s_{\text{dense}}(q, d), \qquad \alpha \in [0, 1].$$

---

## Key Result

Jointly co-clustering documents (lexical SVD sketch + dense embeddings) into contiguous docID blocks paired with our **Local Rank-4 Orthogonal Residual-Subspace Bound** (`subspace`) and **Certified Min-Envelope** (`min_env`) exceeds the audit's $>70\%$ skip-rate target across **all** $\alpha \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$ and **both** $k \in \{10, 100\}$ with **100.0% exact full-corpus top-$k$ recall (zero false skips)**:

- **Correlated sparse/dense regime (`coclustered`, `min_env`):** **91.7%–93.6%** of documents skipped at $k = 10$ and **88.3%–92.9%** at $k = 100$ (vs. **0.0%–22.8%** for the trivial bound at $\alpha \in \{0.1, 0.3\}$).
- **Adversarial orthogonal regime (`coclustered`, `min_env`, zero mutual information between lexical and dense topics):** **90.3%–98.0%** skipped at $k = 10$ and **82.4%–92.8%** at $k = 100$ — **refuting** the audit's falsification risk ($<20\%$ skip rate under orthogonal geometry) because dense bounds are evaluated on dense-coherent doc-blocks rather than raw lexical posting blocks.

---

## Certified Bounds Summary (see [`PROOFS.md`](./PROOFS.md))

| Bound | Formula over doc-block $B$ ($|B| = 64$, $m = 128$) | FP32 Metadata | Co-Clustered Mean Excess | Co-Clustered P95 Excess | Violations |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`trivial`** | $\|q\|_2 \max_{d \in B} \|v_d\|_2$ ($= 1$ on $\mathbb{S}^{m-1}$) | 0.06 B/doc | 0.8310 | 1.0316 | 0 |
| **`ball`** | $q^\top c_B + \|q\|_2 R_B$ (Centroid + Radius) | 8.06 B/doc | 0.5926 | 0.9824 | 0 |
| **`cap`** | $\cos(\max(0, \theta_q - \theta_B))$ (Spherical Cap) | 8.12 B/doc | 0.5453 | 0.8304 | 0 |
| **`box`** | $q^\top c_B + \sum_{i=1}^m \max(q_i \underline{r}_{B,i}, q_i \overline{r}_{B,i})$ | 16.00 B/doc | 0.8452 | 1.0325 | 0 |
| **`subspace`** | $q^\top c_B + \text{box}(V_B^\top q, \underline{z}_B, \overline{z}_B) + \|P_B^\perp q\|_2 R_{B,\perp}$ ($r=4$) | 40.56 B/doc | 0.4967 | 0.5697 | 0 |
| **`min_env`** | $\min(U_{\text{ball}}, U_{\text{cap}}, U_{\text{sub}})$ | 40.75 B/doc | **0.4603** | **0.5503** | **0** |

*Why full-$m$ `box` loses while rank-4 `subspace` wins:* On $m = 128$ dimensions with $|B| = 64$, a full coordinate box suffers an extreme-value penalty of $\sim\sqrt{(4\ln|B|)/\pi} \approx 2.30\times$ over the Euclidean ball (`PROOFS.md`, Theorem 2). Projecting onto each block's top-$4$ local singular vectors $V_B \in \mathbb{R}^{m \times 4}$ captures cluster elongation in a tiny 4-D box while bounding the remaining 124 orthogonal dimensions with $R_{B,\perp}$, cutting p95 excess by **42%** over `ball` (0.9824 $\to$ 0.5697) for only ~7.9% of raw FP32 embedding size (512 B/doc).

---

## Empirical Skip Rates (Full-Corpus Exact Top-$k$, $N = 10{,}000$, $Q = 50$, $B = 64$)

Every entry below achieved **100.0% exact full-corpus recall** (Phase 1 Hybrid BMW over $D_q$ + Phase 2 Certified Dense-Only Closure over $D \setminus D_q$).

### Correlated Regime (Aligned Semantic-Lexical Topics)

| $\alpha$ | $k$ | Unclustered `trivial` | Unclustered `ball` | Co-Clustered `trivial` | Co-Clustered `ball` | Co-Clustered `box` | Co-Clustered `subspace` | Co-Clustered `min_env` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 10 | 0.00% | 0.00% | 0.00% | 66.88% | 22.83% | 90.52% | **91.74%** |
| 0.3 | 10 | 22.98% | 5.89% | 22.77% | 74.88% | 42.43% | 92.17% | **92.49%** |
| 0.5 | 10 | 95.59% | 90.85% | 93.10% | 87.49% | 76.92% | 92.37% | **93.10%** |
| 0.7 | 10 | 97.85% | 97.64% | 93.42% | 92.88% | 92.61% | 92.99% | **93.42%** |
| 0.9 | 10 | 98.14% | 98.12% | 93.60% | 93.44% | 93.35% | 93.47% | **93.60%** |
| 0.1 | 100 | 0.00% | 0.00% | 0.00% | 60.73% | 11.43% | 84.65% | **88.25%** |
| 0.3 | 100 | 0.00% | 0.00% | 0.00% | 65.55% | 20.33% | 89.36% | **91.18%** |
| 0.5 | 100 | 24.25% | 13.57% | 24.66% | 73.33% | 39.11% | 91.70% | **92.28%** |
| 0.7 | 100 | 83.48% | 70.42% | 86.91% | 85.55% | 71.81% | 92.22% | **92.83%** |
| 0.9 | 100 | 84.45% | 84.45% | 89.01% | 91.69% | 89.45% | 92.71% | **92.85%** |

### Orthogonal Regime (Independent Lexical & Dense Topics)

| $\alpha$ | $k$ | Unclustered `trivial` | Unclustered `ball` | Co-Clustered `trivial` | Co-Clustered `ball` | Co-Clustered `box` | Co-Clustered `subspace` | Co-Clustered `min_env` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 10 | 0.00% | 0.00% | 0.00% | 62.82% | 15.03% | 88.15% | **90.30%** |
| 0.3 | 10 | 0.00% | 0.00% | 0.00% | 62.91% | 15.47% | 88.28% | **90.39%** |
| 0.5 | 10 | 0.00% | 0.00% | 0.00% | 63.05% | 15.66% | 88.37% | **90.42%** |
| 0.7 | 10 | 32.94% | 22.28% | 32.85% | 73.72% | 37.80% | 92.56% | **94.32%** |
| 0.9 | 10 | 97.05% | 97.00% | 97.59% | 97.72% | 97.31% | 97.89% | **97.97%** |
| 0.1 | 100 | 0.00% | 0.00% | 0.00% | 54.43% | 6.88% | 77.02% | **82.37%** |
| 0.3 | 100 | 0.00% | 0.00% | 0.00% | 54.47% | 6.97% | 77.13% | **82.41%** |
| 0.5 | 100 | 0.00% | 0.00% | 0.00% | 54.47% | 7.00% | 77.08% | **82.35%** |
| 0.7 | 100 | 0.00% | 0.00% | 0.00% | 56.46% | 8.09% | 80.26% | **84.83%** |
| 0.9 | 100 | 67.27% | 62.31% | 67.50% | 83.51% | 68.43% | 91.77% | **92.81%** |

**Latency Note (Python vs. Native BLAS):** In this pure-Python reference engine at $N = 10{,}000$, `min_env` reduces Hybrid BMW query latency by **$2.2\times\text{--}3.5\times$** over `trivial` (e.g., 14.59 ms $\to$ 6.42 ms on correlated $\alpha=0.1, k=10$; 17.39 ms $\to$ 4.97 ms on orthogonal $\alpha=0.1, k=10$). However, raw NumPy BLAS brute-force (`dense_vecs @ q_dense`) runs in 0.25–1.5 ms at $N = 10\text{K}$ because the WAND cursor loop executes in interpreted Python while brute-force runs in C/BLAS. Converting the 82%–98% document skip rate into wall-clock speedups over BLAS at $N = 10^6\text{--}10^8$ requires a compiled C++/Rust SIMD engine (Loop 2 #1 below).

---

## Exactness Verification

Run the test suite and benchmark locally:

```bash
python3 test_exactness.py   # 30,240+ exact top-k query checks + adversarial unit/non-unit/tie/empty-posting tests
python3 hybrid_bmw.py       # Full 2-regime x 2-layout x 5-alpha x 2-k x 6-bound benchmark -> benchmark_results.json
```

All **30,240** grid evaluations in `test_exactness.py` (spanning $\alpha \in \{0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0\}$, $k \in \{1, 10, 100\}$, all 6 bounds, and 3 layouts) plus adversarial antipodal, rank-0, non-unit, exact-tie, and zero-sparse-overlap tests pass with **0 bound violations and 0 false skips**.

---

## Top Next Optimization Opportunities for Loop 2

1. **Dense-Guided Threshold Warm-Start + Cluster-Ordered Dynamic Traversal:** Notice that at $\alpha \in \{0.5, 0.9\}, k = 10$ on correlated data, `unclustered` slightly out-skips `coclustered` in Phase 1 (98.1% vs. 93.6%) because co-clustering concentrates relevant documents into a single docID range that static docID-order WAND may reach late, delaying $\theta$ warmup. Pre-scoring the top-$1$ or top-$2$ highest-$U_{\text{dense}}$ blocks (or traversing doc-clusters dynamically in descending order of combined cluster upper bound, PISA/MaxScore-style) will raise $\theta$ immediately on step 1 and push high-$\alpha$ skip rates past 98%+.
2. **Quantized Subspace Envelopes (INT8 $c_B, V_B$) + SIMD C++/Rust Kernel:** Quantizing per-block centroids $c_B$ and local rank-4 bases $V_B$ to INT8 with certified quantization-error inflation ($\Delta R_B = \max_d \|v_d - \tilde{c}_B\|_2$ computed against the *quantized* centroid!) cuts metadata from 40.7 B/doc down to ~10.5 B/doc while remaining **100% mathematically certified**. Pairing this with a compiled C++/Rust SIMD WAND + AVX-512/NEON `U_dense` evaluator on real BEIR / MS MARCO ($N = 10^6\text{--}8.8\times 10^6$, BM25/SPLADE + BGE/E5) will translate the 82%–98% skip rate into genuine wall-clock p95 speedups over brute-force GEMV and FAISS IVF-Flat.
3. **Adaptive Per-Block Rank $r_g$ & Welzl Minimum Enclosing Ball Centers:** Instead of fixed $r = 4$ and mean centroid $c_B$, using a lightweight Welzl / approximate 1-center (minimum enclosing ball) per block shrinks $R_B$ on skewed blocks for zero query-time cost, and allocating higher subspace rank $r_g \in \{0, 2, 4, 8\}$ strictly to high-variance boundary blocks (zero rank for tight interior blocks) improves the memory-tightness Pareto frontier.
