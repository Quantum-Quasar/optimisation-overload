# Graveyard: Failed & Naive Vector Search Approaches

This ledger records naive or sub-optimal similarity-search designs that hit memory-bandwidth walls, quantization-error cliffs, or structural misalignment compared to FAISS **PQ-ADC LUT Scan** (`IndexPQ` / `PQFastScan`).

---

### 1. `[NOT PROMISING]` Naive Full-Precision FP32 Brute-Force L2 Scan
- **Idea:** Store every database vector in uncompressed FP32 ($4d$ bytes/vector) and evaluate $\|q - x_i\|_2^2$ across all $N$ candidates per query.
- **Why It Breaks:**
  - **Memory-bandwidth wall:** At $d = 128$, storing FP32 vectors consumes $512\text{ bytes/vec}$ ($10.24\text{ MB}$ at $N = 20{,}000$; $512\text{ GB}$ at $N = 10^9$), saturating DRAM bandwidth and spilling out of L2/L3 cache.
  - **Compute overhead:** Performs $3 d = 384$ FLOPs ($128$ multiplications) per database vector ($7{,}680{,}000$ FLOPs/query at $N = 20{,}000$), vs. $418{,}304$ total FLOPs/query (**$18.36\times$** more compute) and **0 multiplications/DB vector** in PQ-ADC.
- **`breaks_at`:** Strictly dominated in total query FLOPs as soon as $N (3d - M) > 3 K d$ (Lean 4 Theorem 14: `pq_adc_amortized_scan_dominance`). For $d = 128, M = 16, K = 256$, break-even occurs at just **$N = 268$ vectors**; at $N = 20{,}000$, brute-force is **$4.27\times$–$9.51\times$ slower** and uses **$32\times$ more memory**.

---

### 2. `[NOT PROMISING]` Decoded-Vector PQ Scan (Reconstructing $c(x_i) \in \mathbb{R}^d$ On-the-Fly)
- **Idea:** Compress the database to $M$ uint8 codes per vector (`32x` memory savings), but decode each candidate back to a full $d$-dimensional float vector before computing $\|q - c(x_i)\|_2^2$.
- **Why It Breaks:**
  - Destroys the entire computational advantage of Product Quantization: it still executes $O(N \cdot d)$ floating-point subtractions, multiplications, and additions **plus** $N \cdot M$ random codebook gather copies into temporary $d$-dim buffers.
- **`breaks_at`:** Any $N > K$. Produces the **exact same numbers** as PQ-ADC LUT scan (`max_rel_err = 2.09e-16`), yet runs **$22.2\times$–$32.1\times$ slower** (`18.1–22.7 ms/query` vs `0.66–0.71 ms/query` at $N = 20{,}000, d = 128$).

---

### 3. `[NOT PROMISING]` Symmetric Distance Computation (PQ-SDC — Double Quantization)
- **Idea:** Quantize both the database vector $x \to c(x)$ **and** the incoming query $q \to c(q)$, then look up precomputed centroid-to-centroid distances $D_m[c_m(q), c_m(x)]$.
- **Why It Breaks:**
  - Introduces **double quantization distortion**: $\mathbb{E}[\|q - c(q)\|^2] + \mathbb{E}[\|x - c(x)\|^2] = 2D$ instead of $D$ (Lean 4 Theorems 9 & 10: `adc_strictly_dominates_sdc_error_bound`, `sdc_double_quantization_distortion`).
  - Furthermore, storing $M \times K \times K$ centroid-to-centroid tables costs $16 \times 256 \times 256 \times 4 = 4.19\text{ MB}$ (exceeding L2 cache!), whereas an ADC query LUT is only $M \times K \times 4 = 16\text{ KB}$ (fits effortlessly in L1 cache!).
- **`breaks_at`:** Any non-zero query quantization error ($\epsilon_q > 0$). On the $N = 20{,}000, d = 128$ benchmark (`sim.py`), SDC suffers **$1.75\times$ higher distance RMSE** (`0.3509` vs `0.2009` for ADC) and drops **Recall@10 from `0.7350` to `0.6480`** ($-8.7\%$ absolute recall loss) for zero scan-loop speedup.

---

### 4. `[NOT PROMISING]` Unaligned Subspace Dimensionality ($d \bmod M \ne 0$) & Oversized Codebooks ($K > 256$)
- **Idea:** Partition a $d$-dimensional embedding into $M$ subspaces when $M \nmid d$ (e.g., $d = 130, M = 16$), or pick $K > 256$ centroids per subspace.
- **Why It Breaks:**
  - **Subspace misalignment:** Breaks uniform SIMD register packing and uniform $d_{\text{sub}} = d / M$ strided LUT construction (`ProductQuantizer` raises `ValueError` on `d % M != 0`, verified in `test_subspace_dimensionality_alignment_guard`).
  - **Codebook overflow ($K > 256$):** Exceeds 8-bit (`uint8`) code width, doubling code storage to `uint16` (`2x` memory regression) and blowing up the per-query LUT build cost $3 K d$ beyond L1 cache (defeating FAISS `PQFastScan` 4-bit/8-bit register-resident LUT design).
- **`breaks_at`:** Any `d % M != 0`, or `K > 256` (where `uint8` codes overflow and LUT build cost $3 K d$ dominates scan time for moderate $N$).
