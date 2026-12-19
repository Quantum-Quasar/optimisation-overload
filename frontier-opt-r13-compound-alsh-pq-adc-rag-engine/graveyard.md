# Optimization Graveyard: Why Naive RAG Retrieval Approaches Collapse

This graveyard documents the three algorithmic walls eliminated by the **Compounded Xor-Filter + ALSH + PQ-ADC Super-Engine**, with exact verified failure modes from `sim.py` and `proofs.lean`.

---

## 1. Brute-Force `O(N d)` FP32 MIPS Scan — The Memory-Bandwidth Wall
- **Naive Baseline:** Store all $N$ database embeddings in FP32 ($4Nd$ bytes) and compute exact inner products $X q$ for every incoming query ($2Nd$ FLOPs/query).
- **Why It Dies:**
  - At $N = 20{,}000, d = 128$, brute-force scans `10.24 MB` and executes **`5,120,000` FLOPs per query** (`1,151.12 ms` across 200 queries), even when **70% of incoming queries target non-existent, deleted, or unauthorized tenant keys**.
  - Scaling to production RAG corpora ($N = 10^8, d = 1024$) requires `409.6 GB` of HBM just to hold raw vectors, making every query strictly memory-bandwidth bound.
- **How We Kill It:** Compounding a 3-lookup Xor-Filter pre-gate, sublinear ALSH candidate bucketing (`20,000 -> 1,748` candidates), and `32×` compressed PQ-ADC LUT scoring (`10.24 MB -> 0.32 MB`) collapses work from **`5,120,000` ops/q to `42,877` ops/q (`119.4×` op collapse)** and cuts wall time by **`20.63×`** at **`0.9950` Recall@10**.

---

## 2. Naive Cosine SimHash on Unequal-Norm MIPS — The Norm-Blindness Failure
- **Naive Baseline:** Apply standard angular hyperplane LSH (SimHash) directly to raw database vectors $x \in \mathbb{R}^d$ and queries $q \in \mathbb{R}^d$.
- **Why It Dies:**
  - SimHash hashes solely by angle $\cos(x, q) = \langle x, q \rangle / (\|x\| \|q\|)$ and is mathematically blind to $\|x\|$.
  - In real RAG and recommendation retrieval, inner-product winners combine moderate alignment with large norm, while low-norm boilerplate or distractor vectors can align tightly with $q$ yet have tiny inner product.
  - **Verified Stress-Test Collapse (`benchmark_unequal_norm_mips_stress`):** With 500 low-norm distractors ($\|x\| = 0.2, \cos \approx 0.99 \implies \langle x, q \rangle \approx 0.20$) vs. 50 true high-norm MIPS winners ($\|x\| = 3.5\text{–}5.0, \cos = 0.70 \implies \langle x, q \rangle = 2.45\text{–}3.50$):
    - **Naive Cosine SimHash:** **`0.0000` Recall@10**, admitting **`500 / 500`** low-norm distractors into its candidate buckets.
    - **Simple-ALSH (Ours):** **`0.9000` Recall@10**, admitting **`0 / 500`** low-norm distractors.
- **How We Kill It:** Asymmetric Shrivastava–Li / Simple-ALSH maps $P(x) = [x/U,\; \sqrt{1 - \|x/U\|^2}]$ and $Q(q) = [q/\|q\|,\; 0]$. Formally proven in `proofs.lean` (`alsh_zero_padded_dot_preservation`, `alsh_mips_ranking_preservation`): $\langle P(x), Q(q) \rangle = \langle x, q \rangle / (U \|q\|)$ preserves exact MIPS ordering while embedding all vectors on the unit sphere so hyperplane LSH works cleanly (`max_err = 0.000e+00`).

---

## 3. Classic Bloom Filters for Negative-Probe Gating — Probe & Space Overhead
- **Naive Baseline:** Use a standard Bloom filter ($k = \lceil r \ln 2 \rceil$ hash probes, $\approx 1.44 \cdot r$ bits/key) to gate negative/deleted/tenant-filtered queries before vector search.
- **Why It Dies:**
  - Achieving a $16$-bit false-positive target ($2^{-16} \approx 0.0015\%$) requires **$k = 11$ random memory probes** and **$1.44 \times 16 \approx 23.0$ bits/key** (and suffers random cache-line misses across 11 probes on every positive query).
  - Formally proven in `proofs.lean` (`xor_filter_beats_bloom_probes`): $3 < 11$ probes.
- **How We Kill It:** A 3-wise peeling **Xor-Filter** achieves the same $2^{-16}$ false-positive rate in **exactly 3 XOR lookups** (`1.23 * r` bits/key), with **formally proven `0` false negatives** (`xor_filter_zero_false_negatives`) and verified `0/200` FN, `0/10,000` FP, and `140/140` (`100%`) negative-query rejection with zero vector scan.
