# Formal Proofs: GPU MinHash-LSH & Semantic Near-Deduplication at 10T-Token Scale

All 10 core complexity, monotonicity, and cascade-recall theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `synthetic-data-dedup-minhash-gpu/proofs.lean`.

## 1. Exact MinHash-LSH S-Curve & Budget-Optimal $(b, r)$

For two documents with shingle Jaccard similarity $s \in [0, 1]$, MinHash with $b$ bands of $r$ rows ($k = b \cdot r \le K_{\max}$) collides in at least one band with exact probability:
$$P_{\text{coll}}(s; b, r) = 1 - (1 - s^r)^b, \qquad s^* = (1/b)^{1/r}.$$
- **Theorems 1 & 10 (`minhash_signature_budget_bound`, `band_opt_k128_budget_exact`):** Enforces $b \cdot r \le K_{\max} = 128$; exact discrete search selects $(b^*, r^*) = (12, 9)$ ($k = 108 \le 128$), achieving `95.76%` duplicate recall at $s = 0.85$ while cutting background false positives at $s = 0.30$ by **201.10x** vs naive $(b=20, r=5)$ (`2.36e-4` vs `0.0475`).
- **Theorems 5–6 (`band_collision_monotone_in_r`, `multi_band_recall_monotone_in_b`):** Increasing $r$ monotonically tightens single-band precision ($a^{r+1} d^r \le a^r d^{r+1}$), while increasing $b$ monotonically lowers miss probability ($m^{b+1} \le d m^b$).

## 2. Linear Pivot-Chained Mega-Buckets & 10T-Token Scaling

- **Theorems 2–3 (`pivot_chaining_strictly_fewer_edges`, `mega_bucket_5000x_work_reduction`):** Replacing $O(M^2)$ all-pairs clique edges inside a bucket of size $M$ with $M - 1$ pivot-star edges `(bucket[0], bucket[i])` yields exact `0`-mismatch Union-Find connected components while cutting work by **5,000x** on a Zipfian mega-bucket of size $M = 10{,}000$ (`49,995,000` $\to$ `9,999`).
- **Theorems 4 & 9 (`all_pairs_quadratic_dominates_lsh`, `radix_sort_memory_linear_in_n`):** At $10\text{T}$ tokens ($N = 10^{10}$ docs), exact all-pairs requires $5.0 \times 10^{19}$ comparisons vs $1.2 \times 10^{11}$ linear band entries (**4.17e8x** work reduction; `3.84 TB` total radix-sort scan).

## 3. Hybrid Lexical + Semantic Cascade Dominance

- **Theorems 7–8 (`hybrid_cascade_recall_dominates_lexical`, `hybrid_cascade_strict_recall_gain`):** Cascading Charikar SimHash ($P_{\text{sim}}(\phi) = 1 - (1 - (1 - \phi/\pi)^m)^L$) after MinHash strictly reduces miss probability ($m_{\text{lex}} m_{\text{sem}} < m_{\text{lex}} d$), boosting semantic paraphrase recall ($s=0.25, \cos=0.94$) from `0.0046%` (F3) to `99.50%` (**21,737x** recall gain).
