# Ledger: GPU-Accelerated MinHash-LSH & Semantic Near-Deduplication at 10T-Token Scale
- **Directory:** `synthetic-data-dedup-minhash-gpu/`
- **Audit Section(s):** Wave 40 — Data Pipelines, GPU MinHash-LSH & Synthetic Deduplication
- **Verification Contract:** `python3 synthetic-data-dedup-minhash-gpu/verify.py` (`PASS`)
- **Last Updated:** Wave 40 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `ExactBand-GPU-MinHashLSH`** | `[PROMISING]` | Optimal $(b^*,r^*)=(12,9)$ (`k=108<=128`, `95.76%` recall) cuts FP rate **201.10x** vs F2; pivot chaining gives `0` mismatches & **5,000x** mega-bucket reduction; **4.17e8x** less work than F1 at 10T tokens | Exact `0` Union-Find mismatches + exact S-curve | Sharp S-curve threshold $s^*=0.759$ + linear $O(M)$ pivot-star connected components |
| **Algo 2: `Hybrid-MinHash-SimHash-Cascade`** | `[PROMISING]` | Paraphrase recall ($s=0.25,\cos=0.94$) jumps from `0.0046%` (F3) to `99.50%` (**21,737x** gain; MC `99.50%`) with `0.53%` bg FP | Exact collision prob + MC parity | Charikar hyperplane LSH catches low-Jaccard semantic rewrites missed by shingle MinHash |
| **F1: Exact All-Pairs Shingle Jaccard** | `[NOT PROMISING]` | $5.0 \times 10^{19}$ pair checks at $N=10^{10}$ docs (**4.17e8x** more work than Algo 1) | Exact | Quadratic $O(N^2)$ hardware wall at 10T-token scale |
| **F2: Uncapped Naive MinHash-LSH ($b=20,r=5$)** | `[NOT PROMISING]` | **201.10x** higher bg FP (`4.75%` vs `0.024%`); **5,000x** edge blowup on $M=10{,}000$ mega-bucket | Exact | Suboptimal $s^*=0.549$ + quadratic $O(M^2)$ bucket clique verification |
| **F3: Pure Lexical MinHash-Only** | `[NOT PROMISING]` | `0.0046%` exact (`0.0%` MC) recall on paraphrased synthetic duplicates | Exact + MC | Shingle Jaccard collapses under LLM paraphrasing ($s \approx 0.25$) |

## Reusable Verified Primitives (For Other Problems)
- **`ExactBandSignatureOptimizer`**: Discrete search over $b \cdot r \le K_{\max}$ minimizing $1-(1-s_{\text{bg}}^r)^b$ subject to $1-(1-s_{\text{dup}}^r)^b \ge 1-\delta_{\text{FN}}$. Lives in `synthetic-data-dedup-minhash-gpu/simulator.py` (`optimize_minhash_bands`) and `proofs.lean` (`minhash_signature_budget_bound`, `band_collision_monotone_in_r`, `multi_band_recall_monotone_in_b`).
- **`LinearPivotBucketUnionFind`**: Replaces $O(M^2)$ intra-bucket clique emission with $M-1$ pivot-star edges `(bucket[0], bucket[i])`, guaranteeing identical connected components (`0` mismatches). Lives in `simulator.py` (`verify_pivot_chaining_exact_parity`) and `proofs.lean` (`pivot_chaining_strictly_fewer_edges`, `mega_bucket_5000x_work_reduction`).
- **`HybridLexicalSemanticCascade`**: Independent two-stage MinHash + Charikar SimHash cascade with strictly dominant recall bound $1 - m_{\text{lex}} m_{\text{sem}}$. Lives in `simulator.py` (`simhash_collision_prob`, `simulate_hybrid_cascade_corpus`) and `proofs.lean` (`hybrid_cascade_recall_dominates_lexical`, `hybrid_cascade_strict_recall_gain`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Exact all-pairs shingle Jaccard similarity across the full corpus.
  - **`breaks_at`:** $N \ge 10^7$ documents; at 10T tokens ($N = 10^{10}$ docs), requires $5.0 \times 10^{19}$ comparisons (`4.17e8x` more work than GPU MinHash-LSH).
  - **`salvage`:** Exact pairwise Jaccard remains useful ONLY as a final verification filter on tiny LSH candidate clusters ($M \le 32$).
  - **`closeness`:** Viable only for tiny evaluation benchmarks ($N \le 10^5$ docs).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F2 — Default $(b=20, r=5)$ MinHash-LSH emitting all $M(M-1)/2$ pairwise edges per bucket.
  - **`breaks_at`:** Zipfian boilerplate mega-buckets ($M \ge 1{,}000$; at $M=10{,}000$, emits $49{,}995{,}000$ edges vs $9{,}999$ for pivot chaining, a `5,000x` blowup) and $\theta=0.80$ deduplication (`201.10x` higher FP rate than $(12, 9)$).
  - **`salvage`:** GPU radix-sort banding itself scales linearly (`3.84 TB` at 10T tokens) once paired with optimal $(b^*, r^*)$ and pivot-star chaining.
  - **`closeness`:** Only safe on uniform synthetic data with zero boilerplate clusters and low threshold $\theta \approx 0.55$.
- **`kind`:** `gap`
  - **`strategy`:** F3 — Running lexical MinHash-LSH alone on LLM-generated synthetic training corpora.
  - **`breaks_at`:** Semantic paraphrases with Jaccard $s \le 0.30$ and cosine $\ge 0.90$: recall collapses to `0.0046%` (`21,737x` lower than `Hybrid-MinHash-SimHash-Cascade`).
  - **`salvage`:** Lexical MinHash still cleanly removes exact/near-verbatim duplicates at minimal compute cost as Stage 1 of a hybrid cascade.
  - **`closeness`:** Sufficient only for verbatim web-crawl scraping without synthetic paraphrasing.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Hybrid-MinHash-SimHash-Cascade` with quantized RaBitQ binary embeddings to compress Stage 2 SimHash HBM storage by an additional $8\times$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 40 (10T-Token GPU MinHash-LSH & Semantic Dedup):** `[Empirical Note — Promising]` `ExactBand-GPU-MinHashLSH` ($(b^*,r^*)=(12,9)$ + $O(M)$ pivot-chained Union-Find) cuts background FP rate by `201.10x` vs $(20,5)$, eliminates `5,000x` mega-bucket blowup at $M=10{,}000$ with `0` component mismatches, and reduces 10T-token work by `4.17e8x` vs all-pairs; `Hybrid-MinHash-SimHash-Cascade` lifts synthetic paraphrase recall from `0.0046%` to `99.50%` (`21,737x` gain, `synthetic-data-dedup-minhash-gpu/`, 10 Lean 4.36.0 theorems).
