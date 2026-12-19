# Formal Proofs: Top-$k$ + Tail-Bucket Sparse Teacher-Logit Distillation

All 10 core mass-conservation, bandwidth-crossover, and tail-bound theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `distillation-logit-topk-sparsity/proofs.lean`.

## 1. Exact Mass Conservation & Tight KL Error Bounds

For a teacher distribution $p$ over vocabulary $V = 128{,}256$ with top-$k$ support $S_k$ and tail mass $p_{\text{tail}} = 1 - \sum_{j \in S_k} p_j$, the uniform tail-bucket distribution $\tilde{p}$ sets $\tilde{p}_j = p_j$ for $j \in S_k$ and $\tilde{p}_i = \frac{p_{\text{tail}}}{V - k}$ for $i \notin S_k$.

- **Theorems 1–2 (`tail_bucket_mass_conservation`, `dual_tail_partition_mass_conservation`):** Both single-tail and dual-tail (near + far) partitions preserve total probability mass identically (`max_mass_conservation_err = 2.22e-16` in FP64).
- **Theorem 8 (`tail_max_element_dominates_average`):** Since every tail token satisfies $p_i \le p_{(k)}$, summing over the $V - k$ tail tokens proves $p_{\text{tail}} \le (V - k) p_{(k)}$. Substituting $p_i \le p_{(k)}$ into the tail KL sum yields the exact certified chain:
  $$0 \le D_{\text{KL}}(p \| \tilde{p}) = \sum_{i \notin S_k} p_i \ln \frac{p_i}{p_{\text{tail}} / (V - k)} \le p_{\text{tail}} \ln\!\left(\frac{(V - k) p_{(k)}}{p_{\text{tail}}}\right) \le p_{\text{tail}} \ln(V - k).$$
- **Theorem 6 (`adaptive_k_monotone_tail_mass`):** Increasing $k$ monotonically shrinks $p_{\text{tail}}$, enabling `Adaptive-TopK-TailBucket-KL` to cut high-entropy KL by **5.69x** vs static $k = 8$ (F3: `2.198` $\to$ `0.386`).
- **Theorem 9 (`dual_tail_near_bucket_strictly_smaller_support`):** Partitioning the tail at $k_2 = 512$ into near-tail ($k < r \le k_2$, width $k_2 - k \ll V - k$) and far-tail ($r > k_2$) strictly tightens tail KL by **2.92x** at $k = 64$ (`0.833` $\to$ `0.285`).

## 2. $>100\times$–$971\times$ Communication & HBM Bandwidth Reduction

- **Theorems 3–5 & 10 (`dense_vs_sparse_6byte_over_100x`, `dense_vs_packed_4byte_over_900x`, `sparse_100x_crossover_condition`, `packed_24bit_vocab_addressable`):** At $V = 128{,}256$, dense BF16 transfer requires $2V = 256{,}512$ B/token (`16.81 GB` per 64K-token step). Adaptive 6B/entry (`k_avg = 57.4`) needs `348.4` B/token (**736.26x** compression), and 4B packed (24-bit vocab ID covering $2^{24} = 16.78\text{M} > 130 V$ + 8-bit logit) at $k = 64$ needs `264` B/token (**971.64x** compression).
- **Theorem 7 (`zero_tail_renorm_inflates_topk`):** Dropping the tail bucket (F2) yields $D_{\text{KL}}(p \| \tilde{p}) = +\infty$ whenever $p_{\text{tail}} > 0$ and strictly inflates every top-$k$ probability ($p_j D > p_j S_{\text{top}}$, `1.080x` inflation on medium-entropy tokens).
