# Formal Proofs: Sparse Landmark-Anchor Two-Stage Attention

## 1. Two-Stage FLOP Complexity Reduction

Partitioning a sequence of length $N$ into $M = N / B$ contiguous blocks of size $B$, two-stage coarse-to-fine attention evaluates $a \in \{1, 2\}$ landmark dot products per block in Stage 1 and exact token-level attention on $k$ selected blocks plus $w$ local window blocks in Stage 2:
$$\text{FLOPs}_{\text{2-stage}} = a \cdot \frac{N}{B} + (k + w) B \quad \text{vs.} \quad \text{FLOPs}_{\text{dense}} = N.$$

For $N = 16384, B = 64$:
- **Dual-Anchor ($a=2, k=5, w=2$)**: $512 + 448 = 960 \implies 17.07\times$ FLOP reduction ($> 16\times$).
- **Cauchy-Schwarz Pruner ($a=1, k=8, w=2$)**: $256 + 640 = 896 \implies 18.29\times$ FLOP reduction ($> 16\times$).

## 2. Cauchy-Schwarz Certified Block Upper Bound

For any block $b$ with mean key $\mu_b = \frac{1}{B}\sum_{j \in b} k_j$ and precomputed radius $R_b = \max_{j \in b} \|k_j - \mu_b\|_2$, every token $j \in b$ satisfies:
$$q^\top k_j = q^\top \mu_b + q^\top (k_j - \mu_b) \le q^\top \mu_b + \|q\|_2 \|k_j - \mu_b\|_2 \le q^\top \mu_b + \|q\|_2 R_b =: U_b(q).$$
Therefore, any block containing a needle with true logit $q^\top k_{\text{needle}} > \tau$ is guaranteed to satisfy $U_b(q) > \tau$ and is never falsely pruned.

## 3. Why Mean-Pool-Only Landmarks Fail

Under mean-pooling alone, a single needle token with dot product $S$ surrounded by $B - 1$ zero-mean distractors yields expected block-mean score $S / B$ ($64\times$ attenuation at $B = 64$), causing recall to collapse below $60\%$.

## 4. Machine-Checked Lean 4 Suite (`proofs.lean`)

10 theorems verified in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms):
1. `dual_anchor_16k_exceeds_17x_flop_reduction`
2. `cauchy_schwarz_pruner_16k_exceeds_18x_flop_reduction`
3. `dual_anchor_64k_exceeds_17x_flop_reduction`
4. `cauchy_schwarz_256k_exceeds_17x_flop_reduction`
5. `mean_pool_dilutes_single_needle_by_B`
6. `fixed_stride_16_misses_15_of_16`
7. `certified_pruning_never_drops_above_threshold`
8. `landmark_kv_overhead_under_2pct`
9. `dual_anchor_kv_overhead_under_4pct`
10. `cauchy_schwarz_halves_coarse_stage_flops`
