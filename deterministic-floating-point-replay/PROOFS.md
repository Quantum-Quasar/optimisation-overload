# Mathematical Proofs — Bitwise-Reproducible GPU Reduction & Batch-Invariant GEMM

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Batch-Invariant Canonical Reduction Tree (`Fixed-SplitK-Binary-Tree-GEMM`)
Let $A \in \mathbb{F}_{32}^{B \times K}$ and $B \in \mathbb{F}_{32}^{K \times N}$. Because floating-point addition $\oplus$ is non-associative, any schedule whose partition of $K$ depends on $B$ or whose merge order depends on SM arrival order produces distinct bit patterns.

By fixing a canonical tile width $K_{\text{tile}}$ independent of $B$ and reducing the $S = \lceil K / K_{\text{tile}} \rceil$ partial sums via a fixed binary tree $\mathcal{T}_S$, row $i$ of $A B$ is evaluated by the exact same expression tree for all batch sizes $B \ge i+1$ (Theorems 1–3). Tree depth is $\lceil \log_2 S \rceil = 4$ for $S=16$ vs. $15$ serial steps (Theorems 4–5), keeping overhead below $5\%$ (Theorem 9).

## 2. Exact Block-Fixed-Point Superaccumulator (`Two-Level-Kulisch-Block-Accumulator`)
Within each row-column pair $(i,j)$, scaling products by $2^{p - e_{i,j}}$ where $e_{i,j} = \lceil \log_2(\max_k |A_{i,k}| \cdot \max_k |B_{k,j}|) \rceil$ maps every partial product onto a fixed integer grid in $\mathbb{Z}$ (`int64`). Because integer addition is strictly associative and commutative (Theorems 6–8), arbitrary SM arrival permutations and tree topologies produce the exact same integer sum before a single final rounding to FP32, eliminating catastrophic cancellation on $\pm 12\sigma$ outliers.
