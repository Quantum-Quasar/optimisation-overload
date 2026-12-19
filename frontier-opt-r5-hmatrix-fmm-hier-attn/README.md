# Dyadic H-Matrix / Fast Multipole (FMM) Multi-Scale Attention

Fundamental hierarchical-matrix optimization collapsing $O(N^2)$ long-range attention to $O(N r \log N)$ while preserving exact near-field interactions and 100% global receptive field.

## Core Algorithmic Structure

Partition an $N \times N$ attention kernel matrix ($N = b \cdot 2^L$) into a depth-$L$ dyadic HODLR / 1D FMM hierarchy:
- **Near-field (level 0):** $2^L$ exact dense diagonal blocks of size $b \times b$ ($N b$ MACs/channel).
- **Far-field (levels $\ell = 1 \dots L$):** $2 \cdot 2^{L-\ell}$ off-diagonal blocks of size $(b \cdot 2^{\ell-1}) \times (b \cdot 2^{\ell-1})$, each compressed to rank $r$ ($U_\ell V_\ell^\top$) via SVD or $O((m+n)r^2)$ Chebyshev-skeleton Nyström factorization. Every level costs exactly $2 N r$ MACs/channel (level-invariant work).
- **Exact Global Softmax Normalization:** Apply the H-Matrix jointly to $[V, \mathbf{1}_N] \in \mathbb{R}^{N \times (d_v + 1)}$ in a single $O(N r \log N)$ pass to obtain both numerator $K_H V$ and exact global denominator $Z = K_H \mathbf{1}_N$.

Total work per value channel:
$$\text{HMatMACs}(b, L, r) = N \big(b + 2 r \log_2(N/b)\big) < N^2 \iff b + 2 r \log_2(N/b) < N.$$

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `dyadic_partition_exact_area`: $\text{diagArea}(b, L) + \text{offDiagArea}(b, L) = (b \cdot 2^L)^2$ (100% area coverage).
2. `dyadic_cell_coverage`: Constructive proof that every cell $(i, j)$ is covered by `cellOwner b i j`.
3. `dyadic_cell_disjointness`: Pointwise uniqueness proving **zero overlap** across all dyadic regions.
4. `hodlr_total_block_count`: Exact block count `totalBlocks L + 2 = 3 * 2^L`.
5. `fmm_block_count_olog_bound`: General $O((N/b) \log(N/b))$ block-count bound `totalBlocks L <= 3 * 2^L * L` ($L \ge 1$).
6. `far_level_macs_invariant`: Exact level-invariant far-field work `farLevelMACs b L l r = 2 * (b * 2^L) * r`.
7. `hmat_total_macs_closed_form`: Closed-form $O(N r \log N)$ cost `hmatMACs b L r = (b * 2^L) * (b + 2 * r * L)`.
8. `hmat_strict_flop_dominance`: Strict FLOP dominance over dense $N^2$ when $b + 2 r L < b \cdot 2^L$.
9. `hmat_crossover_failure_regime`: Converse failure proof when $b \cdot 2^L \le b + 2 r L$.
10. `causal_hmat_exact_half_far_work`: Exact $2\times$ far-field work reduction for causal H-Matrix attention.
11. `hmat_memory_storage_bound`: Strict storage dominance over dense $N^2$ attention matrices.
12. `global_receptive_field_all_pairs`: Existence and uniqueness of an active region covering every $(i, j)$ pair.
13. `asymptotic_speedup_grows_with_depth`: Doubling $N$ strictly widens the per-token FLOP savings margin once $2 r < N$.

## Verified Metrics (`sim.py`, `verify.py`)

### 1. Near-Field Exactness ($N=512, b=32$)
- Full bidirectional near-field max abs error: **`3.55e-15`**
- Causal near-field max abs error: **`3.55e-15`**

### 2. Exponential Far-Field Error Decay vs. Rank $r$ ($N=512, b=32$)

| Rank $r$ | Full Rel-L2 Error | Full Max Abs Error | Causal Rel-L2 Error | Partition Exact |
| :---: | :---: | :---: | :---: | :---: |
| `2` | `5.21e-2` | `1.96e-2` | `3.09e-2` | Yes |
| `4` | `1.82e-2` | `9.25e-3` | `1.33e-2` | Yes |
| `8` | `2.87e-3` | `1.71e-3` | `1.88e-3` | Yes |
| `12` | `7.05e-4` | `4.62e-4` | `5.01e-4` | Yes |
| `16` | `3.34e-4` | `1.65e-4` | `2.47e-4` | Yes |
| `24` | `1.70e-4` | `8.43e-5` | `1.24e-4` | Yes |

### 3. Asymptotic $O(N r \log N)$ vs. $O(N^2)$ Scaling ($b=32, r=16$)

| Sequence $N$ | Depth $L$ | Blocks | FLOP Reduction | FLOP & Storage Speedup | Output Rel-L2 Error |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` | `3` | `22` | `50.00%` | `2.000x` | `4.08e-4` |
| `512` | `4` | `46` | `68.75%` | `3.200x` | `3.34e-4` |
| `1024` | `5` | `94` | `81.25%` | `5.333x` | `3.28e-4` |
| `2048` | `6` | `190` | `89.06%` | `9.143x` | `6.86e-4` |
| `4096` | `7` | `382` | `93.75%` | `16.000x` | `6.84e-4` |
| `8192` | `8` | `766` | `96.48%` | `28.444x` | `6.26e-4` |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
