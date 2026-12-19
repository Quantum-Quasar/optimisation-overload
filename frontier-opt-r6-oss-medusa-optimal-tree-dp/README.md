# Medusa Optimal Speculative Tree Topology Selection via Greedy Max-Path-Probability Insertion

**OSS Extraction Source:** [`FasterDecoding/Medusa`](https://github.com/FasterDecoding/Medusa) (`medusa/model/medusa_choices.py` & `medusa/eval/heads_accuracy.py`, commit `e2a5d20c048a9b0a4092e6933c34313687422518`, Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*, ICML 2024).

## Technical Overview

In Medusa speculative decoding, $D$ parallel prediction heads propose top-$k$ candidate tokens with marginal rank accuracies $p_{d, r} \in [0, 1]$. Selecting a $K$-node rooted candidate tree $T$ (verified in parallel via tree attention) maximizes expected accepted speculative tokens beyond the root:

$$E(T) = \sum_{v \in T} P(v) = \sum_{v \in T} \prod_{u \in \text{path}(v)} p_u$$

Because every token probability satisfies $p_u \le 1$, path probabilities are **monotonically non-increasing down every root-to-leaf path** ($P(\text{parent}(v)) \ge P(v)$). Consequently:
1. The set $T^*$ of the **$K$ nodes with the largest path probabilities** is **automatically prefix-closed** (a valid rooted tree).
2. By a **threshold-partition greedy exchange argument**, $E(T^*) \ge E(T)$ for *every* valid $K$-node rooted tree $T$.
3. Maintaining a max-heap frontier of children whose parents are already in $T$ constructs $T^*$ in **$O(K \log K)$** time—matching exhaustive exponential brute-force search with **100% global optimality**.

## Verified Metrics (`sim.py`, `seed = 42`)

### 1. Exhaustive Brute-Force Global Optimality Audit (36/36 = 100% Exact)

| Budget $K$ | Random Distributions | Exact Global Matches | Max $|E_{\text{greedy}} - E_{\text{brute}}|$ | Valid Trees Enumerated / Trial |
|---:|---:|---:|---:|---:|
| 4 | 12 | **12 / 12 (100%)** | `2.22e-16` | 192 |
| 6 | 12 | **12 / 12 (100%)** | `2.22e-16` | 1,893 |
| 8 | 12 | **12 / 12 (100%)** | `2.22e-16` | 14,772 |

### 2. Speculative Tree Topology Sweep (`E[accepted extra tokens]`, 5-Head Medusa Profile)

| Budget $K$ | Medusa Greedy | Balanced ($b=2$) | Gain vs $b=2$ | Balanced ($b=3$) | Gain vs $b=3$ | Balanced ($b=4$) | Gain vs $b=4$ | Linear Chain | Flat Width |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | **1.3181** | 1.2249 | +7.6% | 1.2501 | +5.4% | 1.2282 | +7.3% | 0.8734 | 0.9537 |
| 16 | **1.5597** | 1.3234 | +17.9% | 1.4590 | +6.9% | 1.4109 | +10.5% | 0.8734 | 0.9800 |
| 32 | **1.8125** | 1.3576 | **+33.5%** | 1.5598 | +16.2% | 1.6299 | +11.2% | 0.8734 | 0.9800 |
| **63** | **2.0091** | 1.3655 | **+47.1%** | 1.6280 | **+23.4%** | 1.7330 | +15.9% | 0.8734 | 0.9800 |
| 128 | **2.1680** | 1.3655 | **+58.8%** | 1.6631 | **+30.4%** | 1.8205 | **+19.1%** | 0.8734 | 0.9800 |

Monte Carlo verification at $K = 63$ (40,000 trials) matches analytical $1 + E(T^*) = 3.0091$ within `< 0.02`.

## Formal Verification Inventory (`proofs.lean` — 14 Pure Lean 4 `Init` Theorems)

Compiled cleanly with `/home/spark/.elan/bin/lean proofs.lean` (ZERO `Mathlib`, ZERO `sorry`, ZERO custom `axiom`s):

1. `pathProd_nil` — Root path has unit product.
2. `pathProd_cons` — Recursive path probability product.
3. `pathProd_pos` — Strict positivity for positive token probabilities.
4. `prefix_closed_monotonicity` — Exact scaled parent-child monotonicity (`normWeight(child) <= normWeight(parent)`).
5. `prefix_closed_strict_monotonicity` — Strict inequality when $p < S$ and parent product $> 0$.
6. `ancestor_dominates_descendant` — Inductive dominance of any ancestor over any descendant.
7. `top_k_prefix_closed_property` — Automatic prefix-closure of top-$K$ thresholded nodes.
8. `tree_weight_append` — Exact additivity of expected accepted length.
9. `greedy_single_exchange` — Single-node exchange monotonicity.
10. `treeWeight_ge_length_mul` — Threshold lower bound for $A = T^* \setminus T$.
11. `treeWeight_le_length_mul` — Threshold upper bound for $B = T \setminus T^*$.
12. `greedy_topk_global_optimality` — Exact global optimality $E(T) \le E(T^*)$ for every $K$-node tree $T$.
13. `strict_greedy_dominance_gap` — Strict optimality gap when any non-optimal node falls below threshold $\tau$.
14. `medusa_greedy_dominates_balanced_concrete` — Kernel-decided strict dominance of Medusa Greedy over a naive balanced binary tree.

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
