# Mathematical Proofs: `batched-beam-search-trie-prune/`

All 9 core theorems and 1 calibrated witness are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, zero Mathlib, zero `sorry`, zero custom axioms).

## Theorem 1 — Monotonicity of Cumulative NLL (`nll_monotone_nondecreasing`)
Since every token transition has probability $p \in (0, 1]$, its negative log-likelihood $-\log p \ge 0$, so cumulative NLL is monotonically non-decreasing: $c \le c + p$.

## Theorem 2 — Exact Branch-and-Bound Pruning Soundness (`exact_bnb_pruning_soundness`)
If a partial hypothesis has cumulative NLL $c > \text{bound}$ (where $\text{bound}$ is the $B$-th best completed sequence NLL), then for every possible future suffix penalty $p \ge 0$, $c + p > \text{bound}$. Pruning such hypotheses preserves **exact** top-$B$ optimality (`0` mismatches, `0.0e+00` FP64 score diff).

## Theorem 3 — Exact Shared-Prefix KV Savings (`shared_prefix_exact_savings`)
Sharing a structured prefix of length $S$ across $B \ge 1$ active beams reduces KV blocks from $B \cdot S$ to $S$, saving exactly $(B - 1) \cdot S$ blocks.

## Theorem 4 — Strict Trie Memory Dominance (`trie_dedup_strictly_beats_dense`)
Whenever $B \ge 2$ and $S \ge 1$, deduplicated prefix blocks $S < B \cdot S$ strictly beat dense per-beam KV copying.

## Theorem 5 — Memory Bound Under Live Trie GC (`memory_bound_preserved_under_gc`)
Reclaiming $e$ dead trie nodes immediately upon `refcount == 0` keeps live KV occupancy $U - e \le M_{\max}$ whenever $U \le M_{\max} + e$.

## Theorem 6 — Trie KV Block Conservation (`trie_kv_conservation_invariant`)
Every allocation increments `allocs` and every dead-leaf release increments `frees`, conserving `live = allocs - frees` with zero KV leaks.

## Theorem 7 — Strict Expansion Reduction (`bnb_expansions_strictly_fewer`)
Pruning $P > 0$ provably dominated candidates strictly reduces total node expansions: $E - P < E$.

## Theorem 8 — Beam Width Cardinality Bound (`beam_width_cardinality_bound`)
Retaining $\min(C, B)$ top hypotheses at every step enforces active beam cardinality $\le B$.

## Theorem 9 — Structured Grammar Branching Reduction (`structured_grammar_branching_reduction`)
Masking the vocabulary to $V_{\text{valid}} \le V$ grammar-admissible tokens reduces per-step candidate branching from $B \cdot V$ to $B \cdot V_{\text{valid}}$.
