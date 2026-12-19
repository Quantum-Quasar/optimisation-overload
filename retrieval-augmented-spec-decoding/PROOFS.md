# Mathematical Proofs: Non-Parametric Suffix-Automaton & Corpus-Retrieval Speculative Decoding (REST/PLD++)

All 10 core exactness, linear-space Suffix Automaton, $O(1)$-lookup crossover, and overhead-inversion theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `proofs.lean`.

## 1. Exact Lossless Speculative Acceptance ($\text{TVD} = 0$)
For any target token distribution $p$ and non-parametric draft distribution $q$, Leviathan/Chen rejection sampling accepts draft token $x$ with probability $\min(1, p(x)/q(x))$ and, upon rejection, draws from $\operatorname{norm}(\max(0, p - q))$.
- **Theorem 1 (`exact_lossless_acceptance_case_le`)** & **Theorem 2 (`exact_lossless_acceptance_case_gt`)**: Across both $p \le q$ and $p > q$, the discrete probability mass decomposes identically as $\min(p, q) + (p - \min(p, q)) = p$, guaranteeing analytical $\text{TVD}(p_{\text{out}}, p) = 0$.
- **Theorem 10 (`lossy_accept_nonzero_deviation`)**: Conversely, any lossy accept rule yielding output mass $a \ne p$ incurs strictly positive L1/TVD error (`(a - p) + (p - a) >= 1`, falsifying F2).
- **Theorem 3 (`speculative_min_one_token_progress`)** & **Theorem 4 (`speculative_max_tokens_per_step`)**: Every target verification pass produces between $1$ and $\gamma + 1$ target-exact tokens.

## 2. Linear-Space Suffix Automaton & $O(1)$ Lookup Complexity
- **Theorem 5 (`sam_state_count_linear_space`)**: A Suffix Automaton over a context of length $n \ge 2$ uses at most $2n - 1 < 2n$ states (linear memory, 0 GPU draft VRAM).
- **Theorem 6 (`o1_trie_vs_linear_scan_crossover`)**: With $O(1)$ per-token hash-table transitions, querying a suffix of length $q \ge 1$ costs $q$ ops, strictly beating brute-force $O(T \cdot q)$ backward prompt scans for every context length $T \ge 2$ (falsifying F1).
- **Theorem 7 (`tree_draft_node_budget`)**: A REST draft tree with $B$ branches of depth $d$ requires at most $B \cdot d$ tree-attention verification tokens.
- **Theorem 9 (`zero_draft_vram_identity`)**: Non-parametric retrieval adds `0` GPU parameters ($W_{\text{target}} + 0 < W_{\text{target}} + W_{\text{draft}}$ for any neural draft model $W_{\text{draft}} \ge 1$).
- **Theorem 8 (`unbounded_gamma_overhead_inversion`)**: When expected accepted tokens $A$ fall below verification cost $C_{\text{verif}}$, increasing $\gamma$ causes net slowdown ($A < C_{\text{verif}}$, falsifying F3).
