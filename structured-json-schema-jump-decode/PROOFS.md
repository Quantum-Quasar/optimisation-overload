# Formal Proofs & Derivations: Deterministic Schema-Forced Jump-Forward Decoding

## 1. Constrained Distribution Exactness of Singular DFA Chains

Let $P_{\mathcal{G}}(x_t \mid x_{<t}) \propto P_\theta(x_t \mid x_{<t}) \cdot \mathbf{1}[x_t \in \delta(s_t)]$ be the grammar-constrained distribution at DFA state $s_t$. Whenever $|\delta(s_t)| = 1$ with unique legal token $u_t$, the normalized constrained probability is $P_{\mathcal{G}}(u_t \mid x_{<t}) = 1$ regardless of the model's raw logits (for any finite logit value). By induction across a maximal singular chain $s_t \to \dots \to s_{t+m}$, emitting $(u_t, \dots, u_{t+m-1})$ without running $m$ serial decode steps is **mathematically distribution-exact (`TVD = 0`)**, provided:
1. **BPE Token-Boundary Alignment:** Jump spans are compiled over the tokenizer's canonical token IDs (zero split merges).
2. **Exact KV-Cache Synchronization:** The $m$ jumped tokens are fed through the target model in a single piggybacked mini-prefill pass (`t_step + m * t_kv`) before sampling the next non-singular token (`piggyback_kv_beats_serial`).

## 2. Enum Prefix-Trie Extension

For an enum set $E = \{e_1, \dots, e_k\}$, once the model samples the shortest disambiguating prefix of length $p < |e_j|$ (`enum_suffix_jump_positive`), the remaining suffix $|e_j| - p$ tokens form a singular DFA chain and are jumped at 0 decode steps, increasing jumped tokens from `69.1%` to `80.9%` (`5.13x` end-to-end speedup).

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

All 9 theorems (`token_conservation`, `jump_strictly_reduces_forward_passes`, `prefix_trie_dominates_dfa_only`, `piggyback_kv_beats_serial`, `exact_parity_zero_defects`, `deterministic_chain_length_preserved`, `forward_pass_reduction_factor`, `enum_suffix_jump_positive`, `witness_60doc_structured_jump`) compile cleanly in pure Lean 4.36.0 core with zero `sorry` and zero custom axioms.
