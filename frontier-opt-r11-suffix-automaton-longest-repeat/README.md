# Online $O(N)$ Suffix Automaton (SAM) for Prompt Lookup Decoding & KV Deduplication

Replaces $O(N \cdot L)$ naive substring rescanning for speculative Prompt Lookup Decoding (PLD) and repeated-span KV cache detection with an online $O(N)$ Suffix Automaton (Blumer et al.) that maintains $\le 2N - 1$ states and $\le 3N - 4$ transitions while finding the exact longest matching context suffix in $O(1)$ amortized time per generated token.

## Core Suffix Automaton & PLD Mechanics

- **Minimal DAG of `endpos` Equivalence Classes:** Every state $v$ represents all substrings sharing the exact same set of ending positions $\text{endpos}(v)$ in the context, covering a contiguous suffix-length range $[\text{len}(\text{link}(v)) + 1, \text{len}(v)]$.
- **Online $O(1)$ Amortized Extension & Lookup:** `extend(token)` appends context or newly generated tokens online (cloning state $q$ whenever $\text{len}(p) + 1 < \text{len}(q)$). `step_match(state, match_len, token)` tracks the exact longest context suffix match in $O(1)$ amortized time per generated token and drafts the continuation directly from `context[first_pos[state] + 1 :]`.
- **$O(N)$ Longest Repeated Span for KV Deduplication:** Propagating occurrence counts bottom-up along suffix links in topological length order finds the longest repeated span in $O(N)$ time.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `sam_state_upper_bound`: Exact state bound `maxSAMStates N = 2 * N - 1` for $N \ge 2$.
2. `sam_state_bound_vs_suffix_trie`: Strict linear vs. quadratic dominance `2*N - 1 < N*(N+1)/2 + 1` ($N \ge 3$).
3. `sam_transition_upper_bound`: Exact transition bound `maxSAMTransitions N = 3 * N - 4` ($N \ge 3$).
4. `sam_general_edge_bound`: Spanning-tree + non-tree decomposition bound `<= 3 * N - 4`.
5. `endpos_nesting_or_disjoint`: Fundamental Blumer et al. `endpos` nesting theorem (`IsSuffix u v` and `endpos s v q -> endpos s u q`).
6. `suffix_link_strict_length_decrease`: `len(link(v)) < len(v)` for every non-root state.
7. `sam_minlen_contiguous_range`: Every non-root state covers $\ge 1$ distinct substring length.
8. `suffix_link_chain_terminates`: Guaranteed termination at root (`len = 0`) within `len(v)` steps.
9. `clone_preserves_length_invariant`: Strict length sandwich `len(p) < len(clone) < len(q)`.
10. `pld_lookup_amortized_o1_potential`: Exact potential identity `sumList fs + pldSteps fs l = l + Q` ($O(1)$ amortized fallbacks per token).
11. `pld_complexity_collapse_vs_naive`: Strict $O(N + Q) < O(N \cdot Q)$ dominance for $N, Q \ge 4$.
12. `longest_match_optimality_suffix_closed`: Suffix-closed property of context matches.
13. `kv_dedup_savings_strict`: Deduplicating any repeated span of length $L > 0$ strictly reduces KV slots.

## Verified Benchmarks (`sim.py`, `verify.py`, $Q = 128$ Decoding Queries)

| Context $N$ | SAM States ($\le 2N - 1$) | SAM Edges ($\le 3N - 4$) | Naive Trie Worst Nodes | SAM Lookup | Naive Scan | Lookup Speedup | Mismatches | Longest Repeated Span |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4,096` | `5,222` ($\le 8,191$) | `8,065` ($\le 12,284$) | `8,390,657` | `0.068 ms` | `7.652 ms` | **`112.9x`** | `0` | `48` tokens |
| `16,384` | `18,108` ($\le 32,767$) | `29,021` ($\le 49,148$) | `134,225,921` | `0.102 ms` | `29.703 ms` | **`290.0x`** | `0` | `79` tokens |
| `65,536` | `71,033` ($\le 131,071$) | `114,113` ($\le 196,604$) | `2,147,516,417` | `0.187 ms` | `124.463 ms` | **`665.1x`** | `0` | `106` tokens |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
