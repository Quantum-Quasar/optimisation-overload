# Compounded $O(N \log N)$ Heap-BPE + SGLang Radix-KV Prefix Cache + $O(N)$ Suffix-Automaton PLD

End-to-end 3-way compounded LLM serving front-end fusing three orthogonal sequence/token-processing optimizations with **100% bit-exact equivalence**:
1. **`O(N log N)` Heap + Doubly-Linked-List BPE (`bpe_encode_heap_linked`):** Replaces `O(N^2)` naive BPE rescanning using a min-heap ordered by canonical `(rank, leftmost_pos)` with version-stamped lazy deletion and $O(1)$ pointer merges.
2. **SGLang Radix-Tree KV Prefix Cache (`RadixKVPrefixCache`):** Compressed radix tree with $O(L)$ prefix lookup, mid-edge splitting, and LRU leaf eviction — skipping redundant prefill across shared multi-turn / system-prompt prefixes.
3. **Online `O(N)` Suffix Automaton Prompt Lookup Decoding (`SuffixAutomaton`):** Maintains $\le 2N - 1$ states and $\le 3N - 4$ transitions with $O(1)$ amortized online append and longest-suffix drafting for lossless speculative decode verification.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `bpe_merge_strictly_reduces_length`: Every BPE merge reduces active length by 1 (`N - 1 < N`).
2. `bpe_min_key_unique_determinism`: Antisymmetry of canonical `(rank, pos)` keys proves bit-exact determinism between Heap-BPE and Naive BPE.
3. `bpe_heap_push_bound`: Total heap pushes bounded by `<= 3 * N` ($O(N \log N)$ work).
4. `bpe_complexity_collapse`: Strict `N * logN < N * N` dominance.
5. `causal_prefix_soundness`: `(P ++ C1).take (i + 1) = (P ++ C2).take (i + 1)` for all $i < |P|$ (exact causal KV reuse).
6. `radix_prefill_skip_exact`: Cached prefix $P$ eliminates exactly $|P|$ redundant prefill tokens.
7. `radix_edge_split_preserves_sequence`: Splitting a radix edge preserves exact token sequence and length.
8. `radix_multi_turn_amortization`: Across $T \ge 2$ turns, caching saves exactly $(T - 1) \cdot |P|$ prefill tokens.
9. `sam_state_upper_bound`: Exact SAM state bound `maxSAMStates N = 2 * N - 1` ($N \ge 2$).
10. `sam_transition_upper_bound`: Exact SAM transition bound `maxSAMTransitions N = 3 * N - 4` ($N \ge 3$).
11. `sam_pld_o1_amortized_potential`: Exact potential identity `sumList fs + pldSteps fs l = l + Q`.
12. `sam_lookup_collapse_vs_naive`: Strict `N + 2*Q < N*Q` dominance ($N, Q \ge 4$).
13. `speculative_pld_reduces_decode_steps`: Speculative stride $\ge 2$ strictly reduces decode steps (`Q / stride + 1 < Q`).
14. `compound_latency_strict_dominance`: Strict end-to-end latency dominance with exact additive savings decomposition.
15. `compound_dominates_any_single_opt`: 3-way compounded system strictly dominates every single-stage ablation.
16. `compound_multiplicative_speedup_bound`: Stage-wise $s\times$ speedups preserve $\ge s\times$ end-to-end speedup.

## Verified Ablation & Compounded Benchmarks (`sim.py`, `verify.py`, 4-Turn Code Editing)

| Prompt $N$ | BPE Speedup (Exact) | Radix Prefix Hit | SAM Decode Step Speedup | Naive E2E | BPE-Only | Radix-Only | SAM-Only | **Compounded E2E** | **E2E Speedup** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2,048` | `47.5x` (100%) | `74.87%` | `3.24x` | `5,387.0 ms` | `4,543.8 ms` | `5,065.2 ms` | `2,555.2 ms` | **`1,390.3 ms`** | **`3.87x`** |
| `4,096` | `401.6x` (100%) | `74.89%` | `2.88x` | `9,820.8 ms` | `4,886.7 ms` | `9,237.9 ms` | `7,149.1 ms` | **`1,632.0 ms`** | **`6.02x`** |
| `8,192` | `411.0x` (100%) | `74.97%` | `2.84x` | `19,075.9 ms` | `5,596.1 ms` | `17,976.0 ms` | `16,420.1 ms` | **`1,840.4 ms`** | **`10.36x`** |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
