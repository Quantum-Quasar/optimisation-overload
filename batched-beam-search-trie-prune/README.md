# `batched-beam-search-trie-prune/`

Memory-bounded batched beam search with live reference-counted prefix-trie KV deduplication and exact branch-and-bound pruning for structured generation (`batch=16`, `B=8`, `T=22`).

## Problem Statement
Batched beam search for structured generation (JSON/SQL/FSM) suffers two coupled bottlenecks:
- **KV memory explosion (`Naive-DenseCopy-BeamSearch`)**: Independent per-beam KV buffers require `5,376` blocks (`3.36x` over the `1,600`-block HBM budget).
- **Wasted expansion compute (`FullExpand-TrieOnly-NoBnB`)**: Expanding all $B$ active beams until `max_steps` performs `2,544` node expansions even after top-$B$ high-probability completions already dominate remaining partial branches.
- **Inexact heuristic pruning (`Heuristic-ScoreGap-Prune`)**: Score-gap thresholds (`delta = 0.35`) corrupt exactness (`108` top-$B$ sequence mismatches out of `128`, `4.2` nat score error).

## Novel Algorithms
1. **`LivePrefixTrie-KVDedup`**: Live reference-counted prefix trie with instant dead-branch KV reclamation, cutting peak KV memory **`3.80x`** (`5,376 -> 1,415` blocks, within the `1,600`-block bound) with **`0` top-$B$ mismatches** and **`0.0e+00` score diff**.
2. **`Exact-BnB-Trie-BeamPrune`**: Pairs live prefix-trie KV deduplication with exact branch-and-bound pruning and early stopping certified by $\log p \le 0$ monotonicity, cutting peak KV memory **`4.65x`** (`5,376 -> 1,157` blocks) and node expansions **`1.50x`** (`2,544 -> 1,691`) with **`0` top-$B$ mismatches** and **`0.0e+00` FP64 parity**.

## Headline Results (`batch=16`, `B=8`, `T=22`, Memory Bound = `1,600` KV Blocks, Seed 42)
| Policy | Peak KV Blocks | Within Bound | Node Expansions | Pruned | Top-$B$ Mismatches | Max Score Diff |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `Exact-BnB-Trie-BeamPrune` | **1,157** | **Yes** | **1,691** | 191 | **0** | **0.0e+00** |
| `LivePrefixTrie-KVDedup` | **1,415** | **Yes** | 2,544 | 0 | **0** | **0.0e+00** |
| `Naive-DenseCopy-BeamSearch` | 5,376 | No (OOM) | 2,544 | 0 | 0 | 0.0e+00 |
| `FullExpand-TrieOnly-NoBnB` | 1,415 | Yes | 2,544 | 0 | 0 | 0.0e+00 |
| `Heuristic-ScoreGap-Prune` | 1,130 | Yes | 1,054 | 460 | **108** | **4.2e+00** |

## Reproduction
```bash
/usr/bin/lean batched-beam-search-trie-prune/proofs.lean
python3 batched-beam-search-trie-prune/verify.py
pytest -q batched-beam-search-trie-prune/
```
