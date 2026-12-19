# SGLang RadixAttention Compressed Prefix Trie & LPF Scheduler (`frontier-opt-r2-oss-sglang-radix-prefix-tree`)

OSS extraction and formal verification of **RadixAttention** from [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`python/sglang/srt/mem_cache/radix_cache.py`, commit `e555245`).

Extracts the complete compressed radix trie KV manager (`TreeNode`, `RadixCache`: `match_prefix`, `_split_node`, `insert`, `inc_lock_ref`, `dec_lock_ref`, min-heap LRU leaf `evict` with cascading parent promotion) paired with **Longest-Prefix-First (LPF)** scheduling, eliminating redundant $O(L_{\text{prefix}}^2)$ causal prefill attention and KV-projection FLOPs across multi-turn chats, few-shot batches, and Tree-of-Thought agentic branching.

---

## Verified Benchmark Metrics (`sim.py` / `verify.py`, 32-layer `d_model=4096` Transformer)

| Workload | Policy | Prefix Hit Rate | Prefill Tokens | Actual Prefill GFLOPs | Prefill FLOP Reduction | Evicted Tokens | Edge Splits |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `multi_turn_agent` | `NoCache-FCFS` | 0.0% | 48,960 | 333,131.1 | 1.00× | 0 | 0 |
| `multi_turn_agent` | `Radix-FCFS` | 0.0% | 48,960 | 333,131.1 | 1.00× | 44,160 | 0 |
| `multi_turn_agent` | **`Radix-LPF`** | **80.4%** | **9,600** | **65,874.1** | **5.06×** | **3,488** | 0 |
| `few_shot_batch` | `NoCache-FCFS` | 0.0% | 65,280 | 448,491.2 | 1.00× | 0 | 0 |
| `few_shot_batch` | `Radix-FCFS` | 0.0% | 65,280 | 448,491.2 | 1.00× | 62,016 | 0 |
| `few_shot_batch` | **`Radix-LPF`** | **84.7%** | **9,984** | **69,984.3** | **6.41×** | **7,488** | 4 |
| `tree_of_thought` | `NoCache-FCFS` | 0.0% | 67,584 | 460,351.8 | 1.00× | 0 | 0 |
| `tree_of_thought` | `Radix-FCFS` | 68.2% | 21,504 | 151,114.1 | 3.05× | 16,512 | 3 |
| `tree_of_thought` | **`Radix-LPF`** | **81.8%** | **12,288** | **86,174.2** | **5.34×** | **8,192** | 15 |

- **5.06×–6.41× prefill FLOP reduction** across all 3 agentic/multi-turn workloads under tight KV capacity.
- **LPF eliminates cyclic FCFS LRU thrashing**, raising prefix hit rate from `0.0% → 80.4%` (multi-turn) and `0.0% → 84.7%` (few-shot) and adding **`1.75×`** further FLOP reduction over `Radix-FCFS` on Tree-of-Thought (`5.34×` vs `3.05×`).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Pure Lean 4 (`Init`-only; **13 theorems**, `0` `sorry`, `0` `import Mathlib`, `0` custom `axiom`s):

1. `causal_prefix_slice_invariance` — `(P ++ S).take (i + 1) = P.take (i + 1)` for all `i < P.length`.
2. `causal_attention_prefix_exactness` — Any causal attention kernel produces identical output on shared prefix `P` regardless of suffix `S`.
3. `edge_split_key_preservation` — `_split_node` preserves exact concatenated key and token length.
4. `edge_split_lock_inheritance` — Splitting a locked child preserves `lock_ref > 0` on the new parent prefix node.
5. `lock_ref_eviction_safety` & `inc_lock_ref_protects` — Locked nodes (`lock_ref > 0`) are never evictable.
6. `lock_size_conservation` — `(evictable - k) + (protected + k) = evictable + protected`.
7. `radix_linear_token_savings` & `radix_linear_strict_reduction` — Exact `(K - 1) * L_p` linear token-projection savings.
8. `radix_quadratic_attention_flop_identity` & `radix_quadratic_strict_flop_reduction` — Exact `(K - 1) * L_p^2` quadratic attention FLOP reduction.
9. `lru_eviction_capacity_invariant` — Evicting `evicted` tokens before admitting `admit` preserves `<= C`.
10. `tot_branching_exact_savings` — Exact `(B * M - 1) * L_r + B * (M - 1) * L_b` hierarchical ToT prefill savings.

---

## Reproduction Commands

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```

## Upstream Attribution
- Source repository: [`sgl-project/sglang`](https://github.com/sgl-project/sglang) (`python/sglang/srt/mem_cache/radix_cache.py`, commit `e555245`).
- Paper: Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (NeurIPS 2024).
