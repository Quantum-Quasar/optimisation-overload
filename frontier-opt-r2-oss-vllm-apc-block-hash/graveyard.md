# Graveyard — Rejected Naive Designs for Prefix Caching & Paged KV Deduplication

All quantitative failure modes below are deterministically reproduced in `sim.py` and verified by `verify.py`.

---

## 1. `[NOT PROMISING]` Unchained Per-Block Content Hashing (`H_i = hash(tokens_i)`)
- **Idea:** Hash each 16-token KV block independently of prior blocks so repeated boilerplate blocks can be reused anywhere in a prompt.
- **Why it breaks (`breaks_at`: first shared suffix block under 2 distinct causal prefixes):** In causal self-attention, the KV state of block $i$ depends on the entire preceding prefix $(b_0, \dots, b_{i-1})$. Hashing only `tokens_i` maps distinct causal histories `(prefix_A, b_shared)` and `(prefix_B, b_shared)` to the exact same cache key, silently returning corrupted KV tensors.
- **Verified witness:** `unchained_block_hash` in `sim.py` produces `corrupt = 1` (and Lean 4 theorem `unchained_hash_causal_collision_witness` formally exhibits two distinct prefixes with identical block-1 tokens whose unchained hashes collide).

## 2. `[NOT PROMISING]` No-APC Dense Prefill (`no_apc_dense`)
- **Idea:** Recompute full prefill and allocate fresh KV blocks for every request, avoiding hash-table management and reference counting.
- **Why it breaks (`breaks_at`: any multi-tenant workload with shared system prompts $\ge 512$ tokens):** Every request pays 100% prefill FLOPs and duplicates identical KV blocks in HBM.
- **Verified metrics (64 requests, 4 tenants, 1024–2048 tok system prompts, 16-req concurrency window):** `0.0%` cache hit rate, `0.0%` eliminated prefill FLOPs, `1614` peak physical blocks (`1.00x` dedup) vs `vllm_apc_block_hash` at `83.1%` hit rate, `82.9%` eliminated prefill FLOPs, and `558` peak physical blocks (`2.89x` dedup).

## 3. `[NOT PROMISING]` Naive Token-by-Token Trie Prefix Lookup (`naive_trie_lookup`)
- **Idea:** Maintain a per-token radix/prefix trie and walk token-by-token on every incoming request to find the longest cached prefix.
- **Why it breaks (`breaks_at`: prompt length $L \gg B$ with $B=16$, causing $O(L)$ pointer-chasing probes per request instead of $O(L/B)$ block-level hash probes):** Even without quadratic re-hashing, per-token trie traversal multiplies CPU scheduler lookup overhead by the block size $B$ (and degrades to $O(L^2)$ if prefixes are re-hashed from scratch at each step).
- **Verified metrics (64 requests, $B=16$):** `101,600` lookup probes for `naive_trie_lookup` vs `5,344` probes for `vllm_apc_block_hash` (**19.0× more scheduler lookup operations** for identical `83.1%` hit rate). Formally bounded by Lean 4 theorems `lookup_probes_O_L_div_B` and `lookup_probes_lt_token_len`.

## 4. `[NOT PROMISING]` No-CoW Eager Beam Cloning (`no_cow_eager_clone`)
- **Idea:** When forking a prompt into `beam_width` parallel beams, eagerly deep-copy all KV blocks so each beam owns private mutable physical blocks.
- **Why it breaks (`breaks_at`: `beam_width >= 2` on prompts with $L \ge 512$ tokens):** Physical KV memory scales linearly as $W \times \lceil L/B \rceil$, exhausting HBM before decoding even diverges.
- **Verified metrics (8 prompts × beam=8, $L=1030$, 32 decode steps):** `no_cow_eager_clone` consumes `4,288` peak physical blocks (`1.00x` dedup) vs `704` peak physical blocks (`6.09x` dedup) for `vllm_apc_block_hash` with just `56` Copy-on-Write tail-block copies (`8 prompts × 7 forked beams`) and `0` reader corruptions.
