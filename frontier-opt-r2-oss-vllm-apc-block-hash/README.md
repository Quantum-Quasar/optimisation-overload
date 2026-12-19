# vLLM Chained Content-Addressed Block Hashing & CoW Paged KV Deduplication

Extracted from [`vllm-project/vllm`](https://github.com/vllm-project/vllm) (commit `e35ab41`):
- `vllm/v1/core/kv_cache_utils.py`: `NONE_HASH` (`"vllm-none-hash"`), `KVCacheBlock`, and `hash_block_tokens(hash_fn, parent_block_hash, curr_block_token_ids, extra_keys)`.
- `vllm/v1/core/block_pool.py`: `BlockPool.get_cached_block`, `cache_full_blocks`, `touch`, `is_block_writable` (`ref_cnt == 1 and block_hash is None`), and `free_blocks` (unhashed blocks prepended for LIFO reuse; hashed blocks appended for O(1) LRU eviction).

## Algorithm Overview

1. **Chained Content-Addressed Block Hashing ($H_i = \text{Hash}(H_{i-1} \parallel \text{tokens}_i \parallel \text{extra})$):**
   Because causal self-attention makes block $i$'s KV cache a deterministic function of the full token prefix $(b_0, \dots, b_i)$, chaining each block's hash with its parent's hash (`NONE_HASH` at $i=0$) uniquely identifies the causal KV state. Prefix matching stops at the first cache miss in **$O(L/B)$** hash-table probes (1 probe per $B$-token block).
2. **Copy-on-Write (CoW) Reference-Counted Paged KV Pool:**
   Forked sequences (beam search, best-of-$N$) share physical blocks in $O(1)$ by incrementing `ref_cnt` via `touch()`. A block is mutable only when `ref_cnt == 1` and `block_hash is None`. Appending to a shared partial tail block (`ref_cnt > 1`) allocates a fresh physical block, copies the tail prefix, and decrements the shared block's `ref_cnt`, preserving strict reader isolation.
3. **O(1) Doubly-Linked / OrderedDict LRU Eviction:**
   Unreferenced unhashed blocks are evicted before cached blocks; unreferenced cached blocks are evicted in FIFO/LRU order only under memory pressure.

## Verified Headline Metrics (`python3 sim.py`)

### Multi-Tenant System-Prompt Serving (64 requests, 4 tenants, 1024–2048 tok prompts, $B=16$)

| Policy | Cache Hit Rate | Eliminated Prefill FLOPs | Peak Physical / Logical Blocks | KV Memory Dedup | Lookup Probes | Causal Corruptions |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_apc_dense` | 0.0% | 0.0% | 1614 / 1614 | 1.00× | 0 | 0 |
| `vllm_apc_block_hash` | **83.1%** | **82.9%** | **558 / 1614** | **2.89×** | **5,344** | **0** |
| `naive_trie_lookup` | 83.1% | 82.9% | 558 / 1614 | 2.89× | 101,600 (19.0×) | 0 |
| `unchained_block_hash` | 83.1% | 82.9% | 558 / 1614 | 2.89× | 5,344 | **1 (corrupt)** |

### Beam Search Forking (8 prompts × beam=8, $L=1030$, 32 decode steps, $B=16$)

| Policy | Peak Physical / Logical Blocks | KV Memory Dedup | CoW Tail Copies | Reader Corruptions | Eliminated Prefill FLOPs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vllm_apc_block_hash` | **704 / 4288** | **6.09×** | 56 | **0** | **87.5%** |
| `no_cow_eager_clone` | 4288 / 4288 | 1.00× | 0 | 0 | 87.5% |

## Formal Lean 4 Proofs (`proofs.lean`)

10 pure Lean 4 (`Init` only — **0 `Mathlib`**, **0 `sorry`**, **0 custom `axiom`s**) theorems in namespace `VllmApcBlockHash`:
1. `chained_hash_step_deterministic` — Equal parent hash and equal token block yield identical chained hash.
2. `chained_hash_prefix_injective` — Under a collision-resistant step hash, equal chained hashes imply identical full block prefixes (structural induction).
3. `unchained_hash_causal_collision_witness` — Formal counterexample showing unchained per-block hashing collides across distinct causal prefixes.
4. `cow_isolation_preserves_reader` — CoW mutation of a shared block (`ref_cnt > 1`) allocates a fresh physical block and leaves every reader's KV content untouched.
5. `cow_writer_observes_new_value` — Writer's updated block table observes the mutated KV state immediately.
6. `cow_refcount_conservation` — CoW decrements the old block's `ref_cnt` by 1 and initializes the fresh block with `ref_cnt = 1`, conserving total reference count.
7. `lookup_probes_O_L_div_B` — Prefix lookup probes are strictly bounded by $L / B$.
8. `lookup_probes_lt_token_len` — For $B \ge 2$ and $L \ge 1$, block-hash probes are strictly fewer than token-trie length $L$.
9. `kv_dedup_memory_savings` — Sharing $P$ prefix blocks across $W$ concurrent beams saves $(W - 1) P$ physical KV blocks.
10. `prefill_flop_elimination_bound` — Caching $H \le L$ prefix tokens eliminates $H \cdot c_{\text{tok}}$ prefill FLOPs.

## Reproduction Commands

```bash
# 1. Verify all 10 Lean 4 Init theorems
/home/spark/.elan/bin/lean proofs.lean

# 2. Run simulator benchmarks
python3 sim.py

# 3. Run full verification suite (exits 0)
python3 verify.py

# 4. Run pytest suite (7 tests)
python3 -m pytest -q
```
