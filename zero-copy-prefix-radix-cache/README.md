# `zero-copy-prefix-radix-cache` (Wave 18)

Investigating RadixAttention / SGLang-style zero-copy prefix-tree KV caching under multi-tenant noisy-neighbor contention, varying KV page granularity (`16..256` tokens), global mutex contention vs sharded lock-free trees, and flat-hash partial-prefix misses.

## Problem Statement & Architecture

In multi-tenant LLM serving (4× H100-SXM5 TP=4, 70B GQA FP16), zero-copy prefix KV caching eliminates redundant prefill compute across shared system prompts, RAG documents, and multi-turn tool chains. However, naive RadixAttention deployments fail along three orthogonal axes:
1. **Noisy-Neighbor Global LRU Thrashing:** A single tenant streaming unique, non-repeating prompts evicts compliant tenants' hot shared system prompts under global LRU.
2. **Global Mutex Contention:** Protecting the radix tree, refcounts, and LRU eviction list behind a single global lock saturates at high QPS, causing queueing stalls that invert prefix-caching speedup below full recompute (`< 1.0x`).
3. **Page Granularity Trade-off (`16..256` tokens):** Tiny pages (`P = 16`) inflate PagedAttention block-table/radix indirection latency, while coarse pages (`P = 256`) waste up to `P - 1 = 255` token slots per branch leaf (`32.3%` internal fragmentation), shrinking effective cache capacity.

We introduce **`TenantGuard-RadixKV`**, combining:
- **Sharded lock-free prefix radix tree (`S = 16` shards + RCU read traversal):** Eliminates global mutex serialization (`rho <= 0.014` up to `300 QPS`).
- **Tenant-fair min-quota pinning:** Enforces $\sum_t Q_{\min}(t) \le M_{\text{total}}$ and restricts eviction victims strictly to over-quota tenants (or self-eviction), guaranteeing `0` victim evictions and `100.0%` system-prompt survival.
- **Copy-on-Write (CoW) page splitting with optimal page size $P^* = 32$:** Captures arbitrary-offset partial prefix overlaps with exact zero-copy token-prefix & causal KV digest parity (`0` mismatches) while sitting at the fragmentation/metadata Pareto knee.

## Headline Quantitative Results (4× H100-SXM5 TP=4, 70B GQA, `seed=42`)

### 1. Main 4-Way Multi-Tenant Comparison (`P* = 32`, `QPS = 180`, `noisy = 45%`, `8192`-token pool)

| Policy | Compliant Hit Rate | Sys-Prompt Survival | Victim Evictions | Frag. (%) | Lock Wait (ms) | Compliant TTFT (ms) | Speedup vs No Cache | Parity Mismatches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Prefix Cache** | 0.0% | 0.0% | 0 | 0.7% | 0.00 | 37.68 | 1.00× | 0 |
| **Global-Lock Radix + LRU** | 49.5% | 72.6% | 1,589 | 2.2% | 20.65 | 41.07 | **0.92× (inversion)** | 0 |
| **Flat Hash (`B = 256`)** | 24.7% | 52.1% | 3,096 | 0.0% | 2.25 | 31.33 | 1.20× | 0 |
| **`TenantGuard-RadixKV` (`P*=32, S=16`)** | **74.9%** | **100.0%** | **0** | **5.6%** | **0.76** | **12.32** | **3.06×** | **0** |

### 2. Page Granularity Sweep (`TenantGuard-RadixKV`, `16..256` tokens)

| Page Size $P$ | Compliant Hit Rate | Internal Fragmentation | Compliant TTFT (ms) | Speedup vs No Cache | Notes |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 16 | 74.6% | 3.5% | 13.19 | 2.86× | Higher block-table/radix indirection overhead |
| **32 ($P^*$)** | **74.9%** | **5.6%** | **12.32** | **3.06×** | **Strict Pareto optimum** |
| 64 | 73.7% | 12.3% | 12.40 | 3.04× | Near-optimal, 2.2× more fragmentation |
| 128 | 72.4% | 14.9% | 12.66 | 2.98× | Capacity erosion begins |
| **256** | **65.1%** | **32.3%** | **15.12** | **2.49×** | **`[NOT PROMISING]` fragmentation wall (`> 25%`)** |

### 3. Machine-Checked Lean 4 Proofs (`proofs.lean`)

Pure Lean 4 `Init` only (0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s) — **9 verified theorems**:
- `prefix_sharing_kv_memory_conservation` (+ helper `unsharedTokens_eq`)
- `zero_copy_prefix_exact_parity`
- `tenant_min_quota_isolation_bound`
- `global_lru_thrashing_eviction_cliff`
- `page_size_internal_fragmentation_bound`
- `ttft_speedup_dominance_under_hit_rate`
- `global_lock_contention_speedup_inversion`
- `sharded_tree_contention_reduction`

## Reproduction Commands

```bash
$HOME/.elan/bin/lean zero-copy-prefix-radix-cache/proofs.lean
python3 zero-copy-prefix-radix-cache/verify.py
python3 -m pytest zero-copy-prefix-radix-cache/
```
