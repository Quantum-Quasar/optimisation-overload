# `kv-cache-semantic-lsh-routing/`

Cross-request semantic KV-cache routing & locality-aware load balancing across 128 serving replicas maximizing global prefix hit rate under Zipfian multi-tenant RAG/agentic traffic.

## Problem Statement
Large-scale LLM serving fleets (100+ replicas) face a fundamental tension:
- **Prefix-blind load balancing** (`RoundRobin-PrefixBlind`) balances queue load (`1.01x` max/mean) but scatters shared prefixes across all 128 replicas, collapsing global prefix hit rate to `33.1%`.
- **Unbounded exact prefix hashing** (`Greedy-ExactHash-NoCap`) achieves high hit rate (`80.7%`) but triggers severe Zipfian hotspots (`11.63x` max/mean load skew, `646.40 ms` p99 TTFT).
- **Exact full-prefix hashing with bounded load** (`ExactHash-BoundedLoad`) caps skew (`1.39x`) but fractures near-duplicate semantic prompts (shared RAG context with minor wrapper/paraphrase variations) across distinct replicas (`73.0%` hit rate).

## Novel Algorithms
1. **`Semantic-LSH-ConsistentHash`**: Computes a deterministic MinHash LSH signature invariant to minor variant/paraphrase blocks and routes onto a bounded-load consistent-hash ring (`cap = ceil(1.35 * avg_load)`), achieving `75.4%` hit rate, lowest mean TTFT (`15.84 ms`), and tight `1.39x` max/mean load skew.
2. **`LocalityAware-Po2C-LB`**: Combines top-4 semantic LSH ring candidates with Power-of-Two-Choices effective-TTFT water-filling (`queue_wait + uncached_blocks * block_prefill_ms`), achieving the highest global prefix hit rate (`80.9%`, `3.51x` prefill compute reduction vs RoundRobin) and lowest p99 TTFT (`46.80 ms`, `13.81x` better than Greedy).

## Headline Results (`R=128` Replicas, 2,400 Requests, Zipf `alpha=1.25`, Seed 42)
| Policy | Global Hit Rate | Prefill Blocks | Mean TTFT | p99 TTFT | Max/Mean Load |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `LocalityAware-Po2C-LB` | **80.9%** | **14,660** | 18.10 ms | **46.80 ms** | 7.04x |
| `Semantic-LSH-ConsistentHash` | **75.4%** | 18,916 | **15.84 ms** | 69.82 ms | **1.39x** |
| `ExactHash-BoundedLoad` | 73.0% | 20,764 | 17.96 ms | 85.91 ms | 1.39x |
| `Greedy-ExactHash-NoCap` | 80.7% | 14,828 | 127.39 ms | 646.40 ms | 11.63x |
| `RoundRobin-PrefixBlind` | 33.1% | 51,400 | 31.99 ms | 46.80 ms | 1.01x |

## Reproduction
```bash
/usr/bin/lean kv-cache-semantic-lsh-routing/proofs.lean
python3 kv-cache-semantic-lsh-routing/verify.py
pytest -q kv-cache-semantic-lsh-routing/
```
