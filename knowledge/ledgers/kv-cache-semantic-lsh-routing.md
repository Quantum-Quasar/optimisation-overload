# Ledger: Cross-Request Semantic KV-Cache Routing & Locality-Aware Load Balancing
- **Directory:** `kv-cache-semantic-lsh-routing/`
- **Audit Section(s):** `Sec 4.5 / Sec 6.5`
- **Verification Contract:** `python3 kv-cache-semantic-lsh-routing/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `LocalityAware-Po2C-LB` | `[PROMISING]` | `80.9%` global hit rate (`3.51x` prefill reduction vs RoundRobin), `46.80 ms` p99 TTFT (`13.81x` lower than Greedy), `18.10 ms` mean TTFT | Yes (exact KV capacity + TTFT crossover) | Top-4 MinHash LSH candidates + Po2C effective-TTFT water-filling spills hot prefixes only when queue wait exceeds miss penalty |
| `Semantic-LSH-ConsistentHash` | `[PROMISING]` | `75.4%` global hit rate (`+2.4 pp` vs ExactHash), `15.84 ms` mean TTFT (lowest), `1.39x` max/mean load skew across 128 replicas | Yes (exact bounded-load cap) | MinHash LSH coalesces semantic prompt variants onto bounded-load consistent-hash ring |
| `RoundRobin-PrefixBlind` | `[NOT PROMISING]` | `33.1%` hit rate, `51,400` prefill blocks (`3.51x` overhead), `31.99 ms` mean TTFT | Yes | Uniformly dilutes prefix frequency by $1/R$ across 128 replicas |
| `Greedy-ExactHash-NoCap` | `[NOT PROMISING]` | `646.40 ms` p99 TTFT (`13.81x` blowup), `127.39 ms` mean TTFT, `11.63x` max/mean load skew | Yes | Unbounded hashing serializes Zipfian hot prefixes on single primary replicas |
| `ExactHash-BoundedLoad` | `[NOT PROMISING]` | `73.0%` hit rate, `20,764` prefill blocks, `85.91 ms` p99 TTFT | Yes | Sensitive to 4-block variant/paraphrase jitter, fracturing semantic clusters across replicas |

## Reusable Verified Primitives (For Other Problems)
- **MinHash Semantic Prefix LSH (`semantic_lsh_signature`, Lean: `lsh_shared_chunks_monotone`)**: Fast $O(L \cdot B)$ deterministic LSH over KV block IDs that collapses near-duplicate RAG/agentic prompt variants into shared routing buckets.
- **Effective-TTFT Spillover Water-Filler (`LocalityAware-Po2C-LB`, Lean: `spill_crossover_optimality`, `po2c_min_selection_bound`)**: Exact queueing-vs-prefill crossover rule $w_2 + (t_{\text{miss}} - t_{\text{hit}}) < w_1$ reusable in disaggregated P/D routing and multi-tier CXL KV pools.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `RoundRobin-PrefixBlind` — Stateless round-robin dispatch across all 128 serving replicas.
  - **`breaks_at`:** Fleet sizes $R \ge 32$ with finite per-replica KV caches (`33.1%` hit rate at $R=128$, `3.51x` prefill compute penalty vs `LocalityAware-Po2C-LB`).
  - **`salvage`:** Ideal load balance (`1.01x` max/mean) serves as the theoretical floor for queue skew.
  - **`closeness`:** Viable only when workloads have zero cross-request prefix sharing or global shared RDMA/CXL KV memory makes all replicas cache-equivalent.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Greedy-ExactHash-NoCap` — Routing every request deterministically to `hash(prefix) % R` without load capping or spillover.
  - **`breaks_at`:** Zipfian skew $\alpha \ge 1.1$ at moderate-to-high fleet utilization (`2,200 RPS` on 128 replicas -> `11.63x` load skew, `646.40 ms` p99 TTFT).
  - **`salvage`:** Single-replica affinity maximizes cache warmth (`80.7%` hit rate) when traffic is low or uniform.
  - **`closeness`:** Works only under uniform prefix popularity ($\alpha \approx 0$) or heavily over-provisioned fleets ($< 20\%$ utilization).
- **`kind`:** `gap`
  - **`strategy`:** `ExactHash-BoundedLoad` — Full-prefix exact hashing with bounded-load consistent hashing.
  - **`breaks_at`:** Multi-tenant RAG/agentic prompts with $\ge 10\%$ wrapper/paraphrase jitter (`4` variant blocks out of `28`), fracturing hit rate (`73.0%` vs `75.4%–80.9%`) and raising p99 TTFT (`85.91 ms` vs `46.80 ms`).
  - **`salvage`:** Bounded-load consistent hash ring (`cap = ceil((1 + eps) * avg_load)`) directly transfers to `Semantic-LSH-ConsistentHash`.
  - **`closeness`:** Sufficient only for byte-identical static system prompts with zero template variation.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LocalityAware-Po2C-LB` to hierarchical multi-level LSH (system prompt L1 + RAG document L2) with RDMA KV block migration.
- [ ] Co-design semantic LSH routing with disaggregated prefill/decode pools where prefill nodes advertise live Bloom filters of cached block IDs.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / 6.5:** `[Empirical Note — Promising]` MinHash semantic LSH routing paired with Po2C effective-TTFT water-filling (`kv-cache-semantic-lsh-routing/`) achieves `80.9%` global prefix hit rate across 128 replicas (`3.51x` prefill compute reduction vs round-robin) while cutting p99 TTFT `13.81x` (`646.40 -> 46.80 ms`) vs unbounded exact hashing.
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` Prefix-blind round-robin (`33.1%` hit rate), unbounded exact-hash routing (`646.40 ms` p99 hotspot blowup), and variant-sensitive exact hashing (`73.0%` hit rate) are falsified on 128-replica Zipfian RAG workloads.
