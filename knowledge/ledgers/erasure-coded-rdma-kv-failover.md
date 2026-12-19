# Ledger: Erasure-Coded RDMA KV-Cache Durability & Instant Stateless-Decode Failover
- **Directory:** `erasure-coded-rdma-kv-failover/`
- **Audit Section(s):** `Wave 28 — Disaggregated KV-Cache Durability & Sub-Millisecond Failover`
- **Verification Contract:** `python3 erasure-coded-rdma-kv-failover/verify.py` (`PASS`)
- **Last Updated:** Wave 28 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RS-RDMA-StripeKV`** (Systematic Cauchy RS(8,2) over $\text{GF}(2^8)$ + Async Layer-Wise One-Sided RDMA Write Pipeline) | `[PROMISING]` | **2.40x** storage reduction (`1.25x` vs `3.00x`) and **8.00x** RDMA parity write reduction (`0.25x` vs `2.00x`) vs 3x replication while tolerating any `2` simultaneous node failures; `3.95 us` per-layer parity write 100% hidden behind `240 us` decode compute | **Yes** (`0` byte mismatches across all `55` exhaustive 1- and 2-failure patterns; 11 Lean 4 theorems) | Exact MDS barrier at $f \ge 3$ simultaneous shard failures per stripe (`rs_mds_erasure_limit_barrier`) |
| **`InstantFailover-DecodeRouter`** (Parallel $k$-Way RDMA Scatter-Gather + Layer-0 Streaming Failover) | `[PROMISING]` | Sub-ms decode resume at `8K` (**`0.244 ms`**) and `32K` (**`0.833 ms`**) with **`0` recomputed prefill tokens**; **`21,895.6x`** faster than F1 Recomputation (`18,236.1 ms`) and **`195.8x`** faster than F3 Serial Rebuild (`163.10 ms`) at 32K | **Yes** (bit-exact FP16/FP8 tensor recovery + exact analytical RDMA model) | Single 800G NIC layer-0 resume exceeds `1.0 ms` above ~40K context (`1.618 ms` at 64K, `3.189 ms` at 128K), requiring dual-rail 1.6T NICs or TP=2 sharding for sub-ms at 64K+ |
| **Stateless Recomputation Failover** (F1) | `[NOT PROMISING]` | `18,236.1 ms` (`18.24 s`) recomputation storm at 32K (`2,097,152` tokens) and `72,944.5 ms` at 128K (`21,895.6x`–`22,874.0x` slower) | Yes | Serializes $S \cdot L_{\text{ctx}}$ recomputation onto prefill pool (`recomputation_storm_queue_amplification`) |
| **Naive 3x Full KV-Cache Replication** (F2) | `[NOT PROMISING]` | `3.00x` HBM/DRAM storage (`2.40x` worse than RS(8,2)) and `2.00x` extra RDMA writes (`8.00x` worse than RS(8,2)) | Yes | Strictly dominated by MDS RS$(k, m)$ for all $k \ge 2$ (`rs_mds_storage_overhead_beats_replication`) |
| **Unpipelined Serial Full-Context RS Rebuild** (F3) | `[NOT PROMISING]` | Breaks `1.0 ms` failover budget at `context >= 128` tokens; stalls `42.01 ms` (8K), `163.10 ms` (32K), `647.45 ms` (128K) (`172.3x`–`203.0x` slower) | Yes | $L$-fold stop-the-world stall + $k$-fold serial RTT (`layerwise_failover_resume_dominates_stop_the_world`) |

## Reusable Verified Primitives (For Other Problems)
- **`SystematicCauchyRS` (`erasure-coded-rdma-kv-failover/simulator.py`)**: Pure Python + NumPy bit-exact $\text{GF}(2^8)$ Systematic Cauchy RS$(k, m)$ encoder/decoder (`0x11d` primitive polynomial, Gauss-Jordan inversion) verified with `0` byte mismatches across all `55` RS$(8,2)$ erasure patterns.
- **`rs_mds_storage_overhead_beats_replication` & `rs_parity_write_bandwidth_beats_replication` (`erasure-coded-rdma-kv-failover/proofs.lean`)**: Machine-checked MDS storage and write-bandwidth dominance bounds over $(m+1)$-way replication for any $k \ge 2, m \ge 1$.
- **`layerwise_failover_resume_dominates_stop_the_world` (`erasure-coded-rdma-kv-failover/proofs.lean`)**: Machine-checked $L$-fold latency reduction certificate for layer-0 streaming failover vs full-context stop-the-world rebuild.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Stateless recomputation failover (storing zero redundant KV copies and re-prefilling all affected sessions on the prefill pool after a decode-node failure).
  - **`breaks_at`:** Single decode-node failure hosting $S = 64$ active 32K-context sessions dumps `2,097,152` prefill tokens onto the prefill pool (`18,236.1 ms` tail stall, `21,895.6x` slower than `InstantFailover-DecodeRouter`).
  - **`salvage`:** Remains viable only for short-context (`<1K` tokens), low-concurrency workloads where prefill takes `<10 ms`.
  - **`closeness`:** Requires `>100x` overprovisioned idle prefill capacity or sub-1K context lengths.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Naive 3x full KV-cache replication (triple-mirroring every KV page across 3 decode nodes to tolerate $m=2$ failures).
  - **`breaks_at`:** For any $k \ge 2$ data stripes, 3x replication consumes `3.00x` HBM/DRAM capacity (`2.40x` higher than RS(8,2) `1.25x`) and `2.00x` extra RDMA writes (`8.00x` higher than RS(8,2) `0.25x`).
  - **`salvage`:** Zero-CPU-decode copy semantics remain useful only for tiny metadata tables (`<10 MB`) or $k=1$ single-node setups.
  - **`closeness`:** Only competitive when cluster pool size is `<4` nodes (cannot form an RS$(k, m)$ stripe with $k \ge 4$).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Unpipelined serial full-context RS reconstruction (fetching $k$ shards serially across all $L=80$ layers before resuming decode).
  - **`breaks_at`:** Exceeds the `1.0 ms` sub-millisecond failover budget at `context >= 128` tokens (`1.60 ms` from serial RTT alone across 80 layers), reaching `163.10 ms` at 32K (`195.8x` slower than layer-0 streaming).
  - **`salvage`:** The underlying RS$(8,2)$ codec is bit-exact and fully reusable once paired with parallel scatter-gather RDMA READs and layer-0 streaming (`InstantFailover-DecodeRouter`).
  - **`closeness`:** Only tolerable for offline batch jobs with `>200 ms` pause budgets.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `RS-RDMA-StripeKV` with dual-rail 1.6T NICs / TP=2 sharded layer-0 scatter-gather to push sub-millisecond failover past `64K`–`128K` contexts.
- [ ] Compose `RS-RDMA-StripeKV` with `process-reward-mcts-kv-sharing/` to RS-protect shared MCTS radix-tree ancestor blocks across disaggregated pools.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 28 (Disaggregated KV-Cache Durability & Failover):** `[Empirical Note — Promising]` `RS-RDMA-StripeKV` + `InstantFailover-DecodeRouter` delivers bit-exact RS$(8,2)$ KV durability (`0` byte mismatches across all `55` 1- and 2-failure patterns, `2.40x` storage and `8.00x` write savings vs 3x replication, `3.95 us` hidden parity writes) and sub-ms failover (`0.244 ms` at 8K, `0.833 ms` at 32K, `21,895.6x` faster than F1 recomputation with `0` recomputed tokens; 11 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Stateless recomputation triggers `18.24 s` storms, 3x replication wastes `2.40x` HBM/`8.0x` RDMA writes, and serial stop-the-world RS breaks `1.0 ms` at `context >= 128`.
