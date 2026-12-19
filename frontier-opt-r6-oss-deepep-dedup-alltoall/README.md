# DeepEP Hierarchical Node-Deduplicated All-to-All MoE Dispatch & Combine

**OSS Source Extracted:** [`deepseek-ai/DeepEP`](https://github.com/deepseek-ai/DeepEP) — specifically the V2 two-level hybrid EP communication kernels (`deep_ep/include/deep_ep/impls/ep/hybrid_dispatch.cuh` and `deep_ep/include/deep_ep/impls/ep/hybrid_combine.cuh`, dispatched via `csrc/kernels/ep/dispatch.hpp` and `csrc/kernels/ep/combine.hpp` over NCCL Gin `ncclTeamTagRail` + `ncclTeamTagLsa`).

## Algorithmic Insight

In large-scale Mixture-of-Experts (MoE) clusters (e.g., 8 nodes × 8 Hopper GPUs = 64 GPUs, `E = 256` experts, `top-k = 8`), intra-node NVLink bandwidth (`450 GB/s` unidirectional / `900 GB/s` bidirectional) exceeds per-GPU inter-node InfiniBand/RDMA bandwidth (`50 GB/s` on 400 Gbps NDR IB) by **`9×–18×`**.

Naive flat All-to-All sends a separate copy of a token over slow inter-node IB to every remote GPU holding one of its `k` routed experts — transmitting duplicate copies across the same inter-node rail whenever two or more experts land on the same remote node.

**DeepEP Two-Level Node-Deduplicated Dispatch & Combine** eliminates redundant inter-node IB traffic symmetrically in both directions:
1. **Scale-Out RDMA Dispatch (`ncclTeamTagRail`):** Deduplicate each token's destination node set `U_t`; transmit the token **at most once** per remote node over IB/RDMA to the matching local-rank rail peer.
2. **Scale-Up NVLink Fan-Out (`ncclTeamTagLsa`):** Forward warps on each destination node copy the single received token over fast intra-node NVLink to every local GPU holding a selected expert.
3. **Scale-Up NVLink Pre-Reduction (`hybrid_combine.cuh`):** After local expert GEMMs complete, weighted expert outputs for token `t` on the same node are summed locally over NVLink into a single partial vector.
4. **Scale-Out RDMA Return:** Each remote node returns **one** pre-reduced partial vector over IB/RDMA to the source rank, preserving exact mathematical equivalence to flat `k`-way combine.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`), verified via `/home/spark/.elan/bin/lean proofs.lean` (**13 main theorems**, 20 total `theorem` declarations):

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `dedup_mem_iff` | Exact destination-node reachability (`n ∈ dedupNodes xs ↔ n ∈ xs`, zero dropped experts) |
| 2 | `dedup_count_le_len` | Deduplicated inter-node send count `≤ k` |
| 3 | `dedup_count_le_num_nodes` | Deduplicated inter-node send count `≤ N_nodes` |
| 4 | `dedup_count_le_min_k_N` | Combined upper bound: `≤ min(k, N_nodes)` |
| 5 | `strict_ib_savings_on_shared_node` | Strict inter-node savings (`< k`) whenever any two routed experts share a node |
| 6 | `pigeonhole_strict_savings` | Pigeonhole guarantee: whenever `N_nodes < k`, deduplication strictly beats flat All-to-All |
| 7 | `max_dedup_factor_bound` | Maximum deduplication factor bounded by `min(k, G_node)` (`k ≤ d * min(k, G_node)`) |
| 8 | `combine_reduction_equivalence` | Exact combine equivalence: node-grouped NVLink pre-reduction + RDMA sum equals flat `k`-way sum |
| 9 | `weighted_combine_equivalence` | Exact weighted MoE combine equivalence under router gate weights `w_i` |
| 10 | `nvlink_ib_latency_dominance` | Exact bandwidth-ratio latency wall: two-level beats flat iff `(k - d) * B_nvlink > k * B_ib` |
| 11 | `realistic_nvlink_ratio_strict_speedup` | When `B_nvlink ≥ 5 * B_ib` and dedup `≥ 25%`, two-level strictly beats flat even without overlap |
| 12 | `batch_ib_bytes_le` | Batch-level total inter-node IB bytes never exceed flat All-to-All |
| 13 | `node_limited_routing_strict_ib_cap` | DeepSeek-V3 `M`-node-limited routing (`M < k`) strictly caps per-token IB bytes below flat `k` |

## Verified Benchmark Results (`sim.py`)

8-node × 8-GPU (64-GPU) cluster, `E = 256` experts (`4/GPU`), `k = 8`, `H = 7168`, BF16 (`16,384` tokens = `256` tokens/GPU), `B_ib = 50 GB/s`, `B_nvlink = 450 GB/s` (conservative zero-overlap latency model):

- **Exact Functional Parity:** `delivery_exact = True` (bit-identical token delivery to every `(token, expert)` pair), FP64 combine `max_abs_diff = 8.882e-16` (`< 1e-12`).

| Routing Regime | Flat IB Sends/Tok | DeepEP Dedup IB/Tok | IB Traffic Reduction | Flat Latency (µs) | DeepEP Latency (µs) | End-to-End Speedup | All-Node Broadcast Inflation | Dispatch-Only Dedup Reduction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | 6.712 | 4.629 | **1.45×** | 997.3 | 803.5 | **1.24×** | 1.51× | 1.18× |
| `zipf_clustered` | 6.291 | 3.324 | **1.89×** | 935.6 | 605.2 | **1.55×** | 2.11× | 1.31× |
| `node_limited_M4` (DeepSeek-V3) | 6.423 | 3.180 | **2.02×** | 954.9 | 586.1 | **1.63×** | 2.20× | 1.34× |
| `node_limited_M3` | 6.263 | 2.534 | **2.47×** | 931.4 | 488.5 | **1.91×** | 2.76× | 1.42× |
| `node_limited_M2` | 5.884 | 1.739 | **3.38×** | 875.8 | 365.9 | **2.39×** | 4.03× | 1.54× |
| `PCIe-only ablation (M=4, 32 GB/s)` | 6.423 | 3.180 | 2.02× | 954.9 | 1956.0 | **0.49×** *(regression)* | — | — |

*(Note: Even when giving naive flat All-to-All per-GPU deduplication, DeepEP delivers **`2.02×–3.38×`** inter-node IB traffic reduction under `M = 4..2` node-limited routing, and **`2.20×–4.03×`** vs unconditional per-node broadcast / un-deduplicated flat routing.)*

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r6-oss-deepep-dedup-alltoall/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r6-oss-deepep-dedup-alltoall/sim.py
PYTHONDONTWRITEBYTECODE=1 python3 frontier-opt-r6-oss-deepep-dedup-alltoall/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache frontier-opt-r6-oss-deepep-dedup-alltoall/
```
