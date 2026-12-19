# `alltoall-nvlink-ib-hierarchical-ep` (`HierEP-AllToAll`)

Two-level NVLink (`900 GB/s`) + InfiniBand (`50 GB/s`) hierarchical All-to-All for MoE Expert Parallelism (DeepEP-style): combines **node-limited top-`M` routing**, **node-local token deduplication**, **rail-striped 8-GPU IB dispatch**, and **chunked NVLink-IB pipeline overlap**.

## Formal Lean 4 Proof Corpus (`proofs.lean`)

**11 theorems** machine-checked in pure Lean 4 `Init` (zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `dedup_ib_msgs_le_min` — Deduplicated IB messages per token `m ≤ min(k, N_nodes)`.
2. `node_limited_routing_bound` — Under top-`M` node limit, `m ≤ min(min(k, M), N_nodes)` and `m * S ≤ M * S ≤ k * S`.
3. `dedup_traffic_reduction_factor_bound` — Reduction factor satisfies `1 ≤ k / m ≤ k` and `m * S ≤ k * S`.
4. `node_limited_deepseek_2x_guarantee` — DeepSeek-V3 regime (`k = 8, M = 4`) guarantees `≥ 2x` IB volume reduction.
5. `nvlink_ib_bw_asymmetry_fanout_hidden` — `18x` BW ratio (`900` vs `50 GB/s`) ensures NVLink fan-out time `<` IB time whenever `k < 18 * m`.
6. `flat_vs_hier_latency_crossover` — Exact large-batch crossover where `HierEP` strictly beats Flat All-to-All.
7. `small_batch_flat_beats_hier` — Converse small-batch regime inversion where Flat beats `HierEP`.
8. `pipeline_overlap_strictly_beats_sequential` — `C ≥ 2` chunked NVLink-IB pipelining strictly beats sequential two-stage execution.
9. `pipeline_overlap_mono_chunks` — Pipelined latency is monotonically non-increasing in chunk count `C`.
10. `leader_bottleneck_8x_rail_striped` — Single-leader GPU IB aggregation incurs `8x` serialization vs rail-striped 8-GPU dispatch.
11. `hierep_strictly_dominates_naive_twohop` — `HierEP-AllToAll` strictly dominates Naive Two-Hop whenever `m < k`, `C ≥ 2`, `T_nv > 0`.

## Verified Metrics (`sim.py` / `verify.py`)

Workload: `T = 4096` tokens/GPU, `H = 7168` BF16 (`14.336 KB`/token), `k = 8`, node-limit `M = 4`, pipeline chunks `C = 4`, `8` GPUs/node (`NVLink = 900 GB/s`, `IB = 50 GB/s`, `alpha_nv = 1.5 us`, `alpha_ib = 5.0 us`), fixed seed `20261218`.

| EP GPUs | Nodes | Flat IB (MB) | HierEP IB (MB) | IB Reduction | Flat (us) | Naive Two-Hop (us) | HierEP (us) | Speedup vs Flat | Speedup vs Naive2H |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 8 | 411.6 | 191.3 | 2.15x | 16474.6 | 18568.4 | 7926.5 | 2.08x | 2.34x |
| 128 | 16 | 441.5 | 204.2 | 2.16x | 17669.7 | 19763.5 | 8442.6 | 2.09x | 2.34x |
| 256 | 32 | 455.5 | 211.6 | 2.15x | 18230.5 | 20324.3 | 8739.1 | 2.09x | 2.33x |
| 512 | 64 | 462.1 | 215.0 | 2.15x | 18493.7 | 20587.5 | 8873.9 | 2.08x | 2.32x |
| 1024 | 128 | 466.0 | 217.4 | 2.14x | 18649.7 | 20743.5 | 8970.2 | 2.08x | 2.31x |

See `graveyard.md` for 4 quantitatively verified failure modes (small-batch decode inversion at `T = 1`, unconstrained dedup collapse to `1.024x` at `EP = 1024`, single-leader `8.0x` NIC bottleneck, and Naive Two-Hop `+11.49%` regression).

## Reproduction

```bash
/home/spark/.elan/bin/lean alltoall-nvlink-ib-hierarchical-ep/proofs.lean
python3 alltoall-nvlink-ib-hierarchical-ep/verify.py
python3 -m pytest -q alltoall-nvlink-ib-hierarchical-ep/test_hierep.py
```
