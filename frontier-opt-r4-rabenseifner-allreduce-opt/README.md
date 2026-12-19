# `frontier-opt-r4-rabenseifner-allreduce-opt`: Rabenseifner Recursive Halving-Doubling AllReduce

## Technical Overview

Ring AllReduce is bandwidth-optimal (`2 * ((P - 1)/P) * M` bytes/rank) but pays linear **$O(P)$ startup latency** (`2(P - 1)` sequential hops). At `P = 1024` GPUs, Ring executes **`2,046` hops** (`8.18 ms` of pure latency overhead at `alpha = 4 us`), bottlenecking small- and medium-tensor collectives (LayerNorm/router gradients, MoE gates, FSDP buckets).

**Rabenseifner Recursive Halving-Doubling AllReduce** decomposes AllReduce into two `log2(P)`-step XOR-paired phases:
1. **Reduce-Scatter via Recursive Halving (`log2(P)` steps):** At step `s`, rank `r` pairs with `r ^ (1 << (k - 1 - s))` and exchanges/reduces half of its active interval (`M/2, M/4, ..., M/P`). Total volume is the exact geometric sum $\sum_{j=0}^{k-1} M / 2^{j+1} = M \cdot (P - 1) / P$.
2. **AllGather via Recursive Doubling (`log2(P)` steps):** At step `s`, rank `r` pairs with `r ^ (1 << s)` and doubles its gathered slice (`M/P, 2M/P, ..., M/2`). Total volume is again $M \cdot (P - 1) / P$.

Result: **exact `2 * ((P - 1)/P) * M` bandwidth optimality** (`1.000x` vs Ring) while slashing latency hops from `2(P - 1)` to **`2 * log2(P)`** — eliminating **`2,026` redundant hops** (`2046 -> 20`, **102.3x** reduction) at `P = 1024` GPUs.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

12 machine-checked theorems in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `pow2_pos` | `0 < 2 ^ k` for all `k` |
| 2 | `geom_sum_exact` | Exact geometric series `geomSum k + 1 = 2 ^ k` (`sum_{j=0}^{k-1} 2^j = 2^k - 1`) |
| 3 | `rabenseifner_rs_bandwidth_conservation` | `2^k * (c * geomSum k) = (c * 2^k) * (2^k - 1)` (exact `M * (P - 1) / P`) |
| 4 | `rabenseifner_total_bandwidth_matches_ring` | Total volume `2 * (c * geomSum k) = 2 * (c * (2^k - 1))` matches Ring identically |
| 5 | `pow2_strictly_gt_linear_add_one` | `k + 1 < 2 ^ k` for all `k >= 2` |
| 6 | `rabenseifner_latency_hops_strictly_beat_ring` | `2 * k < 2 * (2^k - 1)` for all `k >= 2` (`P >= 4`) |
| 7 | `rabenseifner_eliminated_hops_positive` | `0 < 2 * (2^k - 1) - 2 * k` for all `k >= 2` |
| 8 | `rabenseifner_1024_gpu_102x_hop_reduction` | At `P = 1024`: `2046` vs `20` hops (`2026` eliminated, `102 * 20 < 2046`) |
| 9 | `rabenseifner_strictly_beats_ring_same_bw` | Strict wall-clock dominance under equal `beta` and `alpha > 0` |
| 10 | `ring_vs_rabenseifner_crossover_message_size` | Exact crossover `M*`: Rabenseifner wins `< M*`, Ring wins `> M*` when `beta_ring < beta_rab` |
| 11 | `naive_binary_tree_bandwidth_penalty` | Naive tree (`2 * k * M`) strictly wastes bandwidth vs Rabenseifner for `k >= 2` |
| 12 | `xor_partner_involution_and_distinct` | `r ^^^ 2^j` is a fixed-point-free involution (exact pairwise rank matching) |

## Verified Metrics (`P = 2..1024` GPUs, `alpha = 4 us`, `200 GB/s`)

| GPUs `P` | Ring Hops | Rab Hops | Hop Reduction | BW Ratio | Ring FP64 Err | Rab FP64 Err | 64 KB Speedup | 16 MB Speedup | Congested `M*` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 2 | `1.0x` | `1.000x` | `0.00e+00` | `0.00e+00` | `1.0x` | `1.00x` | 0.0 MB |
| 4 | 6 | 4 | `1.5x` | `1.000x` | `1.78e-15` | `8.88e-16` | `1.5x` | `1.06x` | 4.1 MB |
| 8 | 14 | 6 | `2.3x` | `1.000x` | `1.78e-15` | `1.78e-15` | `2.3x` | `1.19x` | 14.0 MB |
| 16 | 30 | 8 | `3.8x` | `1.000x` | `3.55e-15` | `3.55e-15` | `3.7x` | `1.46x` | 35.8 MB |
| 32 | 62 | 10 | `6.2x` | `1.000x` | `7.11e-15` | `5.33e-15` | `6.1x` | `2.03x` | 81.9 MB |
| 64 | 126 | 12 | `10.5x` | `1.000x` | `1.78e-14` | `1.42e-14` | `10.4x` | `3.14x` | 176.7 MB |
| 128 | 254 | 14 | `18.1x` | `1.000x` | `2.84e-14` | `2.49e-14` | `17.9x` | `5.32x` | 369.1 MB |
| 256 | 510 | 16 | `31.9x` | `1.000x` | `7.11e-14` | `4.26e-14` | `31.6x` | `9.55x` | 756.7 MB |
| 512 | 1,022 | 18 | `56.8x` | `1.000x` | `9.95e-14` | `9.24e-14` | `56.3x` | `17.77x` | 1,535.0 MB |
| **1,024** | **2,046** | **20** | **`102.3x`** | **`1.000x`** | `1.63e-13` | **`1.35e-13`** | **`101.5x`** | **`33.73x`** | **3,094.5 MB** |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/frontier-opt-r4-rabenseifner-allreduce-opt
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
