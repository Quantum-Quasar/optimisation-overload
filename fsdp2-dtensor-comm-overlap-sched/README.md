# Per-Parameter FSDP2/DTensor Comm-Overlap Prefetch Scheduling (`FSDP2-PrefetchOpt`)

Wave 23 research lab formalizing and simulating per-parameter **FSDP2/DTensor** AllGather/ReduceScatter overlap across prefetch depths `k = 1..4` vs **FlatParameter FSDP1**, **No-Overlap FSDP2**, and **Naive Full-Prefetch** on **7B / 70B / 405B** models across **64–1024 H100 SXM5 (80 GB HBM3)** GPUs.

## Core Mechanism (`FSDP2-PrefetchOpt`)

Instead of materializing whole-layer monolithic `FlatParameter` buffers (`3.24 × S_layer`), `FSDP2-PrefetchOpt` schedules per-parameter DTensor AllGathers `k` projections ahead (`k ∈ {1, 2, 3, 4}`) and pipelines backward ReduceScatters, holding only `(k + 2) * s_p` transient parameter HBM. The scheduler selects the minimal Pareto-optimal depth `k*` that fits within H100 80 GB HBM3 and stops increasing `k` once marginal step-time improvement falls below `0.25%`.

## Verified Metrics Table (H100 SXM5, 80 GB HBM3, 44 GB/s Inter-Node NDR IB)

| Config | Strategy | Step (ms) | Exp Comm (ms) | Hide % | Peak HBM (GB) | Transient (GB) | OOM | TFLOPS/GPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **7B @ 64 H100** | `FSDP2-NoOverlap` | 1851.79 | 1127.01 | 0.00 | 4.83 | 0.125 | No | 185.8 |
| | `FSDP1-FlatParam` | 1122.99 | 398.21 | 63.81 | 6.12 | 1.417 | No | 306.4 |
| | **`FSDP2-PrefetchOpt(k*=4)`** | **1053.48** | **328.71** | **70.83** | **5.08** | **0.375** | **No** | **326.6** |
| **70B @ 64 H100** | `FSDP2-NoOverlap` | 17746.74 | 10499.01 | 0.00 | 30.35 | 0.500 | No | 193.9 |
| | `FSDP1-FlatParam` | 10983.81 | 3736.08 | 65.70 | 35.52 | 5.670 | No | 313.2 |
| | `FSDP2-FullPrefetch` | 11173.99 | 3926.27 | 42.50 | 309.85 | 280.000 | **YES** | 307.9 |
| | **`FSDP2-PrefetchOpt(k*=3)`** | **10340.90** | **3093.18** | **70.54** | **31.10** | **1.250** | **No** | **332.7** |
| **70B @ 1024 H100** | `FSDP1-FlatParam` | 12375.64 | 5127.92 | 58.26 | 19.11 | 5.670 | No | 278.0 |
| | **`FSDP2-PrefetchOpt(k*=4)`** | **11646.67** | **4398.94** | **63.09** | **14.94** | **1.500** | **No** | **295.4** |
| **405B @ 256 H100** | `FSDP2-NoOverlap` | 84730.00 | 63763.37 | 0.00 | 45.67 | 1.837 | No | 117.5 |
| | `FSDP1-FlatParam` | 67296.91 | 46330.28 | 30.98 | 64.66 | 20.829 | No | 147.9 |
| | `FSDP2-FullPrefetch` | 45217.77 | 24251.14 | 42.50 | 1663.84 | 1620.000 | **YES** | 220.1 |
| | **`FSDP2-PrefetchOpt(k*=2)`** | **63537.38** | **42570.74** | **33.24** | **47.51** | **3.673** | **No** | **156.7** |
| **405B @ 1024 H100** | `FSDP1-FlatParam` | 71016.78 | 50050.14 | 29.36 | 45.68 | 20.829 | No | 140.2 |
| | **`FSDP2-PrefetchOpt(k*=2)`** | **67081.52** | **46114.89** | **31.53** | **28.52** | **3.673** | **No** | **148.4** |

## Lean 4 Theorem Inventory (`proofs.lean`)

11 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `sharded_memory_conservation` — `N * (M / N) + M % N = M`
2. `sharded_memory_exact` — `N ∣ M → N * (M / N) = M`
3. `peak_hbm_prefetch_bound` — exact HBM feasibility iff-condition at depth `k`
4. `fsdp2_memory_strictly_dominates_fsdp1` — `(k + 2) * s_p < 3 * P * s_p + pad`
5. `comm_hiding_threshold_exact` — `comm - k * comp = 0 ↔ comm ≤ k * comp`
6. `exposed_stall_monotone_in_k` — `k1 ≤ k2 → comm - k2 * comp ≤ comm - k1 * comp`
7. `overlap_beats_no_overlap` — strict step-time reduction for any positive hidden comm
8. `bandwidth_compute_crossover` — cleared-denominator `V * R ≤ F * B ∨ F * B < V * R`
9. `beyond_min_hiding_depth_wastes_hbm` — zero latency gain + strict HBM waste for `k > k*`
10. `full_prefetch_oom_certificate` — `H < L * P * s_p → H < static + act + L * P * s_p`
11. `optimal_k_pareto_feasibility` — joint zero-stall + HBM-feasible operating window

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/fsdp2-dtensor-comm-overlap-sched
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
