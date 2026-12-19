# `moe-offload-expert-prefetch-pcie` — Layer-Ahead Speculative MoE Expert Prefetching & HBM-DRAM Caching (`SpecPrefetch-MoEOffload`)

**Wave 28 Research Lab** (`optimisation-overload`)

## Technical Overview

Serving 100B+ Sparse MoE models (`32` layers, `64` experts/layer, `top-4` routing, `48 MB/expert` = `98.3 GB` routed weights + `18 GB` dense/KV = `116.3 GB` total) on a single 80 GB H100 GPU requires offloading `62.5%` of experts (`40/64` per layer) to host DRAM. `SpecPrefetch-MoEOffload` hides PCIe Gen5 / CXL 3.1 offload latency by combining:
1. **Decayed LFU/Recency Hybrid HBM Cache (`C = 24/layer`)**: Frequency-gated admission prevents one-off tail bursts from evicting hot Zipfian experts (`+5.46 pp` higher HBM hit rate than pure LRU).
2. **Layer-Ahead Residual Hidden-State Expert Prefetcher (`p = 0.85`)**: Predicts next-layer routed experts during layer `l` compute (`1.60 ms`) and asynchronously prefetches only predicted HBM misses over PCIe/CXL, eliminating synchronous stalls whenever `n_pf * S <= T_comp * B`.

## Verified Metrics (`sim.py`, `seed = 42`, Ideal All-in-HBM = `19.53 tok/s`)

| Policy | PCIe Gen4 (`24 GB/s`) | PCIe Gen5 (`48 GB/s`) | CXL 3.1 (`96 GB/s`) | HBM Hit | Gen5 Stall/Layer | PCIe GB/tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sync-OnDemand-Offload` | `3.26 tok/s` | `5.58 tok/s` (`28.6%`) | `8.68 tok/s` | `0.0%` | `4.00 ms` | `6.14` |
| `Naive-FullLayer-Prefetch` | `0.39 tok/s` | `0.78 tok/s` (`4.0%`) | `1.56 tok/s` | `100.0%` | `38.40 ms` | `61.44` |
| `LRU-Only-Cache` | `8.36 tok/s` | `11.71 tok/s` (`60.0%`) | `14.64 tok/s` | `73.3%` | `1.07 ms` | `1.64` |
| **`SpecPrefetch-MoEOffload`** | **`10.72 tok/s`** | **`16.28 tok/s` (`83.3%`)** | **`18.79 tok/s` (`96.2%`)** | **`78.7%`** | **`0.32 ms`** | **`1.91`** |

- **PCIe Gen5 (`48 GB/s`):** **2.92x** faster than `Sync-OnDemand-Offload`, **1.39x** faster than `LRU-Only-Cache`, and **20.84x** faster than `Naive-FullLayer-Prefetch` (`83.3%` of ideal all-in-HBM speed).
- **CXL 3.1 (`96 GB/s`):** Reaches **`18.79 tok/s`** (**`96.2%` of ideal all-in-HBM**), reducing exposed stall to `0.06 ms/layer`.

## Lean 4 Theorem Inventory (`proofs.lean` — 9 Pure `Init` Theorems, 0 Mathlib, 0 `sorry`, 0 Axioms)

1. `hbm_cache_capacity_invariant`: Evict-then-insert inductively preserves HBM capacity `count <= C`.
2. `pcie_prefetch_full_hiding_condition`: `n_pf * S <= T_comp * B` guarantees zero exposed prefetch stall.
3. `expected_stall_reduction_proportional_to_p`: Exact stall conservation and strict stall reduction proportional to accuracy `p`.
4. `lfu_dominates_lru_under_zipf_skew`: Frequency-protected HBM cache strictly beats tail-polluted LRU under Zipfian skew.
5. `naive_full_layer_prefetch_bus_saturation`: Prefetching all `E - C` uncached experts past `k_budget` causes guaranteed stall.
6. `interconnect_bandwidth_monotone_transfer`: Bandwidth scaling `Gen4 < Gen5 < CXL 3.1` strictly reduces transfer cost.
7. `low_accuracy_prefetch_waste_dominates`: Below `p = 50%`, wasted PCIe prefetch traffic strictly exceeds useful traffic.
8. `hybrid_cache_prefetch_composite_speedup`: Hybrid LFU miss reduction + speculative prefetch strictly dominates LRU-only offload.
9. `gen5_doubles_hiding_capacity_over_gen4`: Doubling PCIe bandwidth (`2 * B`) at least doubles the hidden expert budget.

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/moe-offload-expert-prefetch-pcie
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
