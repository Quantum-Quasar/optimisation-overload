# Punica SGMV Batched LoRA Sorting & Rank-Bucket Padding Minimization (`lora-punica-sgmv-batch-sorting`)

**Wave 76 — Inference Serving, Caching & Scheduling**

## Problem Statement
Multi-tenant 70B LoRA serving runs heterogeneous adapter ranks (`r in {4, 8, 16, 32, 64}`) across dozens of concurrent adapters in one batch. Unsorted batches shatter Punica SGMV into hundreds of tiny segments (reloading weights repeatedly), global `r_max = 64` padding wastes `>460%` rank capacity, and sequential per-adapter GEMMs trigger severe kernel-launch storms.

## Pathways Tested
1. **`Adapter-Sorted-SGMV-Coalesce` (Novel 1):** Sorts batch by `(rank, adapter_id)`, coalescing 504 fragments into 64 contiguous segments (1 per unique adapter, `0.0%` padding) across 5 rank-tier SGMV launches, then scatters back via inverse permutation.
2. **`DP-Rank-Bucket-SGMV-Opt` (Novel 2):** Runs exact 1D Dynamic Programming over sorted rank tiers to find the globally optimal fused SGMV bucket partition `((4,), (8, 16), (32, 64))`, balancing launch overhead against HBM/compute padding.
3. **D1 `Unsorted-PerToken-SGMV`:** Arrival-order SGMV (`504` segments, `1,318.5 MB` HBM weight reads).
4. **D2 `Global-MaxRank-Pad-BMM`:** Pads all 64 adapters to `r = 64` (`464.2%` padding waste).
5. **D3 `Sequential-PerAdapter-GEMM`:** Separate GEMM launch pair per unique adapter (`64` pairs = 128 launches/layer).

## Headline Quantitative Results (`H100-SXM5-70B-LoRA-7Mod`, `B = 512`, `U = 64`)
| Method | Segments | Launch Pairs | Padding Overhead | HBM Weight Read | Layer Latency | Buckets | Max FP64 Err |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`DP-Rank-Bucket-SGMV-Opt`** | **64** | **3** | **36.5%** | **212.9 MB** | **128.0 us** | `((4,), (8, 16), (32, 64))` | `1.1e-15` |
| **`Adapter-Sorted-SGMV-Coalesce`** | **64** | **5** | **0.0%** | **154.1 MB** | **150.5 us** | `((4,), (8,), (16,), (32,), (64,))` | `1.1e-15` |
| D1 `Unsorted-PerToken-SGMV` | 504 | 5 | 0.0% | 1,318.5 MB | 493.6 us | per-rank | `1.1e-15` |
| D2 `Global-MaxRank-Pad-BMM` | 64 | 1 | 464.2% | 939.5 MB | 300.5 us | `((4, 8, 16, 32, 64),)` | `1.1e-15` |
| D3 `Sequential-PerAdapter-GEMM` | 64 | 64 | 0.0% | 154.1 MB | 1,326.0 us | per-adapter | `1.1e-15` |

## Reproduction
```bash
/usr/bin/lean lora-punica-sgmv-batch-sorting/proofs.lean
python3 lora-punica-sgmv-batch-sorting/verify.py
pytest -q lora-punica-sgmv-batch-sorting/
```
