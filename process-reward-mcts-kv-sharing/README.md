# `process-reward-mcts-kv-sharing/`

**Copy-on-Write Radix-KV Tree Sharing & Batch-Coalesced Process Reward Model (PRM) Verification for Test-Time MCTS Reasoning at 1,000+ Parallel Rollouts**

## Problem Statement
Scaling test-time Monte Carlo Tree Search (MCTS) reasoning to $N \ge 1{,}024$ parallel rollouts on a 70B FP8 policy model paired with a 7B BF16 Process Reward Model (PRM) hits two simultaneous hardware walls:
1. **HBM KV-Cache Capacity & Bandwidth Wall:** Storing independent KV caches per rollout consumes `429.50 GB` at $N = 1{,}024$ ($L_p = 1024$, $D = 12$, $L_s = 128$), overflowing a 4x H100-SXM5 node's `220 GB` usable KV budget starting at $N \ge 525$ rollouts.
2. **PRM Verification Serial Bottleneck:** Scoring each expanded reasoning step synchronously at $B_{\text{prm}} = 1$ with full-trajectory re-prefill streams `14.0 GB` of PRM weights per step and consumes `189,164.8 ms` (`91.0%` of total test-time latency) at $N = 1{,}024$.

## Novel Algorithms & Falsified Baselines
- **C1 (`CoW-RadixTree-KV`, `[PROMISING]`):** Zero-copy Copy-on-Write radix-KV tree with integer page-level reference counting (`B = 16` tokens) and exact online log-sum-exp Tree-Shared Cascade Attention (`4.441e-16` FP64 max error vs naive attention).
- **C2 (`CoalescePRM-Batch`, `[PROMISING]`):** Synchronized PRM radix-KV cache (incremental `128`-token scoring only) + wave-coalesced micro-batching (`B_prm = 128`) + exact Branch-and-Bound early pruning (`0` top-$K$ rank inversions).
- **F1 (Naive Unshared Rollout KV, `[NOT PROMISING]`):** OOMs 4x H100 (`220 GB` KV wall) at $N \ge 525$ (`429.50 GB` at $N = 1{,}024$).
- **F2 (Synchronous Unbatched Full-Trajectory PRM, `[NOT PROMISING]`):** `71.1x` slower than `CoalescePRM-Batch` at $N = 1{,}024$ (`91.0%` latency share).
- **F3 (Stateless Prefix Recomputation, `[NOT PROMISING]`):** $O(D^2)$ recomputation causes `17.45x` redundant token/FLOP blowup at $N = 1{,}024$.

## Headline Quantitative Results (4x H100-SXM5, 70B FP8 Policy + 7B BF16 PRM)

| Rollouts $N$ | Naive KV (GB) | `CoW-RadixTree-KV` (GB) | Mem Reduction | F2 PRM (ms) | `CoalescePRM-Batch` (ms) | PRM Speedup | BnB Pruned | F3 Recompute Blowup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 26.84 | 8.95 | **3.00x** | 12,907.8 | 492.88 | **26.2x** | 35.1% | 16.68x |
| 256 | 107.37 | 32.93 | **3.26x** | 48,966.3 | 1,239.43 | **39.5x** | 56.2% | 17.21x |
| **1024** | **429.50 (OOM)** | **125.41 (Fits)** | **3.42x** | **189,164.8** | **2,660.06** | **71.1x** | **75.4%** | **17.45x** |
| 2048 | 858.99 (OOM) | 246.42 (OOM*) | **3.49x** | 373,311.8 | 4,767.44 | **78.3x** | 77.6% | 17.53x |

*\*`breaks_at` boundary: `N = 2048` exceeds single-node 4x H100 `220 GB` KV budget (`246.42 GB`), requiring 4x H200 or 8x H100.*

## Exact Reproduction Commands
```bash
/usr/bin/lean process-reward-mcts-kv-sharing/proofs.lean
python3 process-reward-mcts-kv-sharing/verify.py
pytest -q process-reward-mcts-kv-sharing/
```
