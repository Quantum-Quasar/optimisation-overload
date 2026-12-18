# `sparse-kv-paged-attention-v4` — Sub-Page Fine-Grained Paged KV-Attention & Non-Uniform Block-Size Fragmentation Bounds

## Problem Statement

PagedAttention (vLLM) eliminated external fragmentation using fixed-size pages ($B_p = 16$ or $32$ tokens). However, combining paged KV caches with **RadixAttention prefix-sharing trees**, **Quest/NSA sparse block eviction**, and **variable-length agentic/speculative rollouts** exposes a fundamental single-tier impossibility:

- **Small pages ($B_p = 1\text{--}4$)** eliminate internal fragmentation, but collapse Hopper/Blackwell HBM3e burst efficiency ($14\text{--}20\%$ of peak) and explode page tables past SMEM ($512\text{ KiB} > 228/256\text{ KiB}$) and L2 cache ($128\text{ MiB} > 50/96\text{ MiB}$) at high batch / 128K context.
- **Large pages ($B_p = 64\text{--}256$)** maximize HBM3e burst efficiency ($>91\text{--}98\%$), but suffer $>35\%$ internal fragmentation on short/agentic turns, severe radix prefix-alignment misses ($0\%$ hit rate at $B_p = 256$ on 75-token system prompts), and $48\text{--}70\%$ **zombie-page waste** under Quest/NSA sparse eviction.

## Novel Methods Introduced

1. **`BuddySlab-PagedKV` (Two-Tier 64-Token Superpage + 8-Token Tail-Slab Allocator with Zero-Copy Radix Coalescing & $O(1)$ Bitmask Reclamation):**
   - Stores bulk interior tokens in **64-token superpages** ($32\text{ KiB}$ per head K+V, $>91\%$ HBM3e burst efficiency, aligned with WGMMA $64\times 64$ tiles) and sequence tails / branch boundaries in **8-token buddy slabs** ($4\text{ KiB}$), bounding worst-case internal fragmentation to $\le 7$ tokens ($9\times$ lower than $B_p = 64$, $>36\times$ lower than $B_p = 256$).
   - Registers zero-copy 8-token sub-slab views for every superpage in the radix tree, achieving $96.0\text{--}99.99\%$ prefix hit rates without copy-on-write.
   - Tracks an 8-bit liveness mask (`uint8`) per superpage to reclaim evicted 8-token slabs in $O(1)$ with **zero `memcpy` pauses** and **$0.02\%$ zombie waste on 128K RAG**.
   - **Exactness:** Bit-exact KV gather (`0.00e+00` error) and `< 1.39e-16` FP64 online causal Softmax parity against contiguous dense attention.

2. **`Exact-PageSize-Opt` (Closed-Form AM-GM Optimal Page Size $B_p^*$ & Two-Tier Decoupling Theorem):**
   - Minimizes $J(B_p) = \alpha B_p + \gamma / B_p$ in closed form via AM-GM: $B_p^* = \sqrt{\gamma / \alpha}$ with exact geometric-mean power-of-two rounding.
   - Proves formally (in Lean 4) that two-tier `BuddySlab(64,8)` strictly breaks the single-tier AM-GM lower bound $2\sqrt{\alpha\gamma}$, lowering combined fragmentation + burst/PTE cost by **36.0%–48.5% (H100)** and **27.0%–37.4% (B200)** on Short-Chat and Agentic Tree workloads.

## Headline Quantitative Results (GQA-8 BF16, Llama-3-70B Geometry)

### H100-SXM5 (3.35 TB/s HBM3, 228 KiB SMEM, 50 MiB L2)

| Trace | Method | Internal Frag | Prefix Hit | Zombie Waste | Sparse HBM Saved | Eff. HBM BW |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Short-Chat** ($\bar{L}=176.1$) | `Fixed(Bp=1)` | 0.00% | 100.00% | 0.00% | 0.00% | 19.97% (0.67 TB/s) |
| **Short-Chat** | `Fixed(Bp=16)` (vLLM) | 3.77% | 85.33% | 0.00% | 0.00% | 79.35% (2.66 TB/s) |
| **Short-Chat** | `Fixed(Bp=256)` | **36.20%** | **0.00%** | 0.00% | 0.00% | 97.61% (3.27 TB/s) |
| **Short-Chat** | **`BuddySlab(64,8)`** | **2.00%** | **96.00%** | 0.00% | 0.00% | **86.38% (2.89 TB/s)** |
| **Agentic Tree** ($\bar{L}=770.9$) | `Fixed(Bp=16)` (vLLM) | 0.93% | 98.76% | 17.83% | 22.01% | 79.82% (2.67 TB/s) |
| **Agentic Tree** | `Fixed(Bp=64)` | 4.00% | 94.93% | **48.69%** | **4.81%** | 93.88% (3.14 TB/s) |
| **Agentic Tree** | `Fixed(Bp=256)` | 13.96% | 80.79% | **69.64%** | **0.00%** | 98.21% (3.29 TB/s) |
| **Agentic Tree** | **`BuddySlab(64,8)`** | **0.45%** | **99.54%** | **3.88%** | **30.29%** | **92.38% (3.09 TB/s)** |
| **128K RAG** ($\bar{L}=81.8\text{K}$) | `Fixed(Bp=1)` | 0.00% | 100.00% | 0.00% | 54.31% | **19.88% (0.67 TB/s)** |
| **128K RAG** | `Fixed(Bp=16)` (vLLM) | 0.01% | 99.98% | 25.93% | 29.65% | 79.97% (2.68 TB/s) |
| **128K RAG** | `Fixed(Bp=64)` | 0.04% | 99.96% | **58.20%** | **0.93%** | 94.10% (3.15 TB/s) |
| **128K RAG** | **`BuddySlab(64,8)`** | **0.00%** | **99.99%** | **0.02%** | **54.30%** | **94.09% (3.15 TB/s)** |

### B200-SXM (8.00 TB/s HBM3e, 256 KiB SMEM, 96 MiB L2) & High-Batch 128K Page-Table Stress ($B=256, L=128\text{K}$)

- **Short-Chat:** `BuddySlab(64,8)` reaches **80.88% (6.47 TB/s)** vs vLLM `Bp=16` **71.93% (5.75 TB/s)** and `Bp=1` **14.27% (1.14 TB/s)**.
- **Agentic Tree:** `BuddySlab(64,8)` reaches **89.00% (7.12 TB/s)** vs vLLM `Bp=16` **72.52% (5.80 TB/s)**.
- **128K RAG:** `BuddySlab(64,8)` reaches **91.40% (7.31 TB/s)** (**6.42x** over `Bp=1`'s 1.14 TB/s and **+18.70 pp** over vLLM `Bp=16`'s 5.82 TB/s).
- **High-Batch 128K PT Stress ($B=256$):** `Bp=1` requires **512.0 KiB/seq** (overflows SMEM) and **128.00 MiB/layer** (overflows H100 50 MiB L2 & B200 96 MiB L2), whereas `BuddySlab(64,8)` needs only **8.0 KiB/seq** and **2.00 MiB/layer** (64x smaller).
- **Naive Compaction Dead End:** Stop-the-world slab compaction on 128K RAG moves **100.55 GiB** of live KV, causing **44.76 ms (H100)** / **18.74 ms (B200)** p99 decode stalls (+100% HBM traffic amplification) vs **0.00 ms** for `BuddySlab(64,8)`.

## Reproduction Commands

```bash
# 1. Machine-checked Lean 4.36.0 core proofs (0 sorry, 0 custom axioms)
/usr/bin/lean sparse-kv-paged-attention-v4/proofs.lean

# 2. Full verification contract (parity + H100/B200 benchmarks + 4 dead-end falsifications)
python3 sparse-kv-paged-attention-v4/verify.py

# 3. Unit & numerical-parity pytest suite
pytest -q sparse-kv-paged-attention-v4/tests/

# 4. Print full H100 & B200 benchmark tables
python3 -m src.benchmark   # (run from sparse-kv-paged-attention-v4/)
```
