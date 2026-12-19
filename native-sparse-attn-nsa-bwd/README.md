# Native Sparse Attention (NSA) Forward + Backward Fused Kernel Co-Design

**Lab Directory:** `native-sparse-attn-nsa-bwd/`
**Wave / Audit Section:** Wave 29 — Sec 4.4 / Sec 5.1 (Hardware-Aligned Sparse Attention & Atomic-Free Backward Reduction)

## Problem Statement

Hardware-aligned Native Sparse Attention (NSA) achieves $9\times+$ theoretical FLOP reduction at 64K+ context by fusing three causal branches—compressed coarse blocks, GQA-shared top-$n$ selected fine blocks, and a local sliding window—yet two hidden hardware walls routinely destroy real-world training throughput:

1. **Backward Attention-Sink Contention:** Under realistic Zipfian block selection ($\alpha \approx 1.35$), attention-sink blocks ($b = 0$) are selected by up to $100\%$ of queries. Query-centric `atomicAdd` backward suffers catastrophic L2/HBM atomic serialization and non-deterministic FP32 gradient drift, while naive unsplit KV-centric backward trades atomics for a $9.25\times$ SM tail-latency straggler.
2. **GQA Coalescing Collapse:** Selecting fine top-$n$ blocks independently per query head breaks Tensor Core $M=16$ KV reuse, inflating fine-branch HBM reads $16\times$ and pushing NSA into a memory-bound regime ($94.6$ FLOP/B vs B200 ridge $281.2$ FLOP/B).

## Algorithms & Baselines Tested

| Pathway | Verdict | Headline Verified Metric |
| :--- | :--- | :--- |
| **`NSA-FusedTriBranch-GQA`** | `[PROMISING]` | Exact analytical backward vs central finite-diff (`dQ=4.148e-10`, `dK=4.873e-10`, `dV=4.645e-10`, `dg=5.439e-10`); `9.15x` sparse (`3,583` vs `32,768` avg KV) and `9.15x` fwd+bwd speedup over dense FlashAttention on B200 (`109.46 -> 11.97 ms`, `1,003.3 FLOP/B` compute-bound) & H100 (`249.03 -> 27.23 ms`) |
| **`InvCSR-LoadBalanced-Bwd`** | `[PROMISING]` | Exact FP64 parity (`3.553e-15`), `0` HBM atomics, `0.0` FP32 bit-exact determinism; cuts Zipfian sink SM imbalance `9.25x -> 1.003x` on B200 (148 SMs), delivering `8.46x` speedup vs unsplit KV-centric (`1024 -> 121` cycles) and `236.96x` speedup vs `atomicAdd` (`28,672 -> 121` cycles) |
| **`QueryCentric-AtomicAdd-Bwd`** | `[NOT PROMISING]` | `15,746` HBM atomic conflicts (`236.96x` slower makespan under Zipfian sink skew) and `0.250` FP32 non-deterministic schedule drift (`5.39x` worse FP64 error than tree-reduced InvCSR) |
| **`Naive-KVBlock-NoSplit-Bwd`** | `[NOT PROMISING]` | Eliminates atomics but leaves sink block 0 (`deg=1024`) on a single SM, causing `9.25x` SM load imbalance and `8.46x` slower makespan than split-K `InvCSR-LoadBalanced-Bwd` |
| **`PerHead-Independent-TopK-NSA`** | `[NOT PROMISING]` | Inflates fine-branch KV HBM reads `16.0x`, collapsing AI from `1,003.3 -> 94.6 FLOP/B` (memory-bound on B200/H100) and slowing 64K attention `2.97x` on B200 (`11.97 -> 35.57 ms`) and `3.12x` on H100 (`27.23 -> 84.94 ms`) |

## Exact Reproduction Commands

```bash
/usr/bin/lean native-sparse-attn-nsa-bwd/proofs.lean
python3 native-sparse-attn-nsa-bwd/verify.py
pytest -q native-sparse-attn-nsa-bwd/
```
