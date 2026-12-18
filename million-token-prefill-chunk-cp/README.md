# `million-token-prefill-chunk-cp`

**Joint Context Parallelism (CP) + Chunked Prefill + Striped/Zig-Zag Attention Load-Imbalance Bounds at 512K–4M Tokens (0%–80% Prefix Cache Hits on 8×–64× NVIDIA B200).**

## Problem Statement

Prior Context Parallelism (CP) work (`context-parallel-ring-attn/`) analyzed fixed-length uncached sequences. Serving real 1M–4M token contexts in production introduces two coupled regimes that shatter standard CP schemes:

1. **Prefix-Cache Symmetry Breaking:** Static Global Zig-Zag pairs global blocks $r$ and $2p - 1 - r$ over $[0, L)$. When a prefix of fraction $\rho \in [0.5, 0.8]$ is cached and skipped from Q-prefill, rank $0$ still executes the full last block $2p - 1$ while up to $60\%$ of the cluster sits **100% idle**, inflating causal imbalance to $\frac{1}{1 - \rho^2}$ ($1.33\times$ at $\rho=50\%$, $2.29\times$ at $\rho=75\%$, $2.78\times$ at $\rho=80\%$) and giving **zero TTFT speedup** from prefix caching past $\rho = 50\%$ when compute-bound.
2. **Chunked-Prefill Inter-Node Re-Streaming & $\alpha$-Latency Saturation:** Processing uncached suffixes in small chunks $C$ over multi-node 1D Pass-KV Ring re-streams the entire cached KV prefix $P_m$ over 400G IB on every chunk, requiring $q_{\text{loc}} \ge q^*_{\text{BW, IB}} = 3,937.5$ queries/rank ($C \ge 126,000$ at $CP = 32$) to hide IB bandwidth. Meanwhile, Pure Ulysses on GQA-8 ($H_{\text{KV}} = 8$) forces $\lceil CP / 8 \rceil\times$ KV replication for $CP > 8$, pinning 4M-token KV HBM at $171.8\text{ GB/GPU}$ (**OOM on B200-192GB** across all $CP \in \{16, 32, 64\}$).

## Novel Algorithms Implemented & Verified

1. **`PrefixAware-ZigZag-ChunkCP`**: Dynamically partitions **each uncached chunk** $[P_m, P_m + C_m)$ into $2p$ symmetric micro-blocks (assigning micro-blocks $r$ and $2p - 1 - r$ to rank $r$) with uniform cached-KV sharding. Proved in Lean 4 (`zigzag_exact_causal_balance`) to achieve **exact $1.000000\times$ causal load balance** on every chunk and every prefix-hit rate $\rho \in [0, 1)$.
2. **`Hier2D-PrefixZigZag-ChunkCP`**: Combines intra-node NVLink 5.0 Ulysses ($U = \min(8, H_{\text{KV}}, CP) = 8$, exact $1\times$ KV HBM, zero replication) with inter-node IB `PrefixAware-ZigZag-ChunkCP` ($R = CP / U$) and **Adaptive Pass-KV / Pass-Q (Stationary-KV) Direction Switching** (switching to Pass-Q whenever $P_m / C_m > b_{QO} / b_{\text{KV}} = 8.125$). Cuts the IB overlap chunk threshold by exact factor $U = 8\times$ ($126\text{K} \to 15.75\text{K}$) and eliminates cached-KV re-streaming at small chunks.

## Headline Quantitative Results (Llama-3-70B GQA-8 BF16 on 8×–64× B200-SXM-192GB, 400G NDR IB)

| Scenario | Baseline / Dead End | Novel Method | Key Gain |
| :--- | :--- | :--- | :--- |
| **Exact Numerical Parity** (all 6 variants, Pass-KV & Pass-Q) | Monolithic FP64/FP32 Ref | `Hier2D-PrefixZigZag-ChunkCP` | `1.055e-15` (FP64), `5.662e-07` (FP32) |
| **Single-Chunk Causal Imbalance** ($L=1\text{M}, \rho=0\%, CP=64$) | `Contiguous-ChunkCP`: `1.984x` imb (`28.37s`) | `PrefixAware-ZigZag-ChunkCP`: `1.000x` (`14.30s`) | **1.984x faster**, `0.0%` bubble |
| **Prefix Cache Symmetry Break** ($L=1\text{M}, \rho=80\%, CP=8, C=32\text{K}$) | `Static-Global-ZigZag`: `2.691x` imb (`110.80s`, `26.0%` MFU) | `PrefixAware-ZigZag-ChunkCP`: `1.000x` (`41.17s`, `70.0%` MFU) | **2.69x faster**, eliminates 60% idle ranks |
| **Multi-Node Overlap Wall** ($L=2\text{M}, \rho=0\%, CP=32, C=32\text{K}$) | 1D `PrefixAware-ZigZag`: `437.56s` (`18.3%` MFU, `73.9%` comm) | `Hier2D-PrefixZigZag-ChunkCP`: `114.58s` (`69.9%` MFU, `0.2%` comm) | **3.82x faster**, `8x` lower $C^*$ |
| **Adaptive Pass-Q vs Static Pass-KV** ($L=1\text{M}, \rho=50\%, CP=32, C=2\text{K}$) | `Hier2D-PassKV`: `129.82s` (`11.6%` MFU, `83.5%` comm) | `Hier2D-PrefixZigZag-ChunkCP`: `21.55s` (`69.6%` MFU, `0.5%` comm) | **6.02x faster** via Stationary-KV |
| **Tiny-Chunk $\alpha$-Latency Wall** ($L=1\text{M}, \rho=50\%, CP=32, C=512$) | 1D Ring: `5,137.3s` (`0.3%` MFU, `20.32s` $\alpha$-lat) | `Hier2D-PrefixZigZag-ChunkCP`: `21.74s` (`69.1%` MFU) | **236.3x faster** |
| **4M-Token Ulysses GQA-8 OOM** ($L=4\text{M}, \rho=50\%, CP=64, C=32\text{K}$) | `Pure-Ulysses-GQA8`: `171.8 GB/GPU` (**OOM**) | `Hier2D-PrefixZigZag-ChunkCP`: `21.5 GB/GPU` (`70.0%` MFU) | **8x lower KV HBM**, zero OOM |

## Reproduction & Verification Commands

```bash
/usr/bin/lean million-token-prefill-chunk-cp/proofs.lean
python3 million-token-prefill-chunk-cp/verify.py
pytest -q million-token-prefill-chunk-cp/tests/test_chunk_cp.py
python3 million-token-prefill-chunk-cp/run_experiments.py
```
