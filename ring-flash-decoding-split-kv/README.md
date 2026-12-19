# Ring FlashDecoding Split-KV (`ring-flash-decoding-split-kv/`)

Split-KV FlashDecoding across NVLink-5 and InfiniBand (IB-NDR) rings with exact online log-sum-exp (LSE) logarithmic tree reduction and straggler-free dynamic warp work-stealing.

## Pathways Tested
1. **`LSE-Tree-Ring-FlashDecode` (`[PROMISING]`)**: Associative `(m, l, O)` online LSE partial-state merge over a $\lceil \log_2 P \rceil$-round bidirectional tree-ring schedule.
2. **`WarpSteal-SplitKV-Balancer` (`[PROMISING]`)**: Rate-proportional inter-rank Split-KV partitioning + intra-rank atomic micro-tile (`64`-token) warp work-stealing.
3. **`Naive-Linear-Ring-FlashDecode` (`[NOT PROMISING]`)**: Sequential $O(P)$ ring-hop LSE reduction ($P-1$ rounds).
4. **`FixedMax-Unsafe-LSE-Merge` (`[NOT PROMISING]`)**: Unscaled / fixed-max FP16 partial softmax merging without dynamic max rescaling.
5. **`Static-Uniform-SplitKV` (`[NOT PROMISING]`)**: Fixed equal KV chunking across ranks and warps without straggler adaptation.

## Headline Quantitative Results (Seed 42)
- **Exactness Parity (Logit Spikes ~56, $P=16$):** `LSE-Tree-Ring-FlashDecode` achieves `3.109e-15` max FP64 error vs materialized attention (`FixedMax-Unsafe-LSE-Merge` fails with `100.0%` NaN/Inf in FP16).
- **Reduction Latency ($P=64$, $B=4$, $H_q=64$, $d_h=128$):**
  - **IB-NDR:** `242.66 us` (63 rounds) $\to$ `23.11 us` (6 rounds) = **`10.50x`** reduction speedup.
  - **NVLink-5:** `55.13 us` (63 rounds) $\to$ `5.25 us` (6 rounds) = **`10.50x`** reduction speedup.
- **Straggler Load Balancing ($P=16$, 2 straggler ranks at 0.72x/0.65x speed + $\pm 18\%$ warp jitter):**
  - `Static-Uniform-SplitKV`: `2.38 us` makespan (`1.450x` imbalance).
  - `WarpSteal-SplitKV-Balancer`: `1.52 us` makespan (`1.032x` imbalance) = **`1.57x`** makespan speedup.
- **End-to-End 512K Decode Step ($P=64$, $B=4$, $H_q=64$, $H_{kv}=8$, $d_h=128$, 1.45x straggler):**
  - **IB-NDR:** `300.75 us` $\to$ `64.18 us` (**`4.69x`** speedup).
  - **NVLink-5:** `79.46 us` $\to$ `22.45 us` (**`3.54x`** speedup).

## Reproduction
```bash
/usr/bin/lean ring-flash-decoding-split-kv/proofs.lean
python3 ring-flash-decoding-split-kv/verify.py
pytest -q ring-flash-decoding-split-kv/
```
