# `zero-fsdp-comm-overlap` — FSDP2 / ZeRO-3 / ZeRO++ Hierarchical Sharding, Quantized Comms & Optimal Bucket-Size Overlap

**Audit Sections:** Sec 4.5, 4.6  
**Verification Command:** `python3 zero-fsdp-comm-overlap/verify.py` (`PASS`, `< 5s` on CPU)

## Problem Statement

Scaling distributed LLM training (7B / 70B / 405B) across multi-node H100 (8× NVLink 4.0 + 400G NDR IB) and B200 (8× NVLink 5.0 + 800G XDR IB) clusters from $N = 8 \to 2048$ GPUs hits three coupled walls:
1. **Inter-node InfiniBand saturation** under flat global FSDP2/ZeRO-3 at small micro-batches ($B_{\text{micro}} = 1$).
2. **Sub-optimal communication bucketing** (PyTorch's static `25 MiB` default incurs $\alpha$-latency overhead at $N = 512\text{--}2048$ on large models, while tiny unbucketed comms explode $\alpha$ and giant buckets destroy backward overlap).
3. **Unsafe sharding/quantization heuristics** (ZeRO++ `hpZ` triggers OOM under `< 10%` HBM headroom; naive INT4 ReduceScatter without FP32 accumulation causes gradient variance blowup at $N \ge 64$).

## Novel Algorithms & Formal Proofs

1. **`OptBucket-FSDP` (`algorithms.py`):** Exact closed-form global minimizer of the convex 2-stage compute/comm pipeline makespan $T_{\text{pipe}}(B) = \max(T_{\text{bwd}} + \alpha + \beta B,\; \beta M + \frac{T_{\text{bwd}}}{M} B + \frac{\alpha M}{B})$ subject to HBM double-buffer cap $B \le B_{\max}$, with joint forward+backward discrete refinement.
2. **`TopoHSDP-Q` (`algorithms.py`):** Topology-aware adaptive hierarchical sharding solver that jointly optimizes $(S_{\text{intra}}, S_{\text{inter}}, S_{\text{opt}}, q_{\text{ag}}, q_{\text{rs}}, \text{hpZ}, B^*)$ to maximize MFU under strict HBM feasibility and a gradient quantization relative-MSE guardrail ($\le 1\%$).
3. **Machine-Checked Lean 4 Proofs (`proofs.lean`):** 5 core theorems (7 declarations) verified in pure Lean 4.36.0 core (`0 sorry`, `0 custom axioms`): ZeRO-1/2/3 strict memory hierarchy, HSDP inter-node volume reduction vs. global ZeRO-3, `OptBucket-FSDP` AM-GM lower bound and attainment, backward overlap hiding sufficiency, and `hpZ` tight-HBM OOM trigger.

## Headline Quantitative Results (`results.json`)

| Config ($B_{\text{micro}}=1, S=4096$) | Global ZeRO-3 (25 MiB) | Best Feasible Baseline | `OptBucket-FSDP` on ZeRO-3 ($B^*$, speedup) | `TopoHSDP-Q` MFU (gain vs. best baseline) |
| :--- | :---: | :---: | :---: | :---: |
| **LLM-7B, H100 400G, $N=2048$** | 16.93% MFU | 48.70% (HSDP) | $279.4\text{ MiB}$ (**1.0827×**) | **48.73%** (+0.04 pp) |
| **LLM-70B, H100 400G, $N=512$** | 17.18% MFU | 44.02% (HSDP-ZeRO1) | $835.8\text{ MiB}$ (**1.0815×**) | **48.75%** (+4.72 pp, **2.84×** vs Z3) |
| **LLM-70B, H100 400G, $N=2048$** | 16.94% MFU | 43.97% (HSDP-ZeRO1) | $897.1\text{ MiB}$ (**1.0947×**) | **48.75%** (+4.78 pp, **2.88×** vs Z3) |
| **LLM-405B, H100 400G, $N=128$** | 17.50% MFU | 17.50% (ZeRO-3; HSDP/Z++ OOM) | $1922.1\text{ MiB}$ (**1.0715×**) | **41.13%** (+23.64 pp, 0 OOM) |
| **LLM-405B, H100 400G, $N=512$** | 17.18% MFU | 17.18% (ZeRO-3; HSDP/Z++ OOM) | $1984.9\text{ MiB}$ (**1.0846×**) | **48.75%** (+31.57 pp, **2.84×** vs Z3) |
| **LLM-405B, B200 800G, $N=2048$** | 14.19% MFU | 34.67% (ZeRO++) | $2835.6\text{ MiB}$ (**1.1519×**) | **48.75%** (+14.08 pp, **3.44×** vs Z3) |

## Falsified Dead Ends (`falsification.py`)

- **Flat Global ZeRO-3 over 400G IB ($B_{\text{micro}}=1$, $N=512\text{--}2048$):** Transfers 422.5–423.1 GB/step inter-node, exposing 6.61–6.75 s comm stalls (16.94%–17.18% MFU vs. 48.75% `TopoHSDP-Q`). Requires $B_{\text{micro}} \ge 3$ to hide backward comm.
- **Bucket Extremes:** Tiny `0.25 MiB` unbucketed comms slow step time by **9.52×–14.42×** ($\alpha$ explosion); giant full-model buckets slow step time by **1.30×–1.36×** (zero backward overlap).
- **Naive INT4 ReduceScatter (no error feedback / FP32 accum):** Monte Carlo RelMSE reaches **0.924** (analytical **3.36**, SNR $+0.34\text{ dB}$) at $N=64$ and **1.048–1.324** (SNR $-0.21$ to $-1.22\text{ dB}$) at $N=128\text{--}256$, vs. hierarchical FP32-accumulated INT8 RelMSE $\le 1.4 \times 10^{-5}$ (SNR $\ge 48.6\text{ dB}$).
- **ZeRO++ `hpZ` Under Tight HBM (`< 10%` headroom):** Triggers OOM on 405B H100 $N=128$ ($72.21 \to 119.46\text{ GiB}$), 70B H100 $N=32$ $B=7$ ($75.85 \to 84.06\text{ GiB}$), and 405B B200 $N=64$ $B=9, S=2048$ ($179.96 \to 227.20\text{ GiB}$).

## Reproduction

```bash
python3 zero-fsdp-comm-overlap/verify.py
pytest zero-fsdp-comm-overlap/tests/
lean zero-fsdp-comm-overlap/proofs.lean
```
