# Constant-Time Prefix-Cache & Speculative-Decoding Timing Side-Channel Defense (`hardware-sidechannel-kv-timing/`)

Mitigates cross-tenant KV prefix-cache hit leakage and speculative-decoding draft-acceptance length leakage via deterministic deadline pacing with work-conserving GPU cycle reclamation, oblivious fixed-shape verification batching, and leaky-bucket constant-rate token egress.

## Pathways Tested

| Pathway | Verdict | Headline Result | Exact? |
| :--- | :--- | :--- | :--- |
| **Algo 1: `DeadlinePaced-ReclaimPrefixShield`** | `[PROMISING]` | Cuts KV-hit MI from **2.3219 bits** (AUC `1.0000`) to **0.0000 bits** (AUC `0.5000`) while reclaiming `13,824 us`/req for **3.0769x** GPU prefill QPS vs F1 | Exact non-interference (`MI = 0.0`, `AUC = 0.5`) |
| **Algo 2: `ObliviousBatch-SpecDecode-Pacer`** | `[PROMISING]` | Cuts spec-decode draft-length MI from **2.1697 bits/step** to **0.0000 bits/step** (`0.00%` underflow at $W=24, \eta=0.15$) while retaining **85.00%** throughput (**2.1985x** vs F1 AR) | Exact at $W \ge 16$ (`0` underflows / 20k steps) |
| **F1: Disable Prefix Cache & SpecDecode** | `[NOT PROMISING]` | Zero leakage, but forfeits **3.0769x** prefill QPS and **2.5865x** decode throughput (naive 1-tok/step pacing drops further to **0.80x**) | Exact |
| **F2: Global $L_{\max}$ Dummy-Compute Padding** | `[NOT PROMISING]` | Padding to $L_{\max}=8192$ on $L=256$ inflates GPU compute **32.0x** (`29.75x` TTFT) and wastes **96.875%** of GPU prefill FLOPs | Exact |
| **F3: Uncalibrated Random Jitter Injection** | `[NOT PROMISING]` | Even with $\sigma_{\text{jit}} = 2 \cdot \Delta t$, $N=64$ multi-probe averaging collapses attacker ROC-AUC from `0.6358` to **0.9971** | Exact Monte Carlo ($N=64$) |

## Reproduction

```bash
/usr/bin/lean hardware-sidechannel-kv-timing/proofs.lean
python3 hardware-sidechannel-kv-timing/verify.py
pytest -q hardware-sidechannel-kv-timing/
```
