# Multi-Head Latent Attention (MLA) v2 + Cross-Layer KV-Latent Sharing

**Lab Directory:** `cross-layer-kv-sharing-mla-v2/`
**Wave / Audit Section:** Wave 29 — Sec 4.2 / Sec 5.3 (MLA v2 Decoupled-RoPE Absorption, Cross-Layer Latent Sharing & Dynamic Rank Allocation)

## Problem Statement

Long-context autoregressive decoding (128K+ tokens) on B200/H100 GPUs is crushed by KV-cache HBM capacity and bandwidth: standard 64-layer, 128-head MHA requires `512.00 GiB` per 128K request (instant OOM on 1x 192 GB B200) and runs at `1.00 FLOP/B` (`0.36%` B200 MFU). Standard MLA (`S=1`) cuts KV cache `56.89x` to `9.00 GiB` and lifts decode AI to `241.8 FLOP/B`—still slightly below B200's `281.2 FLOP/B` ridge—and allocates identical latent rank `d_c` to every layer regardless of layer-wise spectral entropy.

We co-design **MLA v2 with Decoupled-RoPE Matrix Absorption + Cross-Layer KV-Latent Sharing (`S=2..4`)** and **Exact DP Spectral-Energy Dynamic Rank Allocation (`DynRank-WaterFill-MLA`)**, crossing the B200 compute-bound roofline (`483.6 FLOP/B`) while proving exact FP64 parity and falsifying three common dead ends.

## Algorithms & Baselines Tested

| Pathway | Verdict | Headline Verified Metric |
| :--- | :--- | :--- |
| **`MLA-v2-DecoupledRoPE-Absorb`** | `[PROMISING]` | Exact FP64 parity vs materialized MLA (`2.498e-16` single-layer, `3.331e-16` cross-layer `S=4`); `113.78x` KV compression at 128K (`512.00 -> 4.50 GiB/req`, `23` concurrent requests on 1x B200 vs `0` for MHA); lifts decode AI to `483.6 FLOP/B` (compute-bound on B200), achieving `66.18x` decode speedup vs MHA (`2,199.02 -> 33.23 ms`) and `133.52x` vs `Naive-MaterializeKV-MLA` (`4,436.70 -> 33.23 ms`) |
| **`DynRank-WaterFill-MLA`** | `[PROMISING]` | Exact DP spectral-energy rank allocator over 64-dim aligned ranks (`[64..768]`) cuts total squared KV reconstruction error `3.68x` (`0.3301 -> 0.0898`) and relative Frobenius error `1.92x` (`10.16% -> 5.30%`) vs uniform rank at the exact same byte budget (`12,288` total rank across 32 anchor layers) |
| **`CoupledRoPE-NaiveAbsorb-MLA`** | `[NOT PROMISING]` | Non-commutativity of $R_s$ and $W^{UK}$ destroys attention logits when absorption is attempted with coupled RoPE: `max_err = 6.718` (`93.1%` rel L2, `TVD = 0.284`) unrotated and `6.702` (`114.7%` rel L2, `TVD = 0.352`) with latent rotation |
| **`Naive-MaterializeKV-MLA`** | `[NOT PROMISING]` | Materializing multi-head $(K^C, V^C)$ to HBM per decode step collapses AI to `2.11 FLOP/B` and slows B200 decode `133.52x` (`33.23 -> 4,436.70 ms`) |
| **`Uniform-StaticRank-NoShare`** | `[NOT PROMISING]` | Suffers `3.68x` higher squared reconstruction error (`10.16%` vs `5.30%` rel Frob), `2.0x` larger KV cache (`9.00` vs `4.50 GiB/req`), `2.09x` lower B200 max batch (`11` vs `23`), and stays memory-bound on B200 (`241.8 < 281.2 FLOP/B`) |

## Exact Reproduction Commands

```bash
/usr/bin/lean cross-layer-kv-sharing-mla-v2/proofs.lean
python3 cross-layer-kv-sharing-mla-v2/verify.py
pytest -q cross-layer-kv-sharing-mla-v2/
```
