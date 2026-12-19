# UEC Ultra Ethernet Per-Packet Spraying & PFC-Free Congestion Control (`uec-ultra-ethernet-packet-spray/`)

## Problem Statement
At 100K-GPU scale ($N = 102,400$ GPUs over 3-tier 800GbE Clos fabrics with $P = 64$ equal-cost spine paths), traditional RoCEv2 fabrics suffer two fatal bottlenecks during MoE All-to-All and AllReduce bursts:
1. **ECMP Hash Polarization:** 5-tuple flow-level hashing pins elephant flows onto colliding spine uplinks and degraded links, collapsing bisection utilization.
2. **PFC Pause Storms & Go-Back-N Collapse:** Lossless Priority Flow Control (PFC) spreads backpressure to innocent victim flows under 64:1 incast, while Go-Back-N retransmits entire BDP windows on out-of-order drops.

## Pathways & Headline Results
| Pathway | Verdict | p99 FCT (us) | Bisection Util / RTX | Victim Stall (us) | Exact? |
| :--- | :--- | ---: | :--- | ---: | :--- |
| **`UEC-Spray-Bitmap-OoO`** (Novel 1) | `[PROMISING]` | **56.706** | **0.9852** util (**9.09x** faster p99 vs F1) | 0.0 | Bit-exact (`0` mismatches, 256/256 bits) |
| **`UEC-NSCC-Trim-Pacer`** (Novel 2) | `[PROMISING]` | **700.996** | **0.00599** rtx (**32.38x** lower rtx, **2.33x** faster p99 vs F2) | **0.0** | Bit-exact selective recovery |
| `Static-ECMP-Hash-5Tuple` (F1) | `[NOT PROMISING]` | 515.316 | 0.1598 util (hash polarization + degraded link pinning) | 0.0 | Exact (slow) |
| `RoCEv2-PFC-GoBackN` (F2) | `[NOT PROMISING]` | 1636.590 | 0.19393 rtx (Go-Back-N replay storm) | 514.02 | Exact (stalls victim flows) |

## Reproduction
```bash
/usr/bin/lean uec-ultra-ethernet-packet-spray/proofs.lean
python3 uec-ultra-ethernet-packet-spray/verify.py
pytest -q uec-ultra-ethernet-packet-spray/
```
