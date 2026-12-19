# NVLink Switch SHARP In-Network FP16/BF16 AllReduce (`nvlink-sharp-in-network-reduce`)

## Problem Statement
Collective AllReduce across NVLink Switch domains (H100 NVL8, GB200 NVL36/NVL72) dominates both latency-sensitive tensor-parallel decode (256 KB) and bandwidth-sensitive training gradient synchronization (64–128 MB). Classic Ring AllReduce wastes nearly $2\times$ link bandwidth and suffers $2(P-1)$ hop latency, while naive unchunked or unscaled FP16 SHARP loses full-duplex overlap or overflows IEEE-754 binary16 (`max = 65504`).

## Headline Results
| Scenario | Alg1 `SHARP-Pipelined` | Alg2 `Hybrid-SHARP+Ring` | D1 `Classic-Ring` | D2 `Unchunked-SHARP` | Speedup (Best vs Ring) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NVL72 Decode TP 256 KB** | **2.80 us** | **2.80 us** | 78.67 us | 2.78 us | **28.13x** |
| **NVL72 Grad 128 MB (Contended)** | 219.30 us | **195.95 us** | 372.22 us | 416.45 us | **1.90x** |
| **NVL36 Grad 64 MB (Contended)** | 112.00 us | **100.24 us** | 183.49 us | 209.13 us | **1.83x** |
| **NVL8 H100 Grad 64 MB** | **158.65 us** | **158.65 us** | 269.38 us | 300.06 us | **1.70x** |

- **FP16 Overflow Parity ($P=72$, 256-element high-variance gradients):** Alg1 block-exponent prescaling achieves `0/256` overflows and `2.80e-3` max relative error vs FP64, while D3 unscaled FP16 overflows `256/256` (100%) entries.

## Reproduction
```bash
/usr/bin/lean nvlink-sharp-in-network-reduce/proofs.lean
python3 nvlink-sharp-in-network-reduce/verify.py
pytest -q nvlink-sharp-in-network-reduce/
```
