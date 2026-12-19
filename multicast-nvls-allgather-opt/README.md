# `multicast-nvls-allgather-opt/` — NVLink Switch (NVLS) Hardware Multicast AllGather & ReduceScatter

## Problem Statement
At 72–576 GPU NVLink Switch domains (GB200 NVL72 and 8-rack NVL576), standard NVLink Ring AllGather/ReduceScatter incurs $O(N)$ startup hops ($71$ to $575$ hops), wasting NVLink5 bandwidth on latency-sensitive tensors (4–64 MB). Naive unpaced NVLS multicast flooding avoids ring hops but exhausts the 18-slot NVSwitch multicast credit buffer, causing severe head-of-line (HoL) stalls and tail latency spikes.

## Tested Pathways
- **A1 (Novel — PROMISING):** `NVLS-Striped-Pipelined-Multicast` — Stripes chunks across all $R=18$ NVLink5 rails with hardware credit-window pacing ($W \le C_{\text{mc}}$) and 2-tier hierarchical pipelining at $N=576$.
- **A2 (Novel — PROMISING):** `NVLS-Fused-RS-AG-BidirOverlap` — Full-duplex concurrent ReduceScatter (`multimem.ld_reduce`) + AllGather (`multimem.st`) overlap across complementary NVLink5 TX/RX directions.
- **F1 (Falsified — NOT PROMISING):** `Ring-NVLink` — $O(N)$ startup hops ($71$ at NVL72, $575$ at NVL576) and serial per-hop jitter accumulation.
- **F2 (Falsified — NOT PROMISING):** `Unpaced-NVLS-Flood` — Uncoordinated $W=72$ multicast writers oversubscribe $C_{\text{mc}}=18$ switch credits ($4\times$), causing $2.05\times$ HoL throughput degradation and $7.3\times$ p99 inflation.

## Headline Quantitative Results
| Regime | F1 Ring (ms) | F2 Flood (ms / p99) | A1 Striped NVLS (ms / p99 / BusBW) | A2 Fused RS+AG (ms) | A1 vs F1 | A2 vs Ring |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NVL72, 4 MB | 0.1005 (71 hops) | 0.0402 / 0.1072 | 0.0093 / 0.0147 / 424.7 GB/s (2 hops) | 0.0103 | **10.82x** | **19.73x** |
| NVL72, 64 MB | 0.1690 (71 hops) | 0.1806 / 0.2475 | 0.0792 / 0.0846 / 796.6 GB/s (2 hops) | 0.0917 | **2.13x** | **3.70x** |
| NVL576, 4 MB | 0.7917 (575 hops) | 0.0616 / 0.1285 | 0.0183 / 0.0237 / 218.4 GB/s (4 hops) | 0.0207 | **43.31x** | **76.52x** |
| NVL576, 64 MB | 0.9477 (575 hops) | 0.4551 / 0.5221 | 0.1590 / 0.1644 / 401.8 GB/s (4 hops) | 0.1847 | **5.96x** | **10.28x** |

- **Exactness:** AllGather `0.0` max abs diff (bit-exact across 72 ranks); ReduceScatter `3.20e-16` relL2 (`1.78e-14` max abs diff vs FP64 reference).
- **Formal Proofs:** 9 theorems verified in pure Lean 4.36.0 (`proofs.lean`, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean multicast-nvls-allgather-opt/proofs.lean
python3 multicast-nvls-allgather-opt/verify.py
pytest -q multicast-nvls-allgather-opt/
```
