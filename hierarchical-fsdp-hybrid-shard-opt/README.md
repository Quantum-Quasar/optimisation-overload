# Exact HSDP Replica-Group Sizing Optimizer (`hierarchical-fsdp-hybrid-shard-opt`)

Wave 53 research lab modeling a 1024-GPU cluster with 3 hierarchical bandwidth tiers (900 GB/s intra-node NVLink, 100 GB/s intra-rack IB/NVSwitch, 12.5 GB/s cross-rack WAN — an $8\times$ rack bandwidth cliff) training a 70B parameter model (80 GB HBM, 56 GB model-state budget).

## Pathways Tested
1. **Novel Algorithm 1 — `Exact-HSDP-Cliff-Optimizer`**: Exact divisor DP over $S \cdot R = N$ under HBM capacity and piecewise rack bandwidth cliffs, finding the global optimum $S^* = 64, R^* = 16$.
2. **Novel Algorithm 2 — `Overlapped-HSDP-Bucket-AR`**: Combines rack-aligned $S^* = 64$ sharding with 16-bucket asynchronous WAN AllReduce overlapped with backward compute.
3. **Falsified Baseline F1 — `Flat-Global-FSDP`**: Global $S = 1024, R = 1$ sharding forcing all AllGather/ReduceScatter traffic across the 12.5 GB/s WAN cliff.
4. **Falsified Baseline F2 — `Pure-DDP-and-NodeOnly-HSDP`**: $S = 1$ Pure DDP (1120 GB/GPU) and $S = 8$ Node-Only HSDP (140 GB/GPU), both OOM on 80 GB HBM.

## Headline Quantitative Results (1024 GPUs, 70B Model, 80 GB HBM)
| Pathway | Verdict | Step Time | Cross-Rack WAN / GPU | Exposed Comm | Feasible? |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Exact-HSDP-Cliff-Optimizer` (`S*=64`) | `[PROMISING]` | **5243.32 ms** (`6.50x` vs F1) | **4.10 GB** (`102.3x` cut) | 328.12 ms | Yes (17.5 GB) |
| `Overlapped-HSDP-Bucket-AR` (`S*=64, B=16`) | `[PROMISING]` | **4935.71 ms** (`6.90x` vs F1) | **4.10 GB** (`102.3x` cut) | **20.51 ms** (`16x` cut) | Yes (17.5 GB) |
| `Flat-Global-FSDP` (`S=1024`, F1) | `[NOT PROMISING]` | 34058.71 ms | 419.59 GB | 29143.51 ms | Yes (1.1 GB) |
| `Pure-DDP / NodeOnly` (`S=1 / S=8`, F2) | `[NOT PROMISING]` | OOM | 34.73 GB (`S=8`) | OOM | **No** (1120 / 140 GB) |

## Reproduction
```bash
/usr/bin/lean hierarchical-fsdp-hybrid-shard-opt/proofs.lean
python3 hierarchical-fsdp-hybrid-shard-opt/verify.py
pytest -q hierarchical-fsdp-hybrid-shard-opt/
```
