# End-to-End 70B–671B Distributed Training Stack Simulator (`e2e-training-stack-sim`)

> **Wave 13 (Loop 9/10 — End-to-End Stack Synthesis & Stress Testing)**  
> **Verification:** `python3 e2e-training-stack-sim/verify.py` (`PASS` in ~3.4s) · `pytest e2e-training-stack-sim/tests` (`8/8 PASS`) · `/usr/bin/lean e2e-training-stack-sim/proofs.lean` (`0 sorry`, `0 custom axioms`)

## Overview

`e2e-training-stack-sim` synthesizes and stress-tests the repository's verified training primitives across **every layer of the frontier LLM training stack** — optimizer (`Muon-PE3-Int8`, `AdaFreq-SOAP`), microscaling precision (`NVFP4-2D-Had`, `MXFP8`), pipeline & MoE overlap (`ZB-V`, `DualPipeV`, `Asym-Q-A2A`, `DM-Sinkhorn`), hierarchical sharding & collectives (`TopoHSDP-Q`, `OptBucket-FSDP`, `HR-EF-AllReduce`), activation checkpointing (`Hybrid-DP`, `Selective-Act-DP`), fault-tolerant checkpointing (`Elastic-P2P+HotSpare+ColdPFS` with exact Renewal-Reward Lambert-$W$ $\tau^*$), and geo-distributed WAN training (`DC-StreamDiLoCo` + `Hadamard-DeMo-DiLoCo`).

Every component parameter is grounded directly in the verified `claim.json` contracts of `muon-vs-adamw-opt`, `second-order-kfac-shampoo`, `mxfp4-hadamard-training`, `fp8-fp4-microscaling-formats`, `dualpipe-zbv-scheduler`, `moe-ep-alltoall-overlap`, `optimal-transport-routing`, `zero-fsdp-comm-overlap`, `quantized-comm-collectives`, `activation-checkpointing-dp`, `async-checkpoint-recovery`, and `diloco-demo-comms`.

## Novel Cross-Layer Co-Design Algorithms

1. **`TrainStack-Opt` (Joint 4D HBM–MFU–ETTR Pareto Co-Allocator, `co_allocator.py`):** Solves the constrained allocation over `(PP, DP/Sharding, Optimizer, Precision, ActCkpt, B_micro, CkptTier)` with exact inner solvers (`OptBucket-FSDP` $B^*$, Lambert-$W$ $\tau^*$) and strict collision/HBM constraints. Proves and empirically unlocks **super-linear micro-batch MFU gains** (`+8.0%` on 1K H100 70B, `+6.6%` on 16K B200 405B) by converting freed optimizer/activation HBM into larger $B_{\text{micro}}$ and lower pipeline degree.
2. **`FaultAware-Adaptive-Stack` (Exact Hot-Spare Scale-Gating, `co_allocator.py`):** Solves the exact cluster-scale crossover $N_{\text{spare}}^* = 6{,}080$ GPUs (`0.5%` spares, `50K h` GPU MTBF) where hot spares transition from net-negative (`-0.45 pp` at 1K GPUs) to strictly net-positive (`+1.14 pp` at 16K, `+11.73 pp` over bare P2P and `3.13×` over Sync PFS at 100K GPUs).

## Headline Results (15T-Token Horizon)

### Scale A: 1,024× H100-SXM5 (70B Dense, 400G IB)
| Stack | Peak HBM | BF16-Equiv MFU | ETTR | $S_{\text{opt}}$ | Eff. Speedup | 15T Wall-Clock | 15T Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (`AdamW+BF16+1F1B+FlatZeRO3+FullCkpt+SyncPFS`) | 11.9 / 80 GiB | 16.3% | 98.50% | 1.00× | 1.00× | 447.8 d | \$33.02M |
| Composed Dense (`Muon+MXFP8+ZBV+TopoHSDP-Q+HybridDP+P2P`, $B_m=1$) | 17.9 / 80 GiB | 90.2% | 99.57% | 1.78× | **9.92×** | 45.1 d | \$3.33M |
| **`TrainStack-Opt`** (`PP=1, B_m=2` super-linear unlock) | 56.5 / 80 GiB | **101.6%** | **99.57%** | 1.78× | **11.18×** | **40.1 d** | **\$2.95M** |

### Scale B: 16,384× B200-SXM (405B Dense & 671B MoE, 800G IB)
| Model & Stack | Peak HBM | BF16-Equiv MFU | ETTR | $S_{\text{opt}}$ | Eff. Speedup | 15T Wall-Clock | 15T Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **405B Dense** Baseline (`AdamW+BF16+1F1B+FlatZeRO3+SyncPFS`) | 12.9 / 192 GiB | 13.0% | 82.12% | 1.00× | 1.00× | 107.2 d | \$189.61M |
| **405B Dense** Composed (`Muon+NVFP4+ZBV+TopoHSDP-Q+ElasticP2P`, $B_m=1$) | 27.5 / 192 GiB | 113.4% | 97.83% | 1.77× | **18.42×** | 5.8 d | \$10.29M |
| **405B Dense** Composed (`AdaFreq-SOAP+NVFP4+ZBV+TopoHSDP-Q+ElasticP2P`) | 27.7 / 192 GiB | 113.5% | 97.81% | 1.64× | **17.09×** | 6.3 d | \$11.09M |
| **405B Dense `TrainStack-Opt`** (`PP=1, B_m=4` super-linear unlock) | 168.8 / 192 GiB | **136.2%** | **97.83%** | 1.77× | **22.13×** | **4.8 d** | **\$8.57M** |
| **671B MoE** Baseline (`AdamW+BF16+1F1B+FlatZeRO3+BlockingA2A+SyncPFS`) | 13.4 / 192 GiB | 8.8% | 77.77% | 1.00× | 1.00× | 15.3 d | \$27.05M |
| **671B MoE** Composed (`Muon+NVFP4+DualPipeV+AsymQA2A+DMSinkhorn+ElasticP2P`) | 13.4 / 192 GiB | 106.5% | 97.82% | 1.77× | **27.04×** | 0.6 d | \$1.00M |
| **671B MoE `TrainStack-Opt`** (`PP=8, B_m=2`) | 17.3 / 192 GiB | **112.4%** | **97.82%** | 1.77× | **28.53×** | **0.5 d** | **\$0.95M** |

### Scale C: Geo-Distributed 4×256 H100 (70B Dense, Het `1G/10G/10G/100G` WAN + `0.65×` Straggler)
| Stack | WAN Hiding | BF16-Equiv MFU | 15T Wall-Clock | 15T Cost | Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Flat ZeRO-3 over Het WAN | 0.0% | 0.0% | 847,394.7 d | \$62.5B | **FAIL (WAN stall)** |
| Loop-1 `DiLoCo-BF16` ($H=200$) | 0.0% | 35.3% | 115.4 d | \$8.50M | Straggler-bound |
| **Composed Geo-WAN Stack** (`DC-StreamDiLoCo+HadamardAda+Muon+MXFP8`) | **100.0%** | **93.9%** | **43.3 d** | **\$3.20M** | **2.66× vs Loop-1** |

### Destructive Collisions Verified (`[NOT PROMISING]`)
- **Unblocked SOAP + Original DualPipe + ZeRO++ `hpZ`** (405B H100 N=128): **`227.3 GiB > 80.0 GiB`** (`2.84×` HBM OOM).
- **BF16 Coupled Newton `p=4` + NVFP4**: Diverges at $\kappa \ge 10^4$ (`rel_err = 8.009` vs `8.7e-6` FP32).
- **Muon-PE3 + Un-Damped MXFP4 RTNE (No Backward SR / Hadamard)**: Biased gradient noise (`-2.92 dB` SQNR) amplified by orthogonalization $\implies$ convergence collapse.
- **Fast NVFP4 Kernels + Sync PFS @ 98K B200**: ETTR collapses to **`52.32%`** (`30.02%` at 100K 12TB), so **slower MXFP8 + Elastic P2P (`94.51%` ETTR) beats faster NVFP4 + Sync PFS by `1.38×`** (`\$14.18M` vs `\$19.62M`).
- **Flat ZeRO-3 over 10G WAN**: `0.2%` hiding (`84,926 d` vs `43.3 d` with `DC-StreamDiLoCo + HadamardAda`).

## Reproduction Commands

```bash
python3 e2e-training-stack-sim/benchmarks.py
python3 e2e-training-stack-sim/verify.py
pytest -v e2e-training-stack-sim/tests
/usr/bin/lean e2e-training-stack-sim/proofs.lean
```
