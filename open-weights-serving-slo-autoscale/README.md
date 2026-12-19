# `open-weights-serving-slo-autoscale`

Predictive cold-start-aware GPU autoscaling with pipelined layer-wise RDMA/NVMe weight-streaming snapshot restore eliminating scale-out TTFT SLO violations for open-weights 70B LLM serving.

## Problem Statement
Serving a 70B FP8 open-weights model (`70 GB` weights, `80` layers, `250 ms` TTFT SLO) under bursty traffic spikes exposes a brutal trade-off: reactive HPA with S3 weight pulls (`48.0 s` cold start) violates `26.3%` of requests during flash crowds, while static peak hot pools waste `81.0%` of GPU-hours idling.

## Pathways Tested
- **Algo 1 (`LayerStream-RDMA-NVMe-Restore`) `[PROMISING]`**: Peer-GPU 400G InfiniBand RDMA (`50 GB/s`) / local NVMe RAID-0 (`20 GB/s`) CRIU/CUDA snapshot restore + pipelined layer-wise compute overlap, cutting effective cold start from `48.0 s` to `1.62 s` (`29.63x`).
- **Algo 2 (`Predictive-LeadTime-MPC-Autoscale`) `[PROMISING]`**: EWMA-smoothed conformal lead-time forecaster over $\Delta_{\text{cold}} = 2\text{ s}$ + asymmetric cooldown hysteresis paired with `LayerStream-RDMA-NVMe-Restore`.
- **F1 (`Reactive-HPA-S3-ColdStart`) `[NOT PROMISING]`**: Reactive 85% utilization HPA + `48.0 s` blocking S3 weight pull and CUDA init.
- **F2 (`Static-Peak-HotPool`) `[NOT PROMISING]`**: Always-on peak-provisioned hot GPU pool (`34` 4-GPU replicas = `136` GPUs).

## Headline Quantitative Results (3,600s Bursty Trace, 417,696 Requests, 70B FP8, Seed `20261218`)

| Method | Effective Cold Start | TTFT SLO Violations | GPU-Hours Consumed | Idle GPU Waste | Savings vs F2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LayerStream-RDMA-NVMe-Restore` (Algo 1) | **1.62 s** (`29.63x`) | **0.00%** (0) | **35.68 GPU-hrs** | **27.74%** | **-73.8%** |
| `Predictive-LeadTime-MPC-Autoscale` (Algo 2) | **1.62 s** (`29.63x`) | **0.00%** (0) | **38.21 GPU-hrs** | **32.52%** | **-71.9%** |
| `Reactive-HPA-S3-ColdStart` (F1) | 48.00 s | 26.34% (110,014) | 43.43 GPU-hrs | 49.08% | -68.1% |
| `Static-Peak-HotPool` (F2) | 0.00 s | 0.00% (0) | 136.00 GPU-hrs | 81.04% | 0.0% |

- **Lean 4 Proofs:** 9 theorems verified in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms).

## Reproduction
```bash
/usr/bin/lean open-weights-serving-slo-autoscale/proofs.lean
python3 open-weights-serving-slo-autoscale/verify.py
pytest -q open-weights-serving-slo-autoscale/
```
