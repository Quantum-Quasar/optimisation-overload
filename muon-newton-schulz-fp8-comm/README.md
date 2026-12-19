# Distributed FP8/BF16 Muon Optimizer (`muon-newton-schulz-fp8-comm`)

Wave 29 research lab analyzing master-weight-free FP8/BF16 Muon optimization, low-rank polar-subspace quintic Newton-Schulz (NS5) orthogonalization, exact spectral-norm convergence bounds, and layer-pipelined ZeRO-2/FSDP communication overlap.

## Problem Statement

Standard FP32-master AdamW requires **14.0 B/param** of persistent weight + optimizer state (BF16 weights + FP32 master + FP32 $m_t, v_t$), while FP32-master Muon still requires **10.0 B/param** and incurs heavy $O(K m^2 n)$ full-rank quintic NS5 FLOPs plus blocking ZeRO-2 All-Gather / Reduce-Scatter traffic. Naively dropping FP32 master weights into BF16 with deterministic round-to-nearest (RTN), running NS5 accumulation in pure FP8-E4M3, or running sharded NS5 with 5 blocking Gram All-Reduces per layer all fail catastrophically.

## Pathways Tested

- **Strong Baselines:** `FP32-Master-AdamW` (14.0 B/param), `Full-Rank-BF16-NS5-Muon` (10.0 B/param, FP32 master), `Unoverlapped-Full-Muon` (ZeRO-2).
- **Novel Algorithm 1 (`Subspace-NS-FP8-SR`):** Master-free BF16 weights with unbiased Stochastic Rounding (SR) + blockwise FP8-E4M3 (UE8M0, block=16) momentum (**3.0625 B/param**) + 1-power-iter randomized range sketch $Q \in \mathbb{R}^{m \times r}$ with $r \times r$ spectral normalization and mixed FP8-input / BF16-FP32-accum quintic NS5.
- **Novel Algorithm 2 (`ZeRO2-Muon-Overlap`):** Layer-pipelined FP8-E4M3 gradient Reduce-Scatter + overlapped low-rank NS5 on owned parameter shards + low-rank factor $(Q, \hat{C})$ FP8 All-Gather ($8\times$ fewer elements at $m=n=4096, r=256$).
- **Falsified Dead Ends:**
  - **D1 (`Naive-BF16-RTN-Muon`):** Master-free BF16 weights with deterministic RTN — vanishes below half-ULP (`0.00390625`).
  - **D2 (`Pure-FP8-Accum-NS5`):** Pure FP8-E4M3 tile/polynomial accumulation in quintic NS5 — error amplification $27.927\times$ blows up polar error $8.06\times$.
  - **D3 (`Distributed-Full-NS5-AllReduce`):** 5 sequential Gram All-Reduces per layer — $20.1\times$ comm volume blowup and $752\times$ exposed comm stall.

## Headline Verified Results

| Pathway | State (B/param) | NS5 FLOPs (4096², r=256) | Loss Ratio (140 steps) | Top-$r$ Polar Rel Err | Step Time ($N_{dp}=64$) | Exposed Comm | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FP32-Master-AdamW` | 14.0000 | — | 0.0006 | — | — | — | Baseline |
| `Full-Rank-BF16-NS5-Muon` | 10.0000 | 2.062 TFLOPs | 0.0519 | — | 483.29 ms | 48.04 ms | Baseline |
| **`Subspace-NS-FP8-SR`** | **3.0625** (**4.57x**) | **50.10 GFLOPs** (**41.15x**) | **0.0537** | **0.2097** (spec 1.137) | — | — | **`PROMISING`** |
| **`ZeRO2-Muon-Overlap`** | **3.0625** | **50.10 GFLOPs** | **0.0537** | **0.2097** | **427.26 ms** | **0.36 ms** (**98.1% ovlp**) | **`PROMISING`** |
| `Naive-BF16-RTN-Muon` (D1) | 4.0000 | 2.062 TFLOPs | 0.8789 (**16.4x worse**) | — | — | — | **`NOT PROMISING`** |
| `Pure-FP8-Accum-NS5` (D2) | 3.0625 | 2.062 TFLOPs | — | 1.6907 (**8.06x worse**) | — | — | **`NOT PROMISING`** |
| `Distributed-Full-NS5-AllReduce` (D3) | 10.0000 | 2.062 TFLOPs | — | — | 706.20 ms (**1.65x slower**) | 270.95 ms (**752x worse**) | **`NOT PROMISING`** |

## Reproduction

```bash
/usr/bin/lean muon-newton-schulz-fp8-comm/proofs.lean
python3 muon-newton-schulz-fp8-comm/verify.py
pytest -q muon-newton-schulz-fp8-comm/
```
