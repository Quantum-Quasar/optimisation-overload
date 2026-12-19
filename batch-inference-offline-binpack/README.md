# Offline 24-Hour Batch-API Sequence Packing & Spot-GPU Scheduling (`batch-inference-offline-binpack`)

**Wave 59 — Lab 3**: Offline 24-hour batch-API length-sorted sequence packing (FFD & streaming window-bucketed) composed with micro-batch checkpointed preemptible Spot-GPU scheduling, multiplying tokens/dollar by **7.37x–8.83x** (well above the 3.5x target) while meeting the 24-hour SLA.

## Problem Statement

Online-style FIFO batching on heavy-tailed sequence lengths wastes `63.2%` of GPU FLOPs on intra-batch padding (`36.8%` packing efficiency). Running on On-Demand GPUs (`$3.00/hr`) compounds this waste, whereas running naive uncheckpointed macro-batches on Spot GPUs (`$0.90/hr`, MTBF `3.0h`) loses `46.9%` of compute to preemption restarts and blows past the 24h SLA.

## Headline Results (`seed=42`, `4,800` heavy-tailed job templates, 4-GPU pool, 24h SLA)

| Policy | Verdict | Packing Eff. | Total Cost | Tokens / Dollar | TPD Gain | Wall Time | 24h SLA | Preemption Waste |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LengthSorted-FFD-Spot-Checkpoint` | `[PROMISING]` | **`99.5%`** | **`$32.49`** | **`93.7M / $`** | **`8.83x`** | `9.0 h` | `PASS` | `0.7%` |
| `WindowBucket-Spot-Hybrid` | `[PROMISING]` | `83.0%` | `$38.91` | **`78.2M / $`** | **`7.37x`** | `10.8 h` | `PASS` | `0.6%` |
| `FIFO-Padded-OnDemand` | `[NOT PROMISING]` | `36.8%` | `$286.81` | `10.6M / $` | `1.00x` | `23.9 h` | `PASS` | `0.0%` |
| `Naive-Spot-NoCheckpoint-MacroBatch` | `[NOT PROMISING]` | `36.8%` | `$162.10` | `18.8M / $` | `1.77x` | `45.0 h` | `FAIL` | `46.9%` |
| `LengthSorted-OnDemand-Only` | `[NOT PROMISING]` | `99.5%` | `$106.24` | `28.6M / $` | `2.70x` | `8.9 h` | `PASS` | `0.0%` |

## Reproduction

```bash
python3 batch-inference-offline-binpack/verify.py
pytest -q batch-inference-offline-binpack/
/usr/bin/lean batch-inference-offline-binpack/proofs.lean
```
