# Fused Single-AllReduce Global Gradient-Norm Clipping vs Per-Layer Sync Overhead

## Problem Statement
Global L2 gradient-norm clipping over $L = 291\text{–}1137$ sharded parameter tensors across $N = 8\text{–}256$ GPUs becomes severely latency-bound when implemented with per-layer AllReduces or per-tensor `.item()` host synchronizations, consuming `21%–26%` of total training step time.

## Pathways Tested
- **Novel A1 (`Fused-MultiTensor-SingleAllReduce-Clip`)**: Fuses all $L$ local squared norms into 1 multi-tensor kernel (`_foreach_norm`), executes **1** 8-byte scalar AllReduce, and scales all gradients on-device in 1 fused kernel with `0` host syncs (`0.00e+00` FP64 parity error, `1.000000` cosine similarity).
- **Novel A2 (`Async-Overlap-TwoStage-NormClip`)**: Overlaps local squared-norm accumulation with the trailing backward ReduceScatter, hiding the HBM norm-read pass and cutting clipping latency to `2.70–4.31 ms` (`0.66%–3.17%` of step time) — `8.05x–34.77x` faster than D1 and `5.22x–10.94x` faster than D2.
- **Dead End D1 (`PerLayer-AllReduce-SyncClip`)**: `L` separate AllReduces + `L` host syncs + `2L` kernels (`21.72–150.03 ms`, eating `21.6%–25.6%` of step time).
- **Dead End D2 (`Unfused-PerTensor-HostSync`)**: `2L` separate kernels + `L` `.item()` host syncs (`14.09–47.19 ms`, `5.22x–10.94x` slower than A2).
- **Dead End D3 (`Local-PerRank-Independent-Clip`)**: Skips the global AllReduce by clipping each rank independently; catastrophically distorts the global gradient direction under shard norm imbalance (`cosine_sim = 0.4029`, `rel_l2_err = 109.3%`).

## Headline Quantitative Results
| Workload | `A2_AsyncOverlapClip` (`% Step`) | `A1_FusedSingleAllR` | `D1_PerLayerAllR` (Slowdown) | `D2_UnfusedSync` (Slowdown) | `D3_LocalClip` (Direction) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-8B (8xH100, L=291)** | `2.70 ms` (`3.17%`) | `4.04 ms` | `21.72 ms` (`8.05x`) | `14.09 ms` (`5.22x`) | `4.01 ms` (**cos=0.40**) |
| **Llama-70B (64xH100, L=723)** | `2.98 ms` (`0.93%`) | `4.44 ms` | `69.15 ms` (`23.22x`) | `29.02 ms` (`9.75x`) | `4.39 ms` (**cos=0.40**) |
| **Frontier-405B (256xH100, L=1137)** | `4.31 ms` (`0.66%`) | `6.43 ms` | `150.03 ms` (`34.77x`) | `47.19 ms` (`10.94x`) | `6.34 ms` (**cos=0.40**) |

## Reproduction
```bash
/usr/bin/lean grad-clip-global-norm-fused-allr/proofs.lean
python3 grad-clip-global-norm-fused-allr/verify.py
pytest -q grad-clip-global-norm-fused-allr/
```
