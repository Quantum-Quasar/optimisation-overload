# `point-cloud-3d-sparse-conv-opt`

Kernel-map fused submanifold 3D sparse convolution with hash-free sorted-index rulebook generation for LiDAR and robotics perception.

## Problem Statement
3D LiDAR voxel grids (`256 x 256 x 32`) have `< 0.2%` active occupancy (`4,174` active voxels out of `2,097,152`). Dense 3D convolution wastes `4,778x` FLOPs, open-addressing hash rulebooks suffer catastrophic probe-chain explosions (`364` max tail probes) on clustered LiDAR scan rings, and naive 27-launch explicit gather-GEMM-scatter incurs `27x` kernel launches and `4.63x` HBM traffic.

## Pathways & Headline Results (`seed=42`, `256x256x32` LiDAR cloud, `4,174` active voxels, `11,850` edges, $C=64$ FP16)

| Pathway | Verdict | Launches | Peak Buffer | HBM Traffic | GFLOPs | Lookup Probes (Avg / Max) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`HashFree-SortedRadix-Rulebook`** | `[PROMISING]` | `1` | `0.05 MB` | `0.14 MB` | `0.097` | `13.0 / 13` (deterministic) |
| **`BitmaskFused-ImplicitGEMM-SSC`** | `[PROMISING]` | `1` | `1.03 MB` | `1.25 MB` | `0.097` | `13.0 / 13` |
| **`Dense-3D-Conv-Fallback`** | `[NOT PROMISING]` | `1` | `256.00 MB` | `512.00 MB` | `463.856` | `1.0 / 1` |
| **`OpenAddress-Hash-HighLoad-Rulebook`** | `[NOT PROMISING]` | `27` | `1.52 MB` | `5.79 MB` | `0.097` | `59.9 / 364` |
| **`Naive-27Launch-ExplicitGather-SSC`** | `[NOT PROMISING]` | `27` | `2.89 MB` | `5.79 MB` | `0.097` | `1.0 / 1` |

- **Exactness:** `1.697e-16` FP64 relative $L_2$ error vs dense 3D convolution restricted to active coordinates and `0` rulebook edge mismatches.
- **Formal Verification:** 9 theorems in `proofs.lean` checked in pure Lean 4.36.0 core (`Init`-only, 0 `sorry`).

## Reproduction
```bash
/usr/bin/lean point-cloud-3d-sparse-conv-opt/proofs.lean
python3 point-cloud-3d-sparse-conv-opt/verify.py
pytest -q point-cloud-3d-sparse-conv-opt/
```
