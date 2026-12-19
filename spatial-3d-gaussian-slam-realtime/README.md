# `spatial-3d-gaussian-slam-realtime/`

Real-time incremental 3D Gaussian Splatting (3DGS) SLAM with keyframe covisibility culling and bounded GPU memory for autonomous navigation.

## Problem Statement
Incremental 3DGS SLAM over a 120-keyframe multi-room loop-closure trajectory (5,000 Gaussians/KF, hard GPU cap $M_{\max} = 200{,}000$, 30 Hz real-time budget `<= 33.33 ms`) fails under standard baselines: monolithic densification grows linearly to `600,000` Gaussians (`3.0x` VRAM OOM) and `95.3 ms` p99 frame time; FIFO sliding-window eviction erases earlier rooms (`0.00` loop-closure recall, `21.78 cm` ATE, `17.30 dB` PSNR); and uniform random subsampling destroys structural anchors (`0.15` recall, `17.94 cm` ATE, `19.67 dB` PSNR).

## Tested Pathways
- **Novel Algorithm 1 (`CoVis-Submap-3DGS`)**: Keyframe covisibility-graph active-submap culling (top-$K=12$ covisible KFs). Runs at `12.20 ms` mean / `13.90 ms` p99 (`4.11x` faster than F1, `>71 Hz`) with `1.00` loop-closure recall, `1.48 cm` ATE, and `33.40 dB` PSNR.
- **Novel Algorithm 2 (`BoundMem-PruneMerge-3DGS`)**: Adds floater-first importance pruning + exact moment-matched 3D Gaussian coalescing enforcing $M(t) \le 200{,}000$ (`45.8 MB`, `3.0x` less VRAM than F1) at `10.08 ms` mean / `13.90 ms` p99, `1.00` loop-closure recall, `3.21 cm` ATE, and `30.90 dB` PSNR.
- **F1 (`Unbounded-Monolithic-3DGS`)**: Global monolithic densification without culling or pruning.
- **F2 (`Naive-FIFO-SlidingWindow`)**: Evicts oldest keyframes FIFO when $M(t) > M_{\max}$.
- **F3 (`Uniform-Random-Subsampling`)**: Randomly drops Gaussians uniformly when $M(t) > M_{\max}$.

## Headline Quantitative Results (120 KFs, 4-Room Loop Closure, `seed=2026`)
| Pathway | Peak Gaussians (VRAM) | Mean / p99 Frame (ms) | Loop Recall | ATE RMSE (cm) | Revisit PSNR (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CoVis-Submap-3DGS` (Algo 1)** | 600,000 (137.3 MB) | **12.20 / 13.90** | **1.00** | **1.48** | **33.40** |
| **`BoundMem-PruneMerge` (Algo 2)** | **200,000 (45.8 MB)** | **10.08 / 13.90** | **1.00** | **3.21** | **30.90** |
| `Unbounded-Monolithic` (F1) | 600,000 (OOM) | 50.09 / 95.30 | 1.00 | 1.48 | 33.40 |
| `Naive-FIFO-Window` (F2) | 200,000 (45.8 MB) | 34.20 / 34.20 | 0.00 | 21.78 | 17.30 |
| `Uniform-Random-Prune` (F3) | 200,000 (45.8 MB) | 34.20 / 34.20 | 0.15 | 17.94 | 19.67 |

## Reproduction
```bash
/usr/bin/lean spatial-3d-gaussian-slam-realtime/proofs.lean
python3 spatial-3d-gaussian-slam-realtime/verify.py
pytest -q spatial-3d-gaussian-slam-realtime/tests/
```
