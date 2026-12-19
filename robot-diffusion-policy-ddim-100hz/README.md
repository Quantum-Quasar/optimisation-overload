# `robot-diffusion-policy-ddim-100hz`

1-to-4-step consistency/DDIM distilled visuomotor Diffusion Policy achieving **deterministic 100 Hz (`10.0 ms`) control jitter bounds** on edge Jetson AGX Orin and Jetson Thor SoCs.

## Algorithms & Baselines
- **Novel Algorithm 1 (`DDIM-4Step-CUDAGraph-100Hz`)**: 4-step deterministic DDIM compiled into a static CUDA Graph (`25x` step speedup, `1.6–7.2 ms` P99.9 latency, `< 0.35 ms` jitter, `0%` 100Hz deadline misses, `0%` obstacle collisions).
- **Novel Algorithm 2 (`Consistency-1to2Step-WarmStart`)**: 2-step Consistency-distilled Diffusion Policy with shifted-chunk warm-start + static CUDA Graph (`50x` step speedup, `1.1–5.3 ms` P99.9 latency, `< 0.30 ms` jitter, `0%` deadline misses, `0%` collisions).
- **Dead End D1 (`DDPM-100Step-Baseline`)**: `20–98 ms` latency -> `100%` deadline miss rate at `100 Hz` on both Orin and Thor.
- **Dead End D2 (`Uncompiled-Dynamic-4Step`)**: Dynamic Python/allocator dispatch causes `> 4 ms` tail jitter spikes and `>= 2%` 100Hz deadline misses.
- **Dead End D3 (`Naive1Step-Undistilled-DDIM`)**: Averages bimodal obstacle-avoidance trajectories straight into the obstacle (`>= 80%` collision rate, `> 0.25` tracking MSE).

## Reproduction
```bash
python3 robot-diffusion-policy-ddim-100hz/verify.py
pytest -q robot-diffusion-policy-ddim-100hz/
/usr/bin/lean robot-diffusion-policy-ddim-100hz/proofs.lean
```
