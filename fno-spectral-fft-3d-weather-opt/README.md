# `fno-spectral-fft-3d-weather-opt/` — Distributed 3D Pencil FFT & Truncated-Mode FNO Kernels

Wave 41–42 Scientific AI Lab investigating distributed 3D Fourier Neural Operator (FNO) kernels for global weather and climate PDE emulation ($512 \times 512 \times 64$ atmospheric grids across 256 GPUs).

## Problem Statement
Standard 1D slab-decomposed 3D FNO hits two walls on weather clusters: (1) vertical levels $N_z = 64$ hard-cap 1D slab parallelism at 64 GPUs, leaving 75% of a 256-GPU cluster idle, and (2) unpruned full-grid All-to-All transposes communicate high-frequency modes that the FNO weight tensor immediately zeroes out.

## Pathways Tested
- **`Pruned-Pencil-FNO-AllToAll` (`[PROMISING]`):** 2D pencil decomposition that truncates high frequencies immediately after each 1D FFT axis ($N_z/2 \to K_z$ before Transpose 1; $N_y \to 2K_y$ before Transpose 2), achieving bit-exact (`0.000e+00`) FP64 parity and `7.7x` speedup on 256 GPUs.
- **`Overlap-Factorized-Tucker-FNO` (`[PROMISING]`):** Tucker rank-$r$ spectral factorization (`64.0x` parameter compression at $C=128, r=16$) overlapped with pruned All-to-All micro-chunks (`8.7x` speedup).
- **`Slab-1D-Decomp-FullGrid` (`[NOT PROMISING]`):** Caps at 64/256 GPUs and communicates `7.11x` more bytes/GPU.
- **`Naive-Spatial-Halo-Conv3x3` (`[NOT PROMISING]`):** Finite receptive field fails global 3D Poisson/Rossby Green's function (`49.60%` oracle lower-bound error).
- **`Aggressive-Mode-Drop-K2` (`[NOT PROMISING]`):** Over-truncating to $K=2$ loses `54.65%` relative $L_2$ energy on $k^{-5/3}$ Kolmogorov turbulence.

## Reproduction
```bash
/usr/bin/lean fno-spectral-fft-3d-weather-opt/proofs.lean
python3 fno-spectral-fft-3d-weather-opt/verify.py
pytest -q fno-spectral-fft-3d-weather-opt/
```
