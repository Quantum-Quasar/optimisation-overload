# Mathematical Proofs — `fno-spectral-fft-3d-weather-opt/`

All 10 core distributed scaling, communication pruning, exactness, overlap, and receptive-field barrier theorems are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, zero Mathlib, 0 `sorry`, 0 custom axioms).

## 1. 1D Slab Parallelism Ceiling vs 2D Pencil Decomposition (Lean Theorems 1–2)
On an atmospheric grid $N_x \times N_y \times N_z$ (e.g., $512 \times 512 \times 64$ vertical pressure levels), 1D slab decomposition partitions only along $N_z$, capping active GPUs at $\min(P, N_z) = 64$ and leaving $P - N_z = 192$ GPUs idle on a 256-GPU cluster (Lean Theorem 1). 2D pencil decomposition partitions across $N_y \times N_z = 32{,}768 \gg P$ (Lean Theorem 2), achieving full 256-GPU utilization.

## 2. Exactness & Quadratic Comm Reduction of Early Mode Pruning (Lean Theorems 3–6)
A 3D FNO spectral layer applies a truncated weight tensor $R$ supported strictly on $|k_x| < K_x, |k_y| < K_y, 0 \le k_z < K_z$. Because the 3D DFT is separable ($\mathcal{F}_{xyz} = \mathcal{F}_x \mathcal{F}_y \mathcal{F}_z$) and any mode outside the support is multiplied by zero (Lean Theorem 6), truncating immediately after each 1D FFT axis produces **bit-exact** output (`0.000e+00` FP64 error):
- **Transpose 1 (Z $\to$ Y):** Volume shrinks from $N_x N_y (N_z/2) C$ to $N_x N_y K_z C$ (Lean Theorem 3).
- **Transpose 2 (Y $\to$ X):** Volume shrinks quadratically to $N_x (2K_y) K_z C$ (Lean Theorem 4).
- **1D FFT FLOPs:** Y-axis FFTs run only on $K_z$ pencils and X-axis FFTs only on $2K_y K_z$ pencils (Lean Theorem 5).

## 3. Tucker Spectral Factorization & Overlap Pipeline (Lean Theorems 7–8)
Factorizing $R = G \times_4 U_{\text{in}} \times_5 U_{\text{out}}$ with rank $r \ll C$ cuts spectral parameter memory from $K C^2$ to $K r^2 + 2Cr$ (`64.0x` reduction at $C=128, r=16$; Lean Theorem 7). Overlapping pruned All-to-All micro-chunks with spectral contractions satisfies $\max(T_{\text{comp}}, T_{\text{comm}}) < T_{\text{comp}} + T_{\text{comm}}$ (Lean Theorem 8), lifting total 256-GPU speedup over 1D slab from `7.7x` to `8.7x`.

## 4. Receptive-Field Barrier of Local Halo Convolutions (Lean Theorem 9)
$L$ layers of $3\times 3\times 3$ convolution have periodic $L_\infty$ receptive-field radius $L < N/2$. On a global 3D Poisson / Rossby-wave Green's function, even an oracle local 4-layer stencil suffers `49.6%` relative $L_2$ error.
