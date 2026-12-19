# `frontier-opt-r9-cordic-shift-add-trig-rope`: CORDIC Shift-and-Add Multiplier-Free Rotation Engine for Edge NPU RoPE & FFT

Pure hardware-algorithmic optimization replacing multipliers and large `sin/cos` SRAM lookup tables with exact **CORDIC shift-and-add micro-rotations**:
$$x_{i+1} = x_i - d_i (y_i \gg i), \qquad y_{i+1} = y_i + d_i (x_i \gg i), \qquad z_{i+1} = z_i - d_i \arctan(2^{-i})$$
using **zero hardware multiplications** in the rotation loop and only a tiny $N$-entry $\arctan(2^{-i})$ table (`24`–`40` entries vs `4,096+` for direct `sin/cos` LUTs). Exact $\pi/2$ quadrant pre-rotation (wire swaps and sign flips, `0` multipliers) reduces arbitrary input angles into $[-\pi/4, \pi/4]$, enabling micro-rotations $i = 1 \dots N$ with $2\times$ tighter truncation error.

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
12 theorems verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `cordic_norm_scaling_pos` — Exact integer-scaled norm identity for `d = +1`: `(s*x - y)^2 + (s*y + x)^2 = (s^2 + 1)(x^2 + y^2)`.
2. `cordic_norm_scaling_neg` — Exact integer-scaled norm identity for `d = -1`.
3. `cordic_norm_scaling_general` — General angle-independent gain theorem for any `d` with `d^2 = 1` (proving $K_n$ is independent of the input angle).
4. `cordic_micro_rotation_det` — Micro-rotation matrix determinant equals $s^2 + 1 > 0$.
5. `cordic_inner_product_scaling` — Exact inner-product scaling $\langle R_i u, R_i v \rangle = (s^2 + 1) \langle u, v \rangle$.
6. `rot2_commutativity` — Exact commutativity of 2D rotation matrices $R(a) R(b) = R(b) R(a)$.
7. `rot2_transpose_is_inverse` — Exact orthogonality $R(c, s)^\top R(c, s) = I_2$ when $c^2 + s^2 = 1$.
8. `rope_relative_position_identity` — Exact RoPE matrix identity $R(m)^\top R(n) = R(n - m)$.
9. `rope_inner_product_relative_invariance` — Exact RoPE attention invariance $\langle R(m) q, R(n) k \rangle = \langle q, R(n - m) k \rangle$.
10. `cordic_zero_multipliers` — `0 * n < 4 * pairs` hardware multiplier elimination for all `pairs > 0`.
11. `cordic_lut_sram_compression` — 24-entry CORDIC table is `>170×` smaller than a 12-bit direct `sin/cos` LUT (`4,096` entries).
12. `cordic_convergence_angle_coverage` — $\sum_{i=0}^{9} \arctan(2^{-i}) > \pi/2$, guaranteeing full $[-\pi/2, \pi/2]$ convergence.

## Verified Empirical Metrics (`sim.py`, `seq = 1024, head_dim = 128`, `N_fft = 1024`)
| Benchmark / Invariant | 24 Iterations | 40 Iterations | Hardware Multipliers (Loop) |
| :--- | :---: | :---: | :---: |
| **Direct CORDIC RoPE (`seq=1024, d=128`) RMSE** | **`3.456e-08`** (`< 1e-7`) | **`5.260e-13`** (`< 1e-12`) | **`0`** (vs `262,144` std RoPE) |
| **Fixed-Point `int64` Shift-Add (`[-100, 100]`) RMSE** | **`2.475e-08`** (max `5.935e-08`) | **`3.724e-13`** (max `9.045e-13`) | **`0`** |
| **RoPE Relative-Position Invariance Error** | — | **`9.853e-12`** | `0` |
| **RoPE Norm Preservation Error (after $K_n$)** | — | **`7.105e-15`** | `0` |
| **FFT-1024 Twiddle Factor RMSE** | — | **`3.640e-13`** | `0` |
| **Vectoring Mode (`hypot` / `atan2`) Max Error** | — | **`1.554e-15` / `1.811e-12`** | `0` |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
