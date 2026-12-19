# Two-Level NVFP4 Dual-Scale Hadamard GEMM (`NVFP4-DualHadamard`)

Formal Lean 4 verification and deterministic NumPy simulation of Blackwell-style **Two-Level NVFP4** (`E2M1` payloads + block-16 `FP8-E4M3` micro-scales + `FP32` tensor-level scale) paired with **block-64 Rademacher Hadamard outlier rotation**, benchmarked against `MXFP4-E8M0` (block-32 power-of-2 scales), `NVFP4-Unrotated`, `Naive-FP4`, and `BF16` on heavy-tailed LLM activation/weight GEMMs.

## Architecture Summary
1. **Exact Orthogonal Outlier Flattening**: Applies a shared block-64 Rademacher Hadamard transform $H_{64} = \frac{1}{\sqrt{64}} W_{64} \operatorname{diag}(d)$ to both operands along the reduction dimension $K$:
   $$(X H_{64})(W H_{64})^T = X (H_{64} H_{64}^T) W^T = X W^T.$$
   Sparse coordinate outliers of amplitude $M$ are flattened in $\ell_\infty$ norm by $\sqrt{64} = 8\times$ while preserving exact $\ell_2$ energy and inner products.
2. **Two-Level Dual Scaling**:
   - **Tensor-level FP32 scale** $s_{\text{tensor}} = \frac{\operatorname{amax}(X)}{6 \cdot 448}$ maps the tensor's maximum block scale onto the top of `FP8-E4M3FN` (`448.0`), preventing overflow beyond `448 * 6 = 2,688` at `< 0.001` bits/element amortized overhead (`N >= 32,768`).
   - **Block-16 FP8-E4M3 micro-scales** provide `8` fractional steps per octave (max overshoot `12.5%`) instead of `E8M0`'s `1` power-of-2 step per octave (max overshoot `100%`), eliminating the `E8M0` sawtooth SNR ripple for only `+0.25` bits/element (`4.50` vs `4.25` bits/elem; `>3.55x` compression vs `BF16`).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (**zero** `import Mathlib`, **zero** `sorry`, **zero** custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `nvfp4_dual_scale_dynamic_range` | E4M3 micro-scale spans `229,376x` (`448 * 2^9`), and dual-scale FP32+E4M3 strictly exceeds single-level dynamic range. |
| 2 | `hadamard_4_norm_preservation` | Exact integer-scaled `H_4` preserves $\ell_2$ norm squared (`\|H_4 x\|_2^2 = 4 \|x\|_2^2`) for all $x \in \mathbb{Z}^4$. |
| 3 | `hadamard_4_inner_product_invariance` | Exact GEMM inner-product invariance: $\langle H_4 x, H_4 w \rangle = 4 \langle x, w \rangle$ for all $x, w \in \mathbb{Z}^4$. |
| 4 | `hadamard_spike_infinity_norm_flattening` | A coordinate spike $(M,0,0,0)$ flattens in $\ell_\infty$ norm by exact factor $\sqrt{4} = 2$ (generalizes to $\sqrt{d}$). |
| 5 | `e4m3_fractional_scale_precision_beats_e8m0` | E4M3 (`3` mantissa bits $\Rightarrow 8$ steps/octave, `12.5%` max overshoot) strictly beats E8M0 (`0` mantissa bits, `100%` max overshoot). |
| 6 | `e8m0_sawtooth_scale_waste_bound` | Just above any power of 2 ($8q < a \le 9q$), E8M0 wastes $\ge 7q$ vs E4M3's $< q$ ($>7\times$ less wasted dynamic range). |
| 7 | `nvfp4_vs_mxfp4_bit_overhead_bound` | Exact effective bit-widths: Naive `4.00`, MXFP4 `4.25`, NVFP4 `4.50` (`+0.25` delta; `>3.55x` vs BF16, `>7.11x` vs FP32). |
| 8 | `tensor_scale_amortization_bound` | Amortizing a 32-bit FP32 tensor scale over $N \ge 32,768$ elements adds $< 0.001$ bits/element. |
| 9 | `single_level_e4m3_overflow_cliff` | Any magnitude $A > 2,688$ (`448 * 6`) overflows single-level E4M3+E2M1 and strictly requires $s_{\text{tensor}} \ge 2$. |

## Verified Benchmark Metrics (`sim.py`, `128x512 @ 512x256`, seed `42`)

| Workload | $\ell_\infty$ Flatten | Naive-FP4 | MXFP4-E8M0 | NVFP4-Unrot | **NVFP4-DualHadamard** | Gain vs MXFP4 | BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian` | `1.19x` | `14.32 dB` | `15.54 dB` | `17.33 dB` | **`17.38 dB`** (`l2=0.1352`) | **`+1.84 dB`** | `52.55 dB` |
| `student_t3` | `5.18x` | `4.60 dB` | `14.35 dB` | `17.63 dB` | **`17.29 dB`** (`l2=0.1366`) | **`+2.94 dB`** | `52.48 dB` |
| `outlier_12sigma_cross` | `2.17x` | `10.00 dB` | `9.07 dB` | `11.04 dB` | **`14.40 dB`** (`l2=0.1905`) | **`+5.33 dB`** | `53.35 dB` |
| `outlier_20sigma_cross` | `3.18x` | `5.87 dB` | `3.36 dB` | `6.38 dB` | **`11.34 dB`** (`l2=0.2712`) | **`+7.98 dB`** | `54.57 dB` |

Additional ablations:
- **E8M0 Scale-Phase Sawtooth (`phase = 1.05x`)**: `NVFP4-E4M3 = 20.42 dB` (phase-flat) vs `MXFP4-E8M0 = 18.32 dB` (**`+2.10 dB`** advantage).
- **Single-Level E4M3 Overflow Cliff (`X_std = 2000`, `amax > 2688`)**: `Dual-Scale NVFP4 = 17.54 dB` (`l2=0.1327`) vs `Single-Scale E4M3 = 11.07 dB` (`l2=0.2794`, **`+6.47 dB`** advantage).

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
